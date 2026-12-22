// The engine's GX layer, drawn from its objects.
//
// Entry hooks on the GX immediate-context draw and dispatch methods snapshot
// the pending state they are handed and record the draw from the GX objects;
// the method then writes a host-draw token (a NOP) where its commit and draw
// packets would go, and the command processor draws from the record at the
// token. Hooks on GX's passes (copies, fills, clears, uploads), Scaleform's and
// YEBIS's draws and the Gnm wrapper's emitters do the same for theirs.
#include "guest_abi.h"
#include "engine/yebis_bind.h"
#include "hle/menu_layers.h"
#include "hle/modules.h"

#include "core/memory.h"
#include "core/portable.h"
#include "core/tally.h"
#include "core/thunk.h"
#include "decomp/decomp.h"
#include "decomp/gx/constant_engine.h"
#include "decomp/gx/dead_packets.h"
#include "decomp/gx/dma.h"
#include "decomp/gx/draw.h"
#include "decomp/gx/draw_tags.h"
#include "host/cb_capture.h"
#include "host/draw_hooks.h"
#include "host/cb_proof.h"
#include "host/draw_digest.h"
#include "host/host_lists.h"
#include "engine/addr.h"
#include "host/gpu.h"
#include "host/gxvk.h"
#include "host/gxvk_homes.h"
#include "host/gnm_usage.h"
#include "host/gxvk_lists.h"
#include "host/mw_native.h"
#include "host/vertex_recorded.h"
#include "engine/gx_resources.h"
#include "engine/hud_layout.h"
#include "engine/live_resolution.h"
#include "engine/gx_state.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <immintrin.h>
#include <new>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <thread>
#include <utility>
#include <vector>

namespace {

using ull = unsigned long long;

enum Kind : std::uint8_t {
    // GX immediate context (the hook id is the kind).
    kDraw,
    kDrawIndexed,
    kDrawInstanced,
    kDrawIndexedInstanced,
    kDrawIndirect,
    kDrawIndexedIndirect,
    kCommit,
    kDispatch,
    kDispatchIndirect,
    // Gnm packet emitters.
    kEmitAuto,
    kEmitOffset2,
    kEmitIndirect,
    kEmitIndexIndirect,
    kEmitIndex2,
    kEmitIndex2b,
    kEmitDispatch,
    kEmitDispatchIndirect,
    kEmitDispatchQueue,
    // GX UpdateSubresource (how constant buffers are written).
    kUpdateSubresource,
    // GX buffer-copy passes (copy tokens, BBHOST_GX_NATIVE_COPIES).
    kCopyBuffers,
    kCopyBuffer,
    // YEBIS's own D3D11-shaped context draw (YEBIS tokens).
    kYebisDraw,
    // GX's deferred colour-clear pass, timed to size up the clear family.
    kClearColour,
    // The fill primitive and the per-slice colour clear, as fill tokens.
    kFill,
    kClearRtv,
    kUploadTexture,
    kCopyTexture,
    // The Scaleform HAL's draws (0x73e670 indexed,
    // 0x73e6b0 instanced, 0x73e640 non-indexed) and the Gnm wrapper's
    // index-buffer bind (0x14752c0), which is the index buffer the HAL bound.
    kScaleformDraw,
    kScaleformDrawInstanced,
    kScaleformDrawAuto,
    kSetIndexBuffer,
    // The wrapper's user-data write (0x14764a0: cb, stage, first SGPR, dwords,
    // count), which is how a resource the layout routes to the SGPRs directly
    // reaches them when it is appended.
    kSetUserData,
    // The wrapper's other user-data writers and its
    // state setters (the host keeps the wrapper's context state per command
    // buffer), the depth decompress pass and the depth-stencil clear pass.
    kUd4a,
    kUd8,
    kUd4b,
    kUd1,
    kUdPtr,
    kSetVs,
    kSetPs,
    kSetRt,
    kSetDsv,
    kSetViewport,
    kSetScreenScissor,
    kSetVte,
    kSetScMode,
    kSetBlend,
    kSetTargetMask,
    kSetDsControl,
    kSetStencilControl,
    kSetStencilRef,
    kSetPrimType,
    kSetNumInstances,
    kSetIndexSize,
    kSetClip,
    kSetPrimSetup,
    kSetStages,
    kSetColorControl,
    kSetRenderControl,
    kSetStencilClear,
    kSetVportScissor,
    kSetIndxOffset,
    // The compute program setter and SET_BASE (indirect arguments).
    kSetCs,
    kSetBase,
    // The compute-typed user-data writers (COMPUTE_USER_DATA, SET_SH_REG with
    // the shader-type bit): N dwords, 8, 4, 1 and a pointer.
    kCsUdN,
    kCsUd8,
    kCsUd4,
    kCsUd1,
    kCsUdPtr,
    // The asynchronous compute ring's own setters (gx_upload_initial_data,
    // texture initial data): an 8-dword compute-typed user-data writer
    // (0x148ab60, a T#) and the program bind (0x148a870, through the
    // library's sceGnmSetCsShader rather than 0x1475840).
    kCsUd8b,
    kSetCsQueue,
    kDepthDecompress,
    kDepthStencilClearPass,
    // GX shader creators (per-shader compiles, step 4): the Sony shader container.
    kCreateShader156,    // 0x2566d00: containers of type 1 (vertex), 5 and 6
    kCreateShader15,     // 0x2566f20: types 1 and 5
    kCreatePixelShader,  // 0x25672d0: type 2
    kCreateComputeShader,  // 0x25673e0: type 4
    // GX's CopyStructureCount (0x2568be0: ctx, -, destination holder, offset,
    // UAV view): a count copy token (BBHOST_GX_COUNT_COPIES).
    kCopyStructureCount,
    // YEBIS's compute pass (yebis_gnm_dispatch 0x15fbd10: ctx, x, y, z): a
    // dispatch token from YEBIS's own state (BBHOST_GX_YEBIS_DISPATCH).
    kYebisDispatch,
    // GX's hull-shader creator (0x2566e10: ctx, object** out, container,
    // size - the domain creator's shape): the native hull pipelines' prebuild
    // learns the game's hull shaders when the game creates them.
    kCreateHullShader,
    kKinds
};
const char* const kKindName[kKinds] = {
    "Draw", "DrawIndexed", "DrawInstanced", "DrawIndexedInstanced", "DrawIndirect", "DrawIndexedIndirect", "CommitOnly",
    "Dispatch", "DispatchIndirect", "emit DRAW_INDEX_AUTO", "emit DRAW_INDEX_OFFSET_2", "emit DRAW_INDIRECT",
    "emit DRAW_INDEX_INDIRECT", "emit DRAW_INDEX_2", "emit DRAW_INDEX_2 (b)", "emit DISPATCH_DIRECT",
    "emit DISPATCH_INDIRECT", "emit DISPATCH_DIRECT (compute queue)", "UpdateSubresource", "copy buffers", "copy buffer", "YEBIS draw", "deferred colour clear",
    "fill", "clear render target", "texture upload", "texture copy",
    "Scaleform draw", "Scaleform instanced draw", "Scaleform non-indexed draw", "set index buffer", "set user data",
    "set user data (4)", "set user data (8)", "set user data (4b)", "set user data (1)", "set user data pointer", "set VS", "set PS",
    "set render target", "set depth target", "set viewport", "set screen scissor", "set VTE", "set SC mode", "set blend", "set target mask",
    "set depth-stencil control", "set stencil control", "set stencil ref", "set primitive type", "set instances", "set index size",
    "set clip control", "set primitive setup", "set shader stages", "set colour control", "set render control", "set stencil clear",
    "set viewport scissor", "set index offset", "set CS", "set base", "set CS user data (n)", "set CS user data (8)", "set CS user data (4)",
    "set CS user data (1)", "set CS user data pointer", "set CS user data (8, compute ring)", "set CS (compute ring)", "depth decompress pass", "depth-stencil clear pass",
    "create shader (types 1, 5, 6)", "create shader (types 1, 5)", "create pixel shader", "create compute shader",
    "CopyStructureCount", "YEBIS dispatch", "CreateHullShader"};
bool is_dispatch(int k) { return k == kDispatch || k == kDispatchIndirect; }

// Binary Ninja addresses (guest VA at the preferred slide) and the prologue
// each hook displaces: whole, position-independent instructions, >= 14 bytes.
struct Hook {
    std::uint64_t va;
    std::uint8_t n;
    std::uint8_t bytes[20];
};
#define BB_PUSH6 0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53
#define BB_PUSH4_ECX 0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xce
#define BB_PUSH2_ESI 0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x41, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x4b, 0x08
#define BB_YEBIS_DRAW 0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7
// GX's immediate methods as decomp/gx/draw.cpp numbers them: the kind it
// hands gx_hook is the hook id the stub over the game's method handed.
constexpr bool same_kind(Kind ours, decomp_gx::MethodKind theirs) { return static_cast<std::uint64_t>(ours) == static_cast<std::uint64_t>(theirs); }
static_assert(same_kind(kDraw, decomp_gx::kGxDraw) && same_kind(kDrawIndexed, decomp_gx::kGxDrawIndexed) &&
              same_kind(kDrawInstanced, decomp_gx::kGxDrawInstanced) && same_kind(kDrawIndexedInstanced, decomp_gx::kGxDrawIndexedInstanced) &&
              same_kind(kDrawIndirect, decomp_gx::kGxDrawInstancedIndirect) &&
              same_kind(kDrawIndexedIndirect, decomp_gx::kGxDrawIndexedInstancedIndirect) && same_kind(kCommit, decomp_gx::kGxCommit) &&
              same_kind(kDispatch, decomp_gx::kGxDispatch) && same_kind(kDispatchIndirect, decomp_gx::kGxDispatchIndirect));
const Hook kHooks[kKinds] = {
    {0x25696c0, 14, {BB_PUSH6, 0x50}},                    // push rbp .. push rbx; push rax
    {0x2569780, 14, {BB_PUSH6, 0x50}},
    {0x2569840, 14, {BB_PUSH6, 0x50}},
    {0x2569900, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x18}},  // ...; sub rsp, 0x18
    {0x25699d0, 14, {BB_PUSH6, 0x50}},
    {0x2569ab0, 14, {BB_PUSH6, 0x50}},
    {0x2569ba0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xf6}},
    {0x25695c0, 14, {BB_PUSH6, 0x50}},
    {0x2569640, 14, {BB_PUSH6, 0x50}},
    {0x14741b0, 17, {BB_PUSH2_ESI}},  // ...; mov r14d, esi; mov rbx, rdi; mov rcx, [rbx+8]
    {0x1474420, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x41, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x14744d0, 14, {BB_PUSH6, 0x50}},
    {0x14746f0, 14, {BB_PUSH6, 0x50}},
    {0x14740a0, 14, {BB_PUSH6, 0x50}},
    {0x1474360, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd7, 0x41, 0x89, 0xf6}},
    {0x1474c50, 14, {BB_PUSH4_ECX}},  // ...; mov r14d, ecx
    {0x1474de0, 17, {BB_PUSH2_ESI}},
    {0x148a350, 14, {BB_PUSH4_ECX}},
    {0x2568a20, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x28}},  // ...; sub rsp, 0x28
    {0x2ab2810, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x78}},  // ...; sub rsp, 0x78
    {0x2ab2670, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x48}},  // ...; sub rsp, 0x48
    {0x15fbc40, 16, {BB_YEBIS_DRAW}},                     // YEBIS draw wrapper
    {0x2ab5a70, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x78}},  // deferred colour clear
    {0x2ab5380, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x58}},  // the fill primitive
    {0x2ab4ef0, 20, {BB_PUSH6, 0x48, 0x81, 0xec, 0xb8, 0x00, 0x00, 0x00}},  // the colour clear (sub rsp, 0xb8)
    {0x2ab35e0, 20, {BB_PUSH6, 0x48, 0x81, 0xec, 0xa8, 0x01, 0x00, 0x00}},  // the texture upload (sub rsp, 0x1a8)
    {0x2ab2f40, 20, {BB_PUSH6, 0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00}},  // the texture copy (sub rsp, 0xc8)
    // push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax; mov r15, r8; mov r14d, esi
    {0x73e670, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x4d, 0x89, 0xc7, 0x41, 0x89, 0xf6}},
    {0x73e6b0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x4d, 0x89, 0xc7, 0x41, 0x89, 0xf6}},
    // push rbp; mov rbp, rsp; push r14; push rbx; mov r14d, esi; mov rbx, [rdi+0x2ca30]
    {0x73e640, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x41, 0x89, 0xf6, 0x48, 0x8b, 0x9f, 0x30, 0xca, 0x02, 0x00}},
    // push rbp; mov rbp, rsp; push r14; push rbx; mov r14, rsi; mov rbx, rdi; mov rcx, [rbx+8]
    {0x14752c0, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x4b, 0x08}},
    {0x14764a0, 14, {BB_PUSH6, 0x50}},
    // push rbp; mov rbp, rsp; push r15; push r14; push r12; push rbx; mov r14, rcx (r14d, ecx)
    {0x14761a0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xce}},
    {0x1476240, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xce}},
    {0x14762f0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xce}},
    {0x1476420, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xce}},
    {0x1476390, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x49, 0x89, 0xce}},
    {0x1475480, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x41, 0x89, 0xd6, 0x49, 0x89, 0xf7}},
    {0x14753c0, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x43, 0x08}},
    {0x14738b0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x48, 0x89, 0xd3, 0x41, 0x89, 0xf7}},
    {0x14739b0, 18, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x48, 0x89, 0xf3, 0x49, 0x89, 0xfe, 0xbe, 0x06, 0x00, 0x00, 0x00}},
    {0x14765e0, 15, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x10}},
    {0x1476790, 14, {BB_PUSH6, 0x50}},
    {0x1476980, 17, {BB_PUSH2_ESI}},
    {0x1477150, 15, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x89, 0xd3, 0x41, 0x89, 0xf7}},
    {0x1473090, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x41, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x1472fd0, 17, {BB_PUSH2_ESI}},
    {0x14733a0, 17, {BB_PUSH2_ESI}},
    {0x1473400, 17, {BB_PUSH2_ESI}},
    {0x1473190, 17, {BB_PUSH2_ESI}},
    {0x1473fe0, 17, {BB_PUSH2_ESI}},
    {0x1475370, 17, {BB_PUSH2_ESI}},
    {0x1475270, 17, {BB_PUSH2_ESI}},
    {0x1476b30, 17, {BB_PUSH2_ESI}},
    {0x1476e00, 17, {BB_PUSH2_ESI}},
    {0x1476030, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x41, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x43, 0x08}},
    {0x1473320, 15, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x41, 0x89, 0xd7, 0x89, 0xf3}},
    {0x14769e0, 17, {BB_PUSH2_ESI}},
    {0x14735f0, 17, {BB_PUSH2_ESI}},
    {0x14766d0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50}},
    {0x1474040, 17, {BB_PUSH2_ESI}},
    // push rbp; mov rbp, rsp; push r14; push rbx; mov r14, rsi; mov rbx, rdi; mov rax/rcx, [rbx+8]
    {0x1475840, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x43, 0x08}},
    {0x14742f0, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x4b, 0x08}},
    {0x148ad00, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x89, 0xcb, 0x49, 0x89, 0xd7}},
    {0x148ac00, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x148aad0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x148ada0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x41, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x148ac90, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    {0x148ab60, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7}},
    // push rbp; mov rbp, rsp; push r14; push rbx; mov r14, rsi; mov rbx, rdi; mov rax, [rbx+8]
    {0x148a870, 17, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb, 0x48, 0x8b, 0x43, 0x08}},
    {0x2ab6810, 20, {BB_PUSH6, 0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00}},  // the depth decompress pass (sub rsp, 0x88)
    {0x2ab5f50, 20, {BB_PUSH6, 0x48, 0x81, 0xec, 0xe8, 0x00, 0x00, 0x00}},  // the depth-stencil clear pass (sub rsp, 0xe8)
    // push rbp; mov rbp, rsp; push r15; push r14; push rbx; sub rsp, 0x138 / 0x128
    {0x2566d00, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0x38, 0x01, 0x00, 0x00}},
    {0x2566f20, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0x28, 0x01, 0x00, 0x00}},
    {0x25672d0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0x28, 0x01, 0x00, 0x00}},
    {0x25673e0, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0x28, 0x01, 0x00, 0x00}},
    {0x2568be0, 17, {BB_PUSH6, 0x48, 0x83, 0xec, 0x18}},  // CopyStructureCount (sub rsp, 0x18)
    {0x15fbd10, 14, {BB_PUSH4_ECX}},                      // yebis_gnm_dispatch (..., mov r14d, ecx)
    // push rbp; mov rbp, rsp; push r15; push r14; push rbx; sub rsp, 0x128
    {0x2566e10, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0x28, 0x01, 0x00, 0x00}},
};
#undef BB_PUSH6
#undef BB_PUSH4_ECX
#undef BB_PUSH2_ESI
constexpr std::uint64_t kGxImmediateLo = 0x25695c0, kGxImmediateHi = 0x2569c30;

std::uint64_t g_slide = kPreferredGuestSlide;
std::uint64_t g_image_size = 0;
// A draw that binds a geometry-shader object (the effects' GPU particles)
// carries its GS - its stage registers, copy shader, PS linkage and records
// (GpuDrawInputs::gs, kGxRecordGs) - for the renderer to draw it as one vertex
// stage that runs the ES and the GS (render.cpp gs_draw, gcn/gs_vertex.h).
// Token ids: every GX worker takes one a draw, so the counter has its line to
// itself; the per-draw statistics are Tallies (core/tally.h).
alignas(64) std::atomic<std::uint64_t> g_native_next{0};
// Token ids, handed to each GX thread in blocks: the shared counter is touched
// once a block instead of at every draw, and a thread knows its next id - so
// it can ask for that slot's lines while the game does other work
// (prefetch_next_slot). Nothing orders by id: the ring is indexed by it.
constexpr std::uint64_t kIdBlock = 64;
// A line asked for with the intent to write it (PREFETCHW; a no-op on CPUs
// without it), so the store that follows finds it already this core's.
inline void prefetch_for_write(const void* p) { asm volatile("prefetchw %0" : : "m"(*static_cast<const char*>(p))); }
thread_local std::uint64_t t_id_next = 0, t_id_end = 0;  // [next, end) of this thread's block
std::uint64_t next_native_id() {
    if (t_id_next == t_id_end) {
        t_id_next = g_native_next.fetch_add(kIdBlock, std::memory_order_relaxed) + 1;
        t_id_end = t_id_next + kIdBlock;
    }
    return t_id_next++;
}
alignas(64) std::atomic<std::uint64_t> g_native_refills{0}, g_native_first_chunks{0}, g_native_failed{0}, g_native_seen{0},
    g_native_unmatched{0};
Tally<> g_native_tokens;
// Draws the host ran from their tokens, draws that did not qualify, and draws
// whose token could not be written after the flushes ran.
std::atomic<std::uint64_t> g_native_drawn{0}, g_native_late{0};
Tally<> g_native_ineligible;
// Dwords each guest call of a native draw writes into its context's Gnm command
// buffer (the write pointer moving within a chunk), and calls that moved to
// another chunk, which are not counted.
enum NativeCall { kNcBookkeeping, kNcPostDraw, kNcBookkeepingAfter, kNativeCalls };
Tally<kNativeCalls> g_native_call_dwords;
Tally<> g_native_call_switches;
// A native draw runs none of the method's output-merger, input-assembly and
// rasterizer flushes, nor its output-merger commit: apart from the deferred
// clears the output-merger flush may run (GX's decompress passes, which have
// nothing to do here: the images are their own storage) they only write
// register state against their own caches (0x2abba30: primitive type,
// INDEX_BASE, INDEX_TYPE; 0x2ad3370: rasterizer state, viewports, guard band,
// scissors; 0x2ad2230: blend state, blend factor, depth-stencil state, stencil
// reference, depth bounds; 0x2ad2790: the targets), and a native draw renders
// from the GX objects instead.
// The GX utility passes and the once-a-flip present
// draw as tokens.
//
// What is left of the packet path after Scaleform is GX's own utility code
// and the flip: the two deferred decompress passes (0x2ab6810 depth,
// 0x2ab5a70 colour), the depth-stencil clear pass (0x2ab5f50), the gamma
// pass (0x2ab6cb0) and the present draw in the flip function (0x25d5f80,
// through the flip's own Gnm context data_5ac3cb8). None goes through a GX
// draw method: each sets its state through the Gnm wrapper's setters and
// emits its draw packet itself.
//
// The decompress passes have nothing to do on the host (the images are
// their own storage; skipping the colour pass left frames unchanged)
// and are skipped. The clear pass fills HTILE with the clear word
// and draws a quad that writes depth and stencil: the fill token carries
// the depth and stencil, which is what the host's HTILE clear applies, and
// the draw is skipped. The gamma pass and the present draw are draws whose
// inputs the wrapper's setters were given: the host keeps the wrapper's
// context state per command buffer as the setters are called - the
// programs (0x1475480, 0x14753c0), the user data (0x14761a0, 0x1476240,
// 0x14762f0, 0x1476420, 0x1476390, 0x14764a0), the targets (0x14738b0,
// 0x14739b0), the viewport (0x14765e0), the scissors, the blend,
// depth-stencil, primitive and rasterizer words - and at the draw's
// emitter writes a token built from it instead of the packet. GX's depth
// decompress and colour eliminate passes are skipped, and its depth-stencil
// clear pass is a fill token.
// A YEBIS draw is completed from the wrapper's context state - targets, blend,
// depth-stencil, viewport, scissors, primitive and rasterizer words.
bool wrapper_complete_inputs(std::uint64_t cb, GpuDrawInputs& in, std::uint32_t* index_type);
// Compute dispatches as tokens, at the dispatch emitters (0x1474c50,
// 0x148a350 direct; 0x1474de0 indirect through SET_BASE). A dispatch through
// GX's compute commit takes its compute stage's records from
// the engine's objects (snapshot_cs_records) and its user data is built from
// them when it runs, as a draw's is; the others - YEBIS's, GX's own passes,
// the compute ring's texture uploads - take the user data their writers set,
// in call order on the thread. The 8% "stale user data" the first shadow saw
// was never data a program reads: registers past USER_SGPR and, for YEBIS's
// clear, s[2:3] loaded but overwritten before any read. Shadowed over a world
// soak: 0 of 38,363 dispatches differ in what the program reads; the
// records' user data, tables included, 0 of 848,260 dwords and table entries
// (2026-10-14).
constexpr std::uint64_t kGammaPassDraw = 0x2ab70ff, kPresentDraw = 0x25d84a2;
constexpr std::uint64_t kHtileSizeGetter = 0x1472630;

std::atomic<std::uint64_t> g_wd_taken[3] = {}, g_wd_refused{0}, g_wd_skipped_depth{0}, g_wd_skipped_colour{0}, g_wd_clear_tokens{0},
    g_wd_clear_refused{0}, g_wd_clear_no_htile{0}, g_wd_clear_nothing{0};
std::map<std::uint64_t, std::uint64_t> g_wd_other_callers;  // under g_sf_mu: wrapper draws from callers no token is built for
std::map<std::uint64_t, std::uint64_t> g_wd_taken_callers;  // under g_sf_mu: other callers whose draws took a token


// Why a GX draw never reaches native_eligible() - the gate below it
// returns before the tally there is touched, so these are the draws that are
// not even asked. Such a draw is left to its packets, which no command
// processor runs: it is not drawn (none in any run).
enum NativeSkip { kSkipKind, kSkipInputs, kNativeSkips };
std::atomic<std::uint64_t> g_gs_object_draws{0};
Tally<kNativeSkips> g_native_skipped;
const char* const kNativeSkipName[kNativeSkips] = {"an unsupported kind", "inputs that could not be built"};

// BBHOST_GNM_SOURCES=1 (checks): cut each Gnm command buffer at its draw and
// dispatch packets and add each piece's dwords to the source of the packet
// that ends it: the emitter's caller (Binary Ninja address), or a native draw
// for its token. A piece is everything written on that command buffer since
// the previous draw, dispatch or token packet began, the packet itself going
// to the next piece. Pieces that cross chunks are counted, not measured.
// `gnm sources` lines each window.
const bool g_gnm_sources = [] {
    const char* e = std::getenv("BBHOST_GNM_SOURCES");
    return e && e[0] == '1';
}();
constexpr std::uint64_t kSourceNative = 1;
constexpr std::uint64_t kSourceCopy = 2;
constexpr std::uint64_t kSourceScaleform = 3;
constexpr std::uint64_t kSourceWrapper = 4;
struct SourceCount {
    std::uint64_t pieces = 0;
    std::uint64_t dwords = 0;
};
std::mutex g_sources_mu;
std::unordered_map<std::uint64_t, SourceCount> g_sources;
std::uint64_t g_source_jumps = 0;
std::uint64_t g_source_largest = 0;
// Command buffer -> write pointer where its current piece began, and the
// chunk's end then. Gnmx allocates from the back of a chunk, so the end only
// moves down within one; a piece counts when the write pointer has not passed
// the end recorded at its start (chunks lie next to each other). Shared, not
// per thread: a command buffer need not stay on one thread.
struct PieceStart {
    std::uint64_t wp = 0;
    std::uint64_t end = 0;
};
std::unordered_map<std::uint64_t, PieceStart> g_piece_start;

void note_source(std::uint64_t cb, std::uint64_t wp, std::uint64_t end, std::uint64_t source) {
    std::lock_guard<std::mutex> lk(g_sources_mu);
    PieceStart& start = g_piece_start[cb];
    const bool measured = start.wp && wp >= start.wp && wp < start.end && wp - start.wp < (1u << 20);
    const std::uint64_t dwords = measured ? (wp - start.wp) / 4 : 0;
    start.wp = wp;
    start.end = end;
    if (!measured) {
        ++g_source_jumps;
        return;
    }
    SourceCount& c = g_sources[source];
    ++c.pieces;
    c.dwords += dwords;
    g_source_largest = std::max(g_source_largest, dwords);
}

// BBHOST_GX_COST=1: time the GX hooks and the CP
// hand-off per draw (`gx-cost:` lines) and hash sampled constant buffers at
// the call so the renderer can count how many change before it reads them.
const bool g_gx_cost_enabled = [] {
    const char* e = std::getenv("BBHOST_GX_COST");
    return e && e[0] == '1';
}();
// kCostNative: a native draw's work inside the call hook;
// kCostToken: the command processor turning its token into draw inputs.
// The rest split kCostRecords, kCostNative and kCostToken into their parts.
enum GxCost { kCostCall, kCostEmit, kCostRecords, kCostHandoff, kCostNative, kCostToken, kCostRecAlloc, kCostRecShader,
              kCostRecTex, kCostRecSmp, kCostRecCb, kCostRecHash, kCostNativeRecords, kCostNativeGuest, kCostNativeStore,
              kCostTokenLookup, kCostDispatchHook, kCostDispatchRecords, kGxCosts };
std::atomic<std::uint64_t> g_gx_cost_ns[kGxCosts] = {}, g_gx_cost_n[kGxCosts] = {};
// dynamic_buffer_address under BBHOST_GX_COST: lookups through the key's table, and page scans with the pages they read.
std::atomic<std::uint64_t> g_dynbuf_table{0}, g_dynbuf_scans{0}, g_dynbuf_pages{0};
// Records sets the free list could not supply (new_records).
std::atomic<std::uint64_t> g_records_new{0};
// GX UpdateSubresource calls by kind (note_update). Only counted, so the hook
// is armed only for the trace, BBHOST_GX_COST and BBHOST_WATCH_UPDATE.
Tally<> g_updates_static, g_updates_dynamic, g_updates_other, g_update_static_bytes;
// The texture updates, which are the ones that stage into a
// scratch buffer and dispatch a compute shader to write the image
// (sub_2ab35e0). Counted here so the hook's population can be checked against
// the dispatch packets attributed to that caller before anything is taken over.
Tally<> g_updates_tex, g_update_tex_bytes;
std::mutex g_update_dst_mu;
std::map<std::uint64_t, std::uint64_t> g_update_dst;  // destination address -> calls
const bool g_upload_census = [] {
    const char* e = std::getenv("BBHOST_GX_UPLOAD");
    return e && (e[0] == '1' || e[0] == '2');
}();
std::atomic<std::uint64_t> g_updates_watched{0};
const std::uint64_t g_watch_update = [] {
    const char* e = std::getenv("BBHOST_WATCH_UPDATE");
    return e ? std::strtoull(e, nullptr, 0) : 0ull;
}();
struct GxCostTimer {
    GxCost what;
    std::chrono::steady_clock::time_point start;
    explicit GxCostTimer(GxCost w) : what(w), start(g_gx_cost_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~GxCostTimer() {
        if (!g_gx_cost_enabled) return;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        g_gx_cost_ns[what].fetch_add(static_cast<std::uint64_t>(ns), std::memory_order_relaxed);
        g_gx_cost_n[what].fetch_add(1, std::memory_order_relaxed);
    }
};
// Consecutive sections of one function: to(k) books the time since the last
// stamp (or construction) to cost k.
struct GxCostStamp {
    std::chrono::steady_clock::time_point t = g_gx_cost_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    void to(GxCost what) {
        if (!g_gx_cost_enabled) return;
        const auto now = std::chrono::steady_clock::now();
        g_gx_cost_ns[what].fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - t).count()),
                                     std::memory_order_relaxed);
        g_gx_cost_n[what].fetch_add(1, std::memory_order_relaxed);
        t = now;
    }
};

// BBHOST_GX_REPEATS=1 (a diagnostic; its hashing costs the GX threads ~2 us
// a draw): consecutive draws on one context that repeat the previous draw's
// records and inputs (native_draw_call, records_signature), and each stage's
// parts. A soak on 2026-09-27: records 3.6%, inputs 31.4%; per stage the
// shader 56%, views 73%, samplers 88%, constant buffers 23%.
const bool g_gx_repeats = [] {
    const char* e = std::getenv("BBHOST_GX_REPEATS");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_memo_draws{0}, g_memo_same_records{0}, g_memo_same_inputs{0}, g_memo_same_both{0};
thread_local std::uint64_t t_memo_ctx = 0, t_memo_records = 0, t_memo_inputs = 0;
// Per stage (set 0, pixel): the shader object, the views and the samplers the
// shader reads, and the constant buffers' records, each as the previous draw
// on the context had them.
std::atomic<std::uint64_t> g_memo_stages{0}, g_memo_same_shader{0}, g_memo_same_views{0}, g_memo_same_samplers{0}, g_memo_same_cbs{0};
thread_local std::uint64_t t_memo_part[2][4] = {};
std::uint64_t memo_mix(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

void report_gx_costs() {
    static std::atomic<std::uint64_t> next{200000};
    const std::uint64_t n = g_gx_cost_n[kCostHandoff].load(std::memory_order_relaxed) + g_gx_cost_n[kCostToken].load(std::memory_order_relaxed);
    if (!g_gx_cost_enabled || n < next.load(std::memory_order_relaxed)) return;
    next.store(n + 200000, std::memory_order_relaxed);
    const auto per = [](int k) {
        const std::uint64_t c = g_gx_cost_n[k].load(std::memory_order_relaxed);
        return static_cast<unsigned long long>(c ? g_gx_cost_ns[k].load(std::memory_order_relaxed) / c : 0);
    };
    const auto calls = [](int k) { return static_cast<unsigned long long>(g_gx_cost_n[k].load(std::memory_order_relaxed)); };
    host_log("gx-cost: ns each: draw-call snapshot %llu (%llu calls), of which native draw work %llu (%llu), emitter hook %llu "
             "(%llu), of which records %llu (%llu), CP hand-off %llu (%llu), CP token %llu (%llu)",
             per(kCostCall), calls(kCostCall), per(kCostNative), calls(kCostNative), per(kCostEmit), calls(kCostEmit),
             per(kCostRecords), calls(kCostRecords), per(kCostHandoff), calls(kCostHandoff), per(kCostToken), calls(kCostToken));
    host_log("gx-cost: records split, ns each: allocation %llu (%llu, %llu newly allocated), per stage: shader %llu, textures %llu, samplers %llu, "
             "constant buffers %llu, content hashing %llu (%llu stages); native draw split: records %llu, guest calls %llu per group "
             "(two a draw), token and store %llu; CP token lookup %llu; dynamic buffer lookups: table %llu, scans %llu (%llu pages)",
             per(kCostRecAlloc), calls(kCostRecAlloc), static_cast<unsigned long long>(g_records_new.load()), per(kCostRecShader), per(kCostRecTex), per(kCostRecSmp), per(kCostRecCb),
             per(kCostRecHash), calls(kCostRecHash), per(kCostNativeRecords), per(kCostNativeGuest), per(kCostNativeStore),
             per(kCostTokenLookup), static_cast<unsigned long long>(g_dynbuf_table.load()),
             static_cast<unsigned long long>(g_dynbuf_scans.load()), static_cast<unsigned long long>(g_dynbuf_pages.load()));
    if (g_gx_repeats) {
        const double d = static_cast<double>(std::max<std::uint64_t>(1, g_memo_draws.load(std::memory_order_relaxed)));
        const double st = static_cast<double>(std::max<std::uint64_t>(1, g_memo_stages.load(std::memory_order_relaxed)));
        host_log("gx-cost: consecutive stages on a context: shader the previous draw's %.1f%%, views %.1f%%, samplers %.1f%%, constant "
                 "buffers %.1f%% (of %llu)",
                 100.0 * static_cast<double>(g_memo_same_shader.load(std::memory_order_relaxed)) / st,
                 100.0 * static_cast<double>(g_memo_same_views.load(std::memory_order_relaxed)) / st,
                 100.0 * static_cast<double>(g_memo_same_samplers.load(std::memory_order_relaxed)) / st,
                 100.0 * static_cast<double>(g_memo_same_cbs.load(std::memory_order_relaxed)) / st,
                 static_cast<unsigned long long>(g_memo_stages.load(std::memory_order_relaxed)));
        host_log("gx-cost: consecutive draws on a context: records the previous draw's %.1f%%, inputs %.1f%%, both %.1f%% (of %llu)",
                 100.0 * static_cast<double>(g_memo_same_records.load(std::memory_order_relaxed)) / d,
                 100.0 * static_cast<double>(g_memo_same_inputs.load(std::memory_order_relaxed)) / d,
                 100.0 * static_cast<double>(g_memo_same_both.load(std::memory_order_relaxed)) / d,
                 static_cast<unsigned long long>(g_memo_draws.load(std::memory_order_relaxed)));
    }
    host_log("gx-cost: UpdateSubresource calls: static buffers %llu (%llu KiB), dynamic buffers %llu, other resources %llu; "
             "of the watched buffer %llu",
             static_cast<ull>(g_updates_static.load()), static_cast<ull>(g_update_static_bytes.load() >> 10),
             static_cast<ull>(g_updates_dynamic.load()), static_cast<ull>(g_updates_other.load()),
             static_cast<ull>(g_updates_watched.load()));
    {
        // Printed here rather than in the trace summary: that one runs during
        // the run, so it reported zero while the exit report counted 1,495.
        std::lock_guard<std::mutex> lk(g_update_dst_mu);
        host_log("gx:   of those, texture updates: %llu calls, %llu KiB, %zu distinct destinations (compare the `gnm dispatches=` "
                 "line, printed at exit too)",
                 static_cast<ull>(g_updates_tex.load()), static_cast<ull>(g_update_tex_bytes.load() >> 10), g_update_dst.size());
    }
}
std::uint64_t gx_cb_fnv(std::uint64_t va, std::uint64_t bytes) {
    std::uint64_t h = 1469598103934665603ull;
    const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va));
    for (std::uint64_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

std::uint64_t bn(std::uint64_t va) { return va - g_slide + kPreferredGuestSlide; }
std::uint64_t guest(std::uint64_t bn_va) { return g_slide + (bn_va - kPreferredGuestSlide); }
std::uint64_t rd64(std::uint64_t va) {
    std::uint64_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 8);
    return v;
}
std::uint32_t rd32(std::uint64_t va) {
    std::uint32_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 4);
    return v;
}
std::uint16_t rd16(std::uint64_t va) {
    std::uint16_t v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), 2);
    return v;
}
std::uint8_t rd8(std::uint64_t va) { return *reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va)); }
void wr8(std::uint64_t va, std::uint8_t v) { *reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(va)) = v; }
// Reads of objects we only have a pointer to: a bad pointer fails the call
// instead of faulting the game.
// The audit: how often the fallback below is taken, and what it costs. A guest
// structure the game itself just dereferenced is readable, so a read that lands
// here is one the fast path could not recognise - the YEBIS flip lost about
// 40 us a draw to exactly that.
std::atomic<std::uint64_t> g_safe_reads_slow{0}, g_safe_slow_ns{0}, g_safe_slow_bytes{0};
std::atomic<std::uint64_t> g_safe_reads_stack{0};  // taken off that path by the stack check
// Where those reads point, by megabyte, so the ranges worth teaching
// hle_kernel_va_readable() about can be named rather than guessed. An
// open-addressed table of relaxed counters: a collision just merges two
// megabytes, which is fine for a histogram read once at exit.
constexpr int kSlowBuckets = 512;
std::atomic<std::uint64_t> g_slow_where[kSlowBuckets];
std::atomic<std::uint64_t> g_slow_count[kSlowBuckets];

// And which call site asked, by return address: the fix for a read that
// happens a million times is usually in the caller (read it once a draw)
// rather than in the read.
std::atomic<std::uint64_t> g_slow_from[kSlowBuckets];
std::atomic<std::uint64_t> g_slow_from_n[kSlowBuckets];

void note_slow_site(std::uint64_t ret) {
    std::size_t i = static_cast<std::size_t>((ret * 0x9e3779b97f4a7c15ull) >> 55) % kSlowBuckets;
    for (int probe = 0; probe < 8; ++probe, i = (i + 1) % kSlowBuckets) {
        std::uint64_t held = g_slow_from[i].load(std::memory_order_relaxed);
        if (held == ret) break;
        if (held == 0 && g_slow_from[i].compare_exchange_strong(held, ret, std::memory_order_relaxed)) break;
        if (held == ret) break;
    }
    g_slow_from_n[i].fetch_add(1, std::memory_order_relaxed);
}

void note_slow_read(std::uint64_t va) {
    const std::uint64_t mb = va >> 20;
    std::size_t i = static_cast<std::size_t>((mb * 0x9e3779b97f4a7c15ull) >> 55) % kSlowBuckets;
    for (int probe = 0; probe < 8; ++probe, i = (i + 1) % kSlowBuckets) {
        std::uint64_t held = g_slow_where[i].load(std::memory_order_relaxed);
        if (held == mb + 1) break;
        if (held == 0 && g_slow_where[i].compare_exchange_strong(held, mb + 1, std::memory_order_relaxed)) break;
        if (held == mb + 1) break;
    }
    g_slow_count[i].fetch_add(1, std::memory_order_relaxed);
}

bool safe_read(std::uint64_t va, void* out, std::size_t n) {
    // Nothing to read. hle_kernel_va_readable() rejects an empty range, so
    // without this every zero-length read took the system call below and copied
    // nothing: 194,320 of them a run, 1,355 ns each, 263 ms.
    if (n == 0) return true;
    // Readable guest mappings copy directly; a system call per read made the
    // per-draw snapshots cost about 100 us (gx-cost-01).
    if (hle_kernel_va_readable(va, n)) {
        std::memcpy(out, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), n);
        return true;
    }
    // The reading thread's own stack. The GX layer passes pointers to
    // structures that live there - a shader's descriptor block, a stage's
    // tables - and those are the reads that dominated this fallback: 8.6
    // million a soak, 25 s of process_vm_readv, all of them in two anonymous
    // regions that turned out to be thread stacks (core/portable.h).
    std::uint64_t slo = 0, shi = 0;
    if (host_thread_stack(&slo, &shi) && va >= slo && va + n <= shi && va + n >= va) {
        std::memcpy(out, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), n);
        g_safe_reads_stack.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), out, n);
    g_safe_reads_slow.fetch_add(1, std::memory_order_relaxed);
    g_safe_slow_bytes.fetch_add(n, std::memory_order_relaxed);
    note_slow_read(va);
    note_slow_site(reinterpret_cast<std::uint64_t>(__builtin_return_address(0)));
    g_safe_slow_ns.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - t0).count()),
                             std::memory_order_relaxed);
    return ok;
}
int tid() {
    static thread_local int t = static_cast<int>(host_thread_id());
    return t;
}

struct StageSnap {
    std::uint64_t shader = 0;
};
struct alignas(16) GxRec {
    Kind kind = kKinds;
    int tid = 0;
    std::uint64_t ret = 0, ctx = 0, state = 0, flip = 0;
    std::uint64_t arg[4] = {};
    std::uint64_t indirect_va = 0;  // an indirect draw's arguments, resolved at the call
    std::uint64_t op1 = 0, ib = 0, blend = 0, ds = 0, rtv0 = 0, dsv = 0, pre = 0;
    std::uint64_t ib_base = 0;  // the index buffer's address, renamed ones included
    std::uint32_t topo = 0, ib_fmt = 0, ib_off = 0, stencil_ref = 0;
    // The fetch shader's vertex table as the commit would build it at this
    // call (build_vertex_table): the VS user-data slot it is bound at (0xff:
    // none) and the 16-byte V# record per table slot.
    std::uint8_t vtx_ud = 0xff;
    std::uint16_t vtx_valid = 0;
    std::uint32_t vtx_rec[16][4] = {};
    std::uint64_t vtx_obj[16] = {};
    // GX on Vulkan (host/gxvk.h): the handle each slot's holder carries, and
    // the index buffer's (0: none, or a renamed copy).
    std::uint32_t vtx_handle[16] = {};
    std::uint32_t ib_handle = 0;
    // Where each slot's record lies (GxDrawObjects::vtx_renamed / vtx_dynamic / ib_kind).
    std::uint16_t vtx_renamed = 0, vtx_dynamic = 0;
    std::uint8_t ib_kind = 0;
    StageSnap st[6];
    // Viewport 0 (x y w h minz maxz), scissor 0 (l t r b) and the rasterizer
    // object.
    float vp[6] = {};
    std::int32_t sc[4] = {};
    std::uint64_t raster = 0;
    std::uint32_t blend_id = 0, ds_id = 0, raster_id = 0;  // engine/gx_state.h, at the call
    std::uint32_t frame = 0;  // hle_gnm_flip_calls at the call
    bool gbuffer = false;  // restyled kGxDrawGbuffer at the call
    std::uint8_t style = 0;  // the plugin's style at the call (gx_draw_style_now)
    // The vertex-stage program's object (the domain shader's in a
    // tessellated draw), the pixel shader's and the input layout's, as
    // engine/gx_resources.h ids.
    std::uint32_t vs_prog_id = 0, ps_prog_id = 0, il_id = 0;
    // The draw's inputs as the GX objects give them.
    GpuDrawInputs in;
    bool in_ok = false;
    std::uint64_t native_id = 0;  // this call's host-draw token (0: none)
};
// Records sets (about 13 KB each) are made on the recording threads and freed
// on the command processor's, so malloc took each from a recording thread's
// arena and returned it under that arena's lock: about 1 us a draw
// (cost-native-04). A free list recycles them instead. Each thread caches up to
// 2 * kRecordsBatch and trades batches with a shared list, which keeps at most
// kRecordsShared and frees the rest.
struct GxRecordsRelease {
    void operator()(GxDrawRecords* p) const noexcept;
};
using GxRecordsPtr = std::unique_ptr<GxDrawRecords, GxRecordsRelease>;
static_assert(std::is_trivially_destructible_v<GxDrawRecords>);
constexpr unsigned kRecordsBatch = 64;
constexpr std::size_t kRecordsShared = 4096;
std::mutex g_records_mu;
std::vector<GxDrawRecords*>* const g_records_free = new std::vector<GxDrawRecords*>;  // under g_records_mu; never destroyed
// Trivially destructible, so records released during thread exit still find it.
thread_local GxDrawRecords* t_records_cache[2 * kRecordsBatch] = {};
thread_local unsigned t_records_cached = 0;
// BBHOST_GX_PACKED_RECORDS (decided at start, by the frame rate; 0 or 1
// forces it): 1 packs a native draw's records at the call - each stage's first line, then only what
// its bits and counts say is set, back to back, at the front of a pooled set
// instead of spread over the set's ~28 KB - and the command processor unpacks
// them into a set of its own, which stays in its caches from draw to draw, so
// every reader stays as it is; the token lookahead asks for the packed bytes in
// one run, without first reading each stage's header to find the set slots.
// 2 also keeps the records as they were and compares the unpacked ones with
// them at every draw (the readers then read the unpacked ones).
// Measured (10-18, one hold, A B A B at --fps 120): 669 bytes a draw against
// the ~28 KB set; the command processor 0.5-0.7 ms a flip faster at Mensis'
// 1,270 draws, Central Yharnam and Old Yharnam within their spread. Round 6's
// gate at 60 fps: the GX workers 7-9 points of a core busier together for it,
// and nothing gained - a paced frame does not wait for the command processor.
// Packed by default at every pace since 2026-12-18 (bindless descriptors on,
// Radeon 8060S, Central Yharnam, headless 1080p, alternating runs): the
// command processor uncapped and the limit, 121.6 / 121.8 / 125.2 fps against
// 109.7 / 112.8 / 118.1; at a 60 cap the command processor 45.5% of a core
// against 51.7%, the five GX workers ~2.5 points each busier, all threads 150%
// against 160% - work off the one serial thread onto the parallel ones, which
// is the frame wherever the command processor limits it (a Steam Deck's at 60:
// not measured). Compare mode found 0 of 9.9M draws differing. Set in
// hle_gx_trace_arm; BBHOST_GX_PACKED_RECORDS=0: the sparse set.
int g_packed_records = 0;
// The set a GX thread snapshots a draw into before packing it: the same set
// draw after draw, so in its caches, where a pooled set comes back cold.
thread_local GxDrawRecords* t_gx_scratch = nullptr;
GxDrawRecords* pooled_records_raw();
GxRecordsPtr new_records() {
    // Default-initialized, as `new GxDrawRecords` was: counts and slot bits
    // cleared, the large arrays left as they are.
    return GxRecordsPtr(new (pooled_records_raw()) GxDrawRecords);
}
// A pooled set's memory, not constructed (a packed set is written over its front).
GxDrawRecords* pooled_records_raw() {
    if (!t_records_cached) {
        std::lock_guard<std::mutex> lk(g_records_mu);
        const auto n = static_cast<unsigned>(std::min<std::size_t>(g_records_free->size(), kRecordsBatch));
        std::copy(g_records_free->end() - n, g_records_free->end(), t_records_cache);
        g_records_free->resize(g_records_free->size() - n);
        t_records_cached = n;
    }
    void* raw = nullptr;
    if (t_records_cached) {
        raw = t_records_cache[--t_records_cached];
        // The next draw's set: its stage headers, which the constructor and
        // the snapshot write first, asked for now (a pooled set is cold) - or
        // the front a packed set is written into.
        if (t_records_cached) {
            const auto* next = reinterpret_cast<const char*>(t_records_cache[t_records_cached - 1]);
            if (g_packed_records) {
                for (int off = 0; off < 512; off += 64) prefetch_for_write(next + off);
            } else {
                for (int k = 0; k < kGxRecords; ++k) prefetch_for_write(next + offsetof(GxDrawRecords, stage) + k * sizeof(GxStageRecords));
            }
        }
    } else {
        raw = ::operator new(sizeof(GxDrawRecords), std::align_val_t{alignof(GxDrawRecords)});
        g_records_new.fetch_add(1, std::memory_order_relaxed);
    }
    return static_cast<GxDrawRecords*>(raw);
}
void GxRecordsRelease::operator()(GxDrawRecords* p) const noexcept {
    if (p == t_gx_scratch) return;  // the GX thread's own set, never pooled
    if (t_records_cached == 2 * kRecordsBatch) {
        std::lock_guard<std::mutex> lk(g_records_mu);
        for (unsigned i = kRecordsBatch; i < 2 * kRecordsBatch; ++i) {
            if (g_records_free->size() < kRecordsShared) {
                g_records_free->push_back(t_records_cache[i]);
            } else {
                ::operator delete(t_records_cache[i], std::align_val_t{alignof(GxDrawRecords)});
            }
        }
        t_records_cached = kRecordsBatch;
    }
    t_records_cache[t_records_cached++] = p;
}


// The address the input-assembly flush (0x2abba30) and the vertex builder
// (0x2acfcf0) give a buffer whose byte +0x40 is set (0x2ad0ff0). The context
// keeps a map at ctx + 0xb6f8 of 24-byte entries (key at +8, value at +0x10)
// in chained pages: each holds u32 +0x18 entries followed by the next page's
// address, the last one u32 +0x1c. The key is the object's
// (u32 +0x28 << 40) | u64 +0x20 (0x256e1b0 of its +0x18); the value's +8 is
// the address. No entry: the object's own +0x20. Read-only.
std::uint64_t vertex_buffer_address(std::uint64_t map, std::uint64_t key_obj) {
    const std::uint64_t key = (static_cast<std::uint64_t>(rd32(key_obj + 0x10)) << 40) | rd64(key_obj + 8);
    const std::uint64_t per_page = rd32(map + 0x18);
    std::uint64_t page = rd64(map + 8);
    for (int pages = 0; page && pages < 4096; ++pages) {
        const std::uint64_t next = rd64(page + 0x18 * per_page);
        const std::uint64_t entries = next ? per_page : rd32(map + 0x1c);
        for (std::uint64_t i = 0; i < entries; ++i) {
            if (rd64(page + 0x18 * i + 8) == key) return rd64(rd64(page + 0x18 * i + 0x10) + 8);
        }
        page = next;
    }
    return rd64(key_obj + 8);
}

// The fetch shader's vertex table as the commit's vertex builder (0x2acfcf0)
// makes it for the VS at this call, from the input layout
// (state +0x0) and the vertex streams:
// - layout dwords at +0x30 (count byte +0x44): a stream (byte 2), its first
//   element (byte 0) and element count (byte 1);
// - per element: a 16-byte template (+0x20) and a slot dword (+0x28) whose
//   low byte is its table slot;
// - a record is the template with the address (its 44-bit offset + the
//   buffer's address + the stream offset, 0x1470710), the stride (0x1470730)
//   and the count (buffer size +0x2c / stride, 0x14707b0), then 0x14710c0
//   with (0x10, 0, 0), or (0x6e, 0, 1) for a renamed buffer;
// - streams in the table mask (+0x50) fill slots byte +0x47 up to
//   byte +0x47 + byte +0x48, bound at the VS user-data slot in the low byte
//   of the dword at *(+0x38). Streams in +0x4c bind each element to its own
//   user-data slot instead; those are not built here.
// The handle a GX buffer's holder carries once the host keeps the buffer
// (host/gxvk.h), else 0.
std::uint32_t buffer_handle(std::uint64_t holder) {
    if (!gxvk::buffers_on()) return 0;
    const std::uint32_t w = rd32(holder + gxvk::kHolderSpareA);
    return gxvk::is_handle(w) ? w : 0;
}

void build_vertex_table(GxRec& r, std::uint64_t s) {
    r.vtx_ud = 0xff;
    r.vtx_valid = 0;
    std::memset(r.vtx_obj, 0, sizeof(r.vtx_obj));
    std::memset(r.vtx_handle, 0, sizeof(r.vtx_handle));
    r.vtx_renamed = r.vtx_dynamic = 0;
    const std::uint64_t layout = r.op1;
    if (!layout) return;
    const std::uint32_t table_mask = rd32(layout + 0x50);
    const std::uint64_t bind = rd64(layout + 0x38);
    if (!table_mask || !bind) return;
    r.vtx_ud = static_cast<std::uint8_t>(rd32(bind) & 0xff);
    const std::uint32_t first = rd32(layout + 0x47) & 0xff, slots = rd32(layout + 0x48) & 0xff;
    const std::uint32_t ranges = rd32(layout + 0x44) & 0xff;
    const std::uint64_t range_va = rd64(layout + 0x30), template_va = rd64(layout + 0x20), slot_va = rd64(layout + 0x28);
    for (std::uint32_t i = 0; i < ranges; ++i) {
        const std::uint32_t range = rd32(range_va + 4 * static_cast<std::uint64_t>(i));
        const std::uint32_t j = (range >> 16) & 0xff;
        if (j >= 32 || !((table_mask >> j) & 1)) continue;
        const std::uint64_t obj = rd64(s + 0x20 + 8 * static_cast<std::uint64_t>(j));
        const std::uint32_t stride = rd32(s + 0x120 + 4 * static_cast<std::uint64_t>(j));
        if (!obj || !stride) continue;
        const bool renamed = (rd32(obj + 0x40) & 0xff) != 0;
        const std::uint64_t base = (renamed ? vertex_buffer_address(r.ctx + 0xb6f8, obj + 0x18) : rd64(obj + 0x20)) +
                                   rd32(s + 0x1a0 + 4 * static_cast<std::uint64_t>(j));
        const std::uint32_t handle = renamed ? 0 : buffer_handle(obj);
        // Where the records lie (host/vertex_recorded.h): in the buffer's own memory (+0x20, +0x2c bytes) - a rename
        // table's entry can name it too - or in a renamed copy. A dynamic buffer (D3D11's usage 2 at +0x39) read at its
        // own memory reads what GX's map resolves copied back into it.
        const std::uint64_t home = rd64(obj + 0x20);
        const bool at_home = base >= home && base - home < std::max<std::uint32_t>(rd32(obj + 0x2c), 1u);
        const bool dynamic = at_home && rd8(obj + 0x39) == 2;
        const bool renamed_copy = renamed && !at_home;
        const std::uint32_t count = rd32(obj + 0x2c) / stride;
        for (std::uint32_t e = range & 0xff, end = e + ((range >> 8) & 0xff); e < end; ++e) {
            const std::uint32_t slot = rd32(slot_va + 4 * static_cast<std::uint64_t>(e)) & 0xff;
            std::uint32_t rec[4];
            if (slot < first || slot >= first + slots || slot >= 16 ||
                !safe_read(template_va + 16 * static_cast<std::uint64_t>(e), rec, sizeof(rec))) {
                continue;
            }
            const std::uint64_t addr = base + (static_cast<std::uint64_t>(rec[0]) | (static_cast<std::uint64_t>(rec[1] & 0xfff) << 32));
            rec[0] = static_cast<std::uint32_t>(addr);
            rec[1] = (rec[1] & 0xfffff000) | (static_cast<std::uint32_t>(addr >> 32) & 0xfff);
            rec[1] = (rec[1] & 0xc000ffff) | ((stride << 16) & 0x3fff0000);
            rec[2] = count;
            const std::uint32_t f = renamed ? 0x6e : 0x10;
            rec[1] = ((f & 3) << 14) | (rec[1] & 0xffff0fff) | (renamed ? 0x3000u : 0u);
            rec[3] = (((f >> 2) & 4) << 27) | (rec[3] & 0xc7ffffff);
            std::memcpy(r.vtx_rec[slot], rec, sizeof(rec));
            r.vtx_obj[slot] = obj;
            r.vtx_handle[slot] = handle;
            r.vtx_valid = static_cast<std::uint16_t>(r.vtx_valid | (1u << slot));
            const std::uint16_t bit = static_cast<std::uint16_t>(1u << slot), keep = static_cast<std::uint16_t>(~bit);
            r.vtx_renamed = static_cast<std::uint16_t>(renamed_copy ? r.vtx_renamed | bit : r.vtx_renamed & keep);
            r.vtx_dynamic = static_cast<std::uint16_t>(dynamic ? r.vtx_dynamic | bit : r.vtx_dynamic & keep);
        }
    }
}

// BBHOST_GX_VIEW_CHECK=1: whether a shader-resource view's T#
// and a sampler's S# are still what they were made with when a draw binds
// them - which decides whether the host can know a view by its id alone.
const bool g_view_check = [] {
    const char* e = std::getenv("BBHOST_GX_VIEW_CHECK");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_view_words[2][3] = {};  // [view, sampler][same, changed, not registered]
std::atomic<int> g_view_changed_logs{0};
std::uint32_t check_object_words(std::uint64_t object, const std::uint8_t* words, int kind) {
    std::uint64_t at_creation = 0;
    const std::uint32_t id = gx_object_lookup(object, &at_creation);
    if (!id || !at_creation) {
        g_view_words[kind][2].fetch_add(1, std::memory_order_relaxed);
        return id;
    }
    const bool same = gx_words_hash(words) == at_creation;
    g_view_words[kind][same ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
    if (!same && g_view_changed_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
        std::uint32_t w[8];
        std::memcpy(w, words, sizeof(w));
        host_log("gx: %s 0x%llx (id %u) is bound with words other than it was made with: %08x %08x %08x %08x %08x %08x %08x %08x",
                 kind ? "sampler" : "shader-resource view", static_cast<unsigned long long>(object), id, w[0], w[1], w[2], w[3], w[4], w[5],
                 w[6], w[7]);
    }
    return same ? id : 0;  // a view whose words moved on is not its id any more
}

// The draw's program and input-layout objects as ids, taken
// here where the objects are alive (build_inputs reads the same stages).
void snapshot_ids(GxRec& r) {
    const bool tess = r.st[1].shader || r.st[2].shader;
    r.vs_prog_id = gx_object_id(r.st[tess ? 2 : 0].shader);
    r.ps_prog_id = gx_object_id(r.st[4].shader);
    r.il_id = gx_object_id(r.op1);
}

// Pending draw-state layout. Six stages in D3D11 order
// (VS HS DS GS PS CS), 0x4f8 bytes each from +0x598: samplers[16], SRVs[128],
// constant buffers[14], then the shader. The commit (0x2abc320) reads the
// shaders at +0xa88 / +0xf80 / +0x1970 / +0x1e68 and walks the VS SRV mask
// over +0x618.
void snapshot(GxRec& r, std::uint64_t s) {
    r.op1 = rd64(s + 0x0);
    r.topo = rd32(s + 0x8);
    r.ib = rd64(s + 0x10);
    r.ib_fmt = rd32(s + 0x18);
    r.ib_off = rd32(s + 0x1c);
    // INDEX_BASE without the state offset, as the input-assembly flush takes it.
    const bool ib_renamed = r.ib && (rd32(r.ib + 0x40) & 0xff) != 0;
    r.ib_base = !r.ib ? 0 : ib_renamed ? vertex_buffer_address(r.ctx + 0xb6f8, r.ib + 0x18) : rd64(r.ib + 0x20);
    r.ib_handle = r.ib && !ib_renamed ? buffer_handle(r.ib) : 0;
    if (r.ib) {  // (as the vertex records' above: its own memory, a rename table's entry naming it included, or a renamed copy)
        const std::uint64_t home = rd64(r.ib + 0x20), at = r.ib_base + r.ib_off;
        const bool at_home = at >= home && at - home < std::max<std::uint32_t>(rd32(r.ib + 0x2c), 1u);
        r.ib_kind = at_home ? (rd8(r.ib + 0x39) == 2 ? vtx_recorded::kIbDynamic : 0) : ib_renamed ? vtx_recorded::kIbRenamed : 0;
    } else {
        r.ib_kind = 0;
    }
    build_vertex_table(r, s);
    r.blend = rd64(s + 0x4d0);
    r.ds = rd64(s + 0x4d8);
    r.rtv0 = rd64(s + 0x4e0);
    r.dsv = rd64(s + 0x520);
    r.stencil_ref = rd32(s + 0x584);
    r.pre = rd64(s + 0x590);
    std::memcpy(r.vp, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s + 0x248)), sizeof(r.vp));
    std::memcpy(r.sc, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s + 0x3c8)), sizeof(r.sc));
    r.raster = rd64(s + 0x240);
    // The state objects as ids, here where they are alive (a
    // null pointer is GX's default state, which the registry knows too).
    r.blend_id = gx_blend_id(r.blend);
    r.ds_id = gx_depth_stencil_id(r.ds);
    r.raster_id = gx_raster_id(r.raster);
    r.gbuffer = gx_draw_gbuffer();
    r.style = static_cast<std::uint8_t>(gx_draw_style_now());
    for (int k = 0; k < 6; ++k) {
        // Only the shader: reading six 1272-byte groups a draw to count their
        // slots was ~10% of the GX workers' time - which the main loop spends
        // waiting for them.
        const std::uint64_t g = s + 0x598 + 0x4f8 * static_cast<std::uint64_t>(k);
        std::uint64_t shader = 0;
        if (k < 5) {
            std::memcpy(&shader, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(g + 158 * 8)), 8);
        } else if (!safe_read(g + 158 * 8, &shader, 8)) {
            shader = 0;
        }
        r.st[k] = StageSnap{};
        r.st[k].shader = shader;
    }
    snapshot_ids(r);
}

// Dispatches: only the CS group, through safe reads, since the compute state
// may be a smaller structure than the draw state.
void snapshot_compute(GxRec& r, std::uint64_t s) {
    for (auto& st : r.st) st = StageSnap{};
    std::uint64_t shader = 0;  // only the shader, as for draws
    if (safe_read(s + 0x598 + 0x4f8 * 5 + 158 * 8, &shader, 8)) r.st[5].shader = shader;
}

// A draw's inputs from the GX objects it was recorded with, as the flush
// functions and the Gnm setters turn
// them into registers. The command processor adds what GX does not give yet.
// False for draws the backend leaves on the PM4 path: indirect draws and
// tessellation / geometry stages.
constexpr std::uint64_t kDefaultBlend = 0x586c8f4, kDefaultDepthStencil = 0x586ca1c, kDefaultRasterizer = 0x586ca58;
constexpr std::uint64_t kTopologyTable = 0x4c6fb20;
constexpr std::uint64_t kDefaultSamplerCache = 0x586c8b0;

// `allow_tess` is off for the draw path until the rest of the tessellation work lands: the
// renderer draws from these inputs whenever they are present, and a
// tessellated draw's still lack the user data its stages bind. The shadow
// passes true to check what it can build against what the draw's own packets
// write, and nothing draws from that.
// The inputs only the programs decide, hashed here once rather
// than at every draw on the command processor (render.cpp's pipeline key).
std::uint64_t program_fingerprint(const GpuDrawInputs& in) {
    std::uint32_t k[36];
    k[0] = in.vte_cntl;
    k[1] = in.ps_input_ena;
    k[2] = in.vs_out_cntl;
    k[3] = in.cb_shader_mask;
    std::memcpy(k + 4, in.ps_input_cntl, sizeof(in.ps_input_cntl));
    std::uint64_t h = 1469598103934665603ull;
    for (const std::uint32_t w : k) h = (h ^ w) * 1099511628211ull;
    return h | 1;
}

// What build_inputs takes from a draw's shaders and input layout: the stages'
// program registers and the PS input table, whose linkage (each PS input
// matched against the VS outputs) was a loop over both shader structures at
// every draw. All three objects never change once made, so each GX thread
// keeps it per (VS, PS, input layout) registry ids.
struct LinkInfo {
    std::uint32_t vs_id = 0, ps_id = 0, il_id = 0;  // 0 vs_id: empty
    std::uint32_t vs_pgm[4], ps_pgm[4];
    std::uint32_t vs_out_cntl, ps_input_ena, ps_in_control, cb_shader_mask, ps_col_format, ps_input_count;
    std::uint32_t ps_input_cntl[32];
    // program_fingerprint of the inputs these give (and the constant
    // vte_cntl): 0 until the first draw that made the entry has worked it out.
    std::uint64_t program_fp = 0;
};
constexpr std::size_t kLinkInfos = 256;
thread_local LinkInfo* t_link_infos = nullptr;
Tally<2> g_link_info;  // [0] from the cache, [1] worked out
// BBHOST_GX_LINK_CHECK=1: every draw the cache serves is worked out as well
// and the two compared.
const bool g_link_check = [] {
    const char* e = std::getenv("BBHOST_GX_LINK_CHECK");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_link_checked{0}, g_link_differ{0};

bool build_inputs(const GxRec& r, GpuDrawInputs& in) {
    // A bound geometry-shader object (st[3]) does not refuse the draw: the
    // register file never enabled a geometry stage in any run, so
    // GX draws these as VS/PS and so does the host.
    if (r.kind > kDrawIndexedIndirect || !r.st[0].shader) return false;
    // A tessellated draw is GX's VS/HS/DS/PS, which is the
    // pipeline's vertex/control/evaluation/fragment. The domain shader is the
    // hardware's vertex stage, so it fills vs_*; GX's VS is the LS.
    const bool tess = r.st[1].shader || r.st[2].shader;
    if (tess && !(r.st[1].shader && r.st[2].shader)) return false;  // one without the other is a shape we have not seen
    const std::uint64_t s = r.state;
    in = GpuDrawInputs{};
    in.ps_input_count = 0;
    // The shaders' part from the per-thread cache, when all three objects have
    // ids (a tessellated draw's four stages are worked out each time).
    LinkInfo* link = nullptr;
    LinkInfo cached;
    bool check_cached = false;
    const std::uint32_t link_il = r.op1 ? r.il_id : 0;
    if (!tess && r.vs_prog_id && (r.ps_prog_id || !r.st[4].shader) && (link_il || !r.op1)) {
        if (!t_link_infos) t_link_infos = new LinkInfo[kLinkInfos];
        const std::uint32_t h = (r.vs_prog_id * 0x9e3779b1u) ^ (r.ps_prog_id * 0x85ebca6bu) ^ (link_il * 0xc2b2ae35u);
        link = &t_link_infos[(h ^ (h >> 16)) & (kLinkInfos - 1)];
        if (link->vs_id == r.vs_prog_id && link->ps_id == r.ps_prog_id && link->il_id == link_il && g_link_check) {
            g_link_info.add(1, 0);
            cached = *link;
            check_cached = true;
            link = nullptr;  // worked out below and compared
        } else if (link->vs_id == r.vs_prog_id && link->ps_id == r.ps_prog_id && link->il_id == link_il) {
            g_link_info.add(1, 0);
            std::memcpy(in.vs_pgm, link->vs_pgm, sizeof(in.vs_pgm));
            std::memcpy(in.ps_pgm, link->ps_pgm, sizeof(in.ps_pgm));
            in.vs_out_cntl = link->vs_out_cntl;
            in.ps_input_ena = link->ps_input_ena;
            in.ps_in_control = link->ps_in_control;
            in.cb_shader_mask = link->cb_shader_mask;
            in.ps_col_format = link->ps_col_format;
            in.ps_input_count = link->ps_input_count;
            std::memcpy(in.ps_input_cntl, link->ps_input_cntl, sizeof(in.ps_input_cntl));
            in.program_fp = link->program_fp;  // 0 until worked out: gx_hook does it then
            goto shaders_done;
        }
        if (!check_cached) g_link_info.add(1, 1);
    }
    {
    // Shaders: sceGnmSetVsShader / sceGnmSetPsShader take the Gnm shader
    // structure (+0x100) + 8, whose leading dwords are the stage registers.
    const std::uint64_t vs_gnm = rd64(r.st[tess ? 2 : 0].shader + 0x100);
    if (!vs_gnm) return false;
    for (int i = 0; i < 4; ++i) in.vs_pgm[i] = rd32(vs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    if (!tess && r.op1) in.vs_pgm[2] |= rd32(r.op1 + 0x40);  // the input layout's fetch-shader modifier
    in.vs_out_cntl = rd32(vs_gnm + 8 + 0x18);
    if (tess) {
        in.tess = true;
        const std::uint64_t ls_gnm = rd64(r.st[0].shader + 0x100), hs_gnm = rd64(r.st[1].shader + 0x100);
        if (!ls_gnm || !hs_gnm) return false;
        for (int i = 0; i < 4; ++i) {
            in.ls_pgm[i] = rd32(ls_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
            in.hs_pgm[i] = rd32(hs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
        }
        if (r.op1) in.ls_pgm[2] |= rd32(r.op1 + 0x40);  // the LS is the stage the fetch shader belongs to
        // The patch and domain configuration, from the hull shader's own
        // structure. Read off a run rather than assumed: dword 4 is
        // VGT_TF_PARAM (0x42, a quad domain), 5 and 6 the clamps - the shader
        // that asks for outer factors of 3 has 0x40400000 in 5, which is the
        // 3 the register file shows - and 7 and 8 the input and output control
        // points.
        in.tf_param = rd32(hs_gnm + 8 + 4 * 4);
        in.hos_max = rd32(hs_gnm + 8 + 4 * 5);
        in.hos_min = rd32(hs_gnm + 8 + 4 * 6);
        const std::uint32_t in_cp = rd32(hs_gnm + 8 + 4 * 7), out_cp = rd32(hs_gnm + 8 + 4 * 8);
        // VGT_LS_HS_CONFIG's own bits: patches a group in [7:0], which nothing
        // here reads, then the two control-point counts. A count that is not
        // one is a shape the renderer refuses rather than draws wrongly.
        in.ls_hs_config = ((out_cp & 0x3f) << 14) | ((in_cp & 0x3f) << 8);
        // VGT_SHADER_STAGES_EN: LS and HS on with the domain shader as the
        // vertex stage, which is what a GX draw with a hull and a domain
        // shader and no geometry shader is.
        in.stages = 0x45;
    }
    if (r.st[4].shader) {
        const std::uint64_t ps_gnm = rd64(r.st[4].shader + 0x100);
        if (!ps_gnm) return false;
        for (int i = 0; i < 4; ++i) in.ps_pgm[i] = rd32(ps_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
        in.ps_input_ena = rd32(ps_gnm + 8 + 0x18);
        in.ps_in_control = rd32(ps_gnm + 8 + 0x20);
        in.cb_shader_mask = rd32(ps_gnm + 8 + 0x2c);
        in.ps_col_format = rd32(ps_gnm + 8 + 0x14);
        // SPI_PS_INPUT_CNTL, as the shader bind 0x2ace1e0 computes it
        // (0x14873a0) and writes one entry per PS input (0x1475000). VS
        // outputs are {semantic, register} bytes; PS inputs are words with the
        // semantic in the low byte. Each entry: the register of the VS output
        // with that semantic or 0x20, bit 12 of the word as bit 5, the high
        // byte's low two bits at 8, bit 12 or 10 at 10.
        //
        // The bytes and words are read at their own width, as 0x14873a0
        // reads them: the two tables end their structure, and a 4-byte read
        // of a last entry reads up to 3 bytes past it - past the block where
        // the structure is a heap copy of its own size, as YEBIS's are
        // (0x15e7300 and 0x15e73a0 malloc each to its last table's end).
        const auto u8 = [](std::uint64_t va) { return static_cast<std::uint32_t>(rd8(va)); };
        const std::uint64_t vs_out = vs_gnm + ((static_cast<std::uint64_t>(u8(vs_gnm + 0x24)) + u8(vs_gnm + 3)) << 2) + 0x28;
        const std::uint32_t vs_outs = u8(vs_gnm + 0x25);
        const std::uint64_t ps_in = ps_gnm + (static_cast<std::uint64_t>(u8(ps_gnm + 3)) << 2) + 0x3c;
        in.ps_input_count = std::min<std::uint32_t>(u8(ps_gnm + 0x38), 32);
        for (std::uint32_t i = 0; i < in.ps_input_count; ++i) {
            const std::uint32_t word = rd16(ps_in + 2 * static_cast<std::uint64_t>(i));
            std::uint32_t reg = 0x20;
            for (std::uint32_t j = 0; j < vs_outs; ++j) {
                if (u8(vs_out + 2 * static_cast<std::uint64_t>(j)) == (word & 0xff)) {
                    reg = u8(vs_out + 2 * static_cast<std::uint64_t>(j) + 1);
                    break;
                }
            }
            in.ps_input_cntl[i] = (((word >> 7) & 0x1e0) | reg) & 0x3f;
            in.ps_input_cntl[i] |= ((word >> 8) & 3) << 8;
            in.ps_input_cntl[i] |= (((word >> 12) | (word >> 10)) & 1) << 10;
        }
    }
    if (link) {
        link->vs_id = r.vs_prog_id;
        link->ps_id = r.ps_prog_id;
        link->il_id = link_il;
        std::memcpy(link->vs_pgm, in.vs_pgm, sizeof(in.vs_pgm));
        std::memcpy(link->ps_pgm, in.ps_pgm, sizeof(in.ps_pgm));
        link->vs_out_cntl = in.vs_out_cntl;
        link->ps_input_ena = in.ps_input_ena;
        link->ps_in_control = in.ps_in_control;
        link->cb_shader_mask = in.cb_shader_mask;
        link->ps_col_format = in.ps_col_format;
        link->ps_input_count = in.ps_input_count;
        std::memcpy(link->ps_input_cntl, in.ps_input_cntl, sizeof(in.ps_input_cntl));
        link->program_fp = 0;  // worked out once the draw's inputs are whole (below)
    }
    }
    if (check_cached) {
        g_link_checked.fetch_add(1, std::memory_order_relaxed);
        const bool same = std::memcmp(cached.vs_pgm, in.vs_pgm, sizeof(in.vs_pgm)) == 0 &&
                          std::memcmp(cached.ps_pgm, in.ps_pgm, sizeof(in.ps_pgm)) == 0 && cached.vs_out_cntl == in.vs_out_cntl &&
                          cached.ps_input_ena == in.ps_input_ena && cached.ps_in_control == in.ps_in_control &&
                          cached.cb_shader_mask == in.cb_shader_mask && cached.ps_col_format == in.ps_col_format &&
                          cached.ps_input_count == in.ps_input_count &&
                          std::memcmp(cached.ps_input_cntl, in.ps_input_cntl, sizeof(in.ps_input_cntl)) == 0;
        if (!same && g_link_differ.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("gx-native: the shader linkage cached for VS %u PS %u layout %u differs from the draw's", r.vs_prog_id, r.ps_prog_id,
                     link_il);
        }
    }
shaders_done:
    // A draw that binds a geometry shader (st[3]) keeps its VS
    // (the ES) and PS fields as they are - what it is drawn with where the
    // GS's pipeline is not made - and carries the GS's, from its Gnm GsShader
    // (+0x100): +8 the GS's stage registers, +0x1c VGT_GS_OUT_PRIM_TYPE,
    // +0x24 the stream's vertex size in dwords, +0x34 VGT_GS_MAX_VERT_OUT,
    // and at +0x40 its copy shader's VsShader (+8 its program, +0x18
    // PA_CL_VS_OUT_CNTL, its output semantics as a VS's); the ES's ring vertex
    // size from its EsShader (+0x1c); and the PS's inputs linked to the copy
    // shader's outputs as GX links them to a VS's (above).
    if (r.st[3].shader && !tess && r.st[4].shader) {
        const std::uint64_t gs_gnm = rd64(r.st[3].shader + 0x100), es_gnm = rd64(r.st[0].shader + 0x100), ps_gnm = rd64(r.st[4].shader + 0x100);
        if (gs_gnm && es_gnm && ps_gnm) {
            in.gs = true;
            for (int i = 0; i < 4; ++i) in.gs_pgm[i] = rd32(gs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
            in.gs_out_prim = rd32(gs_gnm + 0x1c);
            in.gs_vertex_dwords = rd32(gs_gnm + 0x24);
            in.gs_max_vertices = rd32(gs_gnm + 0x34);
            const std::uint64_t copy = gs_gnm + 0x40;
            in.gs_copy_pgm[0] = rd32(copy + 8);
            in.gs_copy_pgm[1] = rd32(copy + 0xc);
            in.gs_vs_out_cntl = rd32(copy + 8 + 0x18);
            in.gs_es_dwords = rd32(es_gnm + 0x1c);
            const auto u8 = [](std::uint64_t va) { return static_cast<std::uint32_t>(rd8(va)); };
            const std::uint64_t vs_out = copy + ((static_cast<std::uint64_t>(u8(copy + 0x24)) + u8(copy + 3)) << 2) + 0x28;
            const std::uint32_t vs_outs = u8(copy + 0x25);
            const std::uint64_t ps_in = ps_gnm + (static_cast<std::uint64_t>(u8(ps_gnm + 3)) << 2) + 0x3c;
            const std::uint32_t count = std::min<std::uint32_t>(u8(ps_gnm + 0x38), 32);
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint32_t word = rd16(ps_in + 2 * static_cast<std::uint64_t>(i));
                std::uint32_t reg = 0x20;
                for (std::uint32_t j = 0; j < vs_outs; ++j) {
                    if (u8(vs_out + 2 * static_cast<std::uint64_t>(j)) == (word & 0xff)) {
                        reg = u8(vs_out + 2 * static_cast<std::uint64_t>(j) + 1);
                        break;
                    }
                }
                in.gs_ps_input_cntl[i] = (((word >> 7) & 0x1e0) | reg) & 0x3f;
                in.gs_ps_input_cntl[i] |= ((word >> 8) & 3) << 8;
                in.gs_ps_input_cntl[i] |= (((word >> 12) | (word >> 10)) & 1) << 10;
            }
        }
    }
    const std::uint32_t topology = rd32(s + 0x8);
    if (topology > 0x29) return false;
    in.prim = rd32(guest(kTopologyTable) + 4 * static_cast<std::uint64_t>(topology));

    // Output merger (0x2ad2230): blend [0] CB_TARGET_MASK, [1..8] CB_BLENDn_CONTROL.
    const std::uint64_t blend = r.blend ? r.blend : guest(kDefaultBlend);
    in.target_mask = rd32(blend);
    // The colour targets' write masks from the blend state's description
    // (engine/gx_state.h): what GX encoded the word from - and a plugin's
    // restyled copy of it (kGxDrawDepthOnly writes no colour), which the
    // word knows nothing of. The compare mode keeps the word and checks the
    // two against each other (render.cpp compare_gx_state).
    if (gx_state_mode() == 1) {
        std::uint32_t m = 0;
        if (gx_blend_target_mask(r.blend_id, &m)) in.target_mask = m;
    }
    for (int t = 0; t < 8; ++t) in.blend[t] = rd32(blend + 4 + 4 * static_cast<std::uint64_t>(t));
    std::memcpy(in.blend_const, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s + 0x568)), sizeof(in.blend_const));
    for (int t = 0; t < 8; ++t) {
        const std::uint64_t rtv = rd64(s + 0x4e0 + 8 * static_cast<std::uint64_t>(t));
        if (!rtv) continue;
        for (int k = 0; k < 5; ++k) in.color[t][k] = rd32(rtv + 0x10 + 4 * static_cast<std::uint64_t>(k));
        std::uint64_t gen = 0;
        in.color_extent[t] = gx_view_extent_gen(rtv, &gen);
        in.color_gen[t] = static_cast<std::uint32_t>(gen);
    }
    const std::uint64_t ds = r.ds ? r.ds : guest(kDefaultDepthStencil);
    in.depth_control = rd32(ds);
    in.stencil_control = rd32(ds + 4);
    const std::uint32_t ref = rd32(s + 0x584) & 0xff;
    in.stencil_ref = in.stencil_ref_bf = (rd32(ds + 8) & 0xffff00) | ref | ref << 24;  // both, as 0x1473190 writes
    std::memcpy(in.depth_bounds, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s + 0x578)), sizeof(in.depth_bounds));
    if (r.dsv) {
        in.z_info = rd32(r.dsv + 0x10);
        in.stencil_info = rd32(r.dsv + 0x14);
        in.z_read_base = rd32(r.dsv + 0x18);
        in.depth_size = rd32(r.dsv + 0x28);
        // The descriptor's DEPTH_VIEW word (register 0x02); SetDepthRenderTarget
        // (0x14739b0) packs it after the eight register-0x10 words.
        in.depth_view = rd32(r.dsv + 0x30);
        in.htile_base = rd32(r.dsv + 0x34);
        std::uint64_t gen = 0;
        in.depth_extent = gx_view_extent_gen(r.dsv, &gen);
        in.depth_gen = static_cast<std::uint32_t>(gen);
    }

    // Rasterizer (0x2ad3370), with the masks the Gnm setters apply.
    const std::uint64_t raster = r.raster ? r.raster : guest(kDefaultRasterizer);
    in.clip_cntl = rd32(raster) & 0xf7fe03f;
    in.su_sc_mode = rd32(raster + 4) & 0x393fff;
    in.vte_cntl = 0x43f;
    // PA_SC_MODE_CNTL_0 (sub_1477150): bit 0 from the rasterizer's byte +0x14,
    // bit 1 (VPORT_SCISSOR_ENABLE) from +0x15. With that set the flush writes
    // scissor 0 {left, top, right, bottom} (pending state +0x3c8, each clamped
    // at 0) into PA_SC_VPORT_SCISSOR_0 with WINDOW_OFFSET_DISABLE (sub_14766d0).
    const std::uint32_t modes = rd32(raster + 0x14);
    in.sc_mode_cntl_0 = (modes & 1) | ((modes >> 8) & 1) << 1;
    if ((modes >> 8) & 0xff) {
        const auto edge = [](std::uint64_t va) {
            const auto v = static_cast<std::int32_t>(rd32(va));
            return static_cast<std::uint32_t>(v < 0 ? 0 : v);
        };
        in.vport_scissor[0] = 0x80000000u | ((edge(s + 0x3cc) << 16) & 0x7fff0000) | (edge(s + 0x3c8) & 0x7fff);
        in.vport_scissor[1] = ((edge(s + 0x3d4) << 16) & 0x7fff0000) | (edge(s + 0x3d0) & 0x7fff);
    }
    // Viewport 0 {x, y, w, h, min z, max z}: scale (w/2, -h/2, max z - min z),
    // offset (x + w/2, y + h/2, 0); the screen scissor is its rectangle.
    const float* vp = r.vp;
    in.vport[0] = vp[2] * 0.5f;
    in.vport[1] = vp[0] + vp[2] * 0.5f;
    in.vport[2] = vp[3] * -0.5f;
    in.vport[3] = vp[1] + vp[3] * 0.5f;
    in.vport[4] = vp[5] - vp[4];
    in.vport[5] = 0.0f;
    const auto pack = [](float x, float y) {
        return (static_cast<std::uint32_t>(static_cast<int>(y)) << 16) | (static_cast<std::uint32_t>(static_cast<int>(x)) & 0xffff);
    };
    in.screen_scissor[0] = pack(vp[0], vp[1]);
    in.screen_scissor[1] = pack(vp[0] + vp[2], vp[1] + vp[3]);

    // VGT_INDX_OFFSET: the start vertex / base vertex argument (0x1474040).
    switch (r.kind) {
        case kDraw: in.base_vertex = static_cast<std::int32_t>(r.arg[1]); break;
        case kDrawIndexed: in.base_vertex = static_cast<std::int32_t>(r.arg[2]); break;
        case kDrawInstanced: in.base_vertex = static_cast<std::int32_t>(r.arg[2]); break;
        case kDrawIndexedInstanced: in.base_vertex = static_cast<std::int32_t>(r.arg[3]); break;
        default: break;
    }
    // The program fingerprint reads only what the link entry gives (and the
    // constant vte_cntl): worked out once an entry, not at every draw.
    if (link) {
        if (!link->program_fp) link->program_fp = program_fingerprint(in);
        in.program_fp = link->program_fp;
    }
    return true;
}

// The address the commit gives a buffer (0x2aae840): dynamic buffers are
// renamed through a per-context map at ctx + 0xb3c0, keyed by the buffer's
// +0x18 sub-object. The map's pages hold 128 16-byte {key, address} entries.
// A map id (+0x18) up to 15 indexes the key's own table (+0x38, one 1-based
// u16 per map id); a larger id scans the pages. No entry: the key's +8, the
// buffer's own address. Read-only.
std::uint64_t dynamic_buffer_address(std::uint64_t map, std::uint64_t key) {
    const std::uint32_t id = rd32(map + 0x18);
    const std::uint64_t pages = rd64(map + 8);
    const std::uint32_t used = rd32(map + 0x10);
    if (pages && id <= 0xf) {
        if (g_gx_cost_enabled) g_dynbuf_table.fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t table = rd64(key + 0x38);
        std::uint16_t index1 = 0;
        if (table && safe_read(table + 2 * static_cast<std::uint64_t>(id), &index1, 2) && index1 && used > index1 - 1u) {
            const std::uint32_t index = index1 - 1u;
            const std::uint64_t page = rd64(pages + 8 * static_cast<std::uint64_t>(index >> 7));
            const std::uint64_t entry = page + 16 * static_cast<std::uint64_t>(index & 0x7f);
            if (page && rd64(entry) == key) return rd64(entry + 8);
        }
    } else if (pages) {
        if (g_gx_cost_enabled) g_dynbuf_scans.fetch_add(1, std::memory_order_relaxed);
        const std::uint32_t last = used ? ((used + 0x7f) & 0x7f) + 1 : 0;
        for (std::uint64_t slot = pages;; slot += 8) {
            const std::uint64_t page = rd64(slot);
            if (!page) break;
            if (g_gx_cost_enabled) g_dynbuf_pages.fetch_add(1, std::memory_order_relaxed);
            const std::uint32_t entries = rd64(slot + 8) ? 0x80 : last;
            for (std::uint32_t i = 0; i < entries; ++i) {
                if (rd64(page + 16 * static_cast<std::uint64_t>(i)) == key) return rd64(page + 16 * static_cast<std::uint64_t>(i) + 8);
            }
        }
    }
    return rd64(key + 8);
}

// The records the commit has just written for this draw: VS arrays at ctx
// +0x2930 / +0x8930 / +0x9530 / +0x9b30, PS
// at +0x6930 / +0x9130 / +0x9930 / +0xa030 and the extended blocks at +0xa8f0
// (VS) / +0xa6f0 (PS), with each shader's descriptors (+0xe0, count in the low dword of
// +0xe8).
// What a draw's records take from a shader object, once per object: its
// resource masks, its user-data descriptors with their fingerprint, whether one
// wants the context's 0xc0-byte block, and the slots render mode reads. A GX
// shader object never changes once made (programs are found by its id);
// its registry id tells a new object at an old address apart.
// Per thread, so nothing is shared: the GX threads build draws on the game's
// critical path (its job barrier waits for them), and this was ~20% of a
// draw's records there (gx-cost "shader").
struct ShaderInfo {
    std::uint64_t shader = 0;
    std::uint32_t id = 0;  // 0: empty
    std::uint32_t ndesc = 0;
    std::uint64_t mask[3] = {};
    std::uint64_t desc_fp = 0;
    std::uint64_t tex_needed = 0;
    std::uint32_t smp_needed = 0, cb_needed = 0;
    bool ctx_block = false;  // a descriptor of type 7 or 0x14
    std::uint32_t desc[64];
};
constexpr std::size_t kShaderInfos = 256;
thread_local ShaderInfo* t_shader_infos = nullptr;
Tally<2> g_shader_info;  // [0] records from the cache, [1] read from the object

// BBHOST_GX_PACKED_RECORDS: a draw's records packed into the front of a
// pooled set - a 16-byte head, then per stage its first line (counts, masks,
// slot bits, desc_fp: everything the constructor clears), its descriptors,
// and the set slots' records in slot order (views and their ids, samplers -
// an empty slot's default too -, constant buffers), the context block when it
// has one, the proof's and the cost check's handles when set. What a stage's
// bits and counts do not cover is not in it; no reader looks there.
constexpr std::uint32_t kPackedMagic = 0x44524b50;  // "PKRD"
struct PackedHead {
    std::uint32_t magic;
    std::uint32_t bytes;  // head included
    std::uint8_t stages;  // the first `stages` are packed; the rest are empty
    std::uint8_t pad[7];
};
static_assert(sizeof(PackedHead) == 16);
static_assert(offsetof(GxStageRecords, desc) == 64, "a stage's first line is what the bits and counts are");
constexpr std::size_t kPackedMax = sizeof(PackedHead) + kGxRecords * (64 + 64 * 4 + 64 * 36 + 16 * 32 + 14 * 20 + 0xc0 + 2 * 14 * 8);
static_assert(kPackedMax <= sizeof(GxDrawRecords));
Tally<2> g_packed_sum;  // draws, bytes
std::atomic<std::uint64_t> g_packed_most{0};

std::uint32_t pack_records(const GxDrawRecords& src, int stages, void* dst) {
    auto* const base = static_cast<std::uint8_t*>(dst);
    std::uint8_t* p = base + sizeof(PackedHead);
    const auto put = [&p](const void* from, std::size_t n) {
        std::memcpy(p, from, n);
        p += n;
    };
    for (int k = 0; k < stages; ++k) {
        const GxStageRecords& s = src.stage[k];
        put(&s, 64);
        put(s.desc, std::min<std::uint32_t>(s.ndesc, 64) * 4u);
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) put(s.obj_tex + __builtin_ctzll(m) * 32, 32);
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) put(&s.obj_tex_id[__builtin_ctzll(m)], 4);
        for (std::uint32_t m = s.obj_smp_set | s.obj_smp_default; m; m &= m - 1) put(s.obj_smp + __builtin_ctz(m) * 32, 32);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) put(s.obj_cb + __builtin_ctz(m) * 16, 16);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) put(&s.cb_home[__builtin_ctz(m)], 4);
        if (s.has_ctx_block) put(s.ctx_block, sizeof(s.ctx_block));
        for (std::uint32_t m = s.cb_proofed; m; m &= m - 1) put(&s.cb_proof[__builtin_ctz(m)], 8);
        for (std::uint32_t m = s.cb_hashed; m; m &= m - 1) put(&s.cb_hash[__builtin_ctz(m)], 8);
    }
    const PackedHead head{kPackedMagic, static_cast<std::uint32_t>(p - base), static_cast<std::uint8_t>(stages), {}};
    std::memcpy(base, &head, sizeof(head));
    return head.bytes;
}

// The command processor's set the packed records are unpacked into: the same
// set draw after draw (a draw holds it until hle_gx_native_release, and a
// command processor draws one at a time), so its lines stay in its caches.
thread_local GxDrawRecords* t_cp_unpacked = nullptr;
const GxDrawRecords* unpack_records(const void* packed) {
    const auto* const base = static_cast<const std::uint8_t*>(packed);
    PackedHead head;
    std::memcpy(&head, base, sizeof(head));
    if (head.magic != kPackedMagic) return static_cast<const GxDrawRecords*>(packed);  // (not packed: as it is)
    if (!t_cp_unpacked) t_cp_unpacked = new GxDrawRecords;
    GxDrawRecords& out = *t_cp_unpacked;
    const std::uint8_t* p = base + sizeof(PackedHead);
    const auto get = [&p](void* to, std::size_t n) {
        std::memcpy(to, p, n);
        p += n;
    };
    for (int k = 0; k < kGxRecords; ++k) {
        GxStageRecords& s = out.stage[k];
        if (k >= head.stages) {
            std::memset(static_cast<void*>(&s), 0, 64);  // as constructed: no counts, no bits
            continue;
        }
        get(&s, 64);
        get(s.desc, std::min<std::uint32_t>(s.ndesc, 64) * 4u);
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) get(s.obj_tex + __builtin_ctzll(m) * 32, 32);
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) get(&s.obj_tex_id[__builtin_ctzll(m)], 4);
        for (std::uint32_t m = s.obj_smp_set | s.obj_smp_default; m; m &= m - 1) get(s.obj_smp + __builtin_ctz(m) * 32, 32);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) get(s.obj_cb + __builtin_ctz(m) * 16, 16);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) get(&s.cb_home[__builtin_ctz(m)], 4);
        if (s.has_ctx_block) get(s.ctx_block, sizeof(s.ctx_block));
        for (std::uint32_t m = s.cb_proofed; m; m &= m - 1) get(&s.cb_proof[__builtin_ctz(m)], 8);
        for (std::uint32_t m = s.cb_hashed; m; m &= m - 1) get(&s.cb_hash[__builtin_ctz(m)], 8);
    }
    return &out;
}

// BBHOST_GX_PACKED_RECORDS=2: the unpacked records against the records as
// they were made, field by field where the bits and counts say a reader
// looks (which is everything a reader reads).
enum PackedField { kPfHeader, kPfDesc, kPfTex, kPfTexId, kPfSmp, kPfCb, kPfCtx, kPfProof, kPfHash, kPackedFields };
const char* const kPackedFieldName[kPackedFields] = {"stage headers", "descriptors", "views", "view ids", "samplers",
                                                     "constant buffers", "context blocks", "proof handles", "cost hashes"};
std::atomic<std::uint64_t> g_packed_compared{0}, g_packed_differ[kPackedFields] = {};
void compare_unpacked(const GxDrawRecords& made, const GxDrawRecords& got) {
    g_packed_compared.fetch_add(1, std::memory_order_relaxed);
    bool seen[kPackedFields] = {};
    const auto differ = [&](PackedField f) {
        if (seen[f]) return;
        seen[f] = true;
        g_packed_differ[f].fetch_add(1, std::memory_order_relaxed);
    };
    for (int k = 0; k < kGxRecords; ++k) {
        const GxStageRecords& a = made.stage[k];
        const GxStageRecords& b = got.stage[k];
        if (std::memcmp(&a, &b, 64) != 0) {
            differ(kPfHeader);
            continue;
        }
        if (std::memcmp(a.desc, b.desc, std::min<std::uint32_t>(a.ndesc, 64) * 4u) != 0) differ(kPfDesc);
        for (std::uint64_t m = a.obj_tex_set; m; m &= m - 1) {
            const int j = __builtin_ctzll(m);
            if (std::memcmp(a.obj_tex + j * 32, b.obj_tex + j * 32, 32) != 0) differ(kPfTex);
            if (a.obj_tex_id[j] != b.obj_tex_id[j]) differ(kPfTexId);
        }
        for (std::uint32_t m = a.obj_smp_set; m; m &= m - 1) {
            if (std::memcmp(a.obj_smp + __builtin_ctz(m) * 32, b.obj_smp + __builtin_ctz(m) * 32, 32) != 0) differ(kPfSmp);
        }
        for (std::uint32_t m = a.obj_smp_default; m; m &= m - 1) {
            if (std::memcmp(a.obj_smp + __builtin_ctz(m) * 32, b.obj_smp + __builtin_ctz(m) * 32, 16) != 0) differ(kPfSmp);
        }
        for (std::uint32_t m = a.obj_cb_set; m; m &= m - 1) {
            if (std::memcmp(a.obj_cb + __builtin_ctz(m) * 16, b.obj_cb + __builtin_ctz(m) * 16, 16) != 0) differ(kPfCb);
            if (a.cb_home[__builtin_ctz(m)] != b.cb_home[__builtin_ctz(m)]) differ(kPfCb);
        }
        if (a.has_ctx_block && std::memcmp(a.ctx_block, b.ctx_block, sizeof(a.ctx_block)) != 0) differ(kPfCtx);
        for (std::uint32_t m = a.cb_proofed; m; m &= m - 1) {
            if (a.cb_proof[__builtin_ctz(m)] != b.cb_proof[__builtin_ctz(m)]) differ(kPfProof);
        }
        for (std::uint32_t m = a.cb_hashed; m; m &= m - 1) {
            if (a.cb_hash[__builtin_ctz(m)] != b.cb_hash[__builtin_ctz(m)]) differ(kPfHash);
        }
    }
}

// The packed records' lines, asked for in one run: no header to read first.
void prefetch_packed(const void* packed, std::uint32_t bytes) {
    const auto* p = static_cast<const char*>(packed);
    for (std::uint32_t off = 0; off < bytes; off += 64) __builtin_prefetch(p + off);
}

// `scratch` (BBHOST_GX_PACKED_RECORDS, from native_draw_call): into this
// thread's own set, which is packed into a pooled one where the draw is
// stored; the pointer's release leaves it alone.
GxRecordsPtr snapshot_records(const GxRec& r, bool scratch = false) {
    // Not zeroed: readers check the per-slot bits and counts.
    GxRecordsPtr out;
    {
        GxCostTimer timer(kCostRecAlloc);
        if (scratch) {
            if (!t_gx_scratch) t_gx_scratch = new GxDrawRecords;
            out = GxRecordsPtr(new (t_gx_scratch) GxDrawRecords);
        } else {
            out = new_records();
        }
    }
    static thread_local unsigned hash_count = 0;
    const bool hash_cbs = g_gx_cost_enabled && (hash_count++ % 16) == 0;
    // Which GX stage each record slot holds. A tessellated draw's
    // domain shader is the hardware's vertex stage, so it is what binds set 0;
    // GX's own VS is then the LS, whose user data is wanted and whose
    // bindings are none. Slot 2 is only filled for those draws.
    const bool tess = r.st[1].shader || r.st[2].shader;
    const int set0_stage = tess && r.st[2].shader ? 2 : 0;
    // A draw that binds a geometry shader has its GS's in slot 3
    // (kGxRecordGs; it has no hull), slot 2 unused.
    const bool gs = !tess && r.st[3].shader;
    // BBHOST_ONEPASS_TRACE=1 (a test): at a GS draw's call, constant-buffer
    // slot 0 of every stage's group in the pending state.
    static const bool op_trace = [] {
        const char* e = std::getenv("BBHOST_ONEPASS_TRACE");
        return e && e[0] == '1';
    }();
    if (op_trace && gs) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::uint64_t cb0[6] = {}, cbs[6] = {};
            for (int stg = 0; stg < 6; ++stg) {
                const std::uint64_t at = r.state + 0x598 + 0x4f8ull * static_cast<std::uint64_t>(stg) + 0x480;
                cb0[stg] = rd64(at);
                for (int k = 0; k < 14; ++k) cbs[stg] |= rd64(at + 8ull * static_cast<std::uint64_t>(k)) ? 1ull << k : 0;
            }
            host_log("onepass trace: GS call: shaders VS %llx GS %llx PS %llx; CB slot 0 by stage %llx %llx %llx %llx %llx %llx; "
                     "CB slots set by stage %llx %llx %llx %llx %llx %llx",
                     static_cast<unsigned long long>(r.st[0].shader), static_cast<unsigned long long>(r.st[3].shader),
                     static_cast<unsigned long long>(r.st[4].shader), static_cast<unsigned long long>(cb0[0]),
                     static_cast<unsigned long long>(cb0[1]), static_cast<unsigned long long>(cb0[2]), static_cast<unsigned long long>(cb0[3]),
                     static_cast<unsigned long long>(cb0[4]), static_cast<unsigned long long>(cb0[5]), static_cast<unsigned long long>(cbs[0]),
                     static_cast<unsigned long long>(cbs[1]), static_cast<unsigned long long>(cbs[2]), static_cast<unsigned long long>(cbs[3]),
                     static_cast<unsigned long long>(cbs[4]), static_cast<unsigned long long>(cbs[5]));
        }
    }
    const int stage_of[kGxRecords] = {set0_stage, 4, 0, gs ? 3 : 1};
    const std::uint64_t shaders[kGxRecords] = {r.st[set0_stage].shader, r.st[4].shader, tess ? r.st[0].shader : 0,
                                               tess ? r.st[1].shader : gs ? r.st[3].shader : 0};
    const int nrec = tess || gs ? 4 : 2;
    // The pending state's slot objects for each stage (group: samplers [16]
    // at +0, SRVs [128] at +0x80, constant buffers [14] at +0x480).
    std::uint64_t groups[kGxRecords];
    for (int k = 0; k < kGxRecords; ++k) groups[k] = r.state + 0x598 + 0x4f8ull * static_cast<std::uint64_t>(stage_of[k]);
    std::uint64_t tex_needed[kGxRecords] = {};
    std::uint32_t smp_needed[kGxRecords] = {}, cb_needed[kGxRecords] = {};
    // The shaders' registry ids (snapshot_ids): set 0's stage and the pixel
    // stage. The LS of a tessellated draw is read each time.
    const std::uint32_t shader_ids[kGxRecords] = {r.vs_prog_id, r.ps_prog_id, 0, 0};
    if (!t_shader_infos) t_shader_infos = new ShaderInfo[kShaderInfos];
    for (int k = 0; k < nrec; ++k) {
        GxStageRecords& s = out->stage[k];
        GxCostStamp stamp;
        ShaderInfo* info = nullptr;
        if (shaders[k] && shader_ids[k]) {
            info = &t_shader_infos[shader_ids[k] & (kShaderInfos - 1)];
            if (info->id == shader_ids[k] && info->shader == shaders[k]) {
                g_shader_info.add(1, 0);
                std::memcpy(s.mask, info->mask, sizeof(s.mask));
                s.ndesc = info->ndesc;
                std::memcpy(s.desc, info->desc, info->ndesc * 4u);
                s.desc_fp = info->desc_fp;
                s.has_ctx_block = info->ctx_block && safe_read(r.ctx + 0xb2f0, s.ctx_block, sizeof(s.ctx_block));
                tex_needed[k] = info->tex_needed;
                smp_needed[k] = info->smp_needed;
                cb_needed[k] = info->cb_needed;
                stamp.to(kCostRecShader);
                continue;
            }
            g_shader_info.add(1, 1);
        }
        if (shaders[k]) {
            // Only what was read whole goes into the cache.
            bool whole = safe_read(shaders[k], s.mask, sizeof(s.mask));
            std::uint64_t table = 0, count = 0;
            whole = whole && safe_read(shaders[k] + 0xe0, &table, 8) && safe_read(shaders[k] + 0xe8, &count, 8);
            if (whole && table) {
                const std::uint32_t n = std::min<std::uint32_t>(static_cast<std::uint32_t>(count), 64);
                if (safe_read(table, s.desc, n * 4u)) {
                    s.ndesc = n;
                } else {
                    whole = false;
                }
            }
            if (!whole) info = nullptr;
        }
        // The descriptors' fingerprint, which keys the renderer's binding plans.
        std::uint64_t fp = 1469598103934665603ull ^ s.ndesc;
        for (std::uint32_t i = 0; i < s.ndesc; ++i) fp = (fp ^ s.desc[i]) * 1099511628211ull;
        s.desc_fp = s.ndesc ? fp | 1 : 0;
        // The context's 0xc0-byte block for a descriptor of type 7 or 0x14
        // (0x2ace5e0 copies gx+0x50+0xb2a0 into its ring for them).
        s.has_ctx_block = false;
        for (std::uint32_t i = 0; i < s.ndesc; ++i) {
            const std::uint32_t type = s.desc[i] & 0xff;
            if (type == 0x7 || type == 0x14) {
                s.has_ctx_block = safe_read(r.ctx + 0xb2f0, s.ctx_block, sizeof(s.ctx_block));
                break;
            }
        }
        // Render mode reads only the slots the shader can use: its resource
        // masks (textures 0-63; sampler caches in bits 0-15, constant buffers
        // 16-29, samplers 36-51 of the third) and every slot its user-data
        // descriptors name.
        {
            tex_needed[k] = s.mask[0];
            smp_needed[k] = static_cast<std::uint32_t>((s.mask[2] & 0xffff) | ((s.mask[2] >> 36) & 0xffff));
            cb_needed[k] = static_cast<std::uint32_t>((s.mask[2] >> 16) & 0x3fff);
            for (std::uint32_t i = 0; i < s.ndesc; ++i) {
                const std::uint32_t type = s.desc[i] & 0xff, slot = (s.desc[i] >> 16) & 0xff;
                switch (type) {
                    case 0x0: case 0x1: case 0xd: case 0xe:
                        if (slot < 64) tex_needed[k] |= 1ull << slot;
                        break;
                    case 0x2: case 0x3: case 0x4: case 0xf: case 0x10: case 0x11:
                        if (slot < 16) smp_needed[k] |= 1u << slot;
                        break;
                    case 0x5: case 0x12:
                        if (slot < 14) cb_needed[k] |= 1u << slot;
                        break;
                    default:
                        break;
                }
            }
        }
        if (info) {
            info->shader = shaders[k];
            info->id = shader_ids[k];
            info->ndesc = s.ndesc;
            std::memcpy(info->mask, s.mask, sizeof(info->mask));
            std::memcpy(info->desc, s.desc, s.ndesc * 4u);
            info->desc_fp = s.desc_fp;
            info->tex_needed = tex_needed[k];
            info->smp_needed = smp_needed[k];
            info->cb_needed = cb_needed[k];
            info->ctx_block = false;
            for (std::uint32_t i = 0; i < s.ndesc; ++i) {
                const std::uint32_t type = s.desc[i] & 0xff;
                if (type == 0x7 || type == 0x14) info->ctx_block = true;
            }
        }
        stamp.to(kCostRecShader);
    }
    // Every object below is a cache miss more often than not (views,
    // samplers and buffers the game wrote on other threads), and read one
    // after another they cost a miss each: ask for all of them first, both
    // stages', so the misses overlap. A prefetch of a bad pointer is harmless.
    const auto prefetch = [](std::uint64_t va) { __builtin_prefetch(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va))); };
    // The record set is pooled and comes back cold (the command processor
    // read it last): the lines the copies below write are asked for with the
    // intent to write too, a line once, so their reads for ownership overlap
    // the objects' misses instead of following them one store at a time.
    // BBHOST_GX_RECORDS_PREFETCHW=0: not asked for.
    static const bool prefetch_records_w = [] {
        const char* e = std::getenv("BBHOST_GX_RECORDS_PREFETCHW");
        return !(e && e[0] == '0');
    }();
    const char* last_line = nullptr;
    const auto prefetch_w = [&](const void* p) {
        const char* line = reinterpret_cast<const char*>(reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{63});
        if (line == last_line) return;
        last_line = line;
        prefetch_for_write(line);
    };
    for (int k = 0; k < nrec; ++k) {
        GxStageRecords& s = out->stage[k];
        for (std::uint64_t m = tex_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctzll(m);
            if (const std::uint64_t view = rd64(groups[k] + 0x80 + 8 * static_cast<std::uint64_t>(j))) {
                prefetch(view + 0x10);
                prefetch(view + 0x2f);
                if (prefetch_records_w) prefetch_w(s.obj_tex + j * 32);
            }
        }
        if (prefetch_records_w && tex_needed[k]) {
            last_line = nullptr;
            for (std::uint64_t m = tex_needed[k]; m; m &= m - 1) prefetch_w(&s.obj_tex_id[__builtin_ctzll(m)]);
        }
        for (std::uint32_t m = smp_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctz(m);
            if (const std::uint64_t smp = rd64(groups[k] + 8 * static_cast<std::uint64_t>(j))) {
                prefetch(smp);
                prefetch(smp + 0x1f);
            }
            if (prefetch_records_w) prefetch_w(s.obj_smp + j * 32);  // an empty slot gets the default record
        }
        for (std::uint32_t m = cb_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctz(m);
            if (const std::uint64_t cb = rd64(groups[k] + 0x480 + 8 * static_cast<std::uint64_t>(j))) {
                prefetch(cb + 0x18);
                prefetch(cb + 0x57);
                if (prefetch_records_w) prefetch_w(s.obj_cb + j * 16);
            }
        }
    }
    // The objects sit in a few heaps: the last mapped range one was found in
    // answers the next one without the kernel's map list.
    std::uint64_t mapped_lo = 0, mapped_hi = 0, readable_lo = 0, readable_hi = 0;
    std::uint64_t proof_lo = 0, proof_hi = 0;  // BBHOST_CB_RECORD_PROOF: the buffers' memory, the same way
    const auto object = [&](std::uint64_t slot_va, std::uint64_t bytes) -> std::uint64_t {
        const std::uint64_t obj = rd64(slot_va);
        if (!obj) return 0;
        if (obj >= mapped_lo && obj + bytes <= mapped_hi) return obj;
        return hle_kernel_va_mapped_in(obj, bytes, &mapped_lo, &mapped_hi) ? obj : 0;
    };
    for (int k = 0; k < nrec; ++k) {
        GxStageRecords& s = out->stage[k];
        const std::uint64_t group = groups[k];
        GxCostStamp stamp;
        for (std::uint64_t m = tex_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctzll(m);
            if (const std::uint64_t view = object(group + 0x80 + 8 * static_cast<std::uint64_t>(j), 0x30)) {
                std::memcpy(s.obj_tex + j * 32, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(view + 0x10)), 32);
                s.obj_tex_set |= 1ull << j;
                s.obj_tex_id[j] = g_view_check ? check_object_words(view, s.obj_tex + j * 32, 0) : gx_object_id(view);
                if (gxvk::census()) gxvk::census_view_bound(view, 3);
            }
        }
        stamp.to(kCostRecTex);
        for (std::uint32_t m = smp_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctz(m);
            if (const std::uint64_t smp = object(group + 8 * static_cast<std::uint64_t>(j), 32)) {
                std::memcpy(s.obj_smp + j * 32, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(smp)), 32);
                s.obj_smp_set |= 1u << j;
                if (g_view_check) (void)check_object_words(smp, s.obj_smp + j * 32, 1);
            } else {
                // An empty slot's sampler cache gets the static default record
                // (0x2abc320 loads data_586c8b0).
                std::memcpy(s.obj_smp + j * 32, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(guest(kDefaultSamplerCache))), 16);
                s.obj_smp_default |= 1u << j;
            }
        }
        stamp.to(kCostRecSmp);
        // Constant buffers: 0x1470960's record for the renamed address, then
        // sub_14710c0(record, 0x6e, 0, 0): bits 14-15 of the second dword
        // become 2, bits 27-29 of the fourth are cleared. The record points
        // where the buffer lives: this context's renamed copy of a dynamic
        // buffer, else the buffer itself, which GX updates with GPU copies in
        // command order (static updates, and renamed copies written back when a
        // context's map resolves, 0x2aadf50). A copy taken at the call races
        // them.
        // The renamed address is dynamic_buffer_address's chain of dependent
        // reads (the key's table, its entry, the map page's entry); the
        // buffers' chains run side by side, a level at a time.
        struct Cb {
            int j;
            std::uint64_t key, table, addr;
            std::uint32_t size;
            std::uint16_t index1;
            std::uint64_t own = 0;  // the buffer's own memory (+0x20): its home's (stage 4b.3c)
        };
        Cb cbs[14];
        int ncb = 0;
        for (std::uint32_t m = cb_needed[k]; m; m &= m - 1) {
            const int j = __builtin_ctz(m);
            if (const std::uint64_t cb = object(group + 0x480 + 8 * static_cast<std::uint64_t>(j), 0x30)) {
                cbs[ncb++] = Cb{j, cb + 0x18, 0, 0, rd32(cb + 0x2c), 0};
            }
        }
        const std::uint64_t map = r.ctx + 0xb3c0;
        const std::uint32_t id = rd32(map + 0x18);
        const std::uint64_t pages = rd64(map + 8);
        const std::uint32_t used = rd32(map + 0x10);
        if (pages && id <= 0xf) {
            if (g_gx_cost_enabled) g_dynbuf_table.fetch_add(static_cast<std::uint64_t>(ncb), std::memory_order_relaxed);
            for (int i = 0; i < ncb; ++i) {
                cbs[i].table = rd64(cbs[i].key + 0x38);
                cbs[i].addr = cbs[i].own = rd64(cbs[i].key + 8);  // no entry: the buffer's own address
            }
            for (int i = 0; i < ncb; ++i) {
                // The buffers' per-context index tables sit in a few heaps too:
                // the last readable range, else safe_read's own checks.
                const std::uint64_t at = cbs[i].table + 2 * static_cast<std::uint64_t>(id);
                if (!cbs[i].table) continue;
                if ((at >= readable_lo && at + 2 <= readable_hi) || hle_kernel_va_readable_in(at, 2, &readable_lo, &readable_hi)) {
                    std::memcpy(&cbs[i].index1, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), 2);
                } else {
                    safe_read(at, &cbs[i].index1, 2);
                }
            }
            for (int i = 0; i < ncb; ++i) {
                const std::uint32_t index1 = cbs[i].index1;
                if (!index1 || used <= index1 - 1u) continue;
                const std::uint32_t index = index1 - 1u;
                const std::uint64_t page = rd64(pages + 8 * static_cast<std::uint64_t>(index >> 7));
                const std::uint64_t entry = page + 16 * static_cast<std::uint64_t>(index & 0x7f);
                if (page && rd64(entry) == cbs[i].key) cbs[i].addr = rd64(entry + 8);
            }
        } else {
            for (int i = 0; i < ncb; ++i) {
                cbs[i].addr = dynamic_buffer_address(map, cbs[i].key);
                cbs[i].own = rd64(cbs[i].key + 8);
            }
        }
        // Stage 4b.3c: a record that names the buffer's own memory names its home, whose handle the holder carries
        // (homes made: BBHOST_GXVK_HOMES=1 or compare, or on by default, once the device is chosen).
        const bool homes = gxvk_homes::made_on();
        for (int i = 0; i < ncb; ++i) {
            const std::uint64_t addr = cbs[i].addr;
            const std::uint32_t rec[4] = {static_cast<std::uint32_t>(addr),
                                          ((static_cast<std::uint32_t>(addr >> 32) & 0xfff) | 0x100000 | 0x8000), (cbs[i].size + 15) >> 4,
                                          0x20077fac & 0xc7ffffff};
            std::memcpy(s.obj_cb + cbs[i].j * 16, rec, sizeof(rec));
            s.obj_cb_set |= 1u << cbs[i].j;
            std::uint32_t home = 0;
            if (homes && addr && addr == cbs[i].own) {
                home = rd32(cbs[i].key - 0x18 + gxvk::kHolderSpareA);
                if (!gxvk_homes::is_handle(home)) home = 0;
            }
            s.cb_home[cbs[i].j] = home;
        }
        // BBHOST_GXVK_CENSUS: each one by what holds its bytes (host/gxvk.h).
        if (gxvk::census()) {
            for (int i = 0; i < ncb; ++i) gxvk::census_constant(cbs[i].key - 0x18, cbs[i].addr, ((cbs[i].size + 15) >> 4) * 16);
        }
        stamp.to(kCostRecCb);
        // BBHOST_CB_RECORD_PROOF: each buffer's bytes as they are at the call,
        // which the command processor compares with what it binds
        // (host/cb_proof.h). The buffer object says what it is: a dynamic
        // one (+0x3b bit 2) read through this context's renamed copy or at
        // its own address (+0x20), else a static buffer (type +0x38 == 1).
        if (cb_proof::g_on) {
            const std::uint64_t flip = hle_video_flip_count(), completed = host_gpu_completed_submits_seen();
            for (int i = 0; i < ncb; ++i) {
                const std::uint64_t obj = cbs[i].key - 0x18, addr = cbs[i].addr;
                const std::uint32_t bytes = std::min<std::uint32_t>(((cbs[i].size + 15) >> 4) * 16, cb_proof::kMaxCopy);
                if (!addr || !bytes || !((addr >= proof_lo && addr + bytes <= proof_hi) || hle_kernel_va_mapped_in(addr, bytes, &proof_lo, &proof_hi)))
                    continue;
                std::uint8_t type = 0, flags = 0;
                safe_read(obj + 0x38, &type, 1);
                safe_read(obj + 0x3b, &flags, 1);
                const cb_proof::Kind kind = (flags & 4) ? (addr != rd64(obj + 0x20) ? cb_proof::kRenamed : cb_proof::kDynamicOwn)
                                            : type == 1 ? cb_proof::kStatic
                                                        : cb_proof::kOtherObject;
                if (const std::uint64_t h = cb_proof::record(addr, bytes, kind, flip, completed, obj)) {
                    s.cb_proof[cbs[i].j] = h;
                    s.cb_proofed = static_cast<std::uint16_t>(s.cb_proofed | (1u << cbs[i].j));
                }
            }
        }
        // BBHOST_GX_COST: the constant buffers' contents at the call.
        if (hash_cbs) {
            for (int j = 0; j < 14; ++j) {
                if (!((s.obj_cb_set >> j) & 1)) continue;
                std::uint32_t rec[4];
                std::memcpy(rec, s.obj_cb + j * 16, sizeof(rec));
                const std::uint64_t addr = rec[0] | (static_cast<std::uint64_t>(rec[1] & 0xfff) << 32);
                const std::uint64_t bytes = static_cast<std::uint64_t>(rec[2]) * 16;
                if (!bytes || bytes > (1u << 20) || !hle_kernel_va_mapped(addr, bytes)) continue;
                s.cb_hash[j] = gx_cb_fnv(addr, bytes);
                s.cb_hashed = static_cast<std::uint16_t>(s.cb_hashed | (1u << j));
            }
        }
        stamp.to(kCostRecHash);
    }
    if (g_gx_repeats) {
        const bool same_ctx = t_memo_ctx == r.ctx;
        for (int k = 0; k < 2; ++k) {
            const GxStageRecords& s = out->stage[k];
            std::uint64_t part[4] = {shaders[k], 1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull};
            for (std::uint64_t m = tex_needed[k]; m; m &= m - 1) {
                const std::uint64_t view = rd64(groups[k] + 0x80 + 8 * static_cast<std::uint64_t>(__builtin_ctzll(m)));
                part[1] = (part[1] ^ view) * 1099511628211ull;
            }
            for (std::uint32_t m = smp_needed[k]; m; m &= m - 1) {
                const std::uint64_t smp = rd64(groups[k] + 8 * static_cast<std::uint64_t>(__builtin_ctz(m)));
                part[2] = (part[2] ^ smp) * 1099511628211ull;
            }
            for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) part[3] = memo_mix(part[3], s.obj_cb + __builtin_ctz(m) * 16, 16);
            if (same_ctx) {
                if (part[0] == t_memo_part[k][0]) g_memo_same_shader.fetch_add(1, std::memory_order_relaxed);
                if (part[1] == t_memo_part[k][1]) g_memo_same_views.fetch_add(1, std::memory_order_relaxed);
                if (part[2] == t_memo_part[k][2]) g_memo_same_samplers.fetch_add(1, std::memory_order_relaxed);
                if (part[3] == t_memo_part[k][3]) g_memo_same_cbs.fetch_add(1, std::memory_order_relaxed);
            }
            g_memo_stages.fetch_add(1, std::memory_order_relaxed);
            std::memcpy(t_memo_part[k], part, sizeof(part));
        }
    }
    return out;
}

thread_local GxRec t_last;

// GX UpdateSubresource (0x2568a20: rdi ctx, rsi ?, rdx resource, rcx subresource,
// r8 box, r9 data, ...). A static buffer (type byte +0x38 == 1, flag byte +0x3b
// value 4 clear) is written by a compute copy in command order (0x2ab3560 ->
// 0x2ab1c40); a dynamic one (value 4 set) gets a fresh copy renamed in the
// calling context (0x2aadb90), written back when its map resolves (0x2aadf50).
// Counted, and BBHOST_WATCH_UPDATE=<address> logs updates
// covering that address. The frame is f[0] r9, f[1] r8, f[2] rcx, f[3] rdx,
// f[4] rsi, f[5] rdi.
void note_update(const std::uint64_t* f) {
    const std::uint64_t res = f[3], box = f[1], data = f[0];
    std::uint8_t flags = 0, type = 0;
    if (!res || !safe_read(res + 0x3b, &flags, 1) || !safe_read(res + 0x38, &type, 1)) return;
    const std::uint64_t addr = rd64(res + 0x20);
    const std::uint32_t size = rd32(res + 0x2c);
    std::uint32_t lo = 0, hi = size;
    if (std::uint32_t b[4]; box && safe_read(box, b, sizeof(b))) {
        lo = b[0];
        hi = b[3];
    }
    // BBHOST_GX_UPLOAD=2: who updates which buffer, from flip 3000 on (past
    // the menus), the first six calls of each caller with the first floats
    // of the data - the way to find the code that builds a vertex buffer the
    // GPU then reads. Texture updates are left out.
    static const bool census2 = [] {
        const char* e = std::getenv("BBHOST_GX_UPLOAD");
        return e && e[0] == '2';
    }();
    if (census2 && ((flags & 4) || type == 1) && hle_video_flip_count() >= 3000) {
        static std::mutex mu;
        static std::map<std::uint64_t, int> per_caller;
        const std::uint64_t caller = bn(f[6]);
        int n;
        {
            std::lock_guard<std::mutex> lk(mu);
            n = per_caller[caller]++;
        }
        if (n < 6) {
            float v[12] = {};
            if (data) safe_read(data, v, sizeof(v));
            host_log("gx-update: %s from 0x%llx resource 0x%llx (home 0x%llx, %u bytes) [%u,%u) data 0x%llx: %g %g %g %g | %g %g %g %g | %g %g %g %g",
                     (flags & 4) ? "dynamic" : "static", static_cast<ull>(caller), static_cast<ull>(res), static_cast<ull>(addr), size, lo,
                     hi, static_cast<ull>(data), v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]);
        }
    }
    // Stage 4b.3a(i)'s check (BBHOST_GXVK_COPYBACK_CHECK with BBHOST_GXVK_HOMES): what the rename gets, for the capture
    // to compare with - 0x2aadb90 copies the buffer's whole size from `data`, a box or not; the copy-back takes its
    // whole dwords.
    if ((flags & 4) && cb_capture::check_on() && data)
        cb_capture::note_update(f[5] + 0x10, addr, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(data)), (size >> 2) * 4ull);
    if (flags & 4) {
        g_updates_dynamic.add();
    } else if (type == 1) {
        g_updates_static.add();
        g_update_static_bytes.add(hi > lo ? hi - lo : 0);
    } else {
        g_updates_other.add();
        // A texture update: the size is the resource's, the box gives the
        // span within it, and the destination is where a native upload would
        // have to put the bytes.
        g_updates_tex.add();
        g_update_tex_bytes.add(hi > lo ? hi - lo : 0);
        if (g_upload_census) {
            std::lock_guard<std::mutex> lk(g_update_dst_mu);
            if (g_update_dst.size() < 4096) ++g_update_dst[addr];
        }
    }
    // BBHOST_GXVK_CENSUS: a buffer updated (`res` is its holder).
    if (type == 1) {
        gxvk::census_buffer_updated(res);
        gxvk::buffer_written(res, gxvk::kRetireUpdate);
    }
    const std::uint64_t watch = g_watch_update;
    if (!watch || type != 1 || watch < addr + lo || watch >= addr + hi) return;
    g_updates_watched.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) >= 24) return;
    float v[8] = {};
    if (data) safe_read(data + (watch - addr - lo), v, sizeof(v));
    host_log("gx-update: UpdateSubresource of the watched buffer 0x%llx (resource 0x%llx, %s, bytes [%u,%u)) from 0x%llx at "
             "flip %llu, thread %d: %g %g %g %g %g %g %g %g",
             static_cast<ull>(watch), static_cast<ull>(res), (flags & 4) ? "dynamic" : "static", lo, hi, static_cast<ull>(bn(f[6])),
             static_cast<ull>(hle_video_flip_count()), tid(), v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

// Writes a host-draw token (or, with kGxCopyMagic, a copy
// token) into the context's Gnm command buffer (ctx + 0x10: +0x8 end, +0x10 write pointer, +0x18 the refill
// callback the emitters call as (buffer, dwords, +0x20, dwords left)).
// Returns its id, 0 when it could not be written.
// `id`: one reserved with next_native_id() for a record put in its map before
// the token is written (0: a new one here). The refill this may call is the
// game's: it can submit the full chunk and wait for room in the command
// processor's backlog, so no lock the command processor takes may be held
// over it.
std::uint64_t write_native_token(std::uint64_t ctx, std::uint32_t magic = kGxNativeMagic, std::uint64_t id = 0, std::uint64_t* at = nullptr) {
    const std::uint64_t cb = ctx + 0x10;
    std::uint64_t cmd = rd64(cb + 0x10), end = rd64(cb + 0x8);
    if (!cmd && !end) {
        // No chunk yet (a context's first write of the frame): the method
        // would take one through the same callback from its bookkeeping.
        const std::uint64_t fn = rd64(cb + 0x18), arg = rd64(cb + 0x20);
        if (fn && (hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(fn)), cb, 4, arg, 0) & 0xff)) {
            g_native_first_chunks.fetch_add(1, std::memory_order_relaxed);
            cmd = rd64(cb + 0x10);
            end = rd64(cb + 0x8);
        }
    }
    if (!cmd || end < cmd) {
        if (g_native_failed.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("gx-native: no room for a token: context 0x%llx buffer write 0x%llx end 0x%llx begin 0x%llx refill 0x%llx",
                     static_cast<ull>(ctx), static_cast<ull>(cmd), static_cast<ull>(end), static_cast<ull>(rd64(cb)),
                     static_cast<ull>(rd64(cb + 0x18)));
        }
        return 0;
    }
    if ((end - cmd) / 4 < 4) {
        g_native_refills.fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t fn = rd64(cb + 0x18), arg = rd64(cb + 0x20);
        const bool refilled =
            fn && (hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(fn)), cb, 4, arg, (end - cmd) / 4) & 0xff);
        cmd = rd64(cb + 0x10);
        end = rd64(cb + 0x8);
        if (!refilled || !cmd || end < cmd || (end - cmd) / 4 < 4) {
            g_native_failed.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }
    if (!id) id = next_native_id();
    const std::uint32_t token[4] = {0xC0021000u, magic, static_cast<std::uint32_t>(id), static_cast<std::uint32_t>(id >> 32)};
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(cmd)), token, sizeof(token));
    if (at) *at = cmd;  // where it lies (stage 4b.2's segments: tokens one after another)
    const std::uint64_t next = cmd + sizeof(token);
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(cb + 0x10)), &next, sizeof(next));
    host_lists::note(cb, cmd, 0x10);
    if (magic == kGxNativeMagic) g_native_tokens.add();
    return id;
}

// The calls whose methods the host ran, by token id, until the CP meets the
// token.
struct NativeDraw {
    // What the command processor draws from, read in place: the inputs
    // build_inputs() made at the call, and the draw's GX objects
    // (build_objects). Not the rest of the call's GxRec: the
    // slot is written on a GX thread, on the main loop's critical path (the
    // game's job barrier waits for those threads), and a third of the record
    // was fields the command processor never read.
    alignas(64) GpuDrawInputs in;
    alignas(16) GxDrawObjects objects;
    GxRecordsPtr records;
    // BBHOST_GX_PACKED_RECORDS: the packed records' size (the lookahead asks
    // for that many bytes), and with =2 the packed ones beside `records`.
    std::uint32_t records_bytes = 0;
    GxRecordsPtr packed;
    // The call, for the report on tokens that never came back (the
    // overflow map's entries only; a slot leaves them as they are).
    std::uint64_t ret = 0, ctx = 0;
    Kind kind = kKinds;
};
std::mutex g_native_mu;
std::unordered_map<std::uint64_t, NativeDraw> g_native_draws;  // under g_native_mu

// The fast path: a ring of slots indexed by token id. The recording thread
// claims a free slot (0 -> 1), fills it and publishes it (2); the command
// processor builds the draw from it in place and frees it (0). A slot still in
// use sends the call to g_native_draws instead, so no draw is lost.
struct NativeSlot {
    // 0 free, 1 being written, 2 ready; with stage 4b.1a's pool on
    // (BBHOST_GXVK_LISTS=1/2) also 3, a pool thread reading it (it gives it
    // back as 2 a few microseconds on), and 4, taken by the command processor
    // (the pool reads it no more).
    std::atomic<int> state{0};
    std::uint64_t id = 0;
    // Given to the pool (gxvk_lists::draw_stored): only then can a pool thread
    // pin it or a commit of it exist. Written before the state reads ready.
    bool fed = false;
    alignas(64) NativeDraw draw;  // the inputs start a line of their own
};
// A draw stored while the pool rested (NativeSlot::fed) skips the pool's
// slot protocol and checks at the command processor. BBHOST_GXVK_LISTS_SKIP_UNFED=0:
// every slot as a pooled one, as before.
bool skip_unfed() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_GXVK_LISTS_SKIP_UNFED");
        return !(e && e[0] == '0');
    }();
    return on;
}
// A slot a pool thread is reading (3): the command processor waits for it to
// be given back (counted), as briefly as one draw's lookups.
std::atomic<std::uint64_t> g_native_pinned_waits{0};
std::atomic<std::uint64_t> g_native_plain_takes{0};  // stage 4b.1b: committed draws' slots taken without the CAS
int native_unpinned(std::atomic<int>& state) {
    int s = state.load(std::memory_order_acquire);
    if (s != 3) return s;
    g_native_pinned_waits.fetch_add(1, std::memory_order_relaxed);
    for (unsigned spins = 0; (s = state.load(std::memory_order_acquire)) == 3; ++spins) {
        if (spins < 256) {
            _mm_pause();
        } else {
            std::this_thread::yield();
        }
    }
    return s;
}
static_assert(std::is_trivially_copyable_v<GpuDrawInputs> && std::is_trivially_copyable_v<GxDrawObjects>);

// The GX objects behind a draw, from its record: what the command processor's
// draw reads besides the inputs (GxDrawObjects). Built where the record is
// made - the command processor used to build it at every token.
void build_objects(const GxRec& r, GxDrawObjects& o) {
    o = GxDrawObjects{};
    o.ctx = r.ctx;
    o.state = r.state;
    o.caller = bn(r.ret);
    o.call_flip = r.flip;
    o.call_frame = r.frame;
    for (int k = 0; k < 6; ++k) o.shader[k] = r.st[k].shader;
    o.blend_id = r.blend_id;
    o.depth_stencil_id = r.ds_id;
    o.raster_id = r.raster_id;
    o.gbuffer = r.gbuffer;
    o.style = r.style;
    o.vs_prog_id = r.vs_prog_id;
    o.ps_prog_id = r.ps_prog_id;
    o.il_id = r.il_id;
    if (r.kind <= kDrawIndexedInstanced) {
        o.geometry = true;
        o.count = static_cast<std::uint32_t>(r.arg[0]);
        const bool instanced = r.kind == kDrawInstanced || r.kind == kDrawIndexedInstanced;
        o.instances = instanced ? static_cast<std::uint32_t>(r.arg[1]) : 1;
        o.indexed = r.kind == kDrawIndexed || r.kind == kDrawIndexedInstanced;
        if (o.indexed && r.ib) {
            const std::uint64_t start = r.kind == kDrawIndexed ? r.arg[1] : r.arg[2];
            o.index_type = r.ib_fmt == 0x2a ? 1 : 0;
            o.index_va = r.ib_base + r.ib_off + (start & 0xffffffff) * (o.index_type ? 4 : 2);
            o.index_known = true;
            o.ib_obj = r.ib;
            o.ib_handle = r.ib_handle;
            o.ib_kind = r.ib_kind;
        }
        o.fetch_va = r.op1 ? rd64(r.op1 + 0x10) : 0;
        o.vtx_ud = r.vtx_ud;
        o.vtx_valid = r.vtx_valid;
        std::memcpy(o.vtx_rec, r.vtx_rec, sizeof(r.vtx_rec));
        std::memcpy(o.vtx_obj, r.vtx_obj, sizeof(r.vtx_obj));
        std::memcpy(o.vtx_handle, r.vtx_handle, sizeof(r.vtx_handle));
        o.vtx_renamed = r.vtx_renamed;
        o.vtx_dynamic = r.vtx_dynamic;
    } else if (r.kind == kDrawIndirect || r.kind == kDrawIndexedIndirect) {
        // 0x25699d0 / 0x2569ab0 (ctx, state, args buffer holder,
        // byte offset): SET_BASE to the holder's memory, then DRAW_INDIRECT at
        // the offset. The address was resolved at the call (r.indirect_va).
        o.geometry = true;
        o.indirect_va = r.indirect_va;
        o.indexed = r.kind == kDrawIndexedIndirect;
        if (o.indexed && r.ib) {
            o.index_type = r.ib_fmt == 0x2a ? 1 : 0;
            o.index_va = r.ib_base + r.ib_off;
            o.index_known = true;
            o.ib_obj = r.ib;
            o.ib_handle = r.ib_handle;
            o.ib_kind = r.ib_kind;
        }
        o.fetch_va = r.op1 ? rd64(r.op1 + 0x10) : 0;
        o.vtx_ud = r.vtx_ud;
        o.vtx_valid = r.vtx_valid;
        std::memcpy(o.vtx_rec, r.vtx_rec, sizeof(r.vtx_rec));
        std::memcpy(o.vtx_obj, r.vtx_obj, sizeof(r.vtx_obj));
        std::memcpy(o.vtx_handle, r.vtx_handle, sizeof(r.vtx_handle));
        o.vtx_renamed = r.vtx_renamed;
        o.vtx_dynamic = r.vtx_dynamic;
    }
    // The GX upload heap's hand-outs so far (BBHOST_GXVK_CENSUS: what the
    // command processor checks the draw's renamed copies against; 0 without it).
    o.call_seq = gxvk::handout_seq();
}

// A draw's blend, depth-stencil and rasterizer state as descriptions made from
// the register words in `in` (engine/gx_state.h gx_state_ids_from_words):
// YEBIS's, Scaleform's and the wrapper's own draws, whose state GX did not
// build, and the state of a GX draw whose object the registry refused. Each id
// still 0 in `o` is filled; all stay 0 when the words are off or refused.
void ids_from_words(const GpuDrawInputs& in, GxStateFrom from, GxDrawObjects& o) {
    if (o.blend_id && o.depth_stencil_id && o.raster_id) return;
    GxStateWords w;
    for (int t = 0; t < 8; ++t) {
        w.blend[t] = in.blend[t];
        w.color_info[t] = in.color[t][4];
    }
    w.target_mask = in.target_mask;
    w.depth_control = in.depth_control;
    w.stencil_control = in.stencil_control;
    w.stencil_ref = in.stencil_ref;
    w.su_sc_mode = in.su_sc_mode;
    w.clip_cntl = in.clip_cntl;
    std::uint32_t ids[3];
    gx_state_ids_from_words(w, from, ids);
    if (!ids[0]) return;
    if (!o.blend_id) o.blend_id = ids[0];
    if (!o.depth_stencil_id) o.depth_stencil_id = ids[1];
    if (!o.raster_id) o.raster_id = ids[2];
    o.state_from = from;
}

// A slot comes round again only after the whole ring (16,384 draws, ~0.2 s),
// so its lines are long out of the recording thread's cache, and a plain copy
// of the 1.5 KB record stalled the recording thread on a read for ownership
// of each of them (~2% of the GX workers' time). The command processor reads
// it much later, so it is streamed past the caches instead; the caller fences
// before publishing the slot.
// The lines of a draw's records its draw reads: descriptors and set slots.
void prefetch_records(const GxDrawRecords& rec) {
    for (const GxStageRecords& s : rec.stage) {
        const auto* desc = reinterpret_cast<const char*>(s.desc);
        for (std::uint32_t off = 0; off < s.ndesc * 4u && off < sizeof(s.desc); off += 64) __builtin_prefetch(desc + off);
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) {
            const int j = __builtin_ctzll(m);
            __builtin_prefetch(s.obj_tex + j * 32);
            __builtin_prefetch(&s.obj_tex_id[j]);
        }
        for (std::uint32_t m = s.obj_smp_set | s.obj_smp_default; m; m &= m - 1) __builtin_prefetch(s.obj_smp + __builtin_ctz(m) * 32);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) __builtin_prefetch(s.obj_cb + __builtin_ctz(m) * 16);
    }
}

constexpr std::size_t kNativeSlots = 16384;
Tally<> g_native_slot_pending;  // a gauge: +1 a stored draw, -1 a taken one
std::atomic<std::uint64_t> g_native_overflow{0};
NativeSlot& native_slot(std::uint64_t id) {
    static NativeSlot* const slots = [] {
        host_log("gx-native: token ring of %zu slots, %zu KiB", kNativeSlots, kNativeSlots * sizeof(NativeSlot) / 1024);
        return new NativeSlot[kNativeSlots];
    }();
    return slots[id & (kNativeSlots - 1)];
}
// The slot this thread's next draw will write, asked for now: its lines were
// last the command processor's, 16,384 draws ago.
void prefetch_next_slot() {
    if (t_id_next == t_id_end) return;  // the next id starts a new block
    const auto* p = reinterpret_cast<const char*>(&native_slot(t_id_next));
    for (std::size_t off = 0; off < sizeof(NativeSlot); off += 64) prefetch_for_write(p + off);
}

void* guest_fn(std::uint64_t va) {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + (va - kPreferredGuestSlide)));
}

// A draw the host can run without its packets: records to build every
// stage's user data from (descriptor types up to 0x1a; 7 and 0x14 need the
// context block, textures in slots 0-63), a nonzero count, and an index
// buffer when indexed.
enum IneligibleWhy { kWhyRecords, kWhyArg, kWhyIndexBuffer, kWhyIndirect, kWhyMask, kWhyDesc, kWhyCount };
const char* const kIneligibleWhyName[kWhyCount] = {"no records", "count or holder 0", "no index buffer", "no indirect address",
                                                   "a stage's second resource mask", "a descriptor type above 0x1a, or 7/0x14 without the context block"};
std::atomic<std::uint64_t> g_native_ineligible_why[kWhyCount] = {};
bool native_eligible(const GxRec& r, const GxDrawRecords* records, IneligibleWhy* why) {
    const auto no = [&](IneligibleWhy w) {
        *why = w;
        return false;
    };
    if (!records) return no(kWhyRecords);
    if (!r.arg[0]) return no(kWhyArg);
    if ((r.kind == kDrawIndexed || r.kind == kDrawIndexedInstanced || r.kind == kDrawIndexedIndirect) && !r.ib) return no(kWhyIndexBuffer);
    if ((r.kind == kDrawIndirect || r.kind == kDrawIndexedIndirect) && !r.indirect_va) return no(kWhyIndirect);
    for (const GxStageRecords& st : records->stage) {
        if (st.mask[1]) return no(kWhyMask);
        for (std::uint32_t i = 0; i < st.ndesc && i < 64; ++i) {
            const std::uint32_t type = st.desc[i] & 0xff;
            if (type > 0x1a) return no(kWhyDesc);
            if ((type == 0x7 || type == 0x14) && !st.has_ctx_block) return no(kWhyDesc);
        }
    }
    return true;
}

// A draw method's work without its commit and draw packets. The three flushes
// are skipped and so are the output-merger commit and flush; the post-draw
// (0x2acbd50, which folds the flushes' dirty bits into the flags the next
// commit reads) and the command-buffer bookkeeping around them run as the
// method runs them. One token takes the place of the commit, start vertex,
// instance count and draw packet. False when the draw does not qualify or no
// token could be written; the method then runs (and its packets draw
// nothing: counted).
// BBHOST_GX_COST: how often a draw's records and inputs are what the previous
// draw on its context built - what a per-context memo of them would save the
// GX threads, which the game's job barrier waits for.
std::uint64_t records_signature(const GxDrawRecords& rec) {
    std::uint64_t h = 1469598103934665603ull;
    for (const GxStageRecords& s : rec.stage) {
        h = memo_mix(h, &s.ndesc, sizeof(s.ndesc));
        h = memo_mix(h, s.mask, sizeof(s.mask));
        h = memo_mix(h, &s.obj_tex_set, sizeof(s.obj_tex_set));
        h = memo_mix(h, &s.obj_smp_set, sizeof(s.obj_smp_set));
        h = memo_mix(h, &s.obj_cb_set, sizeof(s.obj_cb_set));
        h = memo_mix(h, &s.obj_smp_default, sizeof(s.obj_smp_default));
        h = memo_mix(h, &s.desc_fp, sizeof(s.desc_fp));
        for (std::uint64_t m = s.obj_tex_set; m; m &= m - 1) {
            const int j = __builtin_ctzll(m);
            h = memo_mix(h, s.obj_tex + j * 32, 32);
            h = memo_mix(h, &s.obj_tex_id[j], 4);
        }
        for (std::uint32_t m = s.obj_smp_set; m; m &= m - 1) h = memo_mix(h, s.obj_smp + __builtin_ctz(m) * 32, 32);
        for (std::uint32_t m = s.obj_smp_default; m; m &= m - 1) h = memo_mix(h, s.obj_smp + __builtin_ctz(m) * 32, 16);
        for (std::uint32_t m = s.obj_cb_set; m; m &= m - 1) h = memo_mix(h, s.obj_cb + __builtin_ctz(m) * 16, 16);
        if (s.has_ctx_block) h = memo_mix(h, s.ctx_block, sizeof(s.ctx_block));
    }
    return h;
}

// ---- Plugin API 31's on_draw (host/draw_hooks.h) ----

// A program's code address from its SPI_SHADER_PGM_LO/HI words.
inline std::uint64_t pgm_code(const std::uint32_t* pgm) {
    return (static_cast<std::uint64_t>(pgm[1] & 0xff) << 40) | (static_cast<std::uint64_t>(pgm[0]) << 8);
}

// The fields a BbDraw has from any source: zeroed, then the call's.
void draw_begin(BbDraw& d, int from, int kind, std::uint32_t count, std::uint32_t instances, std::uint32_t blend, std::uint32_t ds,
                std::uint32_t raster, std::uint64_t flip) {
    std::memset(&d, 0, sizeof d);
    d.size = sizeof d;
    d.from = static_cast<std::uint32_t>(from);
    d.category = d.sub = 0xff;
    d.kind = static_cast<std::uint8_t>(kind);
    d.count = count;
    d.instances = instances;
    d.frame = static_cast<std::uint32_t>(flip);
    d.blend = blend;
    d.depth_stencil = ds;
    d.raster = raster;
}

// A GX draw (native_draw_call, its records taken) as a BbDraw, handed to the
// draw hooks: its tag from the render queue item its context records
// (decomp/gx/draw_tags.h), its programs' names, the texture views its records
// bind and the targets its output merger binds. True when a hook ran.
bool offer_gx_draw(const GxRec& r, const GxDrawRecords* rec, draw_hooks::Edits* edits) {
    BbDraw d;
    const bool indirect = r.kind == kDrawIndirect || r.kind == kDrawIndexedIndirect;
    const bool instanced = r.kind == kDrawInstanced || r.kind == kDrawIndexedInstanced;
    draw_begin(d, BB_DRAW_FROM_GX, r.kind, indirect ? 0 : static_cast<std::uint32_t>(r.arg[0]),
               indirect ? 0 : instanced ? static_cast<std::uint32_t>(r.arg[1]) : 1, r.blend_id, r.ds_id, r.raster_id, r.flip);
    if (const gx_tags::Slot* t = gx_tags::find(r.ctx); t && t->item) {
        d.tagged = 1;
        d.key = t->key;
        d.item = t->item - 1;
        d.category = static_cast<std::uint8_t>((t->key >> 22) & 0x3f);
        d.sub = static_cast<std::uint8_t>((t->key >> 16) & 0x3f);
    }
    // The programs, by GX's stage and its shader object (r.st: VS HS DS GS PS),
    // each named by the object's id; its code is read where the draw's inputs
    // have it: a tessellated draw's VS runs as the LS and its DS as the
    // hardware's VS; a geometry shader only when the draw carries it (r.in.gs:
    // else it is drawn as VS/PS, and its GS has no name here).
    const GpuDrawInputs& in = r.in;
    const bool tess = r.st[1].shader || r.st[2].shader;
    const auto named = [&](int stage, const std::uint32_t* pgm, const char* tag) {
        return r.st[stage].shader ? draw_hooks::program_name(gx_object_id(r.st[stage].shader), pgm_code(pgm), tag) : nullptr;
    };
    d.shader[BB_STAGE_VS] = named(0, tess ? in.ls_pgm : in.vs_pgm, "vs");
    if (tess) {
        d.shader[BB_STAGE_HS] = named(1, in.hs_pgm, "hs");
        d.shader[BB_STAGE_DS] = named(2, in.vs_pgm, "ds");
    }
    if (in.gs) d.shader[BB_STAGE_GS] = named(3, in.gs_pgm, "gs");
    d.shader[BB_STAGE_PS] = named(4, in.ps_pgm, "ps");
    // The views its records bind, as snapshot_records took them: record k is
    // stage stage_of[k]'s, whose group of slots is in the pending state.
    if (rec) {
        const int set0_stage = tess && r.st[2].shader ? 2 : 0;
        const bool gs = !tess && r.st[3].shader;
        const int stage_of[kGxRecords] = {set0_stage, 4, 0, gs ? 3 : 1};
        const int nrec = tess || gs ? 4 : 2;
        static constexpr std::uint8_t kBbStage[6] = {BB_STAGE_VS, BB_STAGE_HS, BB_STAGE_DS, BB_STAGE_GS, BB_STAGE_PS, BB_STAGE_PS};
        for (int stage = 0; stage < 5 && d.n_views < BB_DRAW_VIEWS; ++stage) {
            for (int k = 0; k < nrec; ++k) {
                if (stage_of[k] != stage) continue;
                const GxStageRecords& sr = rec->stage[k];
                const std::uint64_t group = r.state + 0x598 + 0x4f8ull * static_cast<std::uint64_t>(stage);
                for (std::uint64_t m = sr.obj_tex_set; m && d.n_views < BB_DRAW_VIEWS; m &= m - 1) {
                    const int j = __builtin_ctzll(m);
                    BbDrawView& v = d.view[d.n_views++];
                    v.view = rd64(group + 0x80 + 8 * static_cast<std::uint64_t>(j));
                    v.id = sr.obj_tex_id[j];
                    v.stage = kBbStage[stage];
                    v.slot = static_cast<std::uint8_t>(j);
                }
            }
        }
    }
    for (int t = 0; t < BB_DRAW_TARGETS; ++t) {
        const std::uint64_t rtv = rd64(r.state + 0x4e0 + 8 * static_cast<std::uint64_t>(t));
        if (!rtv) continue;
        BbDrawTarget& o = d.target[t];
        o.view = rtv;
        o.id = gx_object_id(rtv);
        o.width = static_cast<std::uint16_t>(in.color_extent[t] >> 16);
        o.height = static_cast<std::uint16_t>(in.color_extent[t] & 0xffff);
        d.n_targets = static_cast<std::uint32_t>(t + 1);
    }
    if (r.dsv) {
        d.depth.view = r.dsv;
        d.depth.id = gx_object_id(r.dsv);
        d.depth.width = static_cast<std::uint16_t>(in.depth_extent >> 16);
        d.depth.height = static_cast<std::uint16_t>(in.depth_extent & 0xffff);
    }
    draw_hooks::count_offered(draw_hooks::kGx, d.tagged != 0);
    return draw_hooks::call(d, edits);
}

// What the hooks asked for, on the draw's objects: its state ids restyled or
// replaced, the colour targets written through the new blend description's
// masks. A draw with no ids keeps its state (counted).
void apply_draw_edits(const draw_hooks::Edits& e, draw_hooks::Source src, GxDrawObjects& o, GpuDrawInputs& in, bool count = true) {
    if (e.n_swaps && src != draw_hooks::kGx && count) {
        for (int k = 0; k < e.n_swaps; ++k) draw_hooks::count_refused(e.swap_by[k], draw_hooks::kRefusedSwapDraw);
    }
    if (e.variant) {
        if (src == draw_hooks::kGx) {
            o.variant = e.variant;
            o.edited |= draw_hooks::kEditedVariant;
            if (count) draw_hooks::count_variant(src);
        } else if (count) {
            draw_hooks::count_refused(e.variant_by, draw_hooks::kRefusedVariantDraw);
        }
    }
    if (!e.style && !e.blend && !e.depth_stencil && !e.raster) return;
    if (!o.blend_id || !o.depth_stencil_id || !o.raster_id) {
        if (count) draw_hooks::count_refused(e.state_by, draw_hooks::kRefusedNoIds);
        return;
    }
    std::uint32_t ids[3] = {e.blend ? e.blend : o.blend_id, e.depth_stencil ? e.depth_stencil : o.depth_stencil_id,
                            e.raster ? e.raster : o.raster_id};
    if (e.blend || e.depth_stencil || e.raster) {
        o.edited |= draw_hooks::kEditedState;
        if (count) draw_hooks::count_state(src);
    }
    if (e.style) {
        gx_state_restyle(e.style, ids);
        o.style = static_cast<std::uint8_t>(o.style | e.style);
        o.edited |= draw_hooks::kEditedStyle;
        if (count) draw_hooks::count_restyled(src);
    }
    o.blend_id = ids[0];
    o.depth_stencil_id = ids[1];
    o.raster_id = ids[2];
    if (gx_state_mode() == 1) {
        std::uint32_t m = 0;
        if (gx_blend_target_mask(o.blend_id, &m)) in.target_mask = m;
    }
}

// The hooks' texture swaps on a GX draw's records, before they are packed:
// the substitute view's T# words (+0x10) and id in place of the slot's, when
// the slot has a view, the substitute is still the view its id names, and it
// is the same kind of texture (the T#'s type, dword 3 bits 28-31).
void apply_draw_swaps(const draw_hooks::Edits& e, const GxRec& r, GxDrawRecords& rec, GxDrawObjects& o) {
    const bool tess = r.st[1].shader || r.st[2].shader;
    const int set0_stage = tess && r.st[2].shader ? 2 : 0;
    const bool gs = !tess && r.st[3].shader;
    const int stage_of[kGxRecords] = {set0_stage, 4, 0, gs ? 3 : 1};
    const int nrec = tess || gs ? 4 : 2;
    for (int k = 0; k < e.n_swaps; ++k) {
        const BbDrawSwap& w = e.swaps[k];
        int at = -1;
        for (int j = 0; j < nrec; ++j)
            if (stage_of[j] == w.stage) at = j;
        GxStageRecords* s = at >= 0 && w.slot < 64 ? &rec.stage[at] : nullptr;
        if (!s || !(s->obj_tex_set >> w.slot & 1)) {
            draw_hooks::count_refused(e.swap_by[k], draw_hooks::kRefusedSwapEmpty);
            continue;
        }
        std::uint32_t words[8];
        if (!w.view || !w.id || gx_object_id(w.view) != w.id || !hle_kernel_va_mapped(w.view + 0x10, 32)) {
            draw_hooks::count_refused(e.swap_by[k], draw_hooks::kRefusedSwapGone);
            continue;
        }
        std::memcpy(words, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(w.view + 0x10)), sizeof words);
        std::uint32_t own[8];
        std::memcpy(own, s->obj_tex + w.slot * 32, sizeof own);
        if ((words[3] >> 28) != (own[3] >> 28)) {
            draw_hooks::count_refused(e.swap_by[k], draw_hooks::kRefusedSwapType);
            continue;
        }
        std::memcpy(s->obj_tex + w.slot * 32, words, sizeof words);
        s->obj_tex_id[w.slot] = w.id;
        o.edited |= draw_hooks::kEditedSwap;
        draw_hooks::count_swapped(draw_hooks::kGx);
    }
}

// A middleware or wrapper draw (YEBIS's, Scaleform's, the wrapper's own) as a
// BbDraw: what its objects give - its kind and counts and its state's ids;
// untagged, no names, views or targets this version. True when a hook ran.
bool offer_middleware_draw(int from, const GxDrawObjects& o, draw_hooks::Edits* edits) {
    BbDraw d;
    const bool instanced = o.instances > 1;
    const int kind = o.indexed ? (instanced ? BB_DRAWCALL_INDEXED_INSTANCED : BB_DRAWCALL_INDEXED)
                               : (instanced ? BB_DRAWCALL_INSTANCED : BB_DRAWCALL_DRAW);
    draw_begin(d, from, kind, o.count, o.instances, o.blend_id, o.depth_stencil_id, o.raster_id, hle_video_flip_count());
    draw_hooks::count_offered(static_cast<draw_hooks::Source>(from), false);
    return draw_hooks::call(d, edits);
}

bool native_draw_call(GxRec& r) {
    GxCostTimer timer(kCostNative);
    GxCostStamp stamp;
    GxRecordsPtr records = snapshot_records(r, g_packed_records == 1);
    stamp.to(kCostNativeRecords);
    IneligibleWhy why = kWhyRecords;
    if (!native_eligible(r, records.get(), &why)) {
        g_native_ineligible.add();
        g_native_ineligible_why[why].fetch_add(1, std::memory_order_relaxed);
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1, std::memory_order_relaxed) < 6) {
            host_log("gx-native: %s from 0x%llx not qualified for a token: %s (holder 0x%llx, indirect 0x%llx); with the register file not "
                     "kept its packets draw nothing",
                     kKindName[r.kind], static_cast<ull>(bn(r.ret)), kIneligibleWhyName[why], static_cast<ull>(r.arg[0]),
                     static_cast<ull>(r.indirect_va));
        }
        return false;
    }
    if (g_gx_repeats) {
        const std::uint64_t rh = records_signature(*records), ih = memo_mix(1469598103934665603ull, &r.in, sizeof(r.in));
        if (t_memo_ctx == r.ctx) {
            const bool same_r = rh == t_memo_records, same_i = ih == t_memo_inputs;
            if (same_r) g_memo_same_records.fetch_add(1, std::memory_order_relaxed);
            if (same_i) g_memo_same_inputs.fetch_add(1, std::memory_order_relaxed);
            if (same_r && same_i) g_memo_same_both.fetch_add(1, std::memory_order_relaxed);
        }
        g_memo_draws.fetch_add(1, std::memory_order_relaxed);
        t_memo_ctx = r.ctx;
        t_memo_records = rh;
        t_memo_inputs = ih;
    }
    // A plugin's on_draw (host/draw_hooks.h): offered here, its records taken
    // and before the token, so what it changes is in what the pool reads.
    draw_hooks::Edits edits;
    const bool hooked = draw_hooks::on() && offer_gx_draw(r, records.get(), &edits);
    // What each guest call still writes into the Gnm stream: the command
    // buffer's write pointer (at ctx + 0x10 + 0x10) before and after it.
    const std::uint64_t write_ptr = r.ctx + 0x20;
    std::uint64_t wp = rd64(write_ptr);
    const auto written = [&](NativeCall call) {
        const std::uint64_t now = rd64(write_ptr);
        if (now >= wp && now - wp < (1u << 20)) {
            g_native_call_dwords.add((now - wp) / 4, call);
        } else {
            g_native_call_switches.add();
        }
        wp = now;
    };
    hle_call_guest(guest_fn(0x2aaf700), r.ctx + 0x10);
    written(kNcBookkeeping);
    stamp.to(kCostNativeGuest);
    if (hooked && edits.drop) [[unlikely]] {
        // Dropped: no token, nothing for the pool or the command processor;
        // the method's bookkeeping after a draw runs as for one taken.
        hle_call_guest(guest_fn(0x2acbd50), r.ctx + 0x50, r.ctx);
        written(kNcPostDraw);
        hle_call_guest(guest_fn(0x2aaf700), r.ctx + 0x10);
        written(kNcBookkeepingAfter);
        draw_hooks::count_dropped(draw_hooks::kGx);
        return true;
    }
    if (g_gnm_sources) note_source(r.ctx + 0x10, rd64(write_ptr), rd64(r.ctx + 0x18), kSourceNative);
    std::uint64_t token_va = 0;
    const std::uint64_t id = write_native_token(r.ctx, kGxNativeMagic, 0, &token_va);
    wp = rd64(write_ptr);
    if (!id) {
        // The method runs its flushes, which write whatever differs from their caches.
        g_native_late.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    NativeSlot& slot = native_slot(id);
    int free_state = 0;
    GxDrawObjects objects;
    build_objects(r, objects);
    if (!objects.blend_id || !objects.depth_stencil_id || !objects.raster_id) ids_from_words(r.in, kGxFromGxWords, objects);
    if (hooked) {
        apply_draw_edits(edits, draw_hooks::kGx, objects, r.in);
        if (edits.n_swaps && records) apply_draw_swaps(edits, r, *records, objects);
    }
    if (gxvk_lists::census()) objects.list_seq = gxvk_lists::draw_recorded(r.ctx);
    // BBHOST_GX_PACKED_RECORDS: the records packed into a pooled set, after
    // everything on this thread that reads them; =1 hands the command
    // processor only those (this thread's own set goes back to being its own),
    // =2 both.
    std::uint32_t records_bytes = 0;
    GxRecordsPtr packed;
    if (g_packed_records && records) {
        GxRecordsPtr block(pooled_records_raw());
        records_bytes = pack_records(*records, (r.st[1].shader || r.st[2].shader || r.st[3].shader) ? 4 : 2, block.get());
        g_packed_sum.add(1, 0);
        g_packed_sum.add(records_bytes, 1);
        for (std::uint64_t most = g_packed_most.load(std::memory_order_relaxed);
             records_bytes > most && !g_packed_most.compare_exchange_weak(most, records_bytes, std::memory_order_relaxed);) {
        }
        if (g_packed_records == 1) {
            records = std::move(block);
        } else {
            packed = std::move(block);
        }
    }
    if (slot.state.compare_exchange_strong(free_state, 1, std::memory_order_acquire)) {
        // Plain stores: the previous draw on this thread asked for these lines
        // (prefetch_next_slot), and the release below orders them before the
        // slot reads ready. Streamed past the caches, they waited on an sfence
        // for the memory writes (~5% of the GX threads' host time).
        slot.id = id;
        // The pool is given it unless it rests (decided once, here: the slot
        // says so before it reads ready).
        const bool feed = gxvk_lists::pool() && !gxvk_lists::resting();
        slot.fed = feed;
        slot.draw.in = r.in;
        slot.draw.objects = objects;
        slot.draw.records = std::move(records);
        slot.draw.records_bytes = records_bytes;
        slot.draw.packed = std::move(packed);
        slot.state.store(2, std::memory_order_release);
        g_native_slot_pending.add();
        if (gxvk_lists::pool()) gxvk_lists::draw_stored(id, r.ctx, token_va, feed);  // stage 4b.1a's pool looks ahead at it
        prefetch_next_slot();
    } else {
        g_native_overflow.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(g_native_mu);
        if (g_native_draws.size() > 65536) g_native_draws.clear();
        NativeDraw& d = g_native_draws[id];
        d.in = r.in;
        d.objects = objects;
        d.records = std::move(records);
        d.records_bytes = records_bytes;
        d.packed = std::move(packed);
        d.ret = r.ret;
        d.ctx = r.ctx;
        d.kind = r.kind;
    }
    stamp.to(kCostNativeStore);
    hle_call_guest(guest_fn(0x2acbd50), r.ctx + 0x50, r.ctx);
    written(kNcPostDraw);
    hle_call_guest(guest_fn(0x2aaf700), r.ctx + 0x10);
    written(kNcBookkeepingAfter);
    stamp.to(kCostNativeGuest);
    return true;
}

// BBHOST_GX_NATIVE_COPIES=0 (checks): the GX buffer-copy passes dispatch their
// compute copies as before. =2 (checks) writes the copy token and still runs
// the pass, so the host copy lands just before the compute one. By default, with native draws on, a call of either
// pass writes a copy token where its compute packets would go and records its
// copies; at the token the command processor runs them (host_gpu_copy_guest)
// in the same place in the command stream: a render-target source as an image
// copy, other memory as buffer copies. The pass
// does not run: the compute stage's bindings, their caches and the register
// file keep what they had, and no range table is allocated.
const int g_native_copies = [] {
    const char* e = std::getenv("BBHOST_GX_NATIVE_COPIES");
    return e ? std::atoi(e) : 1;
}();
// BBHOST_GX_COPY_KINDS=batch or single (checks): replace only that pass.
const int g_copy_kinds = [] {
    const char* e = std::getenv("BBHOST_GX_COPY_KINDS");
    if (e && std::strcmp(e, "batch") == 0) return 1;
    if (e && std::strcmp(e, "single") == 0) return 2;
    return 3;
}();
struct GuestCopy {
    std::uint64_t dst;
    std::uint64_t src;
    std::uint64_t bytes;
    bool back = false;  // a renamed dynamic buffer copied back to its own address (host_gpu_copy_back)
    // A whole texture copied (CopyResource): the generations of the textures
    // whose memory the copy starts at, 0 for anything else (host_gpu_copy_guest).
    std::uint64_t src_gen = 0, dst_gen = 0;
    // BBHOST_GXVK_COPYBACK_CHECK: the upload heap's hand-outs so far as the GX thread recorded the copy-back.
    std::uint64_t seq = 0;
    // Stage 4b.3a(i) (BBHOST_GXVK_HOMES, host/cb_capture.h): the copy-back's bytes captured at the resolve - its place in
    // the captures' ring and the piece the batch's captures are in (cb_capture::kNone: not captured).
    std::uint32_t cap = 0xffffffffu, piece = 0xffffffffu;
    // Vertex data as recorded (host/vertex_recorded.h): what the destination was at the resolve, while its buffer lived -
    // 1 a dynamic buffer bound only as vertex and index data, 2 anything else, 0 not asked (the command processor asks
    // GX's registry at the token then, by when a buffer GX let go is gone from it).
    std::uint8_t dst_class = 0;
};
// The live GX texture whose memory starts at `va` and covers `bytes`: its generation, or 0.
std::uint64_t whole_texture_gen(std::uint64_t va, std::uint64_t bytes) {
    GxResourceInfo r;
    return gx_resource_at(va, bytes, &r) && r.memory == va && r.type >= 2 ? r.gen : 0;
}
std::mutex g_copies_mu;
std::unordered_map<std::uint64_t, std::vector<GuestCopy>> g_copies;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_copy_calls{0}, g_copy_tokens{0}, g_copy_ranges{0}, g_copy_bytes{0}, g_copy_failed{0},
    g_copy_unmatched{0}, g_copy_unwritten{0};

// The frame holds r9 r8 rcx rdx rsi rdi. 0x2ab2810(buffer, usage, usage,
// entries, count) takes 0x18-byte entries {+0x0 destination, +0x8 source,
// +0x10 size} from the map resolves 0x2aadf50 / 0x2ad1090, which copy renamed
// dynamic buffers back to their own addresses. 0x2ab2670(buffer, destination,
// usage, source, usage, size) is one such copy, and CopyResource's. Both
// shaders copy size >> 2 whole dwords.
std::uint64_t native_copy(Kind kind, const std::uint64_t* f) {
    // A GX buffer the host keeps a copy of is immutable, which no copy may
    // write, or default, which one may: a copy into a kept buffer retires it
    // (host/gxvk.h) - the compare mode looks every destination up under the
    // table's lock, as a check, and checks the copy watch's granules against
    // its slots; the handles ask the watch without one.
    if (gxvk::buffers_on()) {
        const bool all = gxvk::watch_writes();
        if (kind == kCopyBuffers) {
            const std::uint64_t entries = f[2];
            const std::uint32_t count = static_cast<std::uint32_t>(f[1]);
            for (std::uint32_t i = 0; entries && i < count; ++i) {
                const std::uint64_t e = entries + 0x18ull * i;
                if (all) {
                    gxvk::copy_watch_check(rd64(e), rd32(e + 0x10));
                    gxvk::memory_written(rd64(e), rd32(e + 0x10), gxvk::kRetireCopy);
                } else {
                    gxvk::copy_written(rd64(e), rd32(e + 0x10));
                }
            }
        } else if (all) {
            gxvk::copy_watch_check(f[4], f[0] & 0xffffffffull);
            gxvk::memory_written(f[4], f[0] & 0xffffffffull, gxvk::kRetireCopy);
        } else {
            gxvk::copy_written(f[4], f[0] & 0xffffffffull);
        }
    }
    // The sources are renamed copies GX writes back (or CopyResource's
    // source): the CPU is done with them, which the buffer shadow's mirrors
    // over them wait for (host_gpu_shadow_gx_settled) - but for a constant
    // buffer's, which the shadow never heard of.
    std::uint64_t cb_dst[4] = {};  // the first 256 copies': whether a constant buffer is their destination (asked once)
    if (kind == kCopyBuffers) {
        const std::uint64_t entries = f[2];
        const std::uint32_t count = static_cast<std::uint32_t>(f[1]);
        for (std::uint32_t i = 0; entries && i < count; ++i) {
            const std::uint64_t e = entries + 0x18ull * i;
            const bool cbuf = gx_constant_buffer_at(rd64(e));
            if (cbuf && i < 256) cb_dst[i >> 6] |= std::uint64_t{1} << (i & 63);
            if (!cbuf) host_gpu_shadow_gx_settled(rd64(e + 8), rd32(e + 0x10));
        }
    } else if (!gx_constant_buffer_at(f[4])) {
        host_gpu_shadow_gx_settled(f[2], f[0] & 0xffffffffull);
    }
    if (!g_native_copies) return 0;
    if (!(g_copy_kinds & (kind == kCopyBuffers ? 1 : 2))) return 0;
    const std::uint64_t cb = f[5];
    std::vector<GuestCopy> copies;
    if (kind == kCopyBuffers) {
        const std::uint64_t entries = f[2];
        const std::uint32_t count = static_cast<std::uint32_t>(f[1]);
        if (!entries || !count) return 0;
        copies.reserve(count);
        const std::uint64_t seq = gxvk::copyback_check_wanted() ? gxvk::arena_handout_seq() : 0;
        const bool classes = host_gpu_vertex_recorded_on();
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint64_t e = entries + 0x18ull * i;
            copies.push_back({rd64(e), rd64(e + 8), (rd32(e + 0x10) >> 2) * 4ull, true});
            copies.back().seq = seq;
            if (classes) {
                GuestCopy& c = copies.back();
                const bool cbuf = i < 256 ? ((cb_dst[i >> 6] >> (i & 63)) & 1) != 0 : gx_constant_buffer_at(c.dst);
                GxResourceInfo info;
                const bool dyn_vi = !cbuf && c.bytes && gx_resource_at(c.dst, c.bytes, &info) && info.type == 1 && info.alive &&
                                    c.dst >= info.memory && info.usage == 2 && (info.bind & 3) && !(info.bind & ~3);
                c.dst_class = dyn_vi ? 1 : 2;
            }
        }
    } else {
        GuestCopy one{f[4], f[2], ((f[0] >> 2) & 0xffffffffull) * 4};
        // CopyResource of two textures reaches here as their memory: name both,
        // so the command processor copies their images by identity.
        if (const std::uint64_t sg = whole_texture_gen(one.src, one.bytes)) {
            one.src_gen = sg;
            one.dst_gen = whole_texture_gen(one.dst, one.bytes);
        }
        copies.push_back(one);
    }
    if (g_copy_calls.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("gx-copy: %s from 0x%llx: %zu copies, first 0x%llx -> 0x%llx, %llu bytes", kKindName[kind], static_cast<ull>(bn(f[6])),
                 copies.size(), static_cast<ull>(copies[0].src), static_cast<ull>(copies[0].dst), static_cast<ull>(copies[0].bytes));
    }
    if (g_gnm_sources) note_source(cb, rd64(cb + 0x10), rd64(cb + 0x8), kSourceCopy);
    const std::uint64_t id = write_native_token(cb - 0x10, kGxCopyMagic);
    if (!id) {
        g_copy_unwritten.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // Stage 4b.3a(i): the copy-backs' bytes taken now, on the GX thread, before GX can take their blocks back.
    if (kind == kCopyBuffers && cb_capture::on()) {
        static thread_local std::vector<std::uint64_t> cd, cs, cn;
        static thread_local std::vector<std::uint32_t> at;
        const std::size_t n = copies.size();
        cd.resize(n);
        cs.resize(n);
        cn.resize(n);
        at.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cd[i] = copies[i].dst;
            cs[i] = copies[i].src;
            cn[i] = copies[i].bytes;
        }
        const std::uint32_t piece = cb_capture::capture(cb, cd.data(), cs.data(), cn.data(), static_cast<std::uint32_t>(n), at.data(), hle_video_flip_count());
        for (std::size_t i = 0; i < n; ++i) {
            copies[i].cap = at[i];
            copies[i].piece = piece;
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_copies_mu);
        if (g_copies.size() > 65536) g_copies.clear();
        g_copies[id] = std::move(copies);
    }
    g_copy_tokens.fetch_add(1, std::memory_order_relaxed);
    return g_native_copies == 2 ? 0 : 1;
}

// GX's fills as fill tokens. 0x2ab5380(ctx, resource, offset,
// bytes, value*) is the fill primitive (a 16-byte value over
// resource memory + offset, through the fill shader and one dispatch): the
// depth-stencil clear pass fills HTILE with it, the colour clear fills a
// whole resource with it. 0x2ab4ef0(ctx, view, resource, value*) clears the
// view's slices otherwise, one dispatch a slice over the subresource's bytes
// (0x2abaf60 gives their offset and size from the resource's layout, and is
// called here for the same numbers). Each call writes one token and records
// its fills; the command processor runs host_gpu_fill at the token - the
// same work the fill recogniser did after walking the dispatch, without the
// dispatch, its scratch memcpy, the shader bind or the compute pipeline.
// BBHOST_GX_NATIVE_FILLS=0 runs the methods as before.
struct GuestFill {
    std::uint64_t va;
    std::uint64_t bytes;
    float rgba[4];
    // The clear pass's depth and stencil, where the
    // fill primitive's tokens take DB_DEPTH_CLEAR / DB_STENCIL_CLEAR at the CP.
    bool clear_known = false;
    std::uint32_t depth_clear = 0, stencil_clear = 0;
    // A depth target without HTILE (the clear pass's quad wrote it): `va` is
    // the depth surface, rgba[0] the HTILE word for the depth.
    bool depth_target = false;
};
const bool g_native_fills = [] {
    const char* e = std::getenv("BBHOST_GX_NATIVE_FILLS");
    return !e || e[0] != '0';
}();
std::mutex g_fills_mu;
std::unordered_map<std::uint64_t, std::vector<GuestFill>> g_fills;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_fill_calls{0}, g_fill_tokens{0}, g_fill_ranges{0}, g_fill_bytes{0}, g_fill_unmatched{0}, g_fill_unwritten{0},
    g_fill_rtv_calls{0}, g_fill_rtv_whole{0}, g_fill_rtv_layout_failed{0};

std::uint64_t fill_token(std::uint64_t ctx, std::vector<GuestFill>&& fills) {
    if (g_gnm_sources) note_source(ctx + 0x10, rd64(ctx + 0x20), rd64(ctx + 0x18), kSourceCopy);
    const std::uint64_t id = write_native_token(ctx, kGxFillMagic);
    if (!id) {
        g_fill_unwritten.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(g_fills_mu);
        if (g_fills.size() > 65536) g_fills.clear();
        g_fills[id] = std::move(fills);
    }
    g_fill_tokens.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

// f: rdi ctx, rsi resource, rdx offset, rcx bytes, r8 value*.
std::uint64_t native_fill(const std::uint64_t* f) {
    if (!g_native_fills) return 0;
    const std::uint64_t ctx = f[5], res = f[4], value = f[1];
    const std::uint64_t memory = res ? rd64(res + 8) : 0;
    if (!memory || !value) return 0;
    GuestFill fill{};
    fill.va = memory + static_cast<std::uint32_t>(f[3]);
    fill.bytes = (f[2] + 15) & ~15ull;  // the dispatch covers whole 16-byte records
    if (!safe_read(value, fill.rgba, sizeof(fill.rgba))) return 0;
    g_fill_calls.fetch_add(1, std::memory_order_relaxed);
    std::vector<GuestFill> fills{fill};
    return fill_token(ctx, std::move(fills));
}

// BBHOST_GX_CLEAR_VIEWS: GX's clears as clear tokens in the view's own terms
// (D3D11's ClearRenderTargetView and ClearDepthStencilView, which Dark Souls
// III PC's GX calls through its wrappers 0x141920200 and 0x1419201a0). The
// colour clear 0x2ab4ef0 and the depth-stencil clear 0x2ab5f50 are what
// GX's immediate methods (0x2568630, 0x25685f0) call, and what the engine
// calls itself in five places (0x2598c10, 0x2660670, 0x26635a0, 0x2690810,
// 0x26f0530); every caller passes the view object + 0x10, its Gnm target
// description. The token names the view - its registry id and the words a
// draw binding it carries - and the value; the command processor clears the
// image a draw binding that view draws into (host_gpu_clear_view), in stream
// order. 0: the fill tokens as before (memory fills the renderer matches to a
// target by address, HTILE and CMASK fills included). 1 (checks): both - the
// clear token is resolved without clearing and the fill token that follows
// reports what it did with the same clear (the exit report's `checked
// against the fill path`). 2 (the default): the clear token alone; the
// method's work (the fills, the depth-stencil quad) does not run. A view the
// host cannot clear keeps the fill path (counted by reason).
const int g_clear_views = [] {
    const char* e = std::getenv("BBHOST_GX_CLEAR_VIEWS");
    return e ? std::atoi(e) : 2;
}();
std::mutex g_clear_views_mu;
std::unordered_map<std::uint64_t, GpuClearView> g_clear_records;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_cv_calls[2] = {}, g_cv_tokens[2] = {}, g_cv_unwritten{0}, g_cv_unmatched{0}, g_cv_failed{0},
    g_cv_no_id{0}, g_cv_extent_from_resource{0}, g_cv_depth_differs{0}, g_cv_aspects[4] = {};
std::mutex g_cv_refused_mu;
std::map<std::string, std::uint64_t> g_cv_refused;  // fell back to the fill path, by reason

// The view's extent at its mip: the registry's (gx_view_extent), else the
// 2D texture it views (resource +0x2c / +0x2e, the holder's +0x44 / +0x46).
std::uint32_t clear_view_extent(std::uint64_t view, std::uint64_t res, std::uint32_t mip) {
    if (const std::uint32_t e = gx_view_extent(view)) return e;
    std::uint8_t type = 0;
    std::uint16_t w = 0, h = 0;
    if (!res || !safe_read(res + 0x20, &type, 1) || type != 3 || !safe_read(res + 0x2c, &w, 2) || !safe_read(res + 0x2e, &h, 2)) return 0;
    const std::uint32_t mw = std::max(1u, static_cast<std::uint32_t>(w) >> mip), mh = std::max(1u, static_cast<std::uint32_t>(h) >> mip);
    g_cv_extent_from_resource.fetch_add(1, std::memory_order_relaxed);
    return (mw << 16) | mh;
}

// Writes the clear token (the record first: the write can run the game's
// refill, which can wait on the command processor). False keeps the fill
// path: the host cannot clear this view, or there was no room.
bool clear_view_token(std::uint64_t ctx, const GpuClearView& c) {
    g_cv_calls[c.depth ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    if (!c.view_id) g_cv_no_id.fetch_add(1, std::memory_order_relaxed);
    const char* why = nullptr;
    if (!host_gpu_clear_view_resolvable(c, &why)) {
        std::lock_guard<std::mutex> lk(g_cv_refused_mu);
        if (g_cv_refused.size() < 64) ++g_cv_refused[std::string(c.depth ? "depth: " : "colour: ") + why];
        return false;
    }
    if (g_gnm_sources) note_source(ctx + 0x10, rd64(ctx + 0x20), rd64(ctx + 0x18), kSourceCopy);
    const std::uint64_t id = next_native_id();
    {
        std::lock_guard<std::mutex> lk(g_clear_views_mu);
        if (g_clear_records.size() > 65536) g_clear_records.clear();
        g_clear_records[id] = c;
    }
    if (!write_native_token(ctx, kGxClearMagic, id)) {
        std::lock_guard<std::mutex> lk(g_clear_views_mu);
        g_clear_records.erase(id);
        g_cv_unwritten.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_cv_tokens[c.depth ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

// The colour clear's view: f is 0x2ab4ef0's frame (rdi ctx, rsi the view's
// Gnm render target = view + 0x10, rdx resource, rcx value*).
bool clear_rtv_view(const std::uint64_t* f) {
    const std::uint64_t ctx = f[5], rt = f[4], res = f[3], value = f[2];
    if (!ctx || !rt || !value) return false;
    GpuClearView c;
    const std::uint64_t view = rt - 0x10;
    c.view_id = gx_object_id(view);
    for (int k = 0; k < 5; ++k) c.color[k] = rd32(rt + 4 * static_cast<std::uint64_t>(k));
    c.mip = rd32(rt + 0x34);
    c.first_slice = rd32(rt + 0x38);
    c.slices = rd32(rt + 0x3c);
    c.fast_clear = (rd32(rt + 0x10) >> 13) & 1;  // CB_COLOR_INFO.FAST_CLEAR: what 0x1486d60 reads
    c.extent = clear_view_extent(view, res, c.mip);
    c.gen = static_cast<std::uint32_t>(gx_view_gen(view));
    if (!safe_read(value, c.rgba, sizeof(c.rgba))) return false;
    // A CMASK fast clear ignores the value on the console: the tiles read as
    // the clear words GX keeps per bound slot (ctx+0xb658, 0x2ad1f80). Said
    // for the first few, to see whether the two ever differ.
    static std::atomic<int> fast_logs{0};
    if (c.fast_clear && fast_logs.fetch_add(1, std::memory_order_relaxed) < 12) {
        std::uint32_t words[16] = {};
        safe_read(ctx + 0xb658, words, sizeof(words));
        host_log("gx-clear: CMASK fast clear of view %u (base 0x%llx, info %08x) to %g %g %g %g; the output merger's clear words "
                 "%08x %08x %08x %08x %08x %08x %08x %08x ...",
                 c.view_id, static_cast<ull>(static_cast<std::uint64_t>(c.color[0]) << 8), c.color[4], c.rgba[0], c.rgba[1], c.rgba[2],
                 c.rgba[3], words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
    }
    return clear_view_token(ctx, c);
}

// hle_gx_depth_clear_rect_next's request, for this thread's next depth clear.
struct ClearRect {
    std::uint32_t extent = 0;
    std::uint16_t x = 0, y = 0, w = 0, h = 0;
};
thread_local ClearRect t_clear_rect;
std::atomic<std::uint64_t> g_cv_rects_refused{0};

// The depth-stencil clear's view: f is 0x2ab5f50's frame (rdi ctx, rsi the
// view's Gnm depth target = view + 0x10, rdx resource, rcx stencil, r8
// flags: 1 depth, 2 stencil; the depth in xmm0, which the prologue stub
// saved 136 bytes below the frame).
bool clear_dsv_view(const std::uint64_t* f) {
    const std::uint64_t ctx = f[5], rt = f[4], res = f[3];
    if (!ctx || !rt) return false;
    GpuClearView c;
    c.depth = true;
    const std::uint64_t view = rt - 0x10;
    c.view_id = gx_object_id(view);
    c.z_info = rd32(rt);
    c.stencil_info = rd32(rt + 4);
    c.z_read_base = rd32(rt + 8);
    c.depth_size = rd32(rt + 0x18);
    c.depth_view = rd32(rt + 0x20);
    c.htile_base = rd32(rt + 0x24);
    c.htile = (c.z_info >> 29) & 1;                   // DB_Z_INFO.TILE_SURFACE_ENABLE (0x1472730)
    c.tile_stencil_off = (c.stencil_info >> 29) & 1;  // DB_STENCIL_INFO.TILE_STENCIL_DISABLE (0x1472750)
    c.stencil = static_cast<std::uint32_t>(f[2]) & 0xff;
    c.flags = static_cast<std::uint32_t>(f[1]) & 3;
    std::memcpy(&c.depth_value, reinterpret_cast<const std::uint8_t*>(f) - 136, 4);
    // The output merger (ctx+0xb558): +0xf8 its depth clear, +0xfc its
    // stencil clear (0x2ad2b4f commits them to DB_DEPTH_CLEAR / DB_STENCIL_CLEAR).
    std::memcpy(&c.om_depth, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ctx + 0xb650)), 4);
    std::memcpy(&c.om_stencil, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ctx + 0xb654)), 4);
    c.om_stencil &= 0xff;
    c.extent = clear_view_extent(view, res, 0);
    c.gen = static_cast<std::uint32_t>(gx_view_gen(view));
    if (t_clear_rect.w && c.extent == t_clear_rect.extent) {
        c.rect[0] = t_clear_rect.x;
        c.rect[1] = t_clear_rect.y;
        c.rect[2] = t_clear_rect.w;
        c.rect[3] = t_clear_rect.h;
        t_clear_rect.w = 0;
        if (!clear_view_token(ctx, c)) {
            g_cv_rects_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        return true;
    }
    // GX's own pass builds HTILE from the output merger's depth clear, and
    // its quad (no HTILE) writes the argument.
    if (c.htile && c.om_depth != c.depth_value) g_cv_depth_differs.fetch_add(1, std::memory_order_relaxed);
    g_cv_aspects[c.flags].fetch_add(1, std::memory_order_relaxed);
    return clear_view_token(ctx, c);
}

// BBHOST_GX_COUNT_COPIES: GX's CopyStructureCount (0x2568be0) as a count
// copy token - D3D11's CopyStructureCount, which copies a UAV's hidden count
// into a buffer. GX keeps the count in the word past the UAV's records
// (buffer memory + size - 8) and copied it with a DMA_DATA packet (4 bytes,
// into the destination at the offset), which the command processor found to
// be a counter word's and copied on the GPU's timeline. The token names the
// two buffers; the command processor makes the same copy at the token
// (hle_gnm_count_copy). 0: the packet as before; 1 (checks): both, and the
// packet that follows is compared with the token; 2 (the default): the token
// alone.
const int g_count_copies = [] {
    const char* e = std::getenv("BBHOST_GX_COUNT_COPIES");
    return e ? std::atoi(e) : 2;
}();
struct CountCopy {
    std::uint64_t dst = 0, src = 0;
};
std::mutex g_count_copies_mu;
std::unordered_map<std::uint64_t, CountCopy> g_count_copy_records;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_cc_calls{0}, g_cc_tokens{0}, g_cc_refused{0}, g_cc_unwritten{0}, g_cc_unmatched{0};

// f: rdi ctx, rsi -, rdx the destination buffer's holder, rcx the byte offset,
// r8 the UAV view (+0x08 its buffer's holder: memory +0x20, size +0x30).
std::uint64_t native_count_copy(const std::uint64_t* f) {
    if (!g_count_copies) return 0;
    const std::uint64_t ctx = f[5], dst_holder = f[3], uav = f[1];
    const std::uint32_t offset = static_cast<std::uint32_t>(f[2]);
    g_cc_calls.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t src_holder = 0, src_mem = 0, dst_mem = 0;
    std::uint32_t src_size = 0;
    if (!ctx || !dst_holder || !uav || !safe_read(uav + 8, &src_holder, 8) || !src_holder || !safe_read(src_holder + 0x20, &src_mem, 8) ||
        !safe_read(src_holder + 0x30, &src_size, 4) || !safe_read(dst_holder + 0x20, &dst_mem, 8) || !src_mem || !dst_mem || src_size < 8) {
        g_cc_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    CountCopy c{dst_mem + offset, src_mem + src_size - 8};
    const std::uint64_t id = next_native_id();
    {
        std::lock_guard<std::mutex> lk(g_count_copies_mu);
        if (g_count_copy_records.size() > 65536) g_count_copy_records.clear();
        g_count_copy_records[id] = c;
    }
    if (!write_native_token(ctx, kGxCountCopyMagic, id)) {
        std::lock_guard<std::mutex> lk(g_count_copies_mu);
        g_count_copy_records.erase(id);
        g_cc_unwritten.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    g_cc_tokens.fetch_add(1, std::memory_order_relaxed);
    if (g_count_copies != 2) return 0;
    // The method's own bookkeeping after its packet: the command buffer's
    // flush (its resource-usage marks write nothing a token draw reads).
    hle_call_guest(guest_fn(0x2aaf700), ctx + 0x10);
    return 1;
}

// f: rdi ctx, rsi view, rdx resource, rcx value*. A view over the whole
// resource (0x1486d60 nonzero) fills it through 0x2ab5380, which the hook
// above takes; the per-slice path is taken here.
std::uint64_t native_clear_rtv(const std::uint64_t* f) {
    if (g_clear_views && clear_rtv_view(f) && g_clear_views == 2) return 1;
    if (!g_native_fills) return 0;
    const std::uint64_t ctx = f[5], view = f[4], res = f[3], value = f[2];
    if (!view || !res || !value) return 0;
    if (hle_call_guest<std::int64_t>(guest_fn(0x1486d60), view) & 0xff) {
        g_fill_rtv_whole.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const std::uint32_t dim = rd32(view + 0x30);
    if (dim - 1 > 7) return 0;  // the method does nothing either
    const std::uint32_t first_mip = rd32(view + 0x34), first_slice = rd32(view + 0x38), slices = rd32(view + 0x3c);
    const std::uint32_t mips = rd32(res + 0x32) & 0xff;
    const std::uint64_t memory = rd64(res + 8);
    if (!memory || !mips || !slices || slices > 4096) return 0;
    float rgba[4];
    if (!safe_read(value, rgba, sizeof(rgba))) return 0;
    std::vector<GuestFill> fills;
    fills.reserve(slices);
    for (std::uint32_t s = first_slice; s < first_slice + slices; ++s) {
        const std::uint32_t subresource = first_mip + s * mips;
        alignas(16) std::uint64_t off = 0, bytes = 0;
        const std::int64_t rc = hle_call_guest<std::int64_t>(guest_fn(0x2abaf60), &off, &bytes, res, subresource, 0, 0);
        if (rc & 0xffffffff) {
            g_fill_rtv_layout_failed.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        GuestFill fill{};
        fill.va = memory + off;
        fill.bytes = bytes;
        std::memcpy(fill.rgba, rgba, sizeof(rgba));
        fills.push_back(fill);
    }
    g_fill_rtv_calls.fetch_add(1, std::memory_order_relaxed);
    return fill_token(ctx, std::move(fills));
}

// The texture upload 0x2ab35e0(ctx, resource, data{ptr, row
// pitch at +8, slice pitch at +0xc}, subresource, box*, flag) as an upload
// token. The guest chunks the rows through scratch and tiles them into its
// memory with a dispatch a chunk; here the rows are copied out (the source
// is the caller's, gone after the call) and the command processor copies
// them into the image at the token (host_gpu_upload_region). 2D textures the
// registry has a T# for (engine/gx_resources.h) only, so the surface can be
// made at the token when the cache has none. BBHOST_GX_NATIVE_UPLOADS=0 runs
// the method.
struct GuestUpload {
    std::uint64_t base;
    std::uint32_t tsharp[8];
    std::uint32_t mip, layer, x, y, w, h, row_bytes;
    std::uint64_t gen;  // the resource's generation at the call (0: not known)
    std::vector<std::uint8_t> data;
};
const bool g_native_uploads = [] {
    const char* e = std::getenv("BBHOST_GX_NATIVE_UPLOADS");
    return !e || e[0] != '0';
}();
std::mutex g_uploads_mu;
std::unordered_map<std::uint64_t, GuestUpload> g_uploads;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_upload_calls{0}, g_upload_tokens{0}, g_upload_bytes{0}, g_upload_not_2d{0}, g_upload_no_tsharp{0},
    g_upload_bad_args{0}, g_upload_unmatched{0}, g_upload_unwritten{0}, g_upload_by_type[8] = {};

// The DXGI block-compressed formats (0x46..0x63 as GX numbers them) and their
// block size: BC1/BC4 8 bytes a 4x4 block, the rest 16.
bool dxgi_bc(std::uint32_t fmt, std::uint32_t* bytes_per_block) {
    if (fmt < 0x46 || fmt > 0x63) return false;
    const std::uint32_t k = fmt - 0x46;
    // BC1 (0x46-0x48) and BC4 (0x4f-0x51) are 8-byte blocks: bits 0-2 and 9-11.
    *bytes_per_block = ((0x0e07u >> k) & 1) ? 8 : 16;
    return true;
}

std::uint64_t native_upload(const std::uint64_t* f) {
    if (!g_native_uploads) return 0;
    // rdi is the command buffer (ctx + 0x10): the method's bookkeeping and
    // dirty flags address it as such (ctx + 0xb478 is its +0xb468).
    const std::uint64_t ctx = f[5] - 0x10, res = f[4], desc = f[3], box = f[1];
    const std::uint32_t subresource = static_cast<std::uint32_t>(f[2]);
    if (!res || !desc) return 0;
    g_upload_calls.fetch_add(1, std::memory_order_relaxed);
    std::uint8_t type = 0, mips = 0, fmt = 0;
    std::uint16_t width = 0, height = 0;
    std::uint64_t memory = 0;
    if (!safe_read(res + 0x20, &type, 1) || !safe_read(res + 0x32, &mips, 1) || !safe_read(res + 0x33, &fmt, 1) ||
        !safe_read(res + 0x2c, &width, 2) || !safe_read(res + 0x2e, &height, 2) || !safe_read(res + 8, &memory, 8)) {
        return 0;
    }
    static const std::uint64_t probe = [] {
        const char* e = std::getenv("BBHOST_TEX_PROBE");
        return e ? std::strtoull(e, nullptr, 0) : 0ull;
    }();
    if (probe && memory == probe) {
        std::uint64_t data = 0;
        std::uint32_t pitch = 0;
        safe_read(desc, &data, 8);
        safe_read(desc + 8, &pitch, 4);
        std::uint64_t head[2] = {};
        if (data) safe_read(data, head, sizeof(head));
        host_log("texture probe: 0x%llx GX upload call: type %u %ux%u mips %u format %u subresource %u box %s, rows at 0x%llx pitch %u: "
                 "%016llx %016llx (flip %llu)",
                 static_cast<unsigned long long>(memory), type, width, height, mips, fmt, subresource, box ? "given" : "none",
                 static_cast<unsigned long long>(data), pitch, static_cast<unsigned long long>(head[0]), static_cast<unsigned long long>(head[1]),
                 static_cast<unsigned long long>(hle_video_flip_count()));
    }
    if ((type != 2 && type != 3) || !mips || !memory) {
        g_upload_not_2d.fetch_add(1, std::memory_order_relaxed);
        if (type < 8) g_upload_by_type[type].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (type == 2) height = 1;  // a 1D texture: one row
    GuestUpload up{};
    up.base = memory;
    if (!gx_resource_tsharp(memory, up.tsharp)) {
        g_upload_no_tsharp.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // Which resource the rows are for: by the token the memory's surface may
    // still be a dead resource's image (retirement waits for the GPU), which
    // must not take them.
    if (GxResourceInfo ri; gx_resource_at(memory, 1, &ri) && ri.memory == memory) up.gen = ri.gen;
    up.mip = subresource % mips;
    up.layer = subresource / mips;
    const std::uint32_t mw = std::max(1u, static_cast<std::uint32_t>(width) >> up.mip), mh = std::max(1u, static_cast<std::uint32_t>(height) >> up.mip);
    up.x = 0;
    up.y = 0;
    up.w = mw;
    up.h = mh;
    if (box) {
        std::uint32_t b[6];
        if (!safe_read(box, b, sizeof(b)) || b[3] < b[0] || b[4] < b[1] || b[3] > mw || b[4] > mh || b[5] - b[2] > 1) {
            g_upload_bad_args.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        up.x = b[0];
        up.y = b[1];
        up.w = b[3] - b[0];
        up.h = b[4] - b[1];
    }
    if (!up.w || !up.h) return 0;
    std::uint32_t block = 1, bpe = 0;
    if (dxgi_bc(fmt, &bpe)) {
        block = 4;
    } else {
        bpe = static_cast<std::uint32_t>(hle_call_guest<std::int64_t>(guest_fn(0x2564ed0), fmt));  // bytes per element
    }
    if (!bpe || bpe > 32) {
        g_upload_bad_args.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const std::uint32_t wb = (up.w + block - 1) / block, hb = (up.h + block - 1) / block;
    up.row_bytes = wb * bpe;
    std::uint64_t data = 0;
    std::uint32_t row_pitch = 0;
    if (!safe_read(desc, &data, 8) || !safe_read(desc + 8, &row_pitch, 4) || !data) return 0;
    if (!row_pitch) row_pitch = up.row_bytes;
    if (row_pitch < up.row_bytes || !hle_kernel_va_mapped(data, static_cast<std::size_t>(row_pitch) * (hb - 1) + up.row_bytes)) {
        g_upload_bad_args.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    up.data.resize(static_cast<std::size_t>(up.row_bytes) * hb);
    for (std::uint32_t r = 0; r < hb; ++r) {
        std::memcpy(up.data.data() + static_cast<std::size_t>(r) * up.row_bytes,
                    reinterpret_cast<const void*>(static_cast<std::uintptr_t>(data + static_cast<std::uint64_t>(r) * row_pitch)), up.row_bytes);
    }
    if (g_gnm_sources) note_source(ctx + 0x10, rd64(ctx + 0x20), rd64(ctx + 0x18), kSourceCopy);
    const std::uint64_t id = write_native_token(ctx, kGxUploadMagic);
    if (!id) {
        g_upload_unwritten.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    g_upload_bytes.fetch_add(up.data.size(), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_uploads_mu);
        if (g_uploads.size() > 65536) g_uploads.clear();
        g_uploads[id] = std::move(up);
    }
    g_upload_tokens.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

// The texture copy 0x2ab2f40(ctx, dst resource, dst subresource,
// dst x, y, z, src resource, src subresource, src box*) as a copy-image
// token. The method built a T# a side and dispatched the copy shader for the
// destination's type (8x8 groups for 2D); the box is clamped to the source
// mip and the destination's room as the method clamps it. Taken for 1D and
// 2D textures the registry has T#s for, with the same format (T# dfmt and
// nfmt); anything else runs the method. BBHOST_GX_NATIVE_IMAGE_COPIES=0 runs
// it always.
const bool g_native_image_copies = [] {
    const char* e = std::getenv("BBHOST_GX_NATIVE_IMAGE_COPIES");
    return !e || e[0] != '0';
}();
std::mutex g_image_copies_mu;
std::unordered_map<std::uint64_t, GpuImageCopy> g_image_copies;  // by token id, until the CP walks the token
std::atomic<std::uint64_t> g_icopy_calls{0}, g_icopy_tokens{0}, g_icopy_not_2d{0}, g_icopy_no_tsharp{0}, g_icopy_format{0}, g_icopy_bad{0},
    g_icopy_unmatched{0}, g_icopy_unwritten{0};

std::uint64_t native_copy_texture(const std::uint64_t* f) {
    if (!g_native_image_copies) return 0;
    const std::uint64_t ctx = f[5], dst = f[4], src = f[7], box = f[9];
    const std::uint32_t dst_sub = static_cast<std::uint32_t>(f[3]), src_sub = static_cast<std::uint32_t>(f[8]);
    const std::uint32_t dst_x = static_cast<std::uint32_t>(f[2]), dst_y = static_cast<std::uint32_t>(f[1]);
    if (!dst || !src) return 0;
    g_icopy_calls.fetch_add(1, std::memory_order_relaxed);
    struct Res {
        std::uint8_t type, mips;
        std::uint16_t w, h;
        std::uint64_t memory;
    };
    const auto read_res = [](std::uint64_t r, Res* o) {
        return safe_read(r + 0x20, &o->type, 1) && safe_read(r + 0x32, &o->mips, 1) && safe_read(r + 0x2c, &o->w, 2) &&
               safe_read(r + 0x2e, &o->h, 2) && safe_read(r + 8, &o->memory, 8);
    };
    Res d{}, s{};
    if (!read_res(dst, &d) || !read_res(src, &s)) return 0;
    if ((d.type != 2 && d.type != 3) || (s.type != 2 && s.type != 3) || !d.mips || !s.mips || !d.memory || !s.memory) {
        g_icopy_not_2d.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (d.type == 2) d.h = 1;
    if (s.type == 2) s.h = 1;
    GpuImageCopy c{};
    if (!gx_resource_tsharp(d.memory, c.dst_tsharp) || !gx_resource_tsharp(s.memory, c.src_tsharp)) {
        g_icopy_no_tsharp.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (((c.src_tsharp[1] >> 20) & 0x3ff) != ((c.dst_tsharp[1] >> 20) & 0x3ff)) {
        g_icopy_format.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    {
        GxResourceInfo ri;
        if (gx_resource_at(d.memory, 1, &ri) && ri.memory == d.memory) c.dst_gen = ri.gen;
        if (gx_resource_at(s.memory, 1, &ri) && ri.memory == s.memory) c.src_gen = ri.gen;
    }
    c.dst_mip = dst_sub % d.mips;
    c.dst_layer = dst_sub / d.mips;
    c.src_mip = src_sub % s.mips;
    c.src_layer = src_sub / s.mips;
    const std::uint32_t sw = std::max(1u, static_cast<std::uint32_t>(s.w) >> c.src_mip), sh = std::max(1u, static_cast<std::uint32_t>(s.h) >> c.src_mip);
    const std::uint32_t dw = std::max(1u, static_cast<std::uint32_t>(d.w) >> c.dst_mip), dh = std::max(1u, static_cast<std::uint32_t>(d.h) >> c.dst_mip);
    std::uint32_t x = 0, y = 0, right = sw, bottom = sh;
    if (box) {
        std::uint32_t b[6];
        if (!safe_read(box, b, sizeof(b)) || b[5] - b[2] > 1) {
            g_icopy_bad.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        x = b[0];
        y = b[1];
        right = std::min(b[3], sw);
        bottom = std::min(b[4], sh);
    }
    if (x >= right || y >= bottom || dst_x >= dw || dst_y >= dh) {
        g_icopy_bad.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    c.src_x = x;
    c.src_y = y;
    c.dst_x = dst_x;
    c.dst_y = dst_y;
    c.w = std::min(right - x, dw - dst_x);
    c.h = std::min(bottom - y, dh - dst_y);
    if (g_gnm_sources) note_source(ctx + 0x10, rd64(ctx + 0x20), rd64(ctx + 0x18), kSourceCopy);
    const std::uint64_t id = write_native_token(ctx, kGxImageCopyMagic);
    if (!id) {
        g_icopy_unwritten.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(g_image_copies_mu);
        if (g_image_copies.size() > 65536) g_image_copies.clear();
        g_image_copies[id] = c;
    }
    g_icopy_tokens.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

// YEBIS's draws: 0x15fbc40(ctx, index count, index VA, ...) runs a prep, the
// commit 0x15f9720, the DRAW_INDEX_2 emitter 0x1474360 and a post-draw; its
// Gnm command buffer is *(ctx + 8), the same struct GX contexts hold at +0x10.
// The hook does the method's work without its packets, builds the draw as GX
// records (yebis_obj) and writes a token in their place; the command
// processor takes the records at the token.
std::atomic<std::uint64_t> g_yebis_calls{0}, g_yebis_tokens{0}, g_yebis_unwritten{0}, g_yebis_walked{0}, g_yebis_lost{0};

// What YEBIS binds, so the native path knows what it has to supply. The commit
// walks a descriptor table per stage - the same one-dword {type, resource slot,
// user-data slot, flags} format GX uses - held just past each stage's shader object, with the entry count in
// the object's byte 3. Types 0-7 name resources in YEBIS's own per-stage array
// at *(state + 8) (stride 0x641 dwords a stage); 0x13 and up take their value
// from the block the builder fills. Read-only: this only counts them.
struct YebisStageTable {
    int stage;
    std::uint32_t off;  // the table's offset past the shader object
    std::uint32_t state_off;
};
const YebisStageTable kYebisStages[] = {
    {2, 0x28, 0x148},  // VS
    {1, 0x3c, 0x150},  // PS
    {6, 0x20, 0x160},  // LS
    {5, 0x40, 0x168},  // HS
    {4, 0x20, 0x170},  // ES
    {3, 0x38, 0x178},  // GS
};
std::atomic<std::uint64_t> g_yebis_desc[2][32] = {};  // [stage is PS][type], types past 31 folded
std::atomic<std::uint64_t> g_yebis_slots[2][16] = {};
std::atomic<std::uint64_t> g_yebis_stage_seen[8] = {};
// Where a descriptor's record lives in YEBIS's per-stage resource array: the
// dword index is stage * 0x641 + base + slot * stride, from the switch in
// sub_15f9190. Types 0x13 and up take their value from the builder's block
// instead, so they have no entry here.
struct YebisRecord {
    std::uint32_t base, stride, dwords;
};
bool yebis_record_of(std::uint32_t type, YebisRecord* out) {
    switch (type) {
    case 0: *out = {0x000, 8, 8}; return true;      // 32-byte texture record
    case 4: *out = {0x400, 8, 8}; return true;
    case 1: *out = {0x480, 4, 4}; return true;      // 16-byte record
    case 3: *out = {0x4c0, 4, 4}; return true;
    case 2: *out = {0x540, 4, 4}; return true;      // sampler
    default: return false;
    }
}
std::atomic<int> g_yebis_dumped{0};
void yebis_dump_resources(std::uint64_t state, int stage, std::uint64_t obj, std::uint32_t off, std::uint32_t count) {
    const std::uint64_t res = rd64(state + 8);
    if (!res) return;
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t d = 0;
        if (!safe_read(obj + off + 4ull * i, &d, 4)) return;
        const std::uint32_t type = d & 0xff, slot = (d >> 8) & 0xff, ud = (d >> 16) & 0xff;
        YebisRecord r{};
        if (!yebis_record_of(type, &r)) {
            host_log("yebis:   stage %d type 0x%x slot %u -> user data s[%u] (from the builder's block)", stage, type, slot, ud);
            continue;
        }
        const std::uint64_t at = res + 4ull * (static_cast<std::uint64_t>(stage) * 0x641 + r.base + static_cast<std::uint64_t>(slot) * r.stride);
        std::uint32_t w[8] = {};
        if (!safe_read(at, w, 4ull * r.dwords)) continue;
        char words[80] = {};
        int n = 0;
        for (std::uint32_t k = 0; k < r.dwords && n < static_cast<int>(sizeof(words)) - 10; ++k) {
            n += std::snprintf(words + n, sizeof(words) - n, " %08x", w[k]);
        }
        host_log("yebis:   stage %d type 0x%x slot %u -> user data s[%u], record at 0x%llx:%s", stage, type, slot, ud,
                 static_cast<ull>(at), words);
    }
}

// BBHOST_GX_YEBIS_INVENTORY=1: count what kind of descriptor each YEBIS stage
// binds and in which user-data slot. It is reconnaissance, printed at exit and
// read by nobody in a normal run, and it was costing every YEBIS draw a walk
// of every stage's descriptor table: 4.6 million of the 8.6 million reads that
// needed process_vm_readv in a three-minute soak, and about 14 seconds of
// system call in them. Off by default; the draw does not use any of it.
const bool g_yebis_inventory = [] {
    const char* e = std::getenv("BBHOST_GX_YEBIS_INVENTORY");
    return e && e[0] == '1';
}();

void yebis_inventory(std::uint64_t state) {
    for (const YebisStageTable& t : kYebisStages) {
        const std::uint64_t obj = rd64(state + t.state_off);
        if (!obj) continue;
        g_yebis_stage_seen[t.stage].fetch_add(1, std::memory_order_relaxed);
        std::uint32_t head = 0;
        if (!safe_read(obj, &head, 4)) continue;
        const std::uint32_t count = (head >> 24) & 0xff;  // byte 3 of the object
        if (!count || count > 64) continue;
        const int which = t.stage == 1 ? 1 : 0;
        if (g_yebis_dumped.fetch_add(1, std::memory_order_relaxed) < 12) {
            host_log("yebis: draw's stage %d table at 0x%llx, %u descriptors", t.stage, static_cast<ull>(obj + t.off), count);
            yebis_dump_resources(state, t.stage, obj, t.off, count);
        }
        // The whole table in one read: a read that cannot take the fast path
        // costs a system call, and this used to take one per descriptor.
        std::uint32_t table[64];
        if (!safe_read(obj + t.off, table, 4ull * count)) continue;
        for (std::uint32_t i = 0; i < count; ++i) {
            const std::uint32_t type = table[i] & 0xff, ud = (table[i] >> 16) & 0xff;
            g_yebis_desc[which][type & 31].fetch_add(1, std::memory_order_relaxed);
            if (ud < 16) g_yebis_slots[which][ud].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

// The draw's programs and user data built from YEBIS's own state. YEBIS's
// shader objects are Gnm shader structures themselves -
// the commit passes *(state + 0x148) + 8 to the same setter GX passes
// rd64(shader + 0x100) + 8 to - so the stage registers, the VS output table and
// the PS input table are at the offsets build_inputs() already uses.
//
// User data: a descriptor whose user-data slot is 0..15 puts its record's
// dwords there (sub_15f9190 writes only those; slots 16 and up are offsets into
// the extended block the builder fills, which this does not reconstruct yet).
void yebis_user_data(std::uint64_t state, int stage, std::uint64_t obj, std::uint32_t off, std::uint32_t* user,
                     const std::uint64_t* block = nullptr) {
    const std::uint64_t res = rd64(state + 8);
    if (!res) return;
    const std::uint32_t count = (rd32(obj) >> 24) & 0xff;
    for (std::uint32_t i = 0; i < count && i < 64; ++i) {
        const std::uint32_t d = rd32(obj + off + 4ull * i);
        const std::uint32_t type = d & 0xff, slot = (d >> 8) & 0xff, ud = (d >> 16) & 0xff;
        if (ud > 15) continue;
        YebisRecord r{};
        if (yebis_record_of(type, &r)) {
            const std::uint64_t at =
                res + 4ull * (static_cast<std::uint64_t>(stage) * 0x641 + r.base + static_cast<std::uint64_t>(slot) * r.stride);
            const std::uint32_t n = std::min<std::uint32_t>(r.dwords, 16 - ud);
            std::memcpy(user + ud, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), 4ull * n);
            continue;
        }
        // The types the builder sources from its own GPU rings: it copies the
        // records in and hands the shader the copy's address, so the host does
        // not have to rebuild the table - only to name where it landed.
        // sub_15f7840 computes ((stride * index) << 2) + base from the ring
        // state at state + stage * 0x118 + (slot + K) * 40.
        std::uint64_t addr = 0;
        if (block) {
            // The builder just ran and left each descriptor's address here, so
            // there is nothing to predict.
            addr = block[i];
            if (!addr) continue;
        } else if (type == 0x1a) {
            addr = rd64(state + 0x198);
        } else if (type == 0x1b) {
            // Everything the loop copied goes in one more ring, whose address
            // sub_15f7840 computes after the loop from its own state.
            const std::uint64_t e = state + static_cast<std::uint64_t>(stage) * 0x118;
            const std::uint64_t base = rd64(e + 0x360);
            const std::uint32_t stride = rd32(e + 0x368), count_of = rd32(e + 0x36c);
            if (!base || !count_of) continue;
            addr = base + ((static_cast<std::uint64_t>(stride) * ((rd64(e + 0x358) + 1) % count_of)) << 2);
        } else if (!block) {
            int k = -1;
            std::uint32_t dirty_at = 0;
            switch (type) {
            case 0x13: k = 0; dirty_at = 0x10; break;
            case 0x19: k = 1; dirty_at = 0x17; break;
            case 0x15: k = 2; dirty_at = 0x1e; break;
            case 0x17: k = 3; dirty_at = 0x25; break;
            case 0x16: k = 4; dirty_at = 0x2c; break;
            case 0x18: k = 5; dirty_at = 0x33; break;
            default: break;
            }
            if (k < 0) continue;
            // The builder only copies, and so only advances the ring, when the
            // descriptor's slot is dirty; otherwise the shader keeps reading the
            // copy already there. Predicting the advance unconditionally put
            // most draws one slot ahead of the address the commit wrote.
            (void)dirty_at;
            const std::uint64_t e = state + static_cast<std::uint64_t>(stage) * 0x118 +
                                    (static_cast<std::uint64_t>(slot) + static_cast<std::uint64_t>(k)) * 40;
            const std::uint64_t base = rd64(e + 0x270);
            const std::uint32_t stride = rd32(e + 0x278), count_of = rd32(e + 0x27c);
            if (!base || !count_of) continue;
            // The builder advances the ring before it copies, so this is the
            // slot it is about to use: it has not run yet when the hook reads.
            const std::uint64_t index = (rd64(e + 0x268) + 1) % count_of;
            addr = base + ((static_cast<std::uint64_t>(stride) * index) << 2);
        }
        if (ud + 1 < 16 && addr) {
            user[ud] = static_cast<std::uint32_t>(addr);
            user[ud + 1] = static_cast<std::uint32_t>(addr >> 32);
        }
    }
}

bool build_yebis_inputs(std::uint64_t state, GpuDrawInputs& in, std::uint32_t prep_a, std::uint32_t prep_b) {
    const std::uint64_t vs_gnm = rd64(state + 0x148), ps_gnm = rd64(state + 0x150);
    if (!vs_gnm || !ps_gnm) return false;
    in = GpuDrawInputs{};
    for (int i = 0; i < 4; ++i) in.vs_pgm[i] = rd32(vs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.vs_pgm[2] |= rd32(state + 0x138);  // the modifier the commit passes to the VS setter
    in.vs_out_cntl = rd32(vs_gnm + 8 + 0x18);
    for (int i = 0; i < 4; ++i) in.ps_pgm[i] = rd32(ps_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.ps_input_ena = rd32(ps_gnm + 8 + 0x18);
    in.ps_in_control = rd32(ps_gnm + 8 + 0x20);
    in.cb_shader_mask = rd32(ps_gnm + 8 + 0x2c);
    in.ps_col_format = rd32(ps_gnm + 8 + 0x14);
    // SPI_PS_INPUT_CNTL, matched to the VS outputs exactly as build_inputs()
    // does it: the Gnm shader structure is the same one, and these are heap
    // copies of their own size (0x15e7300, 0x15e73a0), so the tables at their
    // end are read at their entries' width.
    {
        const auto u8 = [](std::uint64_t va) { return static_cast<std::uint32_t>(rd8(va)); };
        const std::uint64_t vs_out = vs_gnm + ((static_cast<std::uint64_t>(u8(vs_gnm + 0x24)) + u8(vs_gnm + 3)) << 2) + 0x28;
        const std::uint32_t vs_outs = u8(vs_gnm + 0x25);
        const std::uint64_t ps_in = ps_gnm + (static_cast<std::uint64_t>(u8(ps_gnm + 3)) << 2) + 0x3c;
        in.ps_input_count = std::min<std::uint32_t>(u8(ps_gnm + 0x38), 32);
        for (std::uint32_t i = 0; i < in.ps_input_count; ++i) {
            const std::uint32_t word = rd16(ps_in + 2 * static_cast<std::uint64_t>(i));
            std::uint32_t reg = 0x20;
            for (std::uint32_t j = 0; j < vs_outs; ++j) {
                if (u8(vs_out + 2 * static_cast<std::uint64_t>(j)) == (word & 0xff)) {
                    reg = u8(vs_out + 2 * static_cast<std::uint64_t>(j) + 1);
                    break;
                }
            }
            in.ps_input_cntl[i] = (((word >> 7) & 0x1e0) | reg) & 0x3f;
            in.ps_input_cntl[i] |= ((word >> 8) & 3) << 8;
            in.ps_input_cntl[i] |= (((word >> 12) | (word >> 10)) & 1) << 10;
        }
    }
    // The tables' user data come from the binder (yebis_run_builders).
    // Slot 0 of the vertex-side stages is not a table descriptor at all: the
    // commit writes it straight from the state (sub_1476390(cb, stage, 0, ...)).
    if (const std::uint64_t v = rd64(state + 0x120)) {
        in.vs_user[0] = static_cast<std::uint32_t>(v);
        in.vs_user[1] = static_cast<std::uint32_t>(v >> 32);
    }
    // The prep (0x15f9f30) writes the draw's last two arguments into the two
    // user-data slots named by the nibbles of a byte in the first bound
    // vertex-side stage's object - LS and ES at +0x19, the VS at +0x27 (one
    // byte, as the prep reads it: a VS without tables ends at +0x28).
    std::uint32_t slots = 0;
    if (const std::uint64_t ls = rd64(state + 0x160)) {
        slots = rd8(ls + 0x19);
    } else if (const std::uint64_t es = rd64(state + 0x170)) {
        slots = rd8(es + 0x19);
    } else {
        slots = rd8(vs_gnm + 0x27);
    }
    if ((slots & 0xf) != 0 && (slots & 0xf) < 16) in.vs_user[slots & 0xf] = prep_a;
    if (((slots >> 4) & 0xf) != 0 && ((slots >> 4) & 0xf) < 16) in.vs_user[(slots >> 4) & 0xf] = prep_b;
    return true;
}

// The flip: the parts of the commit that are not
// packets, run as guest calls, and nothing else. 0x15f9720 opens the ring it
// builds into (0x15fd230), builds each stage's resources (0x15f7840), writes
// them and the shaders as packets - which is what this drops - uploads the
// extended block with a WRITE_DATA (0x1473b80) and closes the ring (0x15fd190).
constexpr std::uint64_t kYebisPrep = 0x15f9f30, kYebisRingOpen = 0x15fd230, kYebisBuild = 0x15f7840;
constexpr std::uint64_t kYebisRingClose = 0x15fd190, kYebisWriteData = 0x1473b80, kYebisTailA = 0x1477f40;
constexpr std::uint64_t kYebisTailB = 0x14781d0, kYebisPost = 0x15f9d10;
template <typename... A>
std::int64_t yebis_call(std::uint64_t bn_va, A... a) {
    return hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(guest(bn_va))),
                                        static_cast<std::int64_t>(a)...);
}

// (ns_now is declared above)
std::atomic<std::uint64_t> g_yebis_flipped{0}, g_yebis_flip_failed{0};
// Where the flip's own time goes: the guest calls it still makes (the ring, the
// builders, the WRITE_DATA tail, the post-draw) against the host work (reading
// YEBIS's state into inputs, the token, the map).
std::atomic<std::uint64_t> g_yebis_ns_builders{0}, g_yebis_ns_host{0}, g_yebis_ns_n{0}, g_yebis_ns_build_only{0}, g_yebis_ns_native{0};
// Per guest call the flip keeps: ring open, WRITE_DATA, tail A, tail B, ring close, post-draw.
std::atomic<std::uint64_t> g_yebis_ns_call[6] = {};
const char* const kYebisCallName[6] = {"ring open 0x15fd230", "WRITE_DATA 0x1473b80", "tail 0x1477f40", "tail 0x14781d0",
                                       "ring close 0x15fd190", "post-draw 0x15f9d10"};
std::uint64_t ns_now() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
// Runs the commit's non-packet work and fills `block` with the address each
// extended descriptor resolved to. Returns false if a stage could not be built.
bool yebis_run_builders(std::uint64_t state, std::uint64_t cb, std::uint64_t arg3, GpuDrawInputs& in, bool* built_here,
                        yebis_bind::Work& work) {
    // BBHOST_YEBIS_BIND: whether the builder is ours. It has to be all of the
    // draw's stages or none of them - a stage that gives up half way has
    // already moved its rings - so the tables are checked before any is built.
    const int bind = yebis_bind::mode();
    bool ours = bind != 0;
    if (ours) {
        for (const YebisStageTable& t : kYebisStages) {
            const std::uint64_t obj = rd64(state + t.state_off);
            if (!obj) continue;
            const std::uint32_t count = (rd32(obj) >> 24) & 0xff;
            if (!count || count > 64 || !yebis_bind::table_known(obj + t.off, count)) {
                ours = false;
                break;
            }
        }
        if (!ours) yebis_bind::note_fallback();
    }
    // Compare mode lets the guest build, so anything that would replace one of
    // its packets has to stay with it - including the payload writes below and
    // the post-draw's counter.
    const bool native_here = ours && bind != 2;
    if (built_here) *built_here = native_here;
    // The guest builder emits into the constant-engine stream, which its ring
    // bracket (WAIT_ON_DE_COUNTER_DIFF / INCREMENT_CE_COUNTER) and the draw
    // side's WAIT_ON_CE_COUNTER exist to synchronise. Ours does not, so when
    // the build is ours none of the four is needed.
    const bool guest_builds = !ours || bind == 2;
    if (guest_builds) {
        const std::uint64_t tc = ns_now();
        yebis_call(kYebisRingOpen, arg3, rd32(state + 0xa10) >> 2);
        g_yebis_ns_call[0].fetch_add(ns_now() - tc, std::memory_order_relaxed);
    }
    for (const YebisStageTable& t : kYebisStages) {
        const std::uint64_t obj = rd64(state + t.state_off);
        if (!obj) continue;
        const std::uint32_t count = (rd32(obj) >> 24) & 0xff;
        if (!count || count > 64) return false;
        // One block a stage: the writer walks it alongside that stage's table,
        // so a shared one would leave every stage but the last with another's.
        std::uint64_t block[64] = {};
        std::uint64_t mine[64] = {};
        if (ours) {
            const std::uint64_t tn = ns_now();
            // In compare mode ours only predicts: the guest's builder is what
            // moves the state, so both see the same marks and ring indices.
            yebis_bind::build_stage(state, t.stage, obj + t.off, count, bind == 2 ? mine : block, work, bind == 2);
            g_yebis_ns_native.fetch_add(ns_now() - tn, std::memory_order_relaxed);
        }
        if (guest_builds) {
            const std::uint64_t tb = ns_now();
            yebis_call(kYebisBuild, state, arg3, t.stage, obj + t.off, count, reinterpret_cast<std::uint64_t>(block));
            g_yebis_ns_build_only.fetch_add(ns_now() - tb, std::memory_order_relaxed);
            if (bind == 2) yebis_bind::compare(t.stage, mine, block, count);
        }
        if (t.stage == 2) yebis_user_data(state, 2, obj, t.off, in.vs_user, block);
        if (t.stage == 1) yebis_user_data(state, 1, obj, t.off, in.ps_user, block);
    }
    if (rd32(state + 0x260)) {
        // A WRITE_DATA of the draw's own 0x30 dwords to the address the type
        // 0x1a descriptor names. The packet carries a copy of them, so the
        // copy is what this does.
        if (native_here) {
            // Deferred with the windows: the packet would have been walked at
            // the draw's place in the stream, which is where the token is.
            const std::uint64_t tn = ns_now();
            yebis_bind::add_copy(work, rd64(state + 0x198),
                                 reinterpret_cast<const void*>(static_cast<std::uintptr_t>(state + 0x1a0)), 0x30 * 4);
            g_yebis_ns_native.fetch_add(ns_now() - tn, std::memory_order_relaxed);
        } else {
            { const std::uint64_t tc = ns_now(); yebis_call(kYebisWriteData, cb, rd64(state + 0x198), state + 0x1a0, 0x30, 1); g_yebis_ns_call[1].fetch_add(ns_now() - tc, std::memory_order_relaxed); }
            // The tail is a DMA_DATA of ten bytes from address 0 to address 0,
            // which the command processor already ignores.
            { const std::uint64_t tc = ns_now(); yebis_call(kYebisTailA, cb, 0, 0x8000000, 0); g_yebis_ns_call[2].fetch_add(ns_now() - tc, std::memory_order_relaxed); }
        }
        const std::uint32_t zero = 0;
        std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(state + 0x260)), &zero, 4);
    }
    if (guest_builds) {
        { const std::uint64_t tc = ns_now(); yebis_call(kYebisTailB, cb); g_yebis_ns_call[3].fetch_add(ns_now() - tc, std::memory_order_relaxed); }
        { const std::uint64_t tc = ns_now(); yebis_call(kYebisRingClose, arg3); g_yebis_ns_call[4].fetch_add(ns_now() - tc, std::memory_order_relaxed); }
    }
    return true;
}


// Stage 7 (host/mw_native.h): a YEBIS draw as a GX-native
// draw built from YEBIS's own objects - its shaders' input-usage tables in GX's
// dialect (host/gnm_usage.h), its stage arrays' records as GX's records, the
// views it bound by their ids (registered at their creation:
// engine/gx_resources.cpp), its targets by their resources' generations, and
// the constant and vertex buffers it bound as memory whose answers are known.
// The command processor then draws it through GX's records path (render.cpp:
// binding plans, user data and tables built from the records, views by id),
// not from user data and guest memory: no window written into YEBIS's rings,
// no address resolved.
//
// YEBIS's D3D11-shaped context embeds its Gnm context at +0xa98 (its state
// at +0xac0 is the Gnm context's +0x28) and keeps every object it bound, by
// D3D11 stage (VS 0, PS 4): shader-resource views at +0xe38 + stage * 0x400 +
// slot * 8 (128), samplers +0x28d8 + stage * 0x80 (16), constant buffers
// +0x2bd8 + stage * 0x70 (14), the input assembler's vertex buffers +0xc38
// (32), render-target views +0x2e80 (8), the depth-stencil view +0x2ec8, and
// at +0x3190 + stage * 4 the Gnm stage whose arrays its binds wrote (BN, the
// context's Set calls at 0x2e406d0-0x2e40d70 and 0x15d79c0).
void appendf(std::string& s, const char* fmt, ...);  // (below)
namespace yebis_obj {
constexpr std::uint64_t kGnmInContext = 0xa98;
constexpr std::uint64_t kSrvs = 0xe38, kSamplers = 0x28d8, kCbs = 0x2bd8, kVbs = 0xc38, kRtvs = 0x2e80, kDsv = 0x2ec8, kStageMap = 0x3190;
// A view's T# (+0x94); a resource's memory (+0x98, as Map renames it) and a
// buffer's own V# over it (+0xdc: Map's WRITE_DISCARD sets its base and asks
// it for the size, 0x14711b0).
constexpr std::uint64_t kViewTsharp = 0x94, kMemory = 0x98, kBufferVsharp = 0xdc;
// The per-stage arrays (state + 8, 0x641 dwords a Gnm stage): T#s at dword 0
// (8 a slot), read-write resources 0x400, samplers 0x480 (4), vertex buffers
// 0x4c0 (4), constant buffers 0x540 (4) - the regions the pointer tables'
// windows are dumps of (yebis_bind.cpp extended_of).
constexpr std::uint32_t kStageDwords = 0x641, kTexDw = 0x000, kSmpDw = 0x480, kVbDw = 0x4c0, kCbDw = 0x540;

enum Why : int { kBuilt, kNoState, kWrongStages, kOtherStages, kTable, kTableSlot, kTexSlot, kCbSlot, kRw, kIncomplete, kMirror, kSlotBusy, kWhys };
const char* const kWhyName[kWhys] = {"built", "no state", "a stage's arrays not the expected ones", "a hull, domain or geometry stage",
                                     "a usage type GX's dialect cannot carry", "a table at a slot past 0", "a texture slot past 63",
                                     "a constant-buffer slot past 13", "a read-write resource", "the wrapper's state incomplete",
                                     "a window not in the mirror", "its token's slot busy"};
std::atomic<std::uint64_t> g_why[kWhys] = {};
std::atomic<std::uint64_t> g_tex_by_id{0}, g_tex_by_words{0}, g_buf_known{0}, g_buf_unknown{0}, g_vtx_known{0}, g_vtx_unknown{0};
std::atomic<std::uint64_t> g_rt_by_gen{0}, g_rt_no_gen{0}, g_ctx_blocks{0}, g_taken{0}, g_tex_differs{0};

// A YEBIS shader object's table in GX's dialect, converted once: YEBIS's
// shader objects are made at its start and kept, so a thread's few dozen
// entries hold them; an entry is checked against the table it was made from.
struct Xlat {
    std::uint64_t obj = 0;
    std::uint32_t count = 0;
    std::uint32_t usage[64] = {};
    gnm_usage::Converted c;
    std::uint64_t fp = 0;
    bool ok = false;
};
thread_local Xlat* t_xlat = nullptr;  // [256], by the object's address
const Xlat& xlat(std::uint64_t obj, std::uint64_t table, std::uint32_t count) {
    if (!t_xlat) t_xlat = new Xlat[256];
    Xlat& x = t_xlat[(obj >> 4) & 255];
    if (x.obj == obj && x.count == count && count <= 64 &&
        std::memcmp(x.usage, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(table)), 4ull * count) == 0)
        return x;
    x.obj = obj;
    x.count = std::min<std::uint32_t>(count, 64);
    std::memcpy(x.usage, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(table)), 4ull * x.count);
    x.ok = count <= 64 && gnm_usage::convert(x.usage, x.count, x.c);
    x.fp = gnm_usage::fingerprint(x.c);
    return x;
}

// The last internal global table YEBIS wrote (its 0x30 dwords, written at a
// draw whose state +0x260 says so, then read by every draw after): what the
// type 0x1a descriptor's memory holds for a draw - GX's 0xc0-byte context
// block. Kept per YEBIS state.
std::mutex g_global_mu;
std::uint64_t g_global_state = 0;
std::uint8_t g_global[0xc0] = {};
bool g_global_valid = false;
void note_global(std::uint64_t state) {
    if (!rd32(state + 0x260)) return;
    std::lock_guard<std::mutex> lk(g_global_mu);
    g_global_state = state;
    std::memcpy(g_global, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(state + 0x1a0)), sizeof(g_global));
    g_global_valid = true;
}

// A V#'s range, whole in the buffer object's current memory - the range its
// own V# names, which Map's WRITE_DISCARD moves with the memory: bytes YEBIS's
// Map contract keeps until the draw's flush has completed.
std::uint64_t vsharp_base(const std::uint32_t* v) { return static_cast<std::uint64_t>(v[0]) | (static_cast<std::uint64_t>(v[1] & 0xfff) << 32); }
std::uint64_t vsharp_bytes(const std::uint32_t* v) {
    const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
    return stride ? static_cast<std::uint64_t>(v[2]) * stride : v[2];
}
bool known(std::uint64_t object, const std::uint32_t* v) {
    if (!object) return false;
    const std::uint64_t base = vsharp_base(v), bytes = vsharp_bytes(v);
    const std::uint64_t mem = rd64(object + kMemory);
    std::uint32_t own[4];
    std::memcpy(own, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + kBufferVsharp)), sizeof(own));
    const std::uint64_t size = vsharp_bytes(own);
    // An input element's V# starts at its offset into the vertex (YEBIS's
    // binder adds it to the buffer's base) and keeps the buffer's record
    // count: its range runs past the buffer's end by that offset, which no
    // read of it reaches (the element ends inside its record). Less than one
    // stride is allowed past the end.
    const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
    const std::uint64_t over = stride ? stride - 1 : 0;
    return base && mem && bytes && vsharp_base(own) == mem && base >= mem && base - mem < size && bytes <= size - (base - mem) + over;
}

// One stage's records: `k` the GX record slot (0 the vertex stage, 1 the pixel
// stage), `gnm` the Gnm stage of YEBIS's arrays, `d3d` the context's D3D11
// stage, `obj` the stage's Gnm shader object and `off` its table's offset.
Why stage(std::uint64_t ctx, std::uint64_t state, int k, int gnm, int d3d, std::uint64_t obj, std::uint32_t off, GxStageRecords& s,
          GxDrawObjects& o) {
    const std::uint32_t count = (rd32(obj) >> 24) & 0xff;
    const Xlat& x = xlat(obj, obj + off, count);
    if (!x.ok) return kTable;
    if (x.c.tables & gnm_usage::kTableRw) return kRw;
    for (std::uint32_t i = 0; i < x.c.ndesc; ++i) {
        const std::uint32_t type = x.c.desc[i] & 0xff, slot = (x.c.desc[i] >> 16) & 0xff;
        if ((type == 0x2 || type == 0x3 || type == 0xf || type == 0x10)) return kRw;
        if (((type >= 0x8 && type <= 0xc) || (type >= 0x15 && type <= 0x19)) && slot) return kTableSlot;
    }
    const std::uint64_t res = rd64(state + 8);
    if (!res) return kNoState;
    const std::uint64_t arr = res + 4ull * static_cast<std::uint64_t>(gnm) * kStageDwords;  // this stage's array
    const std::uint32_t stage_ce = 4u * static_cast<std::uint32_t>(gnm) * kStageDwords;      // and its windows' place in the mirror
    s.ndesc = x.c.ndesc;
    std::memcpy(s.desc, x.c.desc, 4ull * x.c.ndesc);
    s.desc_fp = x.fp;
    s.mask[0] = x.c.mask[0];
    s.mask[1] = x.c.mask[1];
    s.mask[2] = x.c.mask[2];
    s.cb_hashed = s.cb_proofed = 0;
    s.obj_tex_set = 0;
    s.obj_smp_set = s.obj_cb_set = s.obj_smp_default = 0;
    s.has_ctx_block = false;
    s.compute = false;
    s.cs_smp_set = 0;
    // The slots: what the immediates name, and with a table every slot the
    // context has an object bound at (a superset of what the shader reads;
    // the table's other slots are zero, as GX builds its own).
    std::uint64_t tex = x.c.mask[0];
    std::uint32_t smp = static_cast<std::uint32_t>(x.c.mask[2] & 0xffff), cbs = static_cast<std::uint32_t>((x.c.mask[2] >> 16) & 0xfffff);
    const std::uint64_t srvs = ctx + kSrvs + static_cast<std::uint64_t>(d3d) * 0x400;
    const std::uint64_t samplers = ctx + kSamplers + static_cast<std::uint64_t>(d3d) * 0x80;
    const std::uint64_t buffers = ctx + kCbs + static_cast<std::uint64_t>(d3d) * 0x70;
    if (x.c.tables & gnm_usage::kTableResource) {
        for (int t = 0; t < 128; ++t)
            if (rd64(srvs + 8ull * t)) {
                if (t >= 64) return kTexSlot;
                tex |= 1ull << t;
            }
    }
    if (x.c.mask[1]) return kTexSlot;
    if (x.c.tables & gnm_usage::kTableSampler)
        for (int t = 0; t < 16; ++t)
            if (rd64(samplers + 8ull * t)) smp |= 1u << t;
    if (x.c.tables & gnm_usage::kTableConstBuffer)
        for (int t = 0; t < 14; ++t)
            if (rd64(buffers + 8ull * t)) cbs |= 1u << t;
    if (cbs >> 14) return kCbSlot;
    s.mask[0] = tex;
    s.mask[2] = (s.mask[2] & ~0xfffff0000ull & ~0xffffull) | smp | static_cast<std::uint64_t>(cbs) << 16;
    // A table's records are its window as build_stage left it in the mirror
    // (what today's path dumps); an immediate's, the array's (what today's
    // copies into user data).
    const std::uint8_t* tex_win = nullptr;
    const std::uint8_t* smp_win = nullptr;
    const std::uint8_t* cb_win = nullptr;
    if (x.c.tables & gnm_usage::kTableResource) tex_win = yebis_bind::mirror_at(stage_ce + 4u * kTexDw, 0x80 * 32);
    if (x.c.tables & gnm_usage::kTableSampler) smp_win = yebis_bind::mirror_at(stage_ce + 4u * kSmpDw, 0x10 * 16);
    if (x.c.tables & gnm_usage::kTableConstBuffer) cb_win = yebis_bind::mirror_at(stage_ce + 4u * kCbDw, 0x14 * 16);
    if (((x.c.tables & gnm_usage::kTableResource) && !tex_win) || ((x.c.tables & gnm_usage::kTableSampler) && !smp_win) ||
        ((x.c.tables & gnm_usage::kTableConstBuffer) && !cb_win))
        return kMirror;
    for (std::uint64_t m = tex; m; m &= m - 1) {
        const int t = __builtin_ctzll(m);
        const std::uint8_t* rec = tex_win ? tex_win + 32 * t : reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(arr + 4ull * (kTexDw + 8u * t)));
        std::memcpy(s.obj_tex + 32 * t, rec, 32);
        s.obj_tex_set |= 1ull << t;
        // The view's id where the view bound there still holds this T#: stage 2's entry by id (texture_view_by_id).
        std::uint32_t id = 0;
        if (const std::uint64_t view = rd64(srvs + 8ull * t)) {
            if (std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(view + kViewTsharp)), rec, 32) == 0) {
                gx_yebis_view(view, &id, nullptr, nullptr);
            } else {
                g_tex_differs.fetch_add(1, std::memory_order_relaxed);
            }
        }
        s.obj_tex_id[t] = id;
        (id ? g_tex_by_id : g_tex_by_words).fetch_add(1, std::memory_order_relaxed);
    }
    for (std::uint32_t m = smp; m; m &= m - 1) {
        const int t = __builtin_ctz(m);
        const std::uint8_t* rec = smp_win ? smp_win + 16 * t : reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(arr + 4ull * (kSmpDw + 4u * t)));
        std::memcpy(s.obj_smp + 32 * t, rec, 16);
        std::memset(s.obj_smp + 32 * t + 16, 0, 16);
        s.obj_smp_set |= 1u << t;
    }
    for (std::uint32_t m = cbs; m; m &= m - 1) {
        const int t = __builtin_ctz(m);
        const std::uint8_t* rec = cb_win ? cb_win + 16 * t : reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(arr + 4ull * (kCbDw + 4u * t)));
        std::memcpy(s.obj_cb + 16 * t, rec, 16);
        s.obj_cb_set |= 1u << t;
        std::uint32_t v[4];
        std::memcpy(v, rec, 16);
        const bool k_known = known(rd64(buffers + 8ull * t), v);
        s.cb_home[t] = k_known ? mw_native::kKnownHandle : 0;
        (k_known ? g_buf_known : g_buf_unknown).fetch_add(1, std::memory_order_relaxed);
    }
    if (x.c.ctx_block) {
        std::lock_guard<std::mutex> lk(g_global_mu);
        if (g_global_valid && g_global_state == state) {
            std::memcpy(s.ctx_block, g_global, sizeof(s.ctx_block));
            s.has_ctx_block = true;
            g_ctx_blocks.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (k == 0) {
        // The vertex stage's table of vertex buffers: one V# an input element,
        // as YEBIS's binder writes them into the stage array's vertex region
        // (an element's buffer slot and offset made into a V#; not one an
        // input-assembler slot) - every entry the window holds, as the fetch
        // shader reads the dump. Each is known memory when it lies in the
        // current memory of a buffer the input assembler has bound.
        o.vtx_ud = x.c.vtx_ud < 15 ? x.c.vtx_ud : 0xff;
        o.vtx_valid = 0;
        if (o.vtx_ud != 0xff) {
            const std::uint8_t* vb_win = yebis_bind::mirror_at(stage_ce + 4u * kVbDw, 0x20 * 16);
            std::uint64_t vbs[16];
            for (int t = 0; t < 16; ++t) vbs[t] = rd64(ctx + kVbs + 8ull * t);
            for (int e = 0; e < 16; ++e) {
                const std::uint8_t* rec = vb_win ? vb_win + 16 * e : reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(arr + 4ull * (kVbDw + 4u * e)));
                std::uint32_t v[4];
                std::memcpy(v, rec, 16);
                if (!(v[0] | v[1] | v[2] | v[3])) continue;
                std::memcpy(o.vtx_rec[e], v, 16);
                o.vtx_valid |= static_cast<std::uint16_t>(1u << e);
                std::uint64_t holder = 0;
                for (int t = 0; t < 16 && !holder; ++t) {
                    if (vbs[t] && known(vbs[t], v)) holder = vbs[t];
                }
                o.vtx_obj[e] = holder;
                o.vtx_handle[e] = holder ? mw_native::kKnownHandle : 0;
                (holder ? g_vtx_known : g_vtx_unknown).fetch_add(1, std::memory_order_relaxed);
            }
        }
        o.fetch_va = rd64(state + 0x120);
    }
    return kBuilt;
}

// The draw's objects and records, its targets' generations in `in`. `gnm_ctx`
// the YEBIS Gnm context the draw came through, `state` its state.
Why build(std::uint64_t gnm_ctx, std::uint64_t state, std::uint32_t index_count, std::uint64_t index_va, std::uint32_t index_type,
          GpuDrawInputs& in, GxDrawObjects& o, GxDrawRecords& rec) {
    if (!gnm_ctx || !state) return kNoState;
    const std::uint64_t ctx = gnm_ctx - kGnmInContext;
    // The vertex stage's arrays are Gnm's VS (2), the pixel stage's its PS (1).
    if (static_cast<std::int32_t>(rd32(ctx + kStageMap)) != 2 || static_cast<std::int32_t>(rd32(ctx + kStageMap + 16)) != 1) return kWrongStages;
    if (rd64(state + 0x160) || rd64(state + 0x168) || rd64(state + 0x170) || rd64(state + 0x178)) return kOtherStages;
    const std::uint64_t vs = rd64(state + 0x148), ps = rd64(state + 0x150);
    if (!vs || !ps) return kNoState;
    o = GxDrawObjects{};
    o.ctx = gnm_ctx;
    o.state = state;
    o.caller = 0x15fbc40;  // yebis_gnm_draw_index, as the trace names the draw's site
    o.middleware = mw_native::kYebis;
    o.call_flip = hle_video_flip_count();
    o.call_frame = hle_gnm_call_frame();
    o.shader[0] = vs;
    o.shader[4] = ps;
    o.geometry = true;
    o.count = index_count;
    o.instances = 1;
    o.indexed = index_va != 0;
    o.index_known = o.indexed;
    o.index_va = index_va;
    o.index_type = index_type;
    Why why = stage(ctx, state, 0, 2, 0, vs, 0x28, rec.stage[kGxRecordSet0], o);
    if (why == kBuilt) why = stage(ctx, state, 1, 1, 4, ps, 0x3c, rec.stage[kGxRecordPixel], o);
    if (why != kBuilt) return why;
    // The targets by their views' resources' generations (as a GX draw's: gx_view_extent_gen).
    for (int t = 0; t < 8; ++t) {
        const std::uint64_t rtv = rd64(ctx + kRtvs + 8ull * t);
        if (!rtv || !(in.color[t][0] || in.color[t][4])) continue;
        std::uint64_t gen = 0;
        std::uint32_t extent = 0;
        gx_yebis_view(rtv, nullptr, &extent, &gen);
        if (gen) {
            in.color_gen[t] = static_cast<std::uint32_t>(gen);
            if (extent) in.color_extent[t] = extent;
            g_rt_by_gen.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_rt_no_gen.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (const std::uint64_t dsv = rd64(ctx + kDsv)) {
        std::uint64_t gen = 0;
        std::uint32_t extent = 0;
        gx_yebis_view(dsv, nullptr, &extent, &gen);
        if (gen) {
            in.depth_gen = static_cast<std::uint32_t>(gen);
            if (extent) in.depth_extent = extent;
        }
    }
    return kBuilt;
}

// A draw with no records: not drawn, the first of each why logged.
std::atomic<std::uint32_t> g_said{0};
void not_drawn(Why why, std::uint64_t caller, std::uint32_t index_count) {
    const std::uint32_t bit = 1u << why;
    if (g_said.fetch_or(bit, std::memory_order_relaxed) & bit) return;
    host_log("yebis: a draw from 0x%llx (%u indices) not drawn: %s (the first of that why; counted on the exit line)",
             static_cast<ull>(caller), index_count, kWhyName[why]);
}

void report() {
    std::uint64_t total = 0;
    for (int w = 0; w < kWhys; ++w) total += g_why[w].load();
    if (!total) return;
    std::string why;
    for (int w = 1; w < kWhys; ++w)
        if (const std::uint64_t n = g_why[w].load()) appendf(why, " %s %llu;", kWhyName[w], static_cast<ull>(n));
    host_log("yebis: by identity (stage 7): %llu of %llu draws built as GX records (%llu drawn from them); not drawn (no records):%s",
             static_cast<ull>(g_why[kBuilt].load()), static_cast<ull>(total), static_cast<ull>(g_taken.load()),
             why.empty() ? " none" : why.c_str());
    host_log("yebis:   texture bindings by a view's id %llu, by their T#'s words %llu (a view's T# not its record's %llu); constant buffers "
             "as known memory %llu, not %llu; vertex records known %llu, not %llu; targets by generation %llu, without one %llu; context "
             "blocks %llu",
             static_cast<ull>(g_tex_by_id.load()), static_cast<ull>(g_tex_by_words.load()), static_cast<ull>(g_tex_differs.load()),
             static_cast<ull>(g_buf_known.load()), static_cast<ull>(g_buf_unknown.load()), static_cast<ull>(g_vtx_known.load()),
             static_cast<ull>(g_vtx_unknown.load()), static_cast<ull>(g_rt_by_gen.load()), static_cast<ull>(g_rt_no_gen.load()),
             static_cast<ull>(g_ctx_blocks.load()));
}
}  // namespace yebis_obj

// Stores a built YEBIS draw in the token slot at `id` (state 2, never fed to
// the pool), for the command processor's take (hle_gx_yebis_take). False when
// the slot is busy: the draw is not drawn.
bool yebis_store(std::uint64_t id, const GpuDrawInputs& in, const GxDrawObjects& o, GxRecordsPtr records) {
    NativeSlot& slot = native_slot(id);
    int free_state = 0;
    if (!slot.state.compare_exchange_strong(free_state, 1, std::memory_order_acquire)) return false;
    slot.id = id;
    slot.fed = false;
    slot.draw.in = in;
    slot.draw.objects = o;
    slot.draw.records = std::move(records);
    slot.draw.records_bytes = 0;
    slot.draw.packed.reset();
    slot.state.store(2, std::memory_order_release);
    g_native_slot_pending.add();
    return true;
}

// GX's colour eliminate pass (the flush runs it to prepare a colour target:
// CMASK/FMASK housekeeping the host has no equivalent for) is skipped; its
// calls and slices are counted. f: rdi ctx, rsi target, rdx resource, ecx
// first slice, r8d slices.
std::atomic<std::uint64_t> g_clear_calls{0}, g_clear_slices{0};
void clear_colour_cost(const std::uint64_t* f) {
    g_clear_calls.fetch_add(1, std::memory_order_relaxed);
    g_clear_slices.fetch_add(static_cast<std::uint32_t>(f[1]), std::memory_order_relaxed);
}

std::atomic<std::uint64_t> g_yebis_state_built{0}, g_yebis_state_missing{0};
std::uint64_t native_yebis(const std::uint64_t* f) {
    const std::uint64_t ctx = f[5];
    const std::uint32_t index_count = static_cast<std::uint32_t>(f[4]);
    const std::uint64_t index_va = f[3];
    const std::uint64_t cb = ctx ? rd64(ctx + 8) : 0;
    if (!cb) return 0;
    if (g_yebis_calls.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("yebis: draw from 0x%llx: %u indices at 0x%llx, command buffer 0x%llx", static_cast<ull>(bn(f[6])), index_count,
                 static_cast<ull>(index_va), static_cast<ull>(cb));
    }
    const std::uint64_t state = rd64(ctx + 0x28);
    if (g_yebis_inventory && state) yebis_inventory(state);
    // The method's own work, minus its packets, then the token in their place.
    if (!state) return 0;
    // Stage 7: the internal global table this draw writes, before the builders clear its flag.
    yebis_obj::note_global(state);
    const std::uint64_t t0 = ns_now();
    GpuDrawInputs flip{};
    const bool ok_a = build_yebis_inputs(state, flip, static_cast<std::uint32_t>(f[2]), static_cast<std::uint32_t>(f[1]));
    const std::uint64_t t1 = ns_now();
    bool built_here = false;
    yebis_bind::Work work;
    const bool ok_b = ok_a && yebis_run_builders(state, cb, rd64(ctx + 0x10), flip, &built_here, work);
    const std::uint64_t t2 = ns_now();
    g_yebis_ns_host.fetch_add(t1 - t0, std::memory_order_relaxed);
    g_yebis_ns_builders.fetch_add(t2 - t1, std::memory_order_relaxed);
    g_yebis_ns_n.fetch_add(1, std::memory_order_relaxed);
    if (!ok_b) {
        g_yebis_flip_failed.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // The rest of the draw's state from the wrapper's context state on this
    // command buffer (targets, blend, depth-stencil, viewport, scissors,
    // primitive, rasterizer): the draw reads nothing else.
    std::uint32_t index_type = 0;
    const bool state_built = wrapper_complete_inputs(cb, flip, &index_type);
    if (state_built) {
        flip.complete = true;
        g_yebis_state_built.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_yebis_state_missing.fetch_add(1, std::memory_order_relaxed);
    }
    // Stage 7: the draw as GX's records from YEBIS's own objects, in the
    // token's slot; the command processor draws it through GX's records path
    // (hle_gx_yebis_take). A draw they cannot express is not drawn: counted by
    // why (none in any run), the first of each why logged.
    yebis_obj::Why ob_why = yebis_obj::kIncomplete;
    GxDrawObjects ob{};
    GxRecordsPtr ob_records;
    if (built_here && state_built) {
        ob_records = new_records();
        ob_why = yebis_obj::build(ctx, state, index_count, index_va, index_type, flip, ob, *ob_records);
        // Its state as descriptions, from the words the wrapper's setters wrote.
        if (ob_why == yebis_obj::kBuilt) ids_from_words(flip, kGxFromYebis, ob);
    }
    // A plugin's on_draw (host/draw_hooks.h): a dropped draw writes no token,
    // and the post-draw below runs as for one drawn.
    bool dropped = false;
    if (ob_why == yebis_obj::kBuilt && draw_hooks::on()) [[unlikely]] {
        draw_hooks::Edits edits;
        if (offer_middleware_draw(BB_DRAW_FROM_YEBIS, ob, &edits)) {
            if (edits.drop) {
                dropped = true;
                draw_hooks::count_dropped(draw_hooks::kYebis);
            } else {
                apply_draw_edits(edits, draw_hooks::kYebis, ob, flip);
            }
        }
    }
    if (ob_why == yebis_obj::kBuilt && !dropped) {
        const std::uint64_t fid = write_native_token(cb - 0x10, kGxYebisMagic);
        if (!fid) {
            g_yebis_unwritten.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        if (!yebis_store(fid, flip, ob, std::move(ob_records))) ob_why = yebis_obj::kSlotBusy;
        g_yebis_tokens.fetch_add(1, std::memory_order_relaxed);
    }
    if (!dropped) {
        yebis_obj::g_why[ob_why].fetch_add(1, std::memory_order_relaxed);
        if (ob_why != yebis_obj::kBuilt) yebis_obj::not_drawn(ob_why, bn(f[6]), index_count);
    }
    g_yebis_flipped.fetch_add(1, std::memory_order_relaxed);
    // The post-draw clears one byte of state and increments the draw
    // engine's counter - the other half of the ring bracket, so it goes
    // when that does and the two counters stay level.
    if (built_here) {
        *reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(state + 0xa14)) = 0;
    } else {
        const std::uint64_t tc = ns_now();
        yebis_call(kYebisPost, state, cb);
        g_yebis_ns_call[5].fetch_add(ns_now() - tc, std::memory_order_relaxed);
    }
    return 1;  // the method does not run
}

// The Scaleform HAL's draws as draw tokens built from HAL
// objects. The PS4 HAL (vtable at BN
// 0x55ba060) draws through three methods - 0x73e670 (indexed), 0x73e6b0
// (instanced) and 0x73e640 (non-indexed) - each of which flushes the Gnm
// wrapper's resource tables (0x1498ee0) and emits the draw packet. Everything
// those two write is in HAL objects when the method is entered:
//   - the shader pair in the ShaderInterface (HAL+0x2b828): +0x1158 the VS
//     wrapper {+8 Gnm shader, +0x118 fetch shader, +0x128 modifier, +0x2a
//     layout}, +0x1168 the PS wrapper {+8 Gnm shader, +0x2a layout}; the
//     wrapper's builder (HAL+0x2ca30, +0x2c8) holds the same at +0xc088/+0xc080
//     with the layouts at +0xc168/+0xc160;
//   - the stage resource tables: the uniform block (0x73f930 copies the dirty
//     range into the command buffer and appends its V# at constant-buffer slot
//     0), the textures (each texture object appends its T# and S#), the mesh's
//     vertex V#s (0x73e2f0 through 0x149a920, vertex-buffer slot 0..) are all
//     records in the builder's per-stage arrays (+0x70 + stage * 0x1800: the
//     pixel stage at +0x1870, the vertex stage at +0x3070), placed at the
//     table index the shader's layout gives each slot. The flush copies the
//     layout's first byte of dwords from there and hands the copy's address
//     (and sub-table addresses at the layout's u16 offsets) to the user-data
//     SGPRs the layout names; the token copies the same dwords into the host
//     ring and names the same SGPRs;
//   - blend: HAL+0x224 the mode, +0x228/+0x229 sourceAc/forceAc (0x495d30),
//     which 0x73e0d0 turns into CB_BLEND0_CONTROL from the mode table at
//     0x54dca20 (24 bytes a mode: func, src factor, dst factor, alpha func,
//     alpha src, alpha dst as indices into 0x4b562d0 / 0x2fc6a90);
//   - depth-stencil: HAL+0x108 the mode, +0x214 the stencil reference, which
//     0x73de50 turns into DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK
//     and CB_TARGET_MASK from the mode table at 0x54dcc00 (9 dwords a mode:
//     depth test, depth write off, stencil, colour write, depth func, stencil
//     func, three stencil ops as indices into 0x2fc6a60 / 0x4b562c0);
//   - the render target: the top of the HAL's target stack (HAL+0x1c0, 0x320
//     bytes an entry, count at +0x1c8) is an object whose +0x18 holds the PS4
//     buffer {+0x20 Gnm::RenderTarget, +0x28 Gnm::DepthRenderTarget}, which
//     0x73da50 binds at slot 0;
//   - the viewport: the view rectangle (HAL+0x1194 {l, t, r, b}, or the
//     viewport {x, y, w, h} at +0x1170 when HAL flag 0x10 is set), which
//     0x73d930 passes to setupScreenViewport (0x1496f60: viewport 0, the
//     screen scissor, PA_CL_VTE_CNTL 0x43f);
//   - the raster mode (HAL+0x21c: 0 solid, 1 wireframe, 2 points), which
//     0x73e210 writes as PA_SU_SC_MODE_CNTL;
//   - the geometry: BeginScene (0x73d780) sets triangle lists, 16-bit indices
//     and VGT_INDX_OFFSET 0; the mesh bind sets INDEX_BASE (0x14752c0, hooked
//     here for the buffer the HAL bound) and the draw gives the index offset
//     and count; an instanced draw gives its instance count (0x73e610 wrote it
//     as NUM_INSTANCES).
// The hook writes the token and returns: no flush, no draw packet, the CP
// draws from the token.
// BBHOST_SF_UNIFORMS=0: a Scaleform draw's uniform block is read where the
// game left it, when the command processor and the GPU get to the draw. By
// default the token takes it at the call - the game writes the next frame's
// uniforms at the same addresses, and a draw recorded a frame late read them
// (the inventory menu collapsing for a frame).
const bool g_sf_uniforms = [] {
    const char* e = std::getenv("BBHOST_SF_UNIFORMS");
    return !(e && e[0] == '0');
}();
std::atomic<std::uint64_t> g_sf_uniforms_placed{0};
constexpr std::uint64_t kSfDsModes = 0x54dcc00, kSfBlendModes = 0x54dca20, kSfCmpFuncs = 0x2fc6a60, kSfBlendFactors = 0x2fc6a90;
constexpr std::uint64_t kSfStencilOps = 0x4b562c0, kSfBlendFuncs = 0x4b562d0;
constexpr std::uint32_t kSfDsModeCount = 8, kSfBlendModeCount = 0x14;
constexpr std::uint64_t kSfHalDraw = 0x73e670, kSfHalDrawInstanced = 0x73e6b0, kSfHalDrawAuto = 0x73e640;

struct SfTablePtr {
    std::uint8_t ud;
    std::uint32_t off;  // dwords into the stage's table
};
struct SfStage {
    std::vector<std::uint32_t> table;  // the layout's dwords of the builder's stage array
    SfTablePtr ptrs[7];
    int nptrs = 0;
    std::uint32_t named = 0;  // user-data slots the token sets (tables and values)
    std::uint32_t direct = 0;  // slots the layout routes to SGPRs directly (bit 15), which the arrays do not hold
    // The shader's own data (the uniform block: per-quad transforms, colours)
    // as it was at the call, and where its V# went: user-data slot `ud` when
    // direct, else table dword `ud`. Placed beside the tables when the CP
    // walks the token, and the V# pointed at it (BBHOST_SF_UNIFORMS).
    std::vector<std::uint32_t> uniforms;
    int uniform_ud = -1;
    bool uniform_direct = false;
};
struct ScaleformDraw {
    GpuDrawInputs in;
    GxDrawObjects obj;
    SfStage stage[2];  // [0] the vertex stage, [1] the pixel stage
    std::uint64_t hal = 0, builder = 0;
    std::uint32_t blend_mode = 0, ds_mode = 0, raster_mode = 0;
    std::uint32_t hal_flags = 0, vp_flags = 0;
    std::int32_t rect[4] = {};
    std::int8_t uniform_slot[2] = {-1, -1};  // S7.4: the record slot of each stage's uniform block (-1: none)
};
// The wrapper's context state on a command buffer this thread writes, as its
// setters were called.
struct WrapperState {
    std::uint64_t cb = 0;
    std::uint32_t user[8][16] = {};
    std::uint16_t set[8] = {};
    std::uint32_t set_flip[8][16] = {};  // the flip each slot was last set at (diagnostics; 0: never)
    std::uint32_t created_flip = 0;
    std::uint64_t vs_gnm = 0, ps_gnm = 0;
    std::uint32_t vs_mod = 0;
    std::uint32_t rt[8][11] = {};
    std::uint8_t rt_set = 0;
    std::uint32_t dsv[12] = {};  // words 0..7, depth view, HTILE base, HTILE surface, depth info
    bool dsv_set = false;
    float vport[6] = {};
    std::uint32_t screen_scissor[2] = {}, vport_scissor[2] = {}, vte = 0, sc_mode = 0;
    std::uint32_t blend[8] = {}, target_mask = 0, ds_control = 0, stencil_control = 0, stencil_ref = 0;
    std::uint32_t prim = 0, instances = 1, index_size = 0, indx_offset = 0;
    std::uint32_t clip = 0, su_sc_mode = 0, stages = 0, color_control = 0, render_control = 0, stencil_clear = 0;
    std::uint64_t index_base = 0;
    std::uint64_t cs_gnm = 0, indirect_base = 0;
};
// Per command buffer, not per thread: a buffer's setters and its emitter can
// run on different threads (YEBIS's compute passes wrote user data on one and
// dispatched on another, and the token missed those slots). One writer at a
// time per buffer is the wrapper's own rule; the lock covers the lookup and
// the few dwords a setter writes.
std::mutex g_ws_mu;
std::unordered_map<std::uint64_t, WrapperState> g_ws;  // every buffer seen (a few dozen contexts)
WrapperState* wrapper_state_of_locked(std::uint64_t cb) {
    const auto it = g_ws.find(cb);
    return it == g_ws.end() ? nullptr : &it->second;
}
WrapperState& wrapper_state_locked(std::uint64_t cb) {
    if (WrapperState* w = wrapper_state_of_locked(cb)) return *w;
    if (g_ws.size() > 4096) g_ws.clear();
    WrapperState& w = g_ws[cb];
    w.cb = cb;
    w.created_flip = static_cast<std::uint32_t>(hle_video_flip_count());
    return w;
}
// A copy of the buffer's state for a reader (a token being built).
bool wrapper_state_copy(std::uint64_t cb, WrapperState& out) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    const WrapperState* w = wrapper_state_of_locked(cb);
    if (!w) return false;
    out = *w;
    return true;
}
std::uint64_t sf_index_base(std::uint64_t cb) {
    WrapperState w;
    return wrapper_state_copy(cb, w) ? w.index_base : 0;
}
// BBHOST_GX_UD_TRACE=1 (checks): where each compute user-data write lands.
const bool g_ud_trace = [] {
    const char* e = std::getenv("BBHOST_GX_UD_TRACE");
    return e && e[0] == '1';
}();
void ud_trace(const char* what, std::uint64_t cb, std::uint32_t stage, std::uint32_t sgpr, std::uint32_t count) {
    if (!g_ud_trace || stage != 0) return;
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1, std::memory_order_relaxed) < 40) {
        host_log("ud-trace: %s cb 0x%llx stage %u s[%u] x%u", what, static_cast<ull>(cb), stage, sgpr, count);
    }
}
// The compute stage's user data is not a property of one command buffer: the
// resource builder mirrors some of it to the asynchronous compute queue's
// buffer (0x149a920 writes `builder + 0x68` when the slot asks for it), and
// the command processor keeps one register image per thread over both. So a
// dispatch takes the compute stage from a per-thread image in call order, the
// way the register file has it, and the other stages from the buffer.
struct ComputeUserData {
    std::uint32_t user[16] = {};
    std::uint16_t set = 0;
};
thread_local ComputeUserData t_cs_user;
void note_user_data(std::uint64_t cb, std::uint32_t stage, std::uint32_t sgpr, std::uint64_t data, std::uint32_t count) {
    ud_trace("data", cb, stage, sgpr, count);
    if (stage >= 8 || sgpr >= 16 || !count || count > 16 || sgpr + count > 16 || !data) return;
    std::uint32_t words[16];
    if (!safe_read(data, words, static_cast<std::size_t>(count) * 4)) return;
    if (stage == 0) {
        std::memcpy(t_cs_user.user + sgpr, words, static_cast<std::size_t>(count) * 4);
        t_cs_user.set |= static_cast<std::uint16_t>(((1u << count) - 1) << sgpr);
    }
    std::lock_guard<std::mutex> lk(g_ws_mu);
    WrapperState& w = wrapper_state_locked(cb);
    std::memcpy(w.user[stage] + sgpr, words, static_cast<std::size_t>(count) * 4);
    w.set[stage] |= static_cast<std::uint16_t>(((1u << count) - 1) << sgpr);
    for (std::uint32_t k = 0; k < count; ++k) w.set_flip[stage][sgpr + k] = static_cast<std::uint32_t>(hle_video_flip_count()) | 1u;
}
void note_user_value(std::uint64_t cb, std::uint32_t stage, std::uint32_t sgpr, std::uint64_t value, std::uint32_t count) {
    ud_trace("value", cb, stage, sgpr, count);
    if (stage >= 8 || sgpr >= 16 || sgpr + count > 16) return;
    if (stage == 0) {
        t_cs_user.user[sgpr] = static_cast<std::uint32_t>(value);
        if (count == 2) t_cs_user.user[sgpr + 1] = static_cast<std::uint32_t>(value >> 32);
        t_cs_user.set |= static_cast<std::uint16_t>(((1u << count) - 1) << sgpr);
    }
    std::lock_guard<std::mutex> lk(g_ws_mu);
    WrapperState& w = wrapper_state_locked(cb);
    w.user[stage][sgpr] = static_cast<std::uint32_t>(value);
    if (count == 2) w.user[stage][sgpr + 1] = static_cast<std::uint32_t>(value >> 32);
    w.set[stage] |= static_cast<std::uint16_t>(((1u << count) - 1) << sgpr);
    for (std::uint32_t k = 0; k < count; ++k) w.set_flip[stage][sgpr + k] = static_cast<std::uint32_t>(hle_video_flip_count()) | 1u;
}

// With no draw reading the context register file, the packets
// the wrapper's state setters write are dead: nothing on the host reads
// SET_CONTEXT_REG or SET_UCONFIG_REG, the graphics stages' SET_SH_REG, or the
// index and instance packets any more (every draw is a token carrying its own
// state). The hooks record the state and then return without writing the
// packet. What is *not* suppressed: the compute stage's user data (stage 0,
// whichever writer sets it), the compute program and SET_BASE, which go with
// the compute stage's packets (g_cs_packets_dead).
// BBHOST_GX_SKIP_STATE_PACKETS=0 writes them anyway (nothing reads them).
const bool g_skip_state_packets = [] {
    const char* e = std::getenv("BBHOST_GX_SKIP_STATE_PACKETS");
    return !(e && e[0] == '0');
}();
std::atomic<std::uint64_t> g_state_packets_skipped[kKinds] = {};
// The Gnm packet writers whose packets nothing reads any more - the command
// processor's census found them: the ACQUIRE_MEM cache flushes the host's own
// barriers replace, the context registers no draw reads, Gnm's shader
// prefetch and prepareFlip's room for the
// system's flip packets. They are ours, on the decomp list
// (decomp/gx/dead_packets.cpp, which has their table), and
// BBHOST_CP_DEAD_PACKETS says what the twenty dead ones write
// (hle_gx_trace_arm): 1 (the default) nothing - the write pointer back as the
// packet's address, which no caller reads; 2 nothing and an address no caller
// can follow (0xdead000000000000, non-canonical: a caller that used it would
// fault on the spot); 0 the game's packets. The context-register writers write
// nothing only while the register file is not kept (skip_state_packets): a
// shadow or packet-path mode reads them. prepareFlip's reservation writes the
// game's NOP whatever the mode (the flips' pacing, render/cporder 6e70f0e).
// BBHOST_CP_DEAD_KEEP=<i,j,...> (a bisection aid) keeps the writers at those
// places in the table writing; BBHOST_DECOMP_OFF=<name> keeps the game's code.
//
// BBHOST_GX_DEAD_WRITERS=1 hooks the game's versions instead (the 8.3(g)
// measurement: a prologue hook costs several times what the packet does - two
// soaks with them on were no better than two without, their p95 16.4 and 16.7
// ms against 14.0 and 15.8); with it, and with the census below, the decomp
// leaves the game's in place.
const bool g_dead_writers = [] {
    const char* e = std::getenv("BBHOST_GX_DEAD_WRITERS");
    return e && e[0] == '1';
}();
const int g_dead_packets = [] {
    const char* e = std::getenv("BBHOST_CP_DEAD_PACKETS");
    return e && e[0] ? std::atoi(e) : 1;
}();
constexpr std::size_t kDeadWriterCount = kGnmDeadWriterCount;
std::atomic<std::uint64_t> g_dead_calls[kDeadWriterCount] = {};

// BBHOST_CP_WRITERS=1 (census, off by default): who calls the Gnm writers of
// the packets the command processor walks without drawing from them - the
// labels and waits, the cache actions, the embedded data, the occlusion
// queries, the shader prefetch and the dead context-register writers above -
// by return address. A prologue hook on each, so only for the census (tens of
// millions of calls a tour); with it the dead writers are not patched, so the
// census sees what the game writes.
struct CensusWriter {
    std::uint64_t va;
    std::uint8_t n;
    std::uint8_t bytes[20];
    const char* what;
};
const CensusWriter kCensusWriters[] = {
    {0x14778f0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50}, "EVENT_WRITE_EOP"},
    {0x1477b30, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50}, "WAIT_REG_MEM"},
    {0x1478320, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xce}, "EVENT_WRITE_EOS"},
    {0x14760c0, 14, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xd7}, "embedded data"},
    {0x1477660, 16, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x53, 0x50, 0x49, 0x89, 0xd6, 0x41, 0x89, 0xf7}, "occlusion query"},
    {0x2ab9850, 15, {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x10}, "gx_context_apply_pending_flags"},
};
constexpr std::size_t kCensusWriterCount = sizeof(kCensusWriters) / sizeof(kCensusWriters[0]);
const bool g_cp_writers = [] {
    const char* e = std::getenv("BBHOST_CP_WRITERS");
    return e && e[0] == '1';
}();
// [writer] -> caller -> calls; the dead writers follow the census writers.
std::mutex g_cp_writers_mu;
std::map<std::uint64_t, std::uint64_t> g_cp_writer_callers[kCensusWriterCount + kDeadWriterCount];
std::atomic<std::uint64_t> g_cp_writer_calls[kCensusWriterCount + kDeadWriterCount] = {};
constexpr std::uint64_t kCensusIdBase = kKinds + kDeadWriterCount;  // hook ids past the dead writers'
const char* cp_writer_name(std::size_t i) { return i < kCensusWriterCount ? kCensusWriters[i].what : gnm_dead_writer(i - kCensusWriterCount).what; }
// The dwords each setter writes, for the report (the packet plus its marker).
std::uint8_t state_packet_dwords(Kind id) {
    switch (id) {
        case kSetVs: return 29;
        case kSetPs: return 40;
        case kSetRt: return 15;
        case kSetDsv: return 24;
        case kSetViewport: return 12;
        case kSetScreenScissor: case kSetVportScissor: return 4;
        case kUd4a: case kUd4b: return 8;
        case kUd8: return 12;
        case kUd1: return 3;
        case kUdPtr: return 4;
        case kSetUserData: return 6;
        case kSetIndexBuffer: return 3;
        case kSetNumInstances: case kSetIndexSize: return 2;
        case kSetCs: case kSetCsQueue: return 25;
        case kSetBase: return 4;
        case kCsUd4: case kCsUdN: return 8;
        case kCsUd8: case kCsUd8b: return 12;
        case kCsUd1: return 5;
        case kCsUdPtr: return 6;
        default: return 3;
    }
}
// The state packets go: nothing reads the register file they write.
bool skip_state_packets() { return g_skip_state_packets; }

// The compute stage's packets - its program, its user data and the indirect
// arguments' base - go too when every dispatch is a token and the dead
// packets are on (hle_gx_trace_arm sets it): the tokens carry all three, from
// the hooks' records, and a dispatch that falls back to its packet writes
// their image before it (write_cs_image).
bool g_cs_packets_dead = false;
std::atomic<std::uint64_t> g_cs_images{0}, g_cs_images_failed{0};

// True when this setter's packet is dead: the host reads none of it.
bool suppressible(Kind id, std::uint32_t stage) {
    switch (id) {
        // The compute stage's user data and program stay: the dispatches read them.
        case kUd4a: case kUd8: case kUd4b: case kUd1: case kUdPtr: case kSetUserData:
            return stage != 0;
        case kSetVs: case kSetPs: case kSetRt: case kSetDsv: case kSetViewport: case kSetScreenScissor:
        case kSetVte: case kSetScMode: case kSetBlend: case kSetTargetMask: case kSetDsControl:
        case kSetStencilControl: case kSetStencilRef: case kSetPrimType: case kSetNumInstances:
        case kSetIndexSize: case kSetClip: case kSetPrimSetup: case kSetStages: case kSetColorControl:
        case kSetRenderControl: case kSetStencilClear: case kSetVportScissor: case kSetIndxOffset:
        case kSetIndexBuffer:
            return true;
        default:
            return false;
    }
}

// A setter's call: f[5] rdi (the command buffer), f[4] rsi, f[3] rdx, f[2] rcx, f[1] r8, f[0] r9, f[7..] stack.
// Returns 1 when the packet is suppressed (the guest's setter does not run).
std::uint64_t wrapper_note(Kind id, const std::uint64_t* f) {
    const std::uint64_t cb = f[5];
    if (!cb) return 0;
    const auto u32 = [&](int i) { return static_cast<std::uint32_t>(f[i]); };
    // A compute-stage packet not written: the setter returns what the game's
    // returns on success - SetCsShader the Gnm driver's 0, the others the
    // write pointer (their packet's address) - though no caller reads it.
    const auto suppress_cs = [&]() -> std::uint64_t {
        if (!g_cs_packets_dead) return 0;
        g_state_packets_skipped[id].fetch_add(1, std::memory_order_relaxed);
        const_cast<std::uint64_t*>(f)[-1] = id == kSetCs || id == kSetCsQueue ? 0 : rd64(cb + 0x10);
        return 1;
    };
    const auto suppress = [&](std::uint32_t stage) -> std::uint64_t {
        if (stage == 0 && (id == kUd4a || id == kUd8 || id == kUd4b || id == kUd1 || id == kUdPtr || id == kSetUserData)) return suppress_cs();
        if (!skip_state_packets() || !suppressible(id, stage)) return 0;
        g_state_packets_skipped[id].fetch_add(1, std::memory_order_relaxed);
        return 1;
    };
    switch (id) {
        case kUd4a: case kUd4b: note_user_data(cb, u32(4), u32(3), f[2], 4); return suppress(u32(4));
        case kUd8: note_user_data(cb, u32(4), u32(3), f[2], 8); return suppress(u32(4));
        case kUd1: note_user_value(cb, u32(4), u32(3), f[2], 1); return suppress(u32(4));
        case kUdPtr: note_user_value(cb, u32(4), u32(3), f[2], 2); return suppress(u32(4));
        case kSetUserData: note_user_data(cb, u32(4), u32(3), f[2], u32(1)); return suppress(u32(4));
        // The compute-typed writers: (cb, sgpr, ...) for stage 0.
        case kCsUdN: note_user_data(cb, 0, u32(4), f[3], u32(2)); return suppress_cs();
        case kCsUd8: note_user_data(cb, 0, u32(4), f[3], 4); return suppress_cs();
        case kCsUd4: note_user_data(cb, 0, u32(4), f[3], 4); return suppress_cs();
        case kCsUd1: note_user_value(cb, 0, u32(4), f[3], 1); return suppress_cs();
        case kCsUdPtr: note_user_value(cb, 0, u32(4), f[3], 2); return suppress_cs();
        case kCsUd8b: note_user_data(cb, 0, u32(4), f[3], 8); return suppress_cs();
        default: break;
    }
    // The state setters: the guest reads below happen before the lock.
    std::uint32_t rt[11] = {};
    std::uint32_t dsv[12] = {};
    float scale[3] = {}, offset[3] = {};
    bool read_ok = true;
    if (id == kSetRt) read_ok = f[3] && safe_read(f[3], rt, sizeof(rt));
    if (id == kSetDsv && f[4]) {
        read_ok = safe_read(f[4], dsv, 32);
        if (read_ok) {
            dsv[8] = rd32(f[4] + 0x20);
            dsv[9] = rd32(f[4] + 0x24);
            dsv[10] = rd32(f[4] + 0x28);
            dsv[11] = rd32(f[4] + 0x2c);
        }
    }
    if (id == kSetViewport) {
        // Only viewport 0 is recorded; the others still write their packet.
        if (u32(4) != 0 || !f[3] || !f[2]) return 0;
        if (!safe_read(f[3], scale, sizeof(scale)) || !safe_read(f[2], offset, sizeof(offset))) return 0;
    }
    std::lock_guard<std::mutex> lk(g_ws_mu);
    const auto wrapper_state = [&](std::uint64_t c) -> WrapperState& { return wrapper_state_locked(c); };
    switch (id) {
        case kSetVs: {
            WrapperState& w = wrapper_state(cb);
            w.vs_gnm = f[4] ? f[4] - 8 : 0;
            w.vs_mod = u32(3);
            break;
        }
        case kSetPs: wrapper_state(cb).ps_gnm = f[4] ? f[4] - 8 : 0; break;
        case kSetRt: {
            const std::uint32_t slot = u32(4);
            if (slot >= 8) return 0;
            WrapperState& w = wrapper_state(cb);
            if (read_ok) {
                std::memcpy(w.rt[slot], rt, sizeof(rt));
                w.rt_set |= static_cast<std::uint8_t>(1u << slot);
            } else {
                std::memset(w.rt[slot], 0, sizeof(w.rt[slot]));
                w.rt_set &= static_cast<std::uint8_t>(~(1u << slot));
            }
            break;
        }
        case kSetDsv: {
            WrapperState& w = wrapper_state(cb);
            std::memset(w.dsv, 0, sizeof(w.dsv));
            w.dsv_set = f[4] && read_ok;
            if (w.dsv_set) std::memcpy(w.dsv, dsv, sizeof(dsv));
            break;
        }
        case kSetViewport: {
            WrapperState& w = wrapper_state(cb);
            for (int i = 0; i < 3; ++i) {
                w.vport[2 * i] = scale[i];
                w.vport[2 * i + 1] = offset[i];
            }
            break;
        }
        case kSetScreenScissor: {
            WrapperState& w = wrapper_state(cb);
            w.screen_scissor[0] = (u32(3) << 16) | (u32(4) & 0xffff);
            w.screen_scissor[1] = (u32(1) << 16) | (u32(2) & 0xffff);
            break;
        }
        case kSetVte: wrapper_state(cb).vte = u32(4) & 0xf3f; break;
        case kSetScMode: wrapper_state(cb).sc_mode = (u32(4) & 1) | ((u32(3) & 1) << 1); break;
        case kSetBlend: if (u32(4) < 8) wrapper_state(cb).blend[u32(4)] = u32(3) & 0xffff1fff; break;
        case kSetTargetMask: wrapper_state(cb).target_mask = u32(4); break;
        case kSetDsControl: wrapper_state(cb).ds_control = u32(4) & 0xc07007ff; break;
        case kSetStencilControl: wrapper_state(cb).stencil_control = u32(4) & 0xffffff; break;
        case kSetStencilRef: wrapper_state(cb).stencil_ref = u32(4); break;
        case kSetPrimType: wrapper_state(cb).prim = u32(4) & 0x3f; break;
        case kSetNumInstances: wrapper_state(cb).instances = u32(4); break;
        case kSetIndexSize: wrapper_state(cb).index_size = u32(4); break;
        case kSetClip: wrapper_state(cb).clip = u32(4) & 0xf7fe03f; break;
        case kSetPrimSetup: wrapper_state(cb).su_sc_mode = u32(4) & 0x393fff; break;
        case kSetStages: wrapper_state(cb).stages = u32(4); break;
        case kSetColorControl: wrapper_state(cb).color_control = ((u32(4) << 4) & 0x70) | ((u32(3) << 16) & 0xff0000); break;
        case kSetRenderControl: wrapper_state(cb).render_control = u32(4) & 0xfff; break;
        case kSetStencilClear: wrapper_state(cb).stencil_clear = u32(4); break;
        case kSetVportScissor: {
            if (u32(4) != 0) break;
            WrapperState& w = wrapper_state(cb);
            w.vport_scissor[0] = (u32(7) == 0 ? 0x80000000u : 0u) | ((u32(2) << 16) & 0x7fff0000) | (u32(3) & 0x7fff);
            w.vport_scissor[1] = ((u32(0) << 16) & 0x7fff0000) | (u32(1) & 0x7fff);
            break;
        }
        case kSetIndxOffset: wrapper_state(cb).indx_offset = u32(4); break;
        case kSetCs: case kSetCsQueue: wrapper_state(cb).cs_gnm = f[4] ? f[4] - 8 : 0; return suppress_cs();
        case kSetBase: wrapper_state(cb).indirect_base = f[4] & ~7ull; return suppress_cs();
        case kSetIndexBuffer: wrapper_state(cb).index_base = f[4]; break;
        default: break;
    }
    return suppress(1);  // not a user-data write: the stage does not matter
}

std::mutex g_sf_mu;
std::unordered_map<std::uint64_t, ScaleformDraw> g_sf_draws;  // by token id, until the CP walks the token
enum SfRefusal { kSfRefNoBuilder, kSfRefNoPair, kSfRefPairDiffers, kSfRefLayout, kSfRefTable, kSfRefMode, kSfRefNoTarget, kSfRefNoIndexBuffer, kSfRefusals };
const char* const kSfRefusalName[kSfRefusals] = {"no builder", "no shader pair", "pair differs from the builder's", "layout slot out of range",
                                                  "table unreadable", "mode out of range", "no render target", "no index buffer"};
std::atomic<std::uint64_t> g_sf_calls[3] = {}, g_sf_tokens{0}, g_sf_unwritten{0}, g_sf_refused[kSfRefusals] = {}, g_sf_unmatched{0}, g_sf_drawn{0},
    g_sf_placed_failed{0}, g_sf_direct_layouts{0}, g_sf_no_viewport{0};
std::set<std::uint64_t> g_sf_layouts_seen;  // under g_sf_mu

// Stage 7's S7.4 (host/mw_native.h): a Scaleform HAL draw as
// GX's records, built at the call on the render thread from what
// build_scaleform_draw read - its shaders' input-usage tables in GX's dialect
// (Gnm shader objects as YEBIS's: S7.1's conversion), each slot's words from
// the layout's place in the builder's stage array or the SGPRs the wrapper
// wrote, the shader's own uniform block (Gnm's constant-buffer slot 15, kept
// in record slot 13: GX's records hold 14) placed in GX's tables ring when the
// command processor takes it, the vertex buffers by their words through the
// buffer shadow's mirror of Scaleform's mesh cache as before (or, with
// BBHOST_SF_KNOWN_VERTEX=1, as memory whose bytes are known: written on the CPU
// before the draw, reused after its fence). Nothing of Scaleform's is touched:
// no hook beyond the HAL draw's own, nothing on another thread.
namespace sf_obj {
enum Why : int { kBuilt, kNoPair, kVsTable, kPsTable, kRw, kCbTable, kCbSlot, kUniform, kCbOther, kSlotBusy, kWhys };
const char* const kWhyName[kWhys] = {"built", "no shader pair", "the VS's table refused", "the PS's table refused",
                                     "a read-write resource", "a constant-buffer table holding slot 15",
                                     "a constant-buffer slot 13 or 14 in use", "the uniform block not taken",
                                     "a constant buffer other than the uniform block", "its token's slot busy"};
std::atomic<std::uint64_t> g_why[kWhys] = {}, g_taken{0}, g_placed{0}, g_place_failed{0}, g_unmatched{0};
std::atomic<std::uint64_t> g_tex_by_id{0}, g_tex_by_words{0}, g_rt_by_gen{0}, g_rt_no_gen{0}, g_ds_by_gen{0}, g_ds_no_gen{0};
constexpr int kUniformSlot = 13;  // Gnm's slot 15 (a shader's embedded block) in GX's 14-slot records

Why stage(ScaleformDraw& d, int k, std::uint64_t obj, std::uint64_t layout, GxStageRecords& s, GxDrawObjects& o) {
    const yebis_obj::Xlat& x = yebis_obj::xlat(obj, obj + (k ? 0x3c : 0x28), (rd32(obj) >> 24) & 0xff);
    if (!x.ok) return k ? kPsTable : kVsTable;
    if (x.c.tables & gnm_usage::kTableRw) return kRw;
    gnm_usage::Converted c = x.c;
    for (std::uint32_t i = 0; i < c.ndesc; ++i) {
        const std::uint32_t type = c.desc[i] & 0xff, slot = (c.desc[i] >> 16) & 0xff;
        if (type == 0x2 || type == 0x3 || type == 0xf || type == 0x10) return kRw;
        if ((type == 0x5 || type == 0x12) && slot == 15)  // the embedded block: record slot 13
            c.desc[i] = (c.desc[i] & 0xff00ffffu) | static_cast<std::uint32_t>(kUniformSlot) << 16;
    }
    if ((c.tables & gnm_usage::kTableConstBuffer) && ((c.mask[2] >> (16 + 15)) & 1)) return kCbTable;
    if ((c.mask[2] >> (16 + 15)) & 1) c.mask[2] = (c.mask[2] & ~(1ull << (16 + 15))) | 1ull << (16 + kUniformSlot);
    const auto u16 = [&](int off) { return rd32(layout + static_cast<std::uint64_t>(off)) & 0xffff; };
    const std::vector<std::uint32_t>& table = d.stage[k].table;
    const std::uint32_t* user = k ? d.in.ps_user : d.in.vs_user;
    // A slot's words: the layout's dword in the stage array, or (bit 15) its SGPRs.
    const auto words = [&](std::uint32_t e, std::uint32_t n) -> const std::uint32_t* {
        if (e == 0xffff) return nullptr;
        const std::uint32_t at = e & 0x3fff;
        if (e & 0x8000) return at + n <= 16 ? user + at : nullptr;
        return at + n <= table.size() ? table.data() + at : nullptr;
    };
    s.ndesc = c.ndesc;
    std::memcpy(s.desc, c.desc, 4ull * c.ndesc);
    s.desc_fp = gnm_usage::fingerprint(c);
    s.mask[0] = c.mask[0];
    s.mask[1] = c.mask[1];
    s.mask[2] = c.mask[2];
    s.cb_hashed = s.cb_proofed = 0;
    s.obj_tex_set = 0;
    s.obj_smp_set = s.obj_cb_set = s.obj_smp_default = 0;
    s.has_ctx_block = false;
    s.compute = false;
    s.cs_smp_set = 0;
    for (int t = 0; t < 32; ++t) {
        if (const std::uint32_t* w = words(u16(0x22 + 2 * t), 8)) {
            std::memcpy(s.obj_tex + 32 * t, w, 32);
            s.obj_tex_set |= 1ull << t;
            // A plane Scaleform made (Texture::Initialize) by its view's id while the T# is the one it was made with;
            // a T# over a live GX texture (the game's own) by the id its first binding made; others by their words.
            const std::uint64_t base = (static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32)) << 8;
            s.obj_tex_id[t] = gx_scaleform_view_id(base, w);
            (s.obj_tex_id[t] ? g_tex_by_id : g_tex_by_words).fetch_add(1, std::memory_order_relaxed);
            s.mask[0] |= 1ull << t;
        }
    }
    for (int t = 0; t < 16; ++t) {
        if (const std::uint32_t* w = words(u16(0x62 + 2 * t), 4)) {
            std::memcpy(s.obj_smp + 32 * t, w, 16);
            std::memset(s.obj_smp + 32 * t + 16, 0, 16);
            s.obj_smp_set |= 1u << t;
            s.mask[2] |= 1ull << t;
        }
    }
    const SfStage& st = d.stage[k];
    for (int t = 0; t < 15; ++t) {
        const std::uint32_t e = u16(0x82 + 2 * t);
        const std::uint32_t* w = words(e, 4);
        if (!w) continue;
        if (t >= kUniformSlot) return kCbSlot;
        std::memcpy(s.obj_cb + 16 * t, w, 16);
        s.obj_cb_set |= 1u << t;
        s.cb_home[t] = 0;
        s.mask[2] |= 1ull << (16 + t);
        // The uniform block (the census: Scaleform's constant buffers are its shaders' uniform blocks, routed to
        // SGPRs): its bytes as they were at the call, placed in GX's ring by the CP (hle_gx_scaleform_take).
        if (!st.uniforms.empty() && st.uniform_ud >= 0 && static_cast<std::uint32_t>(st.uniform_ud) == (e & 0x3fff) &&
            st.uniform_direct == ((e & 0x8000) != 0))
            d.uniform_slot[k] = static_cast<std::int8_t>(t);
        else
            return kCbOther;  // (a constant buffer that is not the uniform block: none in the census)
    }
    if ((s.mask[2] >> (16 + kUniformSlot)) & 1) {
        // The uniform block's V# as sf_user_data set it; its base is pointed at GX's ring when the CP takes the draw.
        const SfStage& st = d.stage[k];
        if (st.uniforms.empty() || st.uniform_ud < 0) return kUniform;
        const std::uint32_t* w = st.uniform_direct ? (st.uniform_ud + 4 <= 16 ? user + st.uniform_ud : nullptr)
                                                   : (static_cast<std::size_t>(st.uniform_ud) + 4 <= table.size() ? table.data() + st.uniform_ud : nullptr);
        if (!w) return kUniform;
        std::memcpy(s.obj_cb + 16 * kUniformSlot, w, 16);
        s.obj_cb_set |= 1u << kUniformSlot;
        s.cb_home[kUniformSlot] = 0;  // (GX's ring holds it: known at the draw)
        d.uniform_slot[k] = kUniformSlot;
    }
    if (k == 0) {
        o.vtx_ud = x.c.vtx_ud < 15 ? x.c.vtx_ud : 0xff;
        o.vtx_valid = 0;
        for (int e = 0; o.vtx_ud != 0xff && e < 16; ++e) {
            const std::uint32_t* w = words(u16(0xaa + 2 * e), 4);
            if (!w || !(w[0] | w[1] | w[2] | w[3])) continue;
            std::memcpy(o.vtx_rec[e], w, 16);
            o.vtx_valid |= static_cast<std::uint16_t>(1u << e);
            o.vtx_obj[e] = 0;
            o.vtx_handle[e] = mw_native::sf_known_vertex() == 1 ? mw_native::kKnownHandle : 0;  // (0: the mirror's way)
        }
    }
    return kBuilt;
}

// `rin`: the inputs the records' draw takes - today's, with its targets named by their resources' generations.
Why build(ScaleformDraw& d, GxDrawObjects& o, GxDrawRecords& rec, GpuDrawInputs& rin) {
    const std::uint64_t si = d.hal + 0x2b828;
    const std::uint64_t vs_pair = rd64(si + 0x1158), ps_pair = rd64(si + 0x1168);
    const std::uint64_t vs = vs_pair ? rd64(vs_pair + 8) : 0, ps = ps_pair ? rd64(ps_pair + 8) : 0;
    if (!vs || !ps) return kNoPair;
    o = d.obj;
    o.middleware = mw_native::kScaleform;
    o.shader[0] = vs;
    o.shader[4] = ps;
    Why why = stage(d, 0, vs, vs_pair + 0x2a, rec.stage[kGxRecordSet0], o);
    if (why == kBuilt) why = stage(d, 1, ps, ps_pair + 0x2a, rec.stage[kGxRecordPixel], o);
    if (why != kBuilt) return why;
    // The HAL's colour target and its depth-stencil by their GX textures' generations (as a GX draw's), their extents
    // the textures' own: the registry's answer at the call, not the register words' base looked up at the draw.
    rin = d.in;
    GxTextureExtent te;
    const std::uint64_t cbase = static_cast<std::uint64_t>(d.in.color[0][0]) << 8;
    if (cbase && gx_scaleform_target_extent(cbase, &te) && te.gen) {
        rin.color_gen[0] = static_cast<std::uint32_t>(te.gen);
        if (te.width && te.height) rin.color_extent[0] = (te.width << 16) | te.height;
        g_rt_by_gen.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_rt_no_gen.fetch_add(1, std::memory_order_relaxed);
    }
    const std::uint64_t zbase = static_cast<std::uint64_t>(d.in.z_read_base) << 8;
    if (zbase && gx_scaleform_target_extent(zbase, &te) && te.gen) {
        rin.depth_gen = static_cast<std::uint32_t>(te.gen);
        if (te.width && te.height) rin.depth_extent = (te.width << 16) | te.height;
        g_ds_by_gen.fetch_add(1, std::memory_order_relaxed);
    } else if (zbase) {
        g_ds_no_gen.fetch_add(1, std::memory_order_relaxed);
    }
    return kBuilt;
}

// Each token slot's uniform blocks (2c), in an array beside the slots (the same index): a stage's block of up to
// 256 B inline, a larger one (2% of them in the census, up to 4 KiB) in a vector. Written before the slot reads
// ready (store), read by the command processor that took the slot (hle_gx_scaleform_take): the slot's own protocol
// orders them, so neither side takes a lock and no draw is kept in g_sf_draws' map for its uniforms.
constexpr std::size_t kUniformInline = 64;  // dwords
struct UniformSlot {
    std::uint16_t dwords[2] = {0, 0};  // each stage's block, in dwords (0: none)
    std::int8_t rec_slot[2] = {-1, -1};  // its constant-buffer slot in the stage's records
    std::uint32_t inl[2][kUniformInline];
    std::vector<std::uint32_t> big[2];
    const std::uint32_t* data(int k) const { return dwords[k] <= kUniformInline ? inl[k] : big[k].data(); }
};
UniformSlot& uniform_slot(std::uint64_t id) {
    static UniformSlot* const slots = new UniformSlot[kNativeSlots];
    return slots[id & (kNativeSlots - 1)];
}

// `d`'s uniform blocks go with the slot: copied when small, else taken from `d` (no map entry needs them).
bool store(std::uint64_t id, const GpuDrawInputs& in, const GxDrawObjects& o, GxRecordsPtr records, ScaleformDraw& d) {
    NativeSlot& slot = native_slot(id);
    int free_state = 0;
    if (!slot.state.compare_exchange_strong(free_state, 1, std::memory_order_acquire)) return false;
    slot.id = id;
    slot.fed = false;
    slot.draw.in = in;
    slot.draw.objects = o;
    slot.draw.records = std::move(records);
    slot.draw.records_bytes = 0;
    slot.draw.packed.reset();
    UniformSlot& u = uniform_slot(id);
    for (int k = 0; k < 2; ++k) {
        std::vector<std::uint32_t>& b = d.stage[k].uniforms;
        u.rec_slot[k] = d.uniform_slot[k];
        u.dwords[k] = d.uniform_slot[k] >= 0 ? static_cast<std::uint16_t>(b.size()) : 0;
        if (u.dwords[k] <= kUniformInline) {
            if (u.dwords[k]) std::memcpy(u.inl[k], b.data(), 4ull * u.dwords[k]);
        } else {
            u.big[k].swap(b);
        }
    }
    slot.state.store(2, std::memory_order_release);
    g_native_slot_pending.add();
    return true;
}
// A stored slot whose token was never written (write_native_token failed): nothing will take it.
void unstore(std::uint64_t id) {
    NativeSlot& slot = native_slot(id);
    if (slot.state.load(std::memory_order_acquire) != 2 || slot.id != id) return;
    slot.draw.records.reset();
    slot.draw.packed.reset();
    slot.state.store(0, std::memory_order_release);
    g_native_slot_pending.add(~0ull);
}
}  // namespace sf_obj

// A Scaleform or wrapper draw: its record goes in the map, then its token in
// the command buffer - so the command processor finds the record whenever it
// meets the token - without g_sf_mu held over the write (write_native_token).
// S7.4: a draw whose records went into its token's slot (with its uniform
// blocks) needs no map entry.
bool sf_record_then_token(std::uint64_t ctx, ScaleformDraw&& d, GxRecordsPtr records = {}, const GxDrawObjects* objects = nullptr,
                          const GpuDrawInputs* records_in = nullptr) {
    const std::uint64_t id = next_native_id();
    bool stored = false;
    if (records && objects) {  // S7.4: its records in the token's slot (the CP takes them: hle_gx_scaleform_take)
        stored = sf_obj::store(id, records_in ? *records_in : d.in, *objects, std::move(records), d);
        sf_obj::g_why[stored ? sf_obj::kBuilt : sf_obj::kSlotBusy].fetch_add(1, std::memory_order_relaxed);
    }
    const bool mapped = !stored;
    if (mapped) {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        if (g_sf_draws.size() > 16384) g_sf_draws.clear();
        g_sf_draws[id] = std::move(d);
    }
    if (write_native_token(ctx, kGxScaleformMagic, id)) return true;
    g_sf_unwritten.fetch_add(1, std::memory_order_relaxed);
    if (stored) sf_obj::unstore(id);
    if (mapped) {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        g_sf_draws.erase(id);
    }
    return false;
}

// SPI_PS_INPUT_CNTL from the two Gnm shader structures, as build_inputs()
// does it for GX (the shader bind 0x2ace1e0 and the wrapper's flush both
// compute it through 0x14873a0 from the same structures).
void sf_ps_inputs(std::uint64_t vs_gnm, std::uint64_t ps_gnm, GpuDrawInputs& in) {
    const auto u8 = [](std::uint64_t va) { return static_cast<std::uint32_t>(rd8(va)); };
    const std::uint64_t vs_out = vs_gnm + ((static_cast<std::uint64_t>(u8(vs_gnm + 0x24)) + u8(vs_gnm + 3)) << 2) + 0x28;
    const std::uint32_t vs_outs = u8(vs_gnm + 0x25);
    const std::uint64_t ps_in = ps_gnm + (static_cast<std::uint64_t>(u8(ps_gnm + 3)) << 2) + 0x3c;
    in.ps_input_count = std::min<std::uint32_t>(u8(ps_gnm + 0x38), 32);
    for (std::uint32_t i = 0; i < in.ps_input_count; ++i) {
        const std::uint32_t word = rd16(ps_in + 2 * static_cast<std::uint64_t>(i));
        std::uint32_t reg = 0x20;
        for (std::uint32_t j = 0; j < vs_outs; ++j) {
            if (u8(vs_out + 2 * static_cast<std::uint64_t>(j)) == (word & 0xff)) {
                reg = u8(vs_out + 2 * static_cast<std::uint64_t>(j) + 1);
                break;
            }
        }
        in.ps_input_cntl[i] = (((word >> 7) & 0x1e0) | reg) & 0x3f;
        in.ps_input_cntl[i] |= ((word >> 8) & 3) << 8;
        in.ps_input_cntl[i] |= (((word >> 12) | (word >> 10)) & 1) << 10;
    }
}

// One stage's user data as the wrapper's flush (0x1498ee0) builds it from
// the layout (the shader's resource layout, at the wrapper +0x2a): byte 0 the
// table's dwords; bytes 4..0xf the user-data SGPR of the fetch shader (4), the
// sub-tables (5, 6, 8..0xb, at the u16 dword offsets +0x18, +0x20, +0x16,
// +0x1a, +0x1c, +0x1e), the table itself (7), a global pointer (0xc, the
// builder's +0x58), two per-stage dwords (0xd, 0xe) and for the vertex stage
// a thread count (0xf); u16 +0xa0 the slot of the shader's own data as a V#,
// bit 15 of a slot meaning the SGPRs directly. The table dwords come from the
// builder's stage array; the copy is placed in the host ring when the CP walks
// the token, which is when the pointers are filled in.
bool sf_user_data(std::uint64_t rt, int stage, std::uint64_t layout, std::uint64_t gnm, std::uint64_t fetch, SfStage& s,
                  std::uint32_t user[16], SfRefusal* why) {
    const auto u8 = [&](int k) { return rd32(layout + static_cast<std::uint64_t>(k)) & 0xff; };
    const auto u16 = [&](int k) { return rd32(layout + static_cast<std::uint64_t>(k)) & 0xffff; };
    const std::uint32_t n = u8(0);
    const std::uint64_t arr = rt + 0x70 + static_cast<std::uint64_t>(stage) * 0x1800;
    s.table.assign(n, 0);
    if (n && !safe_read(arr, s.table.data(), static_cast<std::size_t>(n) * 4)) {
        *why = kSfRefTable;
        return false;
    }
    bool ok = true;
    const auto set_ptr = [&](int k, std::uint32_t off) {
        const std::uint32_t ud = u8(k);
        if (ud == 0xff) return;
        if (ud + 1 >= 16 || s.nptrs >= 7 || off >= n) {
            ok = false;
            return;
        }
        s.ptrs[s.nptrs++] = {static_cast<std::uint8_t>(ud), off};
        s.named |= 3u << ud;
    };
    const auto set_value = [&](int k, std::uint64_t v) {
        const std::uint32_t ud = u8(k);
        if (ud == 0xff) return;
        if (ud + 1 >= 16) {
            ok = false;
            return;
        }
        user[ud] = static_cast<std::uint32_t>(v);
        user[ud + 1] = static_cast<std::uint32_t>(v >> 32);
        s.named |= 3u << ud;
    };
    const auto set_dword = [&](int k, std::uint32_t v) {
        const std::uint32_t ud = u8(k);
        if (ud == 0xff) return;
        if (ud >= 16) {
            ok = false;
            return;
        }
        user[ud] = v;
        s.named |= 1u << ud;
    };
    // The shader's own data as a V# (the flush writes it into the array before
    // the copy, so it goes into the copy here).
    const std::uint32_t slot = u16(0xa0), size16 = rd32(gnm + 4) & 0xffff;
    if (slot != 0xffff && size16) {
        const std::uint64_t addr = ((static_cast<std::uint64_t>(rd32(gnm + 0xc)) << 40) | (static_cast<std::uint64_t>(rd32(gnm + 8)) << 8)) +
                                   (rd32(gnm) & 0x7fffff);
        const std::uint32_t v[4] = {static_cast<std::uint32_t>(addr), (static_cast<std::uint32_t>(addr >> 32) & 0xfff) | 0x100000, size16,
                                    0x20077fac};
        const std::uint32_t idx = slot & 0x3fff;
        bool placed = false;
        if (slot & 0x8000) {
            if (idx + 3 < 16) {
                std::memcpy(user + idx, v, sizeof(v));
                s.named |= 0xfu << idx;
                placed = true;
            }
        } else if (idx + 3 < n) {
            std::memcpy(s.table.data() + idx, v, sizeof(v));
            placed = true;
        }
        // The block's bytes now: the game writes the next frame's at the same
        // addresses, and the command processor, then the GPU, read it a frame
        // or more after this call.
        if (placed && g_sf_uniforms && size16 <= 256) {
            s.uniforms.resize(static_cast<std::size_t>(size16) * 4);
            if (safe_read(addr, s.uniforms.data(), s.uniforms.size() * 4)) {
                s.uniform_ud = static_cast<int>(idx);
                s.uniform_direct = (slot & 0x8000) != 0;
            } else {
                s.uniforms.clear();
            }
        }
    }
    set_ptr(7, 0);
    set_ptr(8, u16(0x16));
    set_ptr(9, u16(0x1a));
    set_ptr(0xa, u16(0x1c));
    set_ptr(0xb, u16(0x1e));
    if (stage == 2) {
        set_ptr(5, u16(0x18));
        set_ptr(6, u16(0x20));
        set_value(4, fetch);
    }
    set_value(0xc, rd64(rt + 0x58));
    set_dword(0xd, rd32(rt + 0xc0b8 + static_cast<std::uint64_t>(stage) * 4));
    set_dword(0xe, rd32(rt + 0xc0d8 + static_cast<std::uint64_t>(stage) * 4));
    if (stage == 2) set_dword(0xf, (rd32(rt + 0xc558) & 0xffff) * ((rd32(rt + 0xc558) >> 16) & 0xffff));
    // Slots the layout routes to the SGPRs directly (textures at +0x22,
    // samplers +0x62, constant buffers +0x82, vertex buffers +0xaa): their
    // records were written as packets when appended, not into the arrays;
    // the wrapper's user-data write is hooked and the token takes them from
    // what it wrote on this command buffer.
    std::uint32_t cb_direct = 0;  // the direct slots that start a constant buffer's V#
    for (int k = 0x22; k < 0xca; k += 2) {
        if (k == 0xa0) continue;
        const std::uint32_t e = u16(k);
        if (e != 0xffff && (e & 0x8000)) {
            s.direct |= 1u << std::min<std::uint32_t>(e & 0x3fff, 31);
            if (k >= 0x82 && k < 0xa0) cb_direct |= 1u << std::min<std::uint32_t>(e & 0x3fff, 31);
        }
    }
    if (s.direct) {
        WrapperState ud_copy;
        const WrapperState* ud = wrapper_state_copy(rt - 0x2c8, ud_copy) ? &ud_copy : nullptr;
        std::uint32_t pointer_slots = 0;
        for (int i = 0; i < s.nptrs; ++i) pointer_slots |= 3u << s.ptrs[i].ud;
        for (int k = 0; k < 16; ++k) {
            if (((s.named | pointer_slots) >> k) & 1) continue;
            if (!ud || !((ud->set[stage] >> k) & 1)) continue;
            user[k] = ud->user[stage][k];
            s.named |= 1u << k;
        }
        // A constant buffer routed straight to the SGPRs (the uniform block
        // here: VS s[8..11]): its bytes as they are now, when no uniform block
        // was taken through the layout's own slot above.
        for (int k = 0; g_sf_uniforms && s.uniforms.empty() && k + 3 < 16; ++k) {
            if (!((cb_direct >> k) & 1) || (s.named & (0xfu << k)) != (0xfu << k)) continue;
            const std::uint64_t base = user[k] | (static_cast<std::uint64_t>(user[k + 1] & 0xfff) << 32);
            const std::uint32_t stride = (user[k + 1] >> 16) & 0x3fff, records = user[k + 2];
            const std::uint64_t bytes = static_cast<std::uint64_t>(records) * (stride ? stride : 1);
            if (!base || !bytes || bytes > 4096 || (bytes & 3)) continue;
            s.uniforms.resize(static_cast<std::size_t>(bytes / 4));
            if (safe_read(base, s.uniforms.data(), static_cast<std::size_t>(bytes))) {
                s.uniform_ud = k;
                s.uniform_direct = true;
            } else {
                s.uniforms.clear();
            }
        }
    }
    if (!ok) *why = kSfRefLayout;
    return ok;
}

bool build_scaleform_draw(Kind kind, const std::uint64_t* f, ScaleformDraw& d, SfRefusal* why) {
    const std::uint64_t hal = f[5];
    const std::uint32_t count = static_cast<std::uint32_t>(f[4]);
    const bool indexed = kind != kScaleformDrawAuto;
    const std::uint32_t index_offset = indexed ? static_cast<std::uint32_t>(f[1]) : 0;
    const std::uint32_t instances = kind == kScaleformDrawInstanced ? static_cast<std::uint32_t>(f[2]) : 1;
    d.hal = hal;
    d.builder = hal ? rd64(hal + 0x2ca30) : 0;
    if (!d.builder) {
        *why = kSfRefNoBuilder;
        return false;
    }
    const std::uint64_t rt = d.builder + 0x2c8, si = hal + 0x2b828;
    const std::uint64_t vs_pair = rd64(si + 0x1158), ps_pair = rd64(si + 0x1168);
    const std::uint64_t vs_gnm = vs_pair ? rd64(vs_pair + 8) : 0, ps_gnm = ps_pair ? rd64(ps_pair + 8) : 0;
    if (!vs_gnm || !ps_gnm) {
        *why = kSfRefNoPair;
        return false;
    }
    const std::uint64_t vs_layout = vs_pair + 0x2a, ps_layout = ps_pair + 0x2a;
    if (vs_gnm != rd64(rt + 0xc088) || ps_gnm != rd64(rt + 0xc080) || vs_layout != rd64(rt + 0xc168) || ps_layout != rd64(rt + 0xc160)) {
        *why = kSfRefPairDiffers;
        return false;
    }
    const std::uint64_t fetch = rd64(vs_pair + 0x118);
    const std::uint32_t modifier = rd32(vs_pair + 0x128);
    GpuDrawInputs& in = d.in;
    in = GpuDrawInputs{};
    for (int i = 0; i < 4; ++i) in.vs_pgm[i] = rd32(vs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.vs_pgm[2] |= modifier;
    in.vs_out_cntl = rd32(vs_gnm + 8 + 0x18);
    for (int i = 0; i < 4; ++i) in.ps_pgm[i] = rd32(ps_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.ps_input_ena = rd32(ps_gnm + 8 + 0x18);
    in.ps_in_control = rd32(ps_gnm + 8 + 0x20);
    in.cb_shader_mask = rd32(ps_gnm + 8 + 0x2c);
    in.ps_col_format = rd32(ps_gnm + 8 + 0x14);
    sf_ps_inputs(vs_gnm, ps_gnm, in);
    if (!sf_user_data(rt, 2, vs_layout, vs_gnm, fetch, d.stage[0], in.vs_user, why)) return false;
    if (!sf_user_data(rt, 1, ps_layout, ps_gnm, 0, d.stage[1], in.ps_user, why)) return false;
    in.prim = 4;  // BeginScene: triangle lists
    in.vte_cntl = 0x43f;

    // Depth-stencil mode (0x73de50).
    d.ds_mode = rd32(hal + 0x210);
    if (d.ds_mode >= kSfDsModeCount) {
        *why = kSfRefMode;
        return false;
    }
    {
        const std::uint64_t m = guest(kSfDsModes) + static_cast<std::uint64_t>(d.ds_mode) * 36;
        std::uint32_t w[9];
        for (int i = 0; i < 9; ++i) w[i] = rd32(m + 4 * static_cast<std::uint64_t>(i));
        const auto cmp = [&](std::uint32_t k) { return rd32(guest(kSfCmpFuncs) + 4 * static_cast<std::uint64_t>(k & 0xf)); };
        const auto op = [&](std::uint32_t k) { return rd32(guest(kSfStencilOps) + 4 * static_cast<std::uint64_t>(k & 0x3)); };
        in.target_mask = w[3] ? 0xf : 0;
        std::uint32_t dc = w[2] != 0 ? 1u : 0u;
        if (w[2]) dc |= (cmp(w[5]) & 7) << 8;
        dc |= (cmp(w[4]) << 4) & 0x70;
        dc |= (w[1] == 0 ? 1u : 0u) << 2;
        dc |= (w[0] != 0 ? 1u : 0u) << 1;
        in.depth_control = dc & 0xc07007ff;
        in.stencil_control = w[2] ? (((op(w[6]) & 0xf) << 4) | (op(w[7]) & 0xf) | ((op(w[8]) & 0xf) << 8)) : 0;
        const std::uint32_t ref = rd32(hal + 0x214) & 0xff;
        in.stencil_ref = in.stencil_ref_bf = ref | 0x1ffff00;
    }
    // Blend mode (0x495d30 keeps it, 0x73e0d0 applies it).
    {
        const std::uint32_t mode = rd32(hal + 0x224);
        d.blend_mode = mode <= 0x13 ? mode : 0;
        const bool source_ac = (rd32(hal + 0x228) & 0xff) != 0, force_ac = ((rd32(hal + 0x228) >> 8) & 0xff) != 0;
        const std::uint64_t m = guest(kSfBlendModes) + static_cast<std::uint64_t>(d.blend_mode) * 24;
        std::uint32_t t[6];
        for (int i = 0; i < 6; ++i) t[i] = rd32(m + 4 * static_cast<std::uint64_t>(i));
        const auto factor = [&](std::uint32_t k) { return rd32(guest(kSfBlendFactors) + 4 * static_cast<std::uint64_t>(k & 0x1f)); };
        const auto func = [&](std::uint32_t k) { return rd32(guest(kSfBlendFuncs) + 4 * static_cast<std::uint64_t>(k & 0x7)); };
        std::uint32_t src = factor(t[1]);
        if (source_ac && t[1] == 2) src = 1;
        std::uint32_t v = 1u << 30;
        v |= (src & 0x1f) | ((func(t[0]) & 7) << 5) | ((factor(t[2]) & 0x1f) << 8);
        // The alpha equation only with the viewport's alpha-composite flag
        // (VP.Flags, HAL+0x1190, bit 1) or forceAc.
        d.vp_flags = rd32(hal + 0x1190);
        if ((d.vp_flags & 2) || force_ac) {
            v |= 1u << 29;
            v |= ((factor(t[4]) & 0x1f) << 16) | ((func(t[3]) & 7) << 21) | ((factor(t[5]) & 0x1f) << 24);
        }
        in.blend[0] = v & 0xffff1fff;
    }
    // The render target: the top of the HAL's stack.
    {
        const std::uint32_t depth = rd32(hal + 0x1c8);
        const std::uint64_t stack = rd64(hal + 0x1c0);
        const std::uint64_t entry = depth && stack ? stack + static_cast<std::uint64_t>(depth - 1) * 0x320 : 0;
        const std::uint64_t obj = entry ? rd64(entry) : 0;
        const std::uint64_t buffer = obj ? rd64(obj + 0x18) : 0;
        const std::uint64_t target = buffer ? rd64(buffer + 0x20) : 0;
        if (!target) {
            *why = kSfRefNoTarget;
            return false;
        }
        for (int k = 0; k < 5; ++k) in.color[0][k] = rd32(target + 4 * static_cast<std::uint64_t>(k));
        if (const std::uint64_t ds = rd64(buffer + 0x28)) {
            in.z_info = rd32(ds);
            in.stencil_info = rd32(ds + 4);
            in.z_read_base = rd32(ds + 8);
            in.depth_size = rd32(ds + 0x18);
            in.depth_view = rd32(ds + 0x20);
            in.htile_base = rd32(ds + 0x24);
        }
    }
    // Raster mode (0x73e210): the primitive setup's polygon mode.
    {
        d.raster_mode = rd32(hal + 0x21c);
        const std::uint32_t p = d.raster_mode == 2 ? 0 : d.raster_mode == 1 ? 1 : 2;
        in.su_sc_mode = (((p & 7) << 8) | ((p & 7) << 5) | ((p != 2 ? 1u : 0u) << 3)) & 0x393fff;
    }
    // The viewport (0x73d930 -> setupScreenViewport 0x1496f60).
    {
        d.hal_flags = rd32(hal + 0x5c);
        if (!(d.hal_flags & 0x20)) g_sf_no_viewport.fetch_add(1, std::memory_order_relaxed);
        std::int32_t l, t, r, b;
        if (d.hal_flags & 0x10) {
            const auto x = static_cast<std::int32_t>(rd32(hal + 0x1170)), y = static_cast<std::int32_t>(rd32(hal + 0x1174));
            l = x;
            t = y;
            r = x + static_cast<std::int32_t>(rd32(hal + 0x1178));
            b = y + static_cast<std::int32_t>(rd32(hal + 0x117c));
        } else {
            l = static_cast<std::int32_t>(rd32(hal + 0x1194));
            t = static_cast<std::int32_t>(rd32(hal + 0x1198));
            r = static_cast<std::int32_t>(rd32(hal + 0x119c));
            b = static_cast<std::int32_t>(rd32(hal + 0x11a0));
        }
        if (r == l || b == t) {
            l = t = 0;
            r = b = 1;
        }
        d.rect[0] = l;
        d.rect[1] = t;
        d.rect[2] = r;
        d.rect[3] = b;
        const float w = static_cast<float>(r - l), h = static_cast<float>(b - t);
        in.vport[0] = w * 0.5f;
        in.vport[1] = static_cast<float>(l) + w * 0.5f;
        in.vport[2] = h * -0.5f;
        in.vport[3] = static_cast<float>(t) + h * 0.5f;
        in.vport[4] = 0.5f;
        in.vport[5] = 0.5f;
        const auto pack = [](std::int32_t x, std::int32_t y) {
            return (static_cast<std::uint32_t>(y) << 16) | (static_cast<std::uint32_t>(x) & 0xffff);
        };
        in.screen_scissor[0] = pack(l, t);
        in.screen_scissor[1] = pack(r, b);
    }
    // The geometry.
    d.obj = GxDrawObjects{};
    d.obj.geometry = true;
    d.obj.count = count;
    d.obj.instances = instances ? instances : 1;
    d.obj.indexed = indexed;
    d.obj.caller = kind == kScaleformDraw ? kSfHalDraw : kind == kScaleformDrawInstanced ? kSfHalDrawInstanced : kSfHalDrawAuto;
    d.obj.call_flip = hle_video_flip_count();
    d.obj.call_frame = hle_gnm_call_frame();
    d.obj.fetch_va = fetch;
    d.obj.vtx_ud = 0xff;
    if (indexed) {
        const std::uint64_t base = sf_index_base(d.builder);
        if (!base) {
            *why = kSfRefNoIndexBuffer;
            return false;
        }
        d.obj.index_type = 0;
        d.obj.index_va = (base & ~1ull) + static_cast<std::uint64_t>(index_offset) * 2;
        d.obj.index_known = true;
    }
    // Its state as descriptions, from the words its modes made above.
    ids_from_words(in, kGxFromScaleform, d.obj);
    return true;
}

// Stage 7's S7.4 step 0 (BBHOST_SF_CENSUS=1, counters only): what Scaleform's
// HAL draws would carry as GX's records - their shaders' input-usage tables in
// GX's dialect (Gnm shader objects as YEBIS's: VS table +0x28, PS +0x3c), the
// layout's slots and what their words name, the uniform block's size, the
// geometry's bytes. Taken on the render thread inside the HAL-draw hook from
// what build_scaleform_draw already read (no hook of its own, nothing of
// Scaleform's touched).
namespace sf_census {
const bool g_on = [] {
    const char* e = std::getenv("BBHOST_SF_CENSUS");
    return e && e[0] == '1';
}();
enum Conv : int { kConvOk, kConvVsRefused, kConvPsRefused, kConvRw, kConvTableSlot, kConvTexSlot, kConvCbSlot, kConvs };
const char* const kConvName[kConvs] = {"both converted", "the VS's table refused", "the PS's table refused", "a read-write resource",
                                       "a table at a slot past 0", "a texture slot past 63", "a constant-buffer slot past 13"};
std::atomic<std::uint64_t> g_draws{0}, g_conv[kConvs] = {}, g_types[32] = {};
std::atomic<std::uint64_t> g_tex{0}, g_tex_direct{0}, g_tex_known{0}, g_tex_unknown{0}, g_smp{0}, g_cb_other{0}, g_uniform[5] = {};
std::atomic<std::uint64_t> g_vb{0}, g_vb_known{0}, g_vb_bytes[5] = {}, g_ib{0}, g_ib_known{0}, g_ib_bytes[5] = {};
std::mutex g_mu;
std::set<std::pair<std::uint64_t, std::uint64_t>> g_pairs;  // under g_mu
int bucket(std::uint64_t bytes) { return bytes <= 256 ? 0 : bytes <= 4096 ? 1 : bytes <= 65536 ? 2 : bytes <= (1u << 20) ? 3 : 4; }
const char* const kBucket[5] = {"<=256 B", "<=4 KiB", "<=64 KiB", "<=1 MiB", "more"};

Conv check(const yebis_obj::Xlat& x) {
    if (x.c.tables & gnm_usage::kTableRw) return kConvRw;
    for (std::uint32_t i = 0; i < x.c.ndesc; ++i) {
        const std::uint32_t type = x.c.desc[i] & 0xff, slot = (x.c.desc[i] >> 16) & 0xff;
        g_types[type & 31].fetch_add(1, std::memory_order_relaxed);
        if (type == 0x2 || type == 0x3 || type == 0xf || type == 0x10) return kConvRw;
        if (((type >= 0x8 && type <= 0xc) || (type >= 0x15 && type <= 0x19)) && slot) return kConvTableSlot;
    }
    return kConvOk;
}

void note(const ScaleformDraw& d) {
    if (!g_on) return;
    g_draws.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t si = d.hal + 0x2b828;
    const std::uint64_t vs_pair = rd64(si + 0x1158), ps_pair = rd64(si + 0x1168);
    const std::uint64_t vs = vs_pair ? rd64(vs_pair + 8) : 0, ps = ps_pair ? rd64(ps_pair + 8) : 0;
    if (!vs || !ps) return;
    const yebis_obj::Xlat& xv = yebis_obj::xlat(vs, vs + 0x28, (rd32(vs) >> 24) & 0xff);
    const bool vs_ok = xv.ok;
    const std::uint64_t vs_fp = xv.fp;
    Conv c = vs_ok ? check(xv) : kConvVsRefused;
    const yebis_obj::Xlat& xp = yebis_obj::xlat(ps, ps + 0x3c, (rd32(ps) >> 24) & 0xff);
    if (c == kConvOk) c = xp.ok ? check(xp) : kConvPsRefused;
    g_conv[c].fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_pairs.size() < 4096) g_pairs.insert({vs_fp, xp.fp});
    }
    // The layout's slots (Gnmx's InputResourceOffsets at the pair + 0x2a): the PS's textures (+0x22, 32 slots of 8
    // dwords), samplers (+0x62), constant buffers (+0x82; +0xa0 is the shader's own block); the VS's vertex buffers
    // (+0xaa).
    const std::uint64_t pl = ps_pair + 0x2a, vl = vs_pair + 0x2a;
    const auto u16 = [](std::uint64_t layout, int k) { return rd32(layout + static_cast<std::uint64_t>(k)) & 0xffff; };
    const std::vector<std::uint32_t>& pt = d.stage[1].table;
    for (int i = 0; i < 32; ++i) {
        const std::uint32_t e = u16(pl, 0x22 + 2 * i);
        if (e == 0xffff) continue;
        g_tex.fetch_add(1, std::memory_order_relaxed);
        if (e & 0x8000) {
            g_tex_direct.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (e + 8 > pt.size()) continue;
        const std::uint64_t base = (static_cast<std::uint64_t>(pt[e]) | (static_cast<std::uint64_t>(pt[e + 1] & 0xff) << 32)) << 8;
        GxResourceInfo info;
        (base && gx_resource_at(base, 1, &info) ? g_tex_known : g_tex_unknown).fetch_add(1, std::memory_order_relaxed);
    }
    for (int i = 0; i < 16; ++i)
        if (u16(pl, 0x62 + 2 * i) != 0xffff) g_smp.fetch_add(1, std::memory_order_relaxed);
    for (int st = 0; st < 2; ++st) {
        const std::uint64_t l = st ? pl : vl;
        for (int i = 0; i < 15; ++i)
            if (u16(l, 0x82 + 2 * i) != 0xffff) g_cb_other.fetch_add(1, std::memory_order_relaxed);
        const std::size_t ub = d.stage[st].uniforms.size() * 4;
        g_uniform[ub == 0 ? 0 : ub <= 256 ? 1 : ub <= 1024 ? 2 : ub <= 4096 ? 3 : 4].fetch_add(1, std::memory_order_relaxed);
    }
    const std::vector<std::uint32_t>& vt = d.stage[0].table;
    for (int i = 0; i < 16; ++i) {
        const std::uint32_t e = u16(vl, 0xaa + 2 * i);
        if (e == 0xffff || (e & 0x8000) || e + 4 > vt.size()) continue;
        const std::uint32_t* v = vt.data() + e;
        const std::uint64_t base = static_cast<std::uint64_t>(v[0]) | (static_cast<std::uint64_t>(v[1] & 0xfff) << 32);
        const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
        const std::uint64_t bytes = stride ? static_cast<std::uint64_t>(v[2]) * stride : v[2];
        g_vb.fetch_add(1, std::memory_order_relaxed);
        g_vb_bytes[bucket(bytes)].fetch_add(1, std::memory_order_relaxed);
        GxResourceInfo info;
        if (base && gx_resource_at(base, 1, &info)) g_vb_known.fetch_add(1, std::memory_order_relaxed);
    }
    if (d.obj.indexed && d.obj.index_va) {
        g_ib.fetch_add(1, std::memory_order_relaxed);
        g_ib_bytes[bucket(static_cast<std::uint64_t>(d.obj.count) * 2)].fetch_add(1, std::memory_order_relaxed);
        GxResourceInfo info;
        if (gx_resource_at(d.obj.index_va, 1, &info)) g_ib_known.fetch_add(1, std::memory_order_relaxed);
    }
}

void report() {
    if (!g_on || !g_draws.load()) return;
    std::string conv, types, ub, vb, ib;
    for (int k = 0; k < kConvs; ++k)
        if (const std::uint64_t n = g_conv[k].load()) appendf(conv, " %s %llu;", kConvName[k], static_cast<ull>(n));
    for (int t = 0; t < 32; ++t)
        if (const std::uint64_t n = g_types[t].load()) appendf(types, " 0x%x %llu;", t, static_cast<ull>(n));
    const char* const ubn[5] = {"none", "<=256 B", "<=1 KiB", "<=4 KiB", "more"};
    for (int k = 0; k < 5; ++k) appendf(ub, " %s %llu;", ubn[k], static_cast<ull>(g_uniform[k].load()));
    for (int k = 0; k < 5; ++k) appendf(vb, " %s %llu;", kBucket[k], static_cast<ull>(g_vb_bytes[k].load()));
    for (int k = 0; k < 5; ++k) appendf(ib, " %s %llu;", kBucket[k], static_cast<ull>(g_ib_bytes[k].load()));
    std::size_t pairs;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        pairs = g_pairs.size();
    }
    host_log("gx-scaleform census (S7.4 step 0): %llu draws, %zu shader pairs; tables:%s descriptor types:%s", static_cast<ull>(g_draws.load()), pairs,
             conv.c_str(), types.c_str());
    host_log("gx-scaleform census: textures %llu (in SGPRs %llu; named by the registry %llu, not %llu), samplers %llu, other constant buffers %llu; "
             "uniform blocks a stage:%s vertex buffers %llu (a GX resource's %llu; bytes:%s) indices %llu (a GX resource's %llu; bytes:%s)",
             static_cast<ull>(g_tex.load()), static_cast<ull>(g_tex_direct.load()), static_cast<ull>(g_tex_known.load()),
             static_cast<ull>(g_tex_unknown.load()), static_cast<ull>(g_smp.load()), static_cast<ull>(g_cb_other.load()), ub.c_str(),
             static_cast<ull>(g_vb.load()), static_cast<ull>(g_vb_known.load()), vb.c_str(), static_cast<ull>(g_ib.load()),
             static_cast<ull>(g_ib_known.load()), ib.c_str());
}
}  // namespace sf_census


// The menus' full-screen layers brought to the edges of a screen that is not
// 16:9 (hle/menu_layers.h), in the draw's copy of its uniform block. Where the
// shader keeps the transform is in the HAL's own description of it: the
// ShaderInterface's +0x1160 (one of 172 from 0x55babb0, made at start) has the
// shader's type at +0 and at +0x10 its 25 uniforms, 10 bytes each, of which the
// last, "vfuniforms", is a batch's block with the rows a piece at +9.
// BBHOST_MENU_LAYERS=0: as large as the stage, as the game draws them.
const bool g_menu_layers = [] {
    const char* e = std::getenv("BBHOST_MENU_LAYERS");
    return !(e && e[0] == '0');
}();
std::atomic<std::uint64_t> g_menu_layer_draws{0}, g_menu_layer_done[3] = {}, g_menu_layer_movies{0};
std::atomic<std::uint64_t> g_menu_cover_flip{0};
// A layer that shows a texture the game draws into: a movie's frame (the
// movie player's render target, shown by movie.gfx as large as the stage). It
// is a picture, and keeps its shape, with the black layer under it around it.
// The walls' textures are read from menu/*.tpf.
bool menu_layer_is_movie(const ScaleformDraw& d) {
    const std::uint64_t ps_pair = rd64(d.hal + 0x2b828 + 0x1168);
    const std::uint32_t e = ps_pair ? rd32(ps_pair + 0x2a + 0x22) & 0xffff : 0xffff;  // the layout's first texture
    const std::vector<std::uint32_t>& table = d.stage[1].table;
    const std::uint32_t at = e & 0x3fff;
    const std::uint32_t* w = e == 0xffff ? nullptr
                             : (e & 0x8000) ? (at + 2 <= 16 ? d.in.ps_user + at : nullptr)
                                            : (at + 2 <= table.size() ? table.data() + at : nullptr);
    const std::uint64_t base = w ? (static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32)) << 8 : 0;
    constexpr std::uint8_t kRenderTarget = 0x20;  // (D3D11_BIND_RENDER_TARGET)
    GxResourceInfo info;
    return base && gx_resource_at(base, 1, &info) && (info.bind & kRenderTarget);
}
// A layer of one colour that hides what is under it: the black one under the
// title, a load, a movie. Its colour is its vertices' first stream, times and
// plus the shader's colour rows.
bool menu_layer_is_opaque(const ScaleformDraw& d, std::uint32_t type, const float* rows) {
    constexpr std::uint32_t kSolid = 0x400;
    if (!(type & kSolid) || d.blend_mode || d.ds_mode != 1) return false;
    const std::uint32_t e = rd32(rd64(d.hal + 0x2b828 + 0x1158) + 0x2a + 0xaa) & 0xffff;
    const std::vector<std::uint32_t>& table = d.stage[0].table;
    if (e == 0xffff || (e & 0x8000) || e + 4 > table.size()) return false;
    const std::uint32_t* v = table.data() + e;
    const std::uint64_t base = static_cast<std::uint64_t>(v[0]) | (static_cast<std::uint64_t>(v[1] & 0xfff) << 32);
    std::uint16_t first = 0;
    std::uint32_t colour = 0;
    if (d.obj.indexed && !safe_read(d.obj.index_va, &first, 2)) return false;
    if (!safe_read(base + static_cast<std::uint64_t>(first) * ((v[1] >> 16) & 0x3fff), &colour, 4)) return false;
    const float a = static_cast<float>(colour >> 24) / 255.0f;
    return ((type & menu_layers::kColour) ? a * rows[7] + rows[3] : a) > 0.998f;
}
void cover_menu_layers(ScaleformDraw& d) {
    if (!g_menu_layers) return;
    const int w = d.rect[2] - d.rect[0], h = d.rect[3] - d.rect[1];
    menu_layers::Screen screen = menu_layers::screen(w, h);
    if (!screen.other) return;
    screen.side = hud_layout_side_margin() * (2.0f / menu_layers::kStageW);
    std::vector<std::uint32_t>& block = d.stage[0].uniforms;
    if (block.empty() || rd32(d.hal + 0x1c8) != 1) return;  // (a filter's own target is not the screen)
    unsigned out_w = 0, out_h = 0;
    live_resolution_current(&out_w, &out_h);
    if (out_w && (w != static_cast<int>(out_w) || h != static_cast<int>(out_h))) return;
    const std::uint64_t desc = rd64(d.hal + 0x2b828 + 0x1160), uniforms = desc ? rd64(desc + 0x10) : 0;
    if (!uniforms) return;
    const std::uint32_t type = rd32(desc);
    const menu_layers::Layout layout = menu_layers::layout(type, rd8(uniforms + 24 * 10 + 9));
    if (layout.row < 0) return;
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    float rows[4 * 256];
    const std::size_t n = std::min(block.size(), std::size(rows));
    std::memcpy(rows, block.data(), n * 4);
    const menu_layers::Done done = menu_layers::stretch(rows, static_cast<int>(n / 4), layout, screen);
    if (!done.any()) return;
    if (done.layers && menu_layer_is_movie(d)) {
        g_menu_layer_movies.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (done.layers && !layout.stride && menu_layer_is_opaque(d, type, rows)) g_menu_cover_flip.store(hle_video_flip_count() + 1, std::memory_order_relaxed);
    std::memcpy(block.data(), rows, n * 4);
    g_menu_layer_draws.fetch_add(1, std::memory_order_relaxed);
    g_menu_layer_done[0].fetch_add(static_cast<std::uint64_t>(done.layers), std::memory_order_relaxed);
    g_menu_layer_done[1].fetch_add(static_cast<std::uint64_t>(done.bands), std::memory_order_relaxed);
    g_menu_layer_done[2].fetch_add(static_cast<std::uint64_t>(done.pictures), std::memory_order_relaxed);
}

// f: rdi HAL, esi count, (instanced: ecx instances), r8 index offset.
std::uint64_t native_scaleform_draw(Kind kind, const std::uint64_t* f) {
    g_sf_calls[kind - kScaleformDraw].fetch_add(1, std::memory_order_relaxed);
    ScaleformDraw d;
    SfRefusal why = kSfRefNoBuilder;
    if (!build_scaleform_draw(kind, f, d, &why)) {
        g_sf_refused[why].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    cover_menu_layers(d);
    sf_census::note(d);
    if (d.stage[0].direct || d.stage[1].direct) {
        if (g_sf_direct_layouts.fetch_add(1, std::memory_order_relaxed) < 2) {
            host_log("gx-scaleform: layout routes slots to SGPRs directly (VS slots %08x, PS slots %08x); taken from the wrapper's writes",
                     d.stage[0].direct, d.stage[1].direct);
        }
    }
    const std::uint64_t ctx = d.builder - 0x10;
    if (g_gnm_sources) note_source(d.builder, rd64(d.builder + 0x10), rd64(d.builder + 0x8), kSourceScaleform);
    // The record is in the map before the token can be walked, and the lock
    // is not held over the write: the chunk's refill there can submit and
    // wait for the command processor, which takes the lock to look the id up
    // (a Steam Deck run froze that way at a load, the backlog full).
    // S7.4: the draw as GX's records, in its token's slot; one they cannot
    // express keeps its record in the map, as the wrapper's draws do (counted
    // by why).
    GxRecordsPtr records = new_records();
    GxDrawObjects ob{};
    GpuDrawInputs rin;
    const sf_obj::Why ob_why = sf_obj::build(d, ob, *records, rin);
    if (ob_why != sf_obj::kBuilt) {
        sf_obj::g_why[ob_why].fetch_add(1, std::memory_order_relaxed);
        records.reset();
    }
    const GxDrawObjects* const obp = records ? &ob : nullptr;
    if (draw_hooks::on()) [[unlikely]] {
        // A plugin's on_draw: dropped, no token (the HAL's draw does not run,
        // as for one taken); its edits on the objects the token carries.
        draw_hooks::Edits edits;
        if (offer_middleware_draw(BB_DRAW_FROM_SCALEFORM, d.obj, &edits)) {
            if (edits.drop) {
                draw_hooks::count_dropped(draw_hooks::kScaleform);
                return 1;
            }
            apply_draw_edits(edits, draw_hooks::kScaleform, d.obj, d.in);
            if (records) apply_draw_edits(edits, draw_hooks::kScaleform, ob, rin, false);
        }
    }
    if (!sf_record_then_token(ctx, std::move(d), std::move(records), obp, &rin)) return 0;
    g_sf_tokens.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

void appendf(std::string& s, const char* fmt, ...);
// The draw's state - targets, blend, depth-stencil, viewport, scissors,
// primitive, rasterizer - from the wrapper's context state; not the programs
// or user data.
void wrapper_fill_state(const WrapperState& w, GpuDrawInputs& in) {
    in.prim = w.prim;
    in.target_mask = w.target_mask;
    for (int t = 0; t < 8; ++t) {
        if ((w.rt_set >> t) & 1) std::memcpy(in.color[t], w.rt[t], sizeof(in.color[t]));
        else std::memset(in.color[t], 0, sizeof(in.color[t]));
        in.blend[t] = w.blend[t];
    }
    in.depth_control = w.ds_control;
    in.stencil_control = w.stencil_control;
    in.stencil_ref = in.stencil_ref_bf = w.stencil_ref;
    in.z_info = in.stencil_info = in.z_read_base = in.depth_size = in.depth_view = in.htile_base = 0;
    if (w.dsv_set) {
        in.z_info = w.dsv[0];
        in.stencil_info = w.dsv[1];
        in.z_read_base = w.dsv[2];
        in.depth_size = w.dsv[6];
        in.depth_view = w.dsv[8];
        in.htile_base = w.dsv[9];
    }
    in.render_control = w.render_control;
    in.su_sc_mode = w.su_sc_mode;
    in.clip_cntl = w.clip;
    in.vte_cntl = w.vte;
    in.sc_mode_cntl_0 = w.sc_mode;
    std::memcpy(in.vport, w.vport, sizeof(in.vport));
    in.screen_scissor[0] = w.screen_scissor[0];
    in.screen_scissor[1] = w.screen_scissor[1];
    in.vport_scissor[0] = w.vport_scissor[0];
    in.vport_scissor[1] = w.vport_scissor[1];
    in.base_vertex = static_cast<std::int32_t>(w.indx_offset);
}
bool wrapper_complete_inputs(std::uint64_t cb, GpuDrawInputs& in, std::uint32_t* index_type) {
    WrapperState w;
    if (!wrapper_state_copy(cb, w)) return false;
    wrapper_fill_state(w, in);
    *index_type = w.index_size & 1;
    return true;
}

// An emitter hook for a draw from a caller that is not a GX draw method (the
// gamma pass, the present draw, whatever else emits through the wrapper): 0
// not taken, 2 the token replaces the packet.
int wrapper_draw(Kind kind, const std::uint64_t* f, std::uint64_t caller) {
    const bool gx_caller = caller >= kGxImmediateLo && caller < kGxImmediateHi;
    if (gx_caller) return 0;
    if (kind == kEmitDispatch || kind == kEmitDispatchIndirect || kind == kEmitDispatchQueue) return 0;  // compute keeps its packets
    const bool kind_ok = kind == kEmitAuto || kind == kEmitIndex2 || kind == kEmitIndex2b || kind == kEmitOffset2;
    const std::uint64_t cb = f[5];
    WrapperState w_copy;
    const WrapperState* w = kind_ok && wrapper_state_copy(cb, w_copy) ? &w_copy : nullptr;
    const bool state_ok = w && w->vs_gnm && w->ps_gnm && (kind != kEmitOffset2 || w->index_base);
    if (!kind_ok || !state_ok) {
        if (kind_ok) g_wd_refused.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(g_sf_mu);
        if (g_wd_other_callers.size() < 64 || g_wd_other_callers.count(caller)) ++g_wd_other_callers[caller];
        return 0;
    }
    ScaleformDraw d;
    GpuDrawInputs& in = d.in;
    in = GpuDrawInputs{};
    d.builder = cb;
    for (int i = 0; i < 4; ++i) in.vs_pgm[i] = rd32(w->vs_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.vs_pgm[2] |= w->vs_mod;
    in.vs_out_cntl = rd32(w->vs_gnm + 8 + 0x18);
    for (int i = 0; i < 4; ++i) in.ps_pgm[i] = rd32(w->ps_gnm + 8 + 4 * static_cast<std::uint64_t>(i));
    in.ps_input_ena = rd32(w->ps_gnm + 8 + 0x18);
    in.ps_in_control = rd32(w->ps_gnm + 8 + 0x20);
    in.cb_shader_mask = rd32(w->ps_gnm + 8 + 0x2c);
    in.ps_col_format = rd32(w->ps_gnm + 8 + 0x14);
    sf_ps_inputs(w->vs_gnm, w->ps_gnm, in);
    std::memcpy(in.vs_user, w->user[2], sizeof(in.vs_user));
    std::memcpy(in.ps_user, w->user[1], sizeof(in.ps_user));
    {
        // BBHOST_GLITCH=1: the gamma pass with nothing in the pixel stage's
        // s[2:3] (its lookup table's T# is read through it: a black frame).
        static const bool watch = [] {
            const char* e = std::getenv("BBHOST_GLITCH");
            return e && e[0] == '1';
        }();
        static std::atomic<int> logs{0};
        if (watch && caller == kGammaPassDraw && !in.ps_user[2] && !in.ps_user[3] && logs.fetch_add(1, std::memory_order_relaxed) < 60) {
            host_log("glitch: gamma pass at flip %llu on cb 0x%llx (made at flip %u): PS s[2:3] is 0, %s; PS slots set %04x, "
                     "s[0] set at %u, s[4] at %u",
                     static_cast<ull>(hle_video_flip_count()), static_cast<ull>(cb), w->created_flip,
                     !(w->set[1] & 0xc) ? "never set on this context" : ("last set at flip " + std::to_string(w->set_flip[1][2] & ~1u)).c_str(),
                     w->set[1], w->set_flip[1][0] & ~1u, w->set_flip[1][4] & ~1u);
        }
    }
    d.stage[0].named = w->set[2];
    d.stage[1].named = w->set[1];
    wrapper_fill_state(*w, in);
    in.complete = true;
    d.obj = GxDrawObjects{};
    d.obj.geometry = true;
    d.obj.count = static_cast<std::uint32_t>(kind == kEmitOffset2 ? f[3] : f[4]);
    d.obj.instances = w->instances ? w->instances : 1;
    d.obj.caller = caller;
    d.obj.call_flip = hle_video_flip_count();
    d.obj.call_frame = hle_gnm_call_frame();
    d.obj.vtx_ud = 0xff;
    if (kind == kEmitIndex2 || kind == kEmitIndex2b) {
        d.obj.indexed = true;
        d.obj.index_va = f[3];
        d.obj.index_type = w->index_size & 1;
        d.obj.index_known = true;
    } else if (kind == kEmitOffset2) {
        // 0x1474420(cb, index offset, count): the index buffer the wrapper bound.
        d.obj.indexed = true;
        d.obj.index_type = w->index_size & 1;
        d.obj.index_va = (w->index_base & ~1ull) + f[4] * (d.obj.index_type ? 4 : 2);
        d.obj.index_known = true;
    }
    if (!d.obj.count) return 0;
    // Its state as descriptions, from the wrapper's words.
    ids_from_words(in, kGxFromWrapper, d.obj);
    if (draw_hooks::on()) [[unlikely]] {
        // A plugin's on_draw: dropped, no token (taken, so its packets do not run either).
        draw_hooks::Edits edits;
        if (offer_middleware_draw(BB_DRAW_FROM_WRAPPER, d.obj, &edits)) {
            if (edits.drop) {
                draw_hooks::count_dropped(draw_hooks::kWrapper);
                return 2;
            }
            apply_draw_edits(edits, draw_hooks::kWrapper, d.obj, in);
        }
    }
    if (!sf_record_then_token(cb - 0x10, std::move(d))) return 0;
    g_wd_taken[caller == kPresentDraw ? 1 : caller == kGammaPassDraw ? 0 : 2].fetch_add(1, std::memory_order_relaxed);
    if (caller != kPresentDraw && caller != kGammaPassDraw) {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        if (g_wd_taken_callers.size() < 64 || g_wd_taken_callers.count(caller)) ++g_wd_taken_callers[caller];
    }
    return 2;
}

// A dispatch emitted through the wrapper (GX's Dispatch method,
// YEBIS's compute passes, the flip's two a frame) as a token from the
// wrapper's state: the compute program (0x1475840) and its user data (stage
// 0), the workgroup counts from the call, an indirect dispatch's arguments at
// SET_BASE plus the offset. 0 not taken, 1 token and packet (shadow), 2 the
// token replaces the packet.
// The dispatch emitter's callers that dispatch through GX's compute commit
// (gx_dispatch_commit 0x2acbe50, then the emitter on ctx + 0x10): GX's
// Dispatch and DispatchIndirect methods, the engine render context's inlined
// copies (0x25a2270 / 0x25a2320: GPU particles, the tone-map LUTs) and the
// flip's three (LUT copies, the depth-of-field LUT). Return addresses.
constexpr std::uint64_t kGxCsCommitCallers[] = {0x256960d, 0x256968f, 0x25a22ed, 0x25a23a0, 0x25d654b, 0x25d90df, 0x25d9bf0};
bool gx_cs_commit_caller(std::uint64_t caller) {
    for (const std::uint64_t c : kGxCsCommitCallers) {
        if (c == caller) return true;
    }
    return false;
}
// BBHOST_GX_DISPATCH_RECORDS: a dispatch through GX's compute commit takes
// its compute stage's records at the call, from the context's pending state,
// and the user data is built from them when it runs, as draws build theirs
// (1, the default); 0 takes the user data the commit's writers wrote.
const int g_ds_records_mode = [] {
    const char* e = std::getenv("BBHOST_GX_DISPATCH_RECORDS");
    return e && e[0] ? std::atoi(e) : 1;
}();
// Why a GX compute-commit dispatch got no records (the user data the
// writers wrote stands in): textures past slot 63, a descriptor list that
// could not be read, the shader not the commit's.
enum CsRecordsMiss { kCsMissShader, kCsMissList, kCsMissHighTextures, kCsMisses };
const char* const kCsMissName[kCsMisses] = {"the pending shader is not the one the commit bound", "the descriptor list could not be read",
                                             "textures past slot 63"};
std::atomic<std::uint64_t> g_cs_records_taken{0}, g_cs_records_missed[kCsMisses] = {};

// The compute stage's records for a dispatch through GX's compute commit,
// taken at the dispatch emitter right after the commit, from the context's
// pending state (ctx + 0xb730: samplers +0x1e70, shader-resource views
// +0x1ef0, constant buffers +0x22f0, the shader +0x2360, UAVs +0x2368) the way
// gx_commit_compute_stage (0x2acbe90) builds its records: a view's 32 bytes
// at +0x10, a UAV's at +0x10, a sampler's 16 (an empty slot: the default at
// 0x586c8b0), a constant buffer's V# over its renamed address (the
// context's map at ctx + 0xb3c0) with memory type 0x6e, the shader's own
// buffer (+0xd2, the V# at +0xf0) at slot 15; the context block (ctx +
// 0xb2f0) for a descriptor of type 7 or 0x14; the shader's masks (+0, +8,
// +0x10) and descriptor list (+0xe0, count +0xe8).
bool snapshot_cs_records(std::uint64_t ctx, GxStageRecords& s, CsRecordsMiss* why) {
    const std::uint64_t st = ctx + 0xb730;
    const std::uint64_t shader = rd64(st + 0x2360);
    if (!shader || rd64(ctx + 0x1fc8) != shader) {
        *why = kCsMissShader;
        return false;
    }
    s.compute = true;
    s.ndesc = 0;
    s.cb_hashed = 0;
    s.cb_proofed = 0;
    s.obj_tex_set = 0;
    s.obj_smp_set = 0;
    s.obj_cb_set = 0;
    s.obj_smp_default = 0;
    s.cs_smp_set = 0;
    s.has_ctx_block = false;
    // The count is a dword (the commit zero-extends it; what follows it in
    // the object is something else), and the commit takes at most 64.
    std::uint64_t table = 0;
    std::uint32_t count = 0;
    if (!safe_read(shader, s.mask, sizeof(s.mask)) || !safe_read(shader + 0xe0, &table, 8) || !safe_read(shader + 0xe8, &count, 4)) {
        *why = kCsMissList;
        return false;
    }
    count = std::min<std::uint32_t>(count, 64);
    if (count && !safe_read(table, s.desc, static_cast<std::size_t>(count) * 4)) {
        *why = kCsMissList;
        return false;
    }
    if (s.mask[1]) {
        *why = kCsMissHighTextures;
        return false;
    }
    s.ndesc = count;
    std::uint64_t fp = 1469598103934665603ull ^ s.ndesc;
    for (std::uint32_t i = 0; i < s.ndesc; ++i) fp = (fp ^ s.desc[i]) * 1099511628211ull;
    s.desc_fp = s.ndesc ? fp | 1 : 0;
    // The slots the commit fills: the shader's masks, and every slot a
    // descriptor names (a record of a slot outside the masks is whatever the
    // context's arrays held, which a native build leaves zero).
    std::uint64_t tex = s.mask[0];
    std::uint32_t smp = static_cast<std::uint32_t>(s.mask[2] & 0xffff), cbs = static_cast<std::uint32_t>((s.mask[2] >> 16) & 0xffff),
                  uavs = static_cast<std::uint32_t>((s.mask[2] >> 36) & 0xff);
    for (std::uint32_t i = 0; i < s.ndesc; ++i) {
        const std::uint32_t type = s.desc[i] & 0xff, slot = (s.desc[i] >> 16) & 0xff;
        switch (type) {
            case 0x0: case 0x1: case 0xd: case 0xe: if (slot < 64) tex |= 1ull << slot; break;
            case 0x2: case 0x3: case 0xf: case 0x10: if (slot < 8) uavs |= 1u << slot; break;
            case 0x4: case 0x11: if (slot < 16) smp |= 1u << slot; break;
            case 0x5: case 0x12: if (slot < 16) cbs |= 1u << slot; break;
            case 0x7: case 0x14: s.has_ctx_block = true; break;
            default: break;
        }
    }
    if (s.has_ctx_block) s.has_ctx_block = safe_read(ctx + 0xb2f0, s.ctx_block, sizeof(s.ctx_block));
    for (std::uint64_t m = tex; m; m &= m - 1) {
        const int j = __builtin_ctzll(m);
        const std::uint64_t view = rd64(st + 0x1ef0 + 8 * static_cast<std::uint64_t>(j));
        if (view && safe_read(view + 0x10, s.obj_tex + j * 32, 32)) {
            s.obj_tex_set |= 1ull << j;
            s.obj_tex_id[j] = gx_object_id(view);
        }
    }
    for (std::uint32_t m = uavs; m; m &= m - 1) {
        const int j = __builtin_ctz(m);
        const std::uint64_t uav = rd64(st + 0x2368 + 8 * static_cast<std::uint64_t>(j));
        if (uav && safe_read(uav + 0x10, s.obj_smp + j * 32, 32)) s.obj_smp_set |= 1u << j;
        if (uav && gxvk::census()) gxvk::census_view_bound(uav, 5);
    }
    for (std::uint32_t m = smp; m; m &= m - 1) {
        const int j = __builtin_ctz(m);
        const std::uint64_t obj = rd64(st + 0x1e70 + 8 * static_cast<std::uint64_t>(j));
        if (safe_read(obj ? obj : guest(kDefaultSamplerCache), s.smp_cache + j * 16, 16)) s.cs_smp_set = static_cast<std::uint16_t>(s.cs_smp_set | (1u << j));
    }
    const std::uint64_t map = ctx + 0xb3c0;
    for (std::uint32_t m = cbs & 0x3fff; m; m &= m - 1) {
        const int j = __builtin_ctz(m);
        const std::uint64_t cb = rd64(st + 0x22f0 + 8 * static_cast<std::uint64_t>(j));
        if (!cb) continue;
        const std::uint64_t addr = dynamic_buffer_address(map, cb + 0x18);
        const std::uint32_t size = rd32(cb + 0x2c);
        const std::uint32_t rec[4] = {static_cast<std::uint32_t>(addr), ((static_cast<std::uint32_t>(addr >> 32) & 0xfff) | 0x100000 | 0x8000),
                                      (size + 15) >> 4, 0x20077fac & 0xc7ffffff};
        std::memcpy(s.cb + j * 16, rec, sizeof(rec));
        s.obj_cb_set |= 1u << j;
    }
    // The shader's own constant buffer, slot 15 (gx_commit_compute_stage).
    std::uint8_t embedded = 0;
    if (((cbs >> 15) & 1) && safe_read(shader + 0xd2, &embedded, 1) && embedded && safe_read(shader + 0xf0, s.cb + 15 * 16, 16)) {
        s.obj_cb_set |= 1u << 15;
    }
    return true;
}

// BBHOST_GX_TOKEN_COUNTERS: the GPU particles' append/consume counters in
// the dispatch token, from the engine's objects. A shader that counts (bit 56
// of its misc mask: ds_append / ds_consume in GDS) has each bound UAV's
// hidden counter moved into GDS dword 8 + slot by GX's compute commit and
// back by gx_dispatch_post (0x2accf20), with DMA_DATA - D3D11's UAV counter
// with its initial count. The counter is the word past the buffer's records
// (sub_256e1c0: the holder's memory + its size - 8); the initial count is the
// one CSSetUnorderedAccessViews left at ctx + 0x1fd0 + 4 * slot (sub_2569560;
// -1 keeps the count the word holds), read by the commit at the call. So the
// token carries {word, set to N or kept} for each, and the command processor
// needs neither the moves nor its model of GDS.
//   2 the token's counters; the moves are not written (their two call
//     sites, in the commit and the post, are patched out). The only mode now:
//     1 (the moves written and walked, the token's compared with them) and 0
//     (the moves alone) bound the counters from DMA_DATA packets, which no
//     list carries since nothing walks the command buffers - every counting
//     dispatch ran with no counter. Any other value is said once
//     (hle_gx_trace_arm) and taken as 2.
const char* const g_token_counters_asked = std::getenv("BBHOST_GX_TOKEN_COUNTERS");
const int g_token_counters = 2;
std::atomic<std::uint64_t> g_tc_dispatches{0}, g_tc_counters{0}, g_tc_set{0}, g_tc_kept{0}, g_tc_no_view{0};
bool g_gds_moves_nopped = false;  // the two moves are not written (hle_gx_trace_arm)
// The UAV counters of a dispatch through GX's compute commit, into d (true
// when its shader counts). ctx: the GX context (the command buffer - 0x10).
bool take_cs_counters(std::uint64_t ctx, const GxStageRecords& s, GpuDispatch& d) {
    const std::uint64_t misc = s.mask[2];
    if (!((misc >> 56) & 1)) return false;
    const std::uint32_t uavs = static_cast<std::uint32_t>((misc >> 36) & 0xff);
    if (!uavs) return false;
    const std::uint64_t st = ctx + 0xb730;
    d.gds_base = 8;  // GDS byte 0x20: the commit's 0x20 + 4 * slot
    for (std::uint32_t m = uavs; m; m &= m - 1) {
        const int j = __builtin_ctz(m);
        const std::uint64_t view = rd64(st + 0x2368 + 8 * static_cast<std::uint64_t>(j));
        const std::uint64_t holder = view ? rd64(view + 8) : 0;
        if (!holder) {
            g_tc_no_view.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        GpuDispatch::GdsCounter& c = d.gds[j];
        c.word = rd64(holder + 0x20) + rd32(holder + 0x30) - 8;
        c.buffer_id = rd32(holder + 0x28) & 0xffffff;  // GX's resource id (engine/gx_resources.h)
        const std::uint32_t init = rd32(ctx + 0x1fd0 + 4 * static_cast<std::uint64_t>(j));
        c.start = init == 0xffffffffu ? GpuDispatch::kGdsKeep : GpuDispatch::kGdsSet;
        c.value = init == 0xffffffffu ? 0 : init;
        (c.start == GpuDispatch::kGdsSet ? g_tc_set : g_tc_kept).fetch_add(1, std::memory_order_relaxed);
        g_tc_counters.fetch_add(1, std::memory_order_relaxed);
    }
    d.gds_from_token = g_token_counters == 2;
    g_tc_dispatches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

struct DispatchRecord {
    GpuDispatch d;
    std::uint64_t caller = 0;
    // A dispatch through GX's compute commit: its compute stage's records
    // (snapshot_cs_records), which its user data is built from.
    std::shared_ptr<GxStageRecords> cs;
    // YEBIS's compute pass from YEBIS's own state (native_yebis_dispatch): the
    // windows its stage-0 build stashed, written on the GPU's timeline before
    // the dispatch, as the constant engine's dumps were.
    std::shared_ptr<yebis_bind::Work> yebis;
};
std::mutex g_ds_mu;
std::unordered_map<std::uint64_t, DispatchRecord> g_ds_records;
std::map<std::uint64_t, std::uint64_t> g_ds_callers, g_ds_refused_callers;  // under g_ds_mu
std::atomic<std::uint64_t> g_ds_tokens{0}, g_ds_refused{0}, g_ds_unmatched{0}, g_ds_run{0};
// Why a dispatch got no token and is left to its packet (the fallback, which
// the command processor does not run: counted there, case a): no compute
// program seen on its command buffer, an indirect dispatch whose arguments'
// base was not seen, no room for the token.
enum DsRefusal { kDsRefNoProgram, kDsRefNoBase, kDsRefNotWritten, kDsRefusals };
const char* const kDsRefusalName[kDsRefusals] = {"no compute program seen on its command buffer", "no indirect-argument base seen",
                                                 "the token could not be written"};
std::atomic<std::uint64_t> g_ds_refused_why[kDsRefusals] = {};
// What a dispatch token takes of its command buffer's wrapper state: the
// compute program and the indirect arguments' base - not the ~1.6 KiB of
// graphics state a copy of the whole WrapperState was.
struct ComputeWrapperState {
    std::uint64_t cs_gnm = 0, indirect_base = 0;
    std::uint32_t user[16] = {};
    std::uint16_t set = 0;
};
bool wrapper_compute_copy(std::uint64_t cb, ComputeWrapperState& out) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    const WrapperState* w = wrapper_state_of_locked(cb);
    if (!w) return false;
    out.cs_gnm = w->cs_gnm;
    out.indirect_base = w->indirect_base;
    std::memcpy(out.user, w->user[0], sizeof(out.user));
    out.set = w->set[0];
    return true;
}
void refuse_dispatch(DsRefusal why, std::uint64_t caller) {
    g_ds_refused.fetch_add(1, std::memory_order_relaxed);
    g_ds_refused_why[why].fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_ds_mu);
    if (g_ds_refused_callers.size() < 64 || g_ds_refused_callers.count(caller)) ++g_ds_refused_callers[caller];
}
// A dispatch that falls back to its packet while the compute stage's packets
// are not written (g_cs_packets_dead): their image, written before the
// dispatch's packet as the register file would have had it - the program
// from its command buffer's last SetCsShader, the user data as this thread's
// compute writers wrote it in call order, and for an indirect dispatch the
// arguments' base. SET_SH_REG and SET_BASE as Gnm writes them.
void write_cs_image(std::uint64_t cb, const ComputeWrapperState* w, bool indirect) {
    if (!g_cs_packets_dead) return;
    std::uint32_t pk[48];
    std::size_t n = 0;
    const auto sh = [&](std::uint32_t reg, const std::uint32_t* v, std::uint32_t count) {
        pk[n++] = 0xC0007602u | (count << 16);
        pk[n++] = reg;
        for (std::uint32_t k = 0; k < count; ++k) pk[n++] = v[k];
    };
    if (w && w->cs_gnm) {
        std::uint32_t regs[7];
        if (safe_read(w->cs_gnm + 8, regs, sizeof regs)) {
            sh(0x20c, regs, 2);      // COMPUTE_PGM_LO/HI
            sh(0x212, regs + 2, 2);  // COMPUTE_PGM_RSRC1/2
            sh(0x207, regs + 4, 3);  // COMPUTE_NUM_THREAD_X/Y/Z
        }
    }
    sh(0x240, t_cs_user.user, 16);   // COMPUTE_USER_DATA_0..15
    if (indirect && w && w->indirect_base) {
        pk[n++] = (rd32(cb + 0x28) & 2) | 0xC0021100u;  // SET_BASE, the indirect arguments' table
        pk[n++] = 1;
        pk[n++] = static_cast<std::uint32_t>(w->indirect_base) & 0xfffffff8u;
        pk[n++] = static_cast<std::uint32_t>(w->indirect_base >> 32) & 0xffu;
    }
    std::uint64_t cmd = rd64(cb + 0x10), end = rd64(cb + 0x8);
    if (cmd && end >= cmd && (end - cmd) / 4 < n) {
        const std::uint64_t fn = rd64(cb + 0x18), arg = rd64(cb + 0x20);
        const bool refilled = fn && (hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(fn)), cb, n, arg,
                                                                   (end - cmd) / 4) & 0xff);
        cmd = rd64(cb + 0x10);
        end = rd64(cb + 0x8);
        if (!refilled) cmd = 0;
    }
    if (!cmd || end < cmd || (end - cmd) / 4 < n) {
        g_cs_images_failed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(cmd)), pk, n * 4);
    const std::uint64_t next = cmd + n * 4;
    std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(cb + 0x10)), &next, sizeof next);
    g_cs_images.fetch_add(1, std::memory_order_relaxed);
}

constexpr std::uint64_t kYebisDispatchSite = 0x15fbd4a;  // yebis_gnm_dispatch's call of the dispatch emitter returns here
void check_yebis_dispatch(const std::uint32_t* user, std::uint32_t loaded);
int wrapper_dispatch(Kind kind, const std::uint64_t* f, std::uint64_t caller) {
    if (kind != kEmitDispatch && kind != kEmitDispatchQueue && kind != kEmitDispatchIndirect) return 0;
    GxCostTimer hook_timer(kCostDispatchHook);
    const std::uint64_t cb = f[5];
    ComputeWrapperState w_copy;
    const ComputeWrapperState* w = wrapper_compute_copy(cb, w_copy) ? &w_copy : nullptr;
    if (!w || !w->cs_gnm) {
        refuse_dispatch(kDsRefNoProgram, caller);
        write_cs_image(cb, w, kind == kEmitDispatchIndirect);
        return 0;
    }
    if (kind == kEmitDispatchIndirect && !w->indirect_base) {
        refuse_dispatch(kDsRefNoBase, caller);
        write_cs_image(cb, w, true);
        return 0;
    }
    if (g_ud_trace) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1, std::memory_order_relaxed) < 20) {
            host_log("ud-trace: dispatch from 0x%llx cb 0x%llx, compute slots set %04x (this buffer's %04x)", static_cast<ull>(caller),
                     static_cast<ull>(cb), t_cs_user.set, w->set);
        }
    }
    DispatchRecord r;
    const std::uint64_t regs = w->cs_gnm + 8;
    r.d.code_va = (static_cast<std::uint64_t>(rd32(regs + 4) & 0xff) << 40) | (static_cast<std::uint64_t>(rd32(regs)) << 8);
    r.d.rsrc1 = rd32(regs + 8);
    r.d.rsrc2 = rd32(regs + 12);
    r.d.threads[0] = rd32(regs + 16);
    r.d.threads[1] = rd32(regs + 20);
    r.d.threads[2] = rd32(regs + 24);
    // The user data the program loads (USER_SGPR, RSRC2 bits 1-5), as this
    // thread's compute writers wrote it in call order; the registers past them
    // are not the program's, and stay 0.
    const unsigned loaded = (r.d.rsrc2 >> 1) & 0x1f;
    std::memcpy(r.d.user_data, t_cs_user.user, sizeof(r.d.user_data));
    for (unsigned k = loaded; k < 16; ++k) r.d.user_data[k] = 0;
    if (caller == kYebisDispatchSite) check_yebis_dispatch(r.d.user_data, loaded);
    if (kind == kEmitDispatchIndirect) {
        r.d.indirect_va = w->indirect_base + (f[4] & 0xffffffff);
        r.d.dim[0] = r.d.dim[1] = r.d.dim[2] = 1;
    } else {
        r.d.dim[0] = static_cast<std::uint32_t>(f[4]);
        r.d.dim[1] = static_cast<std::uint32_t>(f[3]);
        r.d.dim[2] = static_cast<std::uint32_t>(f[2]);
    }
    r.caller = caller;
    // Through GX's compute commit: the compute stage's records, which the
    // user data is built from when the dispatch runs (as a draw's is).
    if (g_ds_records_mode && gx_cs_commit_caller(caller)) {
        GxCostTimer records_timer(kCostDispatchRecords);
        auto rec = std::make_shared<GxStageRecords>();
        CsRecordsMiss why = kCsMissShader;
        if (snapshot_cs_records(cb - 0x10, *rec, &why)) {
            if (g_token_counters) take_cs_counters(cb - 0x10, *rec, r.d);
            r.cs = std::move(rec);
            g_cs_records_taken.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_cs_records_missed[why].fetch_add(1, std::memory_order_relaxed);
        }
    }
    // The record first, then the token, the lock not held over the write
    // (as for Scaleform's: the refill can wait for the command processor).
    const std::uint64_t id = next_native_id();
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        // The command processor takes each record as it walks the token; this
        // many outstanding would be thousands of flips behind.
        if (g_ds_records.size() > 65536) {
            host_log("gx-dispatch: %zu dispatch records outstanding: dropped (their dispatches will not run)", g_ds_records.size());
            g_ds_records.clear();
        }
        g_ds_records[id] = std::move(r);
    }
    if (!write_native_token(cb - 0x10, kGxDispatchMagic, id)) {
        {
            std::lock_guard<std::mutex> lk(g_ds_mu);
            g_ds_records.erase(id);
        }
        refuse_dispatch(kDsRefNotWritten, caller);
        write_cs_image(cb, w, kind == kEmitDispatchIndirect);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        if (g_ds_callers.size() < 64 || g_ds_callers.count(caller)) ++g_ds_callers[caller];
    }
    g_ds_tokens.fetch_add(1, std::memory_order_relaxed);
    return 2;
}

const GpuDispatch* dispatch_token_impl(std::uint64_t id) {
    DispatchRecord r;
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        const auto it = g_ds_records.find(id);
        if (it == g_ds_records.end()) {
            g_ds_unmatched.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        r = std::move(it->second);
        g_ds_records.erase(it);
    }
    // YEBIS's windows, into their ring slots in stream order, before the
    // dispatch that reads them.
    if (r.yebis) yebis_bind::run_ordered(*r.yebis);
    // The records stay alive until the next token on this thread: the
    // command processor runs the dispatch before it walks another.
    static thread_local GpuDispatch t_ds;
    static thread_local std::shared_ptr<GxStageRecords> t_ds_cs;
    t_ds = r.d;
    t_ds_cs = std::move(r.cs);
    t_ds.cs_records = t_ds_cs.get();
    g_ds_run.fetch_add(1, std::memory_order_relaxed);
    return &t_ds;
}

// YEBIS's compute pass (yebis_gnm_dispatch 0x15fbd10: ctx, x, y, z) as a
// dispatch token from YEBIS's own state, as its draws are (native_yebis). The
// method's pre (sub_15f9d20) builds stage 0's resources through the constant
// engine - WRITE_CONST_RAM of the changed records, DUMP_CONST_RAM of each
// window into its ring slot, the CE/DE counters that keep the ring from lapping
// the GPU - writes the user data with the graphics writers on stage 0, binds
// the program and, when its 0x30 dwords are dirty, writes them with a
// WRITE_DATA; then the dispatch packet and the post's INCREMENT_DE_COUNTER.
// The last thing in the stream that used the constant engine. Here stage 0 is
// built with yebis_bind as the draws' stages are, the user data comes from
// what it resolved, the windows and the 0x30 dwords go on the GPU's timeline
// at the token (dispatch_token_impl), and the method does not run.
//   2 as above. The only mode now: 1 (ours predicts, the game's method runs
//     and its writers' user data is compared with ours) and 0 (the game's
//     method) left the pass's tables to the constant engine's dumps, which the
//     command processor counts and does not run - the passes read slots
//     nobody filled. Any other value is said once (hle_gx_trace_arm) and
//     taken as 2.
const char* const g_yebis_dispatch_asked = std::getenv("BBHOST_GX_YEBIS_DISPATCH");
const int g_yebis_dispatch = 2;
std::atomic<std::uint64_t> g_yd_native{0}, g_yd_game{0}, g_yd_refused{0}, g_yd_checked{0}, g_yd_slots{0}, g_yd_slots_differ{0};
thread_local bool t_yd_predicted = false;
thread_local std::uint32_t t_yd_user[16] = {};
thread_local std::uint16_t t_yd_written = 0;

std::uint64_t native_yebis_dispatch(const std::uint64_t* f) {
    const int mode = g_yebis_dispatch;
    if (!mode) return 0;
    const std::uint64_t ctx = f[5];
    const std::uint64_t state = ctx ? rd64(ctx + 0x28) : 0, cb = ctx ? rd64(ctx + 8) : 0;
    const std::uint64_t cs = state ? rd64(state + 0x158) : 0;
    const std::uint32_t count = cs ? (rd32(cs) >> 24) & 0xff : 0;
    if (!cb || !cs || !count || count > 64 || !yebis_bind::table_known(cs + 0x28, count) || yebis_bind::mode() == 0) {
        g_yd_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    std::uint64_t block[64] = {};
    auto work = std::make_shared<yebis_bind::Work>();
    if (mode == 1) {
        // Predict, without moving YEBIS's rings or marks: the game's build follows.
        yebis_bind::build_stage(state, 0, cs + 0x28, count, block, *work, true);
        std::memset(t_yd_user, 0, sizeof(t_yd_user));
        t_yd_written = yebis_bind::user_data(state, 0, cs + 0x28, count, block, t_yd_user);
        t_yd_predicted = true;
        g_yd_game.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (!yebis_bind::build_stage(state, 0, cs + 0x28, count, block, *work, false)) {
        // Refused part way (no room for the windows): the stage is half built,
        // which the game's builder cannot finish either - count it; the
        // game's method runs on whatever it finds.
        g_yd_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    DispatchRecord r;
    const std::uint64_t regs = cs + 8;  // gnm_set_cs_shader's argument: the Gnm CS shader's registers
    r.d.code_va = (static_cast<std::uint64_t>(rd32(regs + 4) & 0xff) << 40) | (static_cast<std::uint64_t>(rd32(regs)) << 8);
    r.d.rsrc1 = rd32(regs + 8);
    r.d.rsrc2 = rd32(regs + 12);
    r.d.threads[0] = rd32(regs + 16);
    r.d.threads[1] = rd32(regs + 20);
    r.d.threads[2] = rd32(regs + 24);
    yebis_bind::user_data(state, 0, cs + 0x28, count, block, r.d.user_data);
    const unsigned loaded = (r.d.rsrc2 >> 1) & 0x1f;
    for (unsigned k = loaded; k < 16; ++k) r.d.user_data[k] = 0;
    r.d.dim[0] = static_cast<std::uint32_t>(f[4]);
    r.d.dim[1] = static_cast<std::uint32_t>(f[3]);
    r.d.dim[2] = static_cast<std::uint32_t>(f[2]);
    // The pre's WRITE_DATA of the pass's 0x30 dwords, when they are dirty.
    if (rd8(state + 0x260)) {
        yebis_bind::add_copy(*work, rd64(state + 0x198), reinterpret_cast<const void*>(static_cast<std::uintptr_t>(state + 0x1a0)), 0x30 * 4);
        wr8(state + 0x260, 0);
    }
    // What the pre and post leave in YEBIS's state: the program bound, no
    // ring lapped since, the pass over.
    wr8(state + 0x180, 0);
    wr8(state + 0x187, 0);
    wr8(state + 0xa14, 0);
    r.caller = kYebisDispatchSite;
    r.yebis = std::move(work);
    const std::uint64_t id = next_native_id();
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        if (g_ds_records.size() > 65536) g_ds_records.clear();
        g_ds_records[id] = std::move(r);
    }
    if (!write_native_token(cb - 0x10, kGxDispatchMagic, id)) {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        g_ds_records.erase(id);
        // The stage is built and the rings moved: the dispatch is lost, as a
        // dispatch whose token could not be written is (counted).
        refuse_dispatch(kDsRefNotWritten, kYebisDispatchSite);
        return 1;
    }
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        if (g_ds_callers.size() < 64 || g_ds_callers.count(kYebisDispatchSite)) ++g_ds_callers[kYebisDispatchSite];
    }
    g_ds_tokens.fetch_add(1, std::memory_order_relaxed);
    g_yd_native.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

// BBHOST_GX_YEBIS_DISPATCH=1: the user data the game's writers set for the
// YEBIS dispatch about to be tokenized, against what ours predicted.
void check_yebis_dispatch(const std::uint32_t* user, std::uint32_t loaded) {
    if (!t_yd_predicted) return;
    t_yd_predicted = false;
    g_yd_checked.fetch_add(1, std::memory_order_relaxed);
    for (std::uint32_t k = 0; k < loaded && k < 16; ++k) {
        if (!((t_yd_written >> k) & 1)) continue;
        g_yd_slots.fetch_add(1, std::memory_order_relaxed);
        if (user[k] == t_yd_user[k]) continue;
        if (g_yd_slots_differ.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("gx-dispatch: YEBIS's dispatch user data s[%u]: the game's writers 0x%08x, ours 0x%08x", k, user[k], t_yd_user[k]);
        }
    }
}
void report_state_packets() {
    std::uint64_t calls = 0, dwords = 0;
    std::string by_kind;
    for (int k = 0; k < kKinds; ++k) {
        const std::uint64_t n = g_state_packets_skipped[k].load();
        if (!n) continue;
        calls += n;
        dwords += n * state_packet_dwords(static_cast<Kind>(k));
        appendf(by_kind, " %s %llu;", kKindName[k], static_cast<ull>(n));
    }
    if (!calls) {
        host_log("gx-state: the wrapper's state packets are %s", skip_state_packets() ? "skipped (none seen)" : "written");
        return;
    }
    host_log("gx-state: %llu state packets not written (about %llu dwords, %.1f MiB): %s", static_cast<ull>(calls), static_cast<ull>(dwords),
             static_cast<double>(dwords) * 4 / (1 << 20), by_kind.c_str());
    if (g_cs_packets_dead) {
        host_log("gx-state: dispatches that fell back to their packet with the compute stage's image written before it: %llu (%llu with "
                 "no room for it)",
                 static_cast<ull>(g_cs_images.load()), static_cast<ull>(g_cs_images_failed.load()));
    }
    std::uint64_t dead_calls = 0, dead_dwords = 0;
    std::string dead_by;
    for (std::size_t i = 0; i < kDeadWriterCount; ++i) {
        const std::uint64_t n = g_dead_calls[i].load();
        if (!n) continue;
        dead_calls += n;
        dead_dwords += n * gnm_dead_writer(i).dwords;
        appendf(dead_by, " %s %llu;", gnm_dead_writer(i).what, static_cast<ull>(n));
    }
    if (dead_calls) {
        host_log("gx-state: %llu dead packets not written (about %llu dwords, %.1f MiB):%s", static_cast<ull>(dead_calls),
                 static_cast<ull>(dead_dwords), static_cast<double>(dead_dwords) * 4 / (1 << 20), dead_by.c_str());
    }
}

// (BBHOST_CP_WRITERS) the packet writers' callers. What the dead writers
// wrote is the decomp's report (decomp/gx/dead_packets.cpp).
void report_cp_writers() {
    if (!g_cp_writers) return;
    std::lock_guard<std::mutex> lk(g_cp_writers_mu);
    for (std::size_t i = 0; i < kCensusWriterCount + kDeadWriterCount; ++i) {
        const std::uint64_t n = g_cp_writer_calls[i].load();
        if (!n) continue;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> rows;
        for (const auto& [caller, k] : g_cp_writer_callers[i]) rows.push_back({k, caller});
        std::sort(rows.rbegin(), rows.rend());
        std::string by;
        for (std::size_t r = 0; r < rows.size() && r < 40; ++r) appendf(by, " 0x%llx %llu;", static_cast<ull>(rows[r].second), static_cast<ull>(rows[r].first));
        host_log("cp-writers: %s: %llu calls from %zu callers:%s", cp_writer_name(i), static_cast<ull>(n), rows.size(), by.c_str());
    }
}

void report_dispatch_tokens() {
    if (!g_ds_tokens.load() && !g_ds_refused.load()) return;
    std::string callers, refused;
    {
        std::lock_guard<std::mutex> lk(g_ds_mu);
        for (const auto& [c, n] : g_ds_callers) appendf(callers, " 0x%llx %llu;", static_cast<ull>(c), static_cast<ull>(n));
        for (const auto& [c, n] : g_ds_refused_callers) appendf(refused, " 0x%llx %llu;", static_cast<ull>(c), static_cast<ull>(n));
    }
    {
        std::string missed;
        for (int k = 0; k < kCsMisses; ++k) {
            if (const std::uint64_t m = g_cs_records_missed[k].load()) appendf(missed, " %s %llu;", kCsMissName[k], static_cast<ull>(m));
        }
        host_log("gx-dispatch: compute records taken at %llu dispatches through GX's compute commit; not taken:%s",
                 static_cast<ull>(g_cs_records_taken.load()), missed.empty() ? " none" : missed.c_str());
        if (g_yd_native.load() || g_yd_game.load() || g_yd_refused.load()) {
            host_log("gx-dispatch: YEBIS's compute passes from YEBIS's state (BBHOST_GX_YEBIS_DISPATCH=%d): %llu as tokens with stage 0 "
                     "built by ours, %llu left to the game's method and its constant engine (%llu checked against ours: %llu user-data "
                     "slots, %llu differing), %llu refused (a table ours does not know, or no room for its windows)",
                     g_yebis_dispatch, static_cast<ull>(g_yd_native.load()), static_cast<ull>(g_yd_game.load()),
                     static_cast<ull>(g_yd_checked.load()), static_cast<ull>(g_yd_slots.load()), static_cast<ull>(g_yd_slots_differ.load()),
                     static_cast<ull>(g_yd_refused.load()));
        }
        if (g_tc_dispatches.load()) {
            host_log("gx-dispatch: GPU particle counters taken with the token from the UAVs (BBHOST_GX_TOKEN_COUNTERS=%d): %llu counting "
                     "dispatches, %llu counters (%llu set to an initial count, %llu kept), %llu UAV slots with no view; the moves through "
                     "GDS %s",
                     g_token_counters, static_cast<ull>(g_tc_dispatches.load()), static_cast<ull>(g_tc_counters.load()),
                     static_cast<ull>(g_tc_set.load()), static_cast<ull>(g_tc_kept.load()), static_cast<ull>(g_tc_no_view.load()),
                     g_gds_moves_nopped ? "not written" : "written");
        }
    }
    if (g_gx_cost_enabled) {
        const auto per = [](int k) {
            const std::uint64_t c = g_gx_cost_n[k].load();
            return static_cast<ull>(c ? g_gx_cost_ns[k].load() / c : 0);
        };
        host_log("gx-dispatch: cost on the recording threads, ns each: the dispatch hook %llu (%llu calls), of which the compute records %llu (%llu)",
                 per(kCostDispatchHook), static_cast<ull>(g_gx_cost_n[kCostDispatchHook].load()), per(kCostDispatchRecords),
                 static_cast<ull>(g_gx_cost_n[kCostDispatchRecords].load()));
    }
    {
        std::string why;
        for (int k = 0; k < kDsRefusals; ++k) {
            if (const std::uint64_t m = g_ds_refused_why[k].load()) appendf(why, " %s %llu;", kDsRefusalName[k], static_cast<ull>(m));
        }
        host_log("gx-dispatch: dispatches left to their packets (fallbacks, not run) by reason:%s", why.empty() ? " none" : why.c_str());
    }
    host_log("gx-dispatch: tokens %llu (run %llu, unmatched %llu) by caller:%s refused %llu by caller:%s",
             static_cast<ull>(g_ds_tokens.load()), static_cast<ull>(g_ds_run.load()), static_cast<ull>(g_ds_unmatched.load()),
             callers.empty() ? " none;" : callers.c_str(), static_cast<ull>(g_ds_refused.load()), refused.empty() ? " none" : refused.c_str());
}

// The depth-stencil clear pass (0x2ab5f50: ctx, depth view, resource,
// stencil, flags; the depth in xmm0, which the pass reads back from
// ctx+0xb650): HTILE is filled with the clear word over the view's slices
// and a quad writes the depth and stencil. The fill token carries the depth
// and the stencil; the host's HTILE clear applies both at the target's next
// draw, so the draw is not needed.
std::uint64_t native_clear_pass(const std::uint64_t* f) {
    if (g_clear_views && clear_dsv_view(f) && g_clear_views == 2) return 1;
    if (!g_native_fills) return 0;
    const std::uint64_t ctx = f[5], view = f[4], res = f[3];
    if (!ctx || !view || !res) return 0;
    const std::uint32_t stencil = static_cast<std::uint32_t>(f[2]) & 0xff;
    float depth;
    std::memcpy(&depth, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ctx + 0xb650)), 4);
    const auto scaled = static_cast<std::uint32_t>(std::floor(depth * 16383.0f));
    const bool stencil_plane = (rd32(view + 4) >> 29) & 1;  // 0x1472750: byte 7 bit 5
    const bool htile = (rd32(view) >> 29) & 1;              // 0x1472730: byte 3 bit 5
    const std::uint32_t word = stencil_plane ? (((scaled << 4) & 0x3fff0) | (scaled << 18)) : (scaled << 18);
    GuestFill fill{};
    for (float& c : fill.rgba) std::memcpy(&c, &word, 4);
    fill.clear_known = true;
    std::memcpy(&fill.depth_clear, &depth, 4);
    fill.stencil_clear = stencil;
    if (htile) {
        const std::uint64_t size = static_cast<std::uint64_t>(hle_call_guest<std::int64_t>(guest_fn(kHtileSizeGetter), view)) & 0xffffffff;
        const std::uint32_t slice_start = rd32(view + 0x20) & 0x7ff, slice_max = (rd32(view + 0x20) >> 13) & 0x7ff;
        const std::uint64_t base = static_cast<std::uint64_t>(rd32(view + 0x24)) << 8;
        if (!size || !base) {
            g_wd_clear_refused.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        std::uint64_t va = base;
        if (slice_start) {
            const std::uint32_t slices = slice_max + 1 - slice_start;
            if (slices) va += (size / slices) * slice_start;
        }
        fill.va = va;
        fill.bytes = (size + 15) & ~15ull;
    } else {
        // No HTILE: the pass only draws its quad, and only when asked to clear
        // a plane the target has (0x2ab5f50: flags bit 0 depth, bit 1 stencil).
        const std::uint32_t flags = static_cast<std::uint32_t>(f[1]);
        const bool wanted = (flags & 1) || ((flags & 2) && stencil_plane);
        const std::uint64_t base = static_cast<std::uint64_t>(rd32(view + 8)) << 8;  // DB_Z_READ_BASE
        if (!base) {
            g_wd_clear_refused.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        if (!wanted) {
            g_wd_clear_nothing.fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        fill.va = base;
        fill.bytes = 0;
        fill.depth_target = true;
        g_wd_clear_no_htile.fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<GuestFill> fills{fill};
    if (!fill_token(ctx, std::move(fills))) return 0;
    g_wd_clear_tokens.fetch_add(1, std::memory_order_relaxed);
    return 1;
}

void report_wrapper_draws() {
    if (!g_wd_taken[0].load() && !g_wd_taken[1].load() && !g_wd_taken[2].load() && !g_wd_skipped_depth.load() && !g_wd_clear_tokens.load() &&
        !g_wd_refused.load() && !g_yebis_state_built.load()) return;
    std::string others, taken;
    {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        for (const auto& [caller, n] : g_wd_other_callers) appendf(others, " 0x%llx %llu;", static_cast<ull>(caller), static_cast<ull>(n));
        for (const auto& [caller, n] : g_wd_taken_callers) appendf(taken, " 0x%llx %llu;", static_cast<ull>(caller), static_cast<ull>(n));
    }
    host_log("gx-wrapper: other callers whose draws took a token:%s; YEBIS tokens completed from the wrapper's state %llu, state missing %llu",
             taken.empty() ? " none" : taken.c_str(), static_cast<ull>(g_yebis_state_built.load()), static_cast<ull>(g_yebis_state_missing.load()));
    host_log("gx-wrapper: draw tokens from the wrapper's state: gamma pass %llu, present %llu, refused (no programs) %llu, not written %llu; "
             "passes skipped: depth decompress %llu, colour eliminate %llu; clear-pass tokens %llu (of them depth targets without HTILE %llu; "
             "passes asked to clear nothing %llu, refused %llu); wrapper draws left on the packet path by caller:%s",
             static_cast<ull>(g_wd_taken[0].load()), static_cast<ull>(g_wd_taken[1].load()), static_cast<ull>(g_wd_refused.load()),
             static_cast<ull>(g_sf_unwritten.load()), static_cast<ull>(g_wd_skipped_depth.load()), static_cast<ull>(g_wd_skipped_colour.load()),
             static_cast<ull>(g_wd_clear_tokens.load()), static_cast<ull>(g_wd_clear_no_htile.load()), static_cast<ull>(g_wd_clear_nothing.load()),
             static_cast<ull>(g_wd_clear_refused.load()), others.empty() ? " none" : others.c_str());
}

// Per-shader compiles: the GX shader creators
// (0x2566d00 and 0x2566f20 build container types 1, 5 and 6; 0x25672d0 builds
// pixel shaders, type 2, through 0x2575280; 0x25673e0 compute shaders, type 4,
// through 0x2572db0) take the Sony shader container in rdx and its size in ecx;
// the renderer learns each shader when the game creates it.
void note_shader_created(int creator, std::uint64_t va, std::uint32_t size) {
    if (!va || size < 0x40 || size > (16u << 20)) return;
    std::vector<std::uint8_t> bytes(size);
    if (!safe_read(va, bytes.data(), size)) return;
    host_gpu_note_shader_created(creator, bytes.data(), bytes.size(), hle_video_flip_count());
}

// frame: r9 r8 rcx rdx rsi rdi, then the return address (see emit_stub).
// Returns nonzero when the host did the method's work; the stub then returns
// to the method's caller without running it.
GUEST_ABI std::uint64_t gx_hook(std::uint64_t id, const std::uint64_t* f) {
    if (id >= kKinds) {
        const std::size_t i = static_cast<std::size_t>(id - kKinds);
        if (i < kDeadWriterCount) {
            // A dead packet writer (BBHOST_GX_DEAD_WRITERS=1).
            g_dead_calls[i].fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        // A census writer (BBHOST_CP_WRITERS): who called it; it runs.
        const std::size_t w = i - kDeadWriterCount;
        if (w >= kCensusWriterCount + kDeadWriterCount) return 0;
        g_cp_writer_calls[w].fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t caller = bn(f[6]);
        std::lock_guard<std::mutex> lk(g_cp_writers_mu);
        std::map<std::uint64_t, std::uint64_t>& m = g_cp_writer_callers[w];
        if (m.size() < 1024 || m.count(caller)) ++m[caller];
        return 0;
    }
    if (id == kCreateHullShader) {
        note_shader_created(4, f[3], static_cast<std::uint32_t>(f[2]));
        gx_objects_watch_creator(const_cast<std::uint64_t*>(f));  // the object gets an id at the return
        return 0;
    }
    if (id >= kCreateShader156 && id <= kCreateComputeShader) {
        note_shader_created(static_cast<int>(id - kCreateShader156), f[3], static_cast<std::uint32_t>(f[2]));
        gx_objects_watch_creator(const_cast<std::uint64_t*>(f));  // the object gets an id at the return
        return 0;
    }
    if (id == kUpdateSubresource) {
        note_update(f);
        return 0;
    }
    if (id == kCopyStructureCount) return native_count_copy(f);
    if (id == kYebisDispatch) return native_yebis_dispatch(f);
    if (id == kCopyBuffers || id == kCopyBuffer) return native_copy(static_cast<Kind>(id), f);
    if (id == kYebisDraw) return native_yebis(f);
    if (id == kClearColour) {
        g_wd_skipped_colour.fetch_add(1, std::memory_order_relaxed);
        clear_colour_cost(f);
        return 1;
    }
    if (id == kFill) return native_fill(f);
    if (id == kClearRtv) return native_clear_rtv(f);
    if (id == kUploadTexture) return native_upload(f);
    if (id == kCopyTexture) return native_copy_texture(f);
    if (id >= kScaleformDraw && id <= kScaleformDrawAuto) return native_scaleform_draw(static_cast<Kind>(id), f);
    if (id >= kSetIndexBuffer && id <= kSetCsQueue) return wrapper_note(static_cast<Kind>(id), f);
    if (id == kDepthDecompress) {
        g_wd_skipped_depth.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }
    if (id == kDepthStencilClearPass) return native_clear_pass(f);
    // A writer called from GX's methods as ours (decomp/gx/draw.cpp) has the
    // game's return address from the method here, as the range checks and
    // the compute commit's callers below know it.
    const std::uint64_t ret = decomp_gx::game_return(f[6]);
    const std::uint64_t flip = hle_video_flip_count();
    if (id < kEmitAuto) {
        GxRec& r = t_last;
        r.kind = static_cast<Kind>(id);
        r.native_id = 0;
        r.tid = tid();
        r.ret = ret;
        r.ctx = f[5];
        r.state = f[4];
        r.flip = flip;
        r.frame = hle_gnm_call_frame();
        r.arg[0] = f[3];
        r.arg[1] = f[2];
        r.arg[2] = f[1];
        r.arg[3] = f[0];
        r.indirect_va = 0;
        if (id == kDrawIndirect || id == kDrawIndexedIndirect) {
            const std::uint64_t memory = f[3] ? rd64(f[3] + 0x20) : 0;
            r.indirect_va = memory ? memory + (f[2] & 0xffffffff) : 0;
        }
        if (is_dispatch(static_cast<int>(id))) {
            snapshot_compute(r, r.state);
        } else {
            GxCostTimer timer(kCostCall);
            snapshot(r, r.state);
            // Every draw builds its inputs from GX and takes a token, a
            // tessellated one included (its state and user data were checked
            // field by field against the registers it would have written: 0
            // differing over 379,602 draws, the patch count included).
            r.in_ok = build_inputs(r, r.in);
            if (r.in_ok && !r.in.program_fp) r.in.program_fp = program_fingerprint(r.in);  // build_inputs' link entry may have it
            if (r.kind > kDrawIndexedIndirect) g_native_skipped.add(1, kSkipKind);
            else if (!r.in_ok) g_native_skipped.add(1, kSkipInputs);
            if (r.st[3].shader && g_gs_object_draws.fetch_add(1, std::memory_order_relaxed) < 6) {
                host_log("gx-native: %s from 0x%llx binds a geometry-shader object 0x%llx (VS 0x%llx, PS 0x%llx)%s%s",
                         kKindName[r.kind], static_cast<ull>(bn(r.ret)), static_cast<ull>(r.st[3].shader), static_cast<ull>(r.st[0].shader),
                         static_cast<ull>(r.st[4].shader), r.indirect_va ? ", indirect" : "",
                         r.in.gs ? "; it carries the GS" : "; drawn as VS/PS");
            }
            if (r.in_ok && native_draw_call(r)) return 1;
        }
        return 0;
    }
    // Emitter: the first argument is the Gnm command buffer {+0x8 end, +0x10 write pointer}.
    GxCostTimer timer(kCostEmit);
    const std::uint64_t cb = f[5];
    const std::uint64_t cmd = rd64(cb + 0x10), end = rd64(cb + 0x8);
    const std::uint64_t caller = bn(ret);
    // A utility draw's token from the wrapper's state.
    int wd = wrapper_draw(static_cast<Kind>(id), f, caller);
    if (!wd) wd = wrapper_dispatch(static_cast<Kind>(id), f, caller);
    if (g_gnm_sources) note_source(cb, cmd, end, wd == 2 ? kSourceWrapper : caller);
    // Anything else is a draw or dispatch left to its packet (counted where it was left: the hooks' fallbacks by
    // reason), which no command processor runs.
    return wd == 2 ? 1 : 0;
}

// The GX objects of the Scaleform draw last taken on this (CP) thread, for
// hle_gx_trace_objects.
thread_local GxDrawObjects t_objects;
thread_local bool t_objects_valid = false;
// The token draw being drawn, in its slot (or taken from the
// overflow map), until hle_gx_native_release.
thread_local NativeSlot* t_native_slot = nullptr;
thread_local NativeDraw t_native_overflow;
thread_local const GxDrawObjects* t_native_objects = nullptr;

void appendf(std::string& s, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    s += buf;
}

// The stub: core/thunk.h's thunk_emit_prologue_stub, over this hook's
// displaced prologue.
std::uint8_t* emit_stub(std::uint8_t* c, std::uint64_t id, void* host, std::uint64_t resume, const Hook& h) {
    return thunk_emit_prologue_stub(c, id, host, resume, h.bytes, h.n);
}

}  // namespace

namespace {
// What the arm placed (hle_gx_trace_hooks): its stub page, the methods it needs a token hook on, and those it has one on.
bool g_arm_page = false;
std::vector<std::string> g_hooks_wanted, g_hooks_placed;
}  // namespace

void hle_gx_trace_hooks(bool* page, std::vector<std::string>* wanted, std::vector<std::string>* placed) {
    if (page) *page = g_arm_page;
    if (wanted) *wanted = g_hooks_wanted;
    if (placed) *placed = g_hooks_placed;
}

void hle_gx_trace_arm(GuestMemory* mem) {
    // GX's draws and dispatches are drawn from the engine's objects: every draw
    // the hooks take runs from its host-draw token, without its Gnm packets.
    // Two switches that had check modes keep only the one that draws.
    for (const auto& [name, asked] : {std::pair<const char*, const char*>{"BBHOST_GX_TOKEN_COUNTERS", g_token_counters_asked},
                                      std::pair<const char*, const char*>{"BBHOST_GX_YEBIS_DISPATCH", g_yebis_dispatch_asked}}) {
        if (asked && *asked && std::strcmp(asked, "2") != 0)
            host_log("gx: %s=%s is not a mode any more (nothing walks the command buffers to feed it): 2, the only one", name, asked);
    }
    g_slide = mem->slide;
    g_image_size = mem->size;
    {
        const char* e = std::getenv("BBHOST_GX_PACKED_RECORDS");
        g_packed_records = e && e[0] ? std::atoi(e) : 1;
        if (e && e[0]) {
            host_log("gx-native: a draw's records %s (BBHOST_GX_PACKED_RECORDS=%d)", g_packed_records ? "packed at the call" : "handed over as the sparse set",
                     g_packed_records);
        } else {
            host_log("gx-native: a draw's records packed at the call, on the GX threads, which the command processor reads in one run "
                     "(BBHOST_GX_PACKED_RECORDS=0: the sparse set)");
        }
    }
    void* host = thunk_wrap(reinterpret_cast<void*>(&gx_hook));
    void* page = host_page_alloc(0x10000, true);  // a stub of up to ~230 bytes per hook (with the xmm save)
    if (!page) {
        host_log("gx: stub page allocation failed; trace off");
        draw_hooks::set_offered(false, "the GX trace is off (its stub page could not be allocated)");
        return;
    }
    g_arm_page = true;
    // Plugin API 31's on_draw: the game's draws are offered while their state is descriptions.
    if (gx_state_mode() == 0) {
        draw_hooks::set_offered(false, "GX's draws carry their state as register words here (BBHOST_GX_STATE=0)");
    } else {
        draw_hooks::set_offered(true, nullptr);
    }
    // GX's immediate methods and YEBIS's Gnm wrappers on the decomp list call
    // it themselves (decomp/gx/draw.cpp, decomp/yebis/gnm.cpp); no stub goes
    // over one that is placed.
    decomp_gx::g_yebis_draw_kind = kYebisDraw;
    decomp_gx::g_yebis_dispatch_kind = kYebisDispatch;
    decomp_gx::g_yebis_dispatch_hooked = g_yebis_dispatch != 0;
    decomp_gx::g_gx_hook_entry = host;
    auto* c = static_cast<std::uint8_t*>(page);
    int hooked = 0;
    for (std::uint64_t id = 0; id < kKinds; ++id) {
        if (id == kUpdateSubresource && !g_gx_cost_enabled && !g_watch_update && !g_upload_census && !gxvk::census() &&
            !gxvk::watch_writes() && !cb_capture::check_on())
            continue;
        if (id == kCopyStructureCount && !g_count_copies) continue;
        if (id == kYebisDispatch && !g_yebis_dispatch) continue;
        // Every hook the loop arms is one a draw or a dispatch is drawn through: needed (the start's check). Ours on the
        // decomp list stands for it (1, which calls gx_hook; 2, its compare stand-in).
        g_hooks_wanted.emplace_back(kKindName[id]);
        const int ours = id <= kDispatchIndirect ? decomp_placed(decomp_gx::kMethodNames[id])
                         : id == kYebisDraw     ? decomp_placed("yebis_gnm_draw_index")
                         : id == kYebisDispatch ? decomp_placed("yebis_gnm_dispatch")
                                                : 0;
        if (ours) g_hooks_placed.emplace_back(kKindName[id]);
        if (ours == 1) continue;
        const Hook& h = kHooks[id];
        const std::uint64_t va = g_slide + (h.va - kPreferredGuestSlide);
        if (va < mem->slide || va + h.n > mem->slide + mem->size) continue;
        auto* p = static_cast<std::uint8_t*>(guest_ptr(*mem, va));
        if (std::memcmp(p, h.bytes, h.n) != 0) {
            host_log("gx: %s at 0x%llx does not start with the expected prologue; not hooked", kKindName[id],
                     static_cast<ull>(h.va));
            continue;
        }
        const std::uint8_t* stub = c;
        c = emit_stub(c, id, host, va + h.n, h);
        const std::uint64_t lo = va & ~0xfffull, hi = (va + h.n + 0xfff) & ~0xfffull;
        if (!guest_protect_rwx(mem, lo, hi - lo)) {
            host_log("gx: cannot unprotect 0x%llx", static_cast<ull>(h.va));
            continue;
        }
        const std::uint64_t dest = reinterpret_cast<std::uint64_t>(stub);
        p[0] = 0xff;
        p[1] = 0x25;  // jmp [rip+0]
        std::memset(p + 2, 0, 4);
        std::memcpy(p + 6, &dest, 8);
        std::memset(p + 14, 0xcc, h.n - 14u);
        guest_protect_rx(mem, lo, hi - lo);
        ++hooked;
        if (!ours) g_hooks_placed.emplace_back(kKindName[id]);
    }
    // A prologue hook on one of the writers below (the dead writers, the
    // census writers): its stub, then a jump to it over the prologue.
    const auto hook_writer = [&](std::uint64_t bn_va, std::uint8_t n, const std::uint8_t* bytes, std::uint64_t id, const char* what) {
        Hook h{};
        h.va = bn_va;
        h.n = n;
        std::memcpy(h.bytes, bytes, sizeof(h.bytes));
        const std::uint64_t va = g_slide + (h.va - kPreferredGuestSlide);
        if (va < mem->slide || va + h.n > mem->slide + mem->size) return false;
        auto* p = static_cast<std::uint8_t*>(guest_ptr(*mem, va));
        if (std::memcmp(p, h.bytes, h.n) != 0) {
            host_log("gx: the writer of %s at 0x%llx does not start with the expected prologue; not hooked", what, static_cast<ull>(h.va));
            return false;
        }
        const std::uint8_t* stub = c;
        c = emit_stub(c, id, host, va + h.n, h);
        const std::uint64_t lo = va & ~0xfffull, hi = (va + h.n + 0xfff) & ~0xfffull;
        if (!guest_protect_rwx(mem, lo, hi - lo)) return false;
        const std::uint64_t dest = reinterpret_cast<std::uint64_t>(stub);
        p[0] = 0xff;
        p[1] = 0x25;
        std::memset(p + 2, 0, 4);
        std::memcpy(p + 6, &dest, 8);
        std::memset(p + 14, 0xcc, h.n - 14u);
        guest_protect_rx(mem, lo, hi - lo);
        return true;
    };
    int dead = 0;
    for (std::size_t i = 0; g_dead_writers && i < kDeadWriterCount; ++i) {
        const GnmDeadWriter& w = gnm_dead_writer(i);
        if (!w.dead) continue;  // written whatever the mode (prepareFlip's reservation)
        if (hook_writer(w.bn, w.n, w.bytes, kKinds + i, w.what)) ++dead;
    }
    if (g_dead_writers) host_log("gx: %d of %zu dead packet writers hooked; their packets are not written", dead, kDeadWriterCount);
    // BBHOST_CP_WRITERS: the census writers, and the dead writers unless hooked above - not the ones the decomp list
    // keeps ours whatever it is asked (the packet writers bbhost draws from: DecompFunction::required).
    int census = 0, ours = 0;
    for (std::size_t i = 0; g_cp_writers && i < kCensusWriterCount + kDeadWriterCount; ++i) {
        const bool is_dead = i >= kCensusWriterCount;
        if (is_dead && g_dead_writers) continue;
        const std::uint8_t* bytes = is_dead ? gnm_dead_writer(i - kCensusWriterCount).bytes : kCensusWriters[i].bytes;
        const std::uint64_t bn_va = is_dead ? gnm_dead_writer(i - kCensusWriterCount).bn : kCensusWriters[i].va;
        const std::uint8_t n = is_dead ? gnm_dead_writer(i - kCensusWriterCount).n : kCensusWriters[i].n;
        if (decomp_placed_at(bn_va)) {
            ++ours;
            continue;
        }
        if (hook_writer(bn_va, n, bytes, kCensusIdBase + i, cp_writer_name(i))) ++census;
    }
    if (g_cp_writers) {
        host_log("gx: BBHOST_CP_WRITERS: %d of %zu packet writers hooked for the census (callers in the exit report); %d stay ours", census,
                 kCensusWriterCount + kDeadWriterCount, ours);
    }
    // BBHOST_CP_DEAD_PACKETS: what the dead writers - ours, on the decomp list
    // (decomp/gx/dead_packets.cpp) - write. Nothing (every draw is a token),
    // and for the context registers only while no check asks for them; the
    // game's packets for the writers BBHOST_CP_DEAD_KEEP names and the ones the
    // table keeps. With the
    // census or the hooks above the decomp left the game's versions in place.
    {
        const bool on = g_dead_packets;
        const GnmDeadMode dead = g_dead_packets == 2 ? GnmDeadMode::kPoison : GnmDeadMode::kNothing;
        const bool context_dead = on && skip_state_packets();
        const std::uint64_t keep = gnm_dead_keep_mask(std::getenv("BBHOST_CP_DEAD_KEEP"));
        gnm_dead_writers_configure(on ? dead : GnmDeadMode::kWrite, context_dead ? dead : GnmDeadMode::kWrite, keep);
        // The compute stage's program, user data and indirect base: with
        // every dispatch a token, which carries them.
        g_cs_packets_dead = context_dead;
        host_log("gx: the compute stage's packets (its program, user data and indirect base) are %s",
                 g_cs_packets_dead ? "not written: every dispatch is a token, and a fallback writes their image before its packet"
                                   : "written");
        // The constant engine's counter steps: nothing dumps its RAM while
        // YEBIS's tables come from its own state (its binder and its compute
        // passes ours) and Gnmx's draws are tokens. Its waits stay the game's
        // packets - their callers NOP over them (decomp/gx/constant_engine.cpp).
        const bool ce_dead = g_cs_packets_dead && yebis_bind::mode() == 1 && g_yebis_dispatch == 2;
        gnm_ce_configure(ce_dead);
        host_log("gx: the constant engine's counter steps are %s",
                 ce_dead ? "not written (nothing dumps its RAM); its waits, RAM writes and dumps are written" : "written, as all its packets");
        std::size_t ours = 0, nothing = 0, kept = 0;
        for (std::size_t i = 0; i < kDeadWriterCount; ++i) {
            if (!gnm_dead_writer_placed(i)) continue;
            ++ours;
            if (gnm_dead_writer(i).dead && ((keep >> i) & 1)) ++kept;
            if (decomp_comparing()) continue;  // the compare stand-ins write the game's packets
            if (gnm_dead_writer_mode(i) != GnmDeadMode::kWrite) ++nothing;
        }
        host_log("gx: dead packets: %zu of %zu writers ours (decomp), %zu of them write nothing%s (BBHOST_CP_DEAD_PACKETS=0 writes the game's "
                 "packets); prepareFlip's reservation writes its NOP%s%s",
                 ours, kDeadWriterCount, nothing, g_dead_packets == 2 ? " and return an address no caller can follow" : "",
                 kept ? (std::string("; ") + std::to_string(kept) + " kept writing by BBHOST_CP_DEAD_KEEP").c_str() : "",
                 on && !context_dead ? "; the context-register writers write theirs (BBHOST_GX_SKIP_STATE_PACKETS=0)" : "");
    }
    // BBHOST_GX_TOKEN_COUNTERS=2: the counters ride in the dispatch tokens, so
    // the DMA_DATA moves through GDS around a counting dispatch are not
    // written - the commit's load and the post's store, each one call of the
    // DMA writer whose result nothing reads, which is ours
    // (decomp/gx/dma.cpp) and writes nothing for those two callers. Only with
    // every compute-commit dispatch a token with its records (the defaults),
    // which is what carries them.
    {
        const bool gds_dead = g_token_counters == 2 && g_ds_records_mode;
        gnm_dma_configure(gds_dead);
        g_gds_moves_nopped = gds_dead && gnm_dma_placed();
        if (gds_dead) {
            host_log("gx: GPU particle counters in the dispatch tokens: the 2 moves through GDS %s",
                     g_gds_moves_nopped ? "not written (the DMA writer is ours)" : "written: the DMA writer is the game's");
        }
    }
    host_log("gx: %d of %d hooks armed", hooked, static_cast<int>(kKinds));
}

// BBHOST_GNM_SOURCES=1: the command-buffer pieces since the last call by
// source, largest first; empty when the switch is off.
std::string hle_gx_source_window() {
    if (!g_gnm_sources) return {};
    std::vector<std::pair<std::uint64_t, SourceCount>> rows;
    std::uint64_t jumps = 0, largest = 0;
    {
        std::lock_guard<std::mutex> lk(g_sources_mu);
        rows.assign(g_sources.begin(), g_sources.end());
        g_sources.clear();
        jumps = g_source_jumps;
        g_source_jumps = 0;
        largest = g_source_largest;
        g_source_largest = 0;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.dwords > b.second.dwords; });
    std::uint64_t pieces = 0, dwords = 0;
    for (const auto& [source, c] : rows) {
        pieces += c.pieces;
        dwords += c.dwords;
    }
    std::string out;
    appendf(out, "pieces %llu, dwords %llu, pieces across chunks %llu, largest piece %llu dwords, sources %zu;",
            static_cast<ull>(pieces), static_cast<ull>(dwords), static_cast<ull>(jumps), static_cast<ull>(largest), rows.size());
    for (std::size_t i = 0; i < rows.size() && i < 32; ++i) {
        const auto& [source, c] = rows[i];
        if (source == kSourceNative) {
            appendf(out, " native draw");
        } else if (source == kSourceCopy) {
            appendf(out, " copy token");
        } else if (source == kSourceScaleform) {
            appendf(out, " Scaleform token");
        } else if (source == kSourceWrapper) {
            appendf(out, " wrapper token");
        } else {
            appendf(out, " 0x%llx", static_cast<ull>(source));
        }
        appendf(out, " %llu pieces %llu dwords;", static_cast<ull>(c.pieces), static_cast<ull>(c.dwords));
    }
    return out;
}

// Stage 7: the command processor at a YEBIS token, whose draw its call stored
// as GX records (yebis_store): the slot taken as a GX-native draw's is (its
// records unpacked: YEBIS's never are packed), its objects the trace's for
// native_draw, released with hle_gx_native_release. Its user data are kept:
// the prep's two values and the fetch shader's slot, which no descriptor
// names; the named ones are built from the records. Null when the slot is not
// the token's (a GX draw's slot is at that index).
const GpuDrawInputs* hle_gx_yebis_take(std::uint64_t id) {
    NativeSlot& slot = native_slot(id);
    int expect = slot.state.load(std::memory_order_acquire);
    if (expect != 2 || slot.id != id || slot.fed ||
        !slot.state.compare_exchange_strong(expect, 4, std::memory_order_acquire, std::memory_order_relaxed)) {
        g_yebis_lost.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (slot.id != id) {
        slot.state.store(2, std::memory_order_release);
        g_yebis_lost.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    NativeDraw& draw = slot.draw;
    draw.objects.records = draw.records.get();
    t_native_slot = &slot;
    t_native_objects = &draw.objects;
    yebis_obj::g_taken.fetch_add(1, std::memory_order_relaxed);
    g_yebis_walked.fetch_add(1, std::memory_order_relaxed);
    return &draw.in;
}

void hle_gx_image_copy_token(std::uint64_t id) {
    GpuImageCopy c;
    {
        std::lock_guard<std::mutex> lk(g_image_copies_mu);
        const auto it = g_image_copies.find(id);
        if (it == g_image_copies.end()) {
            g_icopy_unmatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        c = it->second;
        g_image_copies.erase(it);
    }
    host_gpu_copy_image_region(c);
}

bool hle_gx_count_copy_token(std::uint64_t id, std::uint64_t* dst, std::uint64_t* src, bool* check) {
    std::lock_guard<std::mutex> lk(g_count_copies_mu);
    const auto it = g_count_copy_records.find(id);
    if (it == g_count_copy_records.end()) {
        g_cc_unmatched.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    *dst = it->second.dst;
    *src = it->second.src;
    *check = g_count_copies == 1;
    g_count_copy_records.erase(it);
    return true;
}

void hle_gx_depth_clear_rect_next(std::uint32_t extent, std::uint16_t x, std::uint16_t y, std::uint16_t w, std::uint16_t h) {
    t_clear_rect = ClearRect{extent, x, y, w, h};
}
bool hle_gx_depth_clear_rects_work() { return g_clear_views == 2; }
std::uint64_t hle_gx_depth_clear_rects_refused() { return g_cv_rects_refused.load(std::memory_order_relaxed); }

void hle_gx_clear_token(std::uint64_t id) {
    GpuClearView c;
    {
        std::lock_guard<std::mutex> lk(g_clear_views_mu);
        const auto it = g_clear_records.find(id);
        if (it == g_clear_records.end()) {
            g_cv_unmatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        c = it->second;
        g_clear_records.erase(it);
    }
    if (g_clear_views == 1) {
        GpuClearViewResult expect;
        host_gpu_clear_view(c, false, &expect);
        host_gpu_clear_view_check_begin(c, expect);
        return;
    }
    if (!host_gpu_clear_view(c, true) && g_cv_failed.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("gx-clear: the %s clear of view %u (words %08x %08x %08x) found no image to clear", c.depth ? "depth" : "colour", c.view_id,
                 c.depth ? c.z_info : c.color[0], c.depth ? c.z_read_base : c.color[3], c.depth ? c.depth_size : c.color[4]);
    }
}

void hle_gx_clear_words(const std::uint32_t* w) {
    GpuClearView c;
    std::memcpy(c.color, w, sizeof(c.color));
    std::memcpy(c.rgba, w + 5, sizeof(c.rgba));
    c.extent = w[9];
    c.gen = w[10];
    // The first clears of each target, for the record: what is cleared, and to what.
    static std::set<std::uint64_t> said;  // (the command processor's thread)
    if (said.size() < 24 && said.insert(static_cast<std::uint64_t>(c.color[0]) << 32 | c.color[4]).second) {
        GpuClearViewResult r;
        host_gpu_clear_view(c, false, &r);
        host_log("gx-clear: YEBIS clears its target 0x%llx (info %08x, %ux%u) to %g %g %g %g: %s", static_cast<ull>(static_cast<std::uint64_t>(c.color[0]) << 8),
                 c.color[4], c.extent >> 16, c.extent & 0xffff, c.rgba[0], c.rgba[1], c.rgba[2], c.rgba[3],
                 r.image ? "drawn into before" : "no image yet");
    }
    const char* why = nullptr;
    if (!host_gpu_clear_view_resolvable(c, &why) || !host_gpu_clear_view(c, true)) {
        if (g_cv_failed.fetch_add(1, std::memory_order_relaxed) < 8)
            host_log("gx-clear: YEBIS's clear of target 0x%llx (info %08x) not made: %s", static_cast<ull>(static_cast<std::uint64_t>(c.color[0]) << 8),
                     c.color[4], why ? why : "no image to clear");
    }
}

void hle_gx_upload_token(std::uint64_t id) {
    GuestUpload up;
    {
        std::lock_guard<std::mutex> lk(g_uploads_mu);
        const auto it = g_uploads.find(id);
        if (it == g_uploads.end()) {
            g_upload_unmatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        up = std::move(it->second);
        g_uploads.erase(it);
    }
    host_gpu_upload_region(up.base, up.tsharp, up.gen, up.mip, up.layer, up.x, up.y, up.w, up.h, up.data.data(), up.data.size(), up.row_bytes);
}

void hle_gx_fill_token(std::uint64_t id) {
    std::vector<GuestFill> fills;
    {
        std::lock_guard<std::mutex> lk(g_fills_mu);
        const auto it = g_fills.find(id);
        if (it == g_fills.end()) {
            g_fill_unmatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        fills = std::move(it->second);
        g_fills.erase(it);
    }
    for (const GuestFill& fl : fills) {
        g_fill_ranges.fetch_add(1, std::memory_order_relaxed);
        g_fill_bytes.fetch_add(fl.bytes, std::memory_order_relaxed);
        if (fl.depth_target) {
            std::uint32_t word;
            std::memcpy(&word, &fl.rgba[0], 4);
            host_gpu_depth_clear(fl.va, word, fl.stencil_clear);
            continue;
        }
        host_gpu_fill(fl.va, fl.bytes, fl.rgba, fl.clear_known ? fl.depth_clear : 0, fl.clear_known ? fl.stencil_clear : 0);
    }
}

void hle_gx_copy_token(std::uint64_t id) {
    std::vector<GuestCopy> copies;
    {
        std::lock_guard<std::mutex> lk(g_copies_mu);
        const auto it = g_copies.find(id);
        if (it == g_copies.end()) {
            g_copy_unmatched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        copies = std::move(it->second);
        g_copies.erase(it);
    }
    // BBHOST_COPY_TRACE=<flip>: each token of that flip and the next, with the
    // draw it falls before (BBHOST_DUMP_DRAWS lists the draws), for G9.
    static const long trace_flip = [] {
        const char* e = std::getenv("BBHOST_COPY_TRACE");
        return e ? std::strtol(e, nullptr, 10) : -1L;
    }();
    if (trace_flip >= 0) {
        const long flip = static_cast<long>(hle_video_flip_count());
        if (flip >= trace_flip && flip <= trace_flip + 1) {
            std::uint64_t bytes = 0;
            for (const GuestCopy& c : copies) bytes += c.bytes;
            host_log("copy-trace: flip %ld before draw %llu: %zu copies, %llu bytes; first 0x%llx -> 0x%llx (%llu bytes)", flip,
                     static_cast<ull>(host_gpu_draw_mark()), copies.size(), static_cast<ull>(bytes),
                     copies.empty() ? 0ull : static_cast<ull>(copies[0].src), copies.empty() ? 0ull : static_cast<ull>(copies[0].dst),
                     copies.empty() ? 0ull : static_cast<ull>(copies[0].bytes));
        }
    }
    // The copies in order. A run of copy-backs goes to the renderer under one
    // hold of its lock while each becomes a copy version (host_gpu_copy_backs);
    // the one a run stops at is copied on the GPU (host_gpu_copy_guest, what
    // host_gpu_copy_back does with a copy it cannot make a version of), and
    // every other copy goes one at a time as before. The counters are added
    // once, after: a locked add between two copies waited for the first one's
    // bytes to leave the write-combining buffers.
    std::uint64_t ranges = 0, bytes = 0;
    static thread_local std::vector<std::uint64_t> run_dst, run_src, run_bytes;
    static thread_local std::vector<std::uint32_t> run_at;
    static thread_local std::vector<std::uint8_t> run_class;
    // Stage 4b.3a(i): the batch's captures (one piece for the token), released once the token is walked.
    const std::uint32_t piece = !copies.empty() ? copies[0].piece : 0xffffffffu;
    for (std::size_t i = 0; i < copies.size();) {
        bool refused = false;
        if (copies[i].back && copies[i].bytes) {
            run_dst.clear();
            run_src.clear();
            run_bytes.clear();
            run_at.clear();
            run_class.clear();
            static const bool check = gxvk::copyback_check_wanted();
            for (std::size_t j = i; j < copies.size() && copies[j].back; ++j) {
                run_dst.push_back(copies[j].dst);
                run_src.push_back(copies[j].src);
                run_bytes.push_back(copies[j].bytes);
                run_at.push_back(copies[j].cap);
                run_class.push_back(copies[j].dst_class);
                if (check) gxvk::copyback_check(copies[j].src, copies[j].bytes, copies[j].seq);
            }
            const std::size_t took = cb_capture::on() ? host_gpu_copy_backs_captured(run_dst.data(), run_src.data(), run_bytes.data(), run_at.data(),
                                                                                    piece, run_dst.size(), run_class.data())
                                                      : host_gpu_copy_backs(run_dst.data(), run_src.data(), run_bytes.data(), run_dst.size(),
                                                                            run_class.data());
            for (std::size_t k = 0; k < took; ++k) bytes += copies[i + k].bytes;
            ranges += took;
            i += took;
            if (i >= copies.size() || !copies[i].back) continue;
            refused = true;  // copies[i]: no version (or no renderer); not asked twice
        }
        const GuestCopy& c = copies[i++];
        ++ranges;
        bytes += c.bytes;
        if (!c.bytes ||
            (c.back && !refused ? host_gpu_copy_back(c.dst, c.src, c.bytes, c.dst_class)
                                : host_gpu_copy_guest(c.dst, c.src, c.bytes, c.src_gen, c.dst_gen,
                                                      cb_capture::mode() == cb_capture::Mode::kOn ? c.cap : cb_capture::kNone, c.piece)))
            continue;
        if (g_copy_failed.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("gx-copy: buffer copy 0x%llx -> 0x%llx (%llu bytes) could not be recorded", static_cast<ull>(c.src),
                     static_cast<ull>(c.dst), static_cast<ull>(c.bytes));
        }
    }
    cb_capture::release(piece);
    g_copy_ranges.fetch_add(ranges, std::memory_order_relaxed);
    g_copy_bytes.fetch_add(bytes, std::memory_order_relaxed);
    static std::atomic<std::uint64_t> walked{0};
    if (walked.fetch_add(1, std::memory_order_relaxed) % 50000 == 49999) {
        host_log("gx-copy: calls %llu, tokens written %llu, walked %llu, copies %llu (%.1f MiB; render-target images %llu), failed %llu, "
                 "tokens without copies %llu, not written %llu",
                 static_cast<ull>(g_copy_calls.load()), static_cast<ull>(g_copy_tokens.load()), static_cast<ull>(walked.load()),
                 static_cast<ull>(g_copy_ranges.load()), static_cast<double>(g_copy_bytes.load()) / (1 << 20),
                 static_cast<ull>(host_gpu_guest_copy_targets()), static_cast<ull>(g_copy_failed.load()), static_cast<ull>(g_copy_unmatched.load()), static_cast<ull>(g_copy_unwritten.load()));
    }
}

// The CP met a Scaleform or wrapper draw's token whose record is in the map:
// the stage tables placed in the host ring, the user-data pointers filled in,
// the inputs handed to the CP's draw.
bool sf_place_tables(ScaleformDraw& d) {
    for (int s = 0; s < 2; ++s) {
        SfStage& st = d.stage[s];
        std::uint32_t* user = s == 0 ? d.in.vs_user : d.in.ps_user;
        // The uniform block as it was at the call, and its V# pointed there.
        if (!st.uniforms.empty() && st.uniform_ud >= 0) {
            const std::uint64_t va = host_gpu_ring_place(st.uniforms.data(), st.uniforms.size() * 4, 256);
            if (va) {
                std::uint32_t* v = st.uniform_direct ? user + st.uniform_ud
                                   : static_cast<std::size_t>(st.uniform_ud) + 1 < st.table.size() ? st.table.data() + st.uniform_ud
                                                                                                   : nullptr;
                if (v) {
                    v[0] = static_cast<std::uint32_t>(va);
                    v[1] = (v[1] & ~0xfffu) | (static_cast<std::uint32_t>(va >> 32) & 0xfff);
                    g_sf_uniforms_placed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        if (st.table.empty()) continue;
        const std::uint64_t va = host_gpu_ring_place(st.table.data(), st.table.size() * 4);
        if (!va) return false;
        for (int i = 0; i < st.nptrs; ++i) {
            const std::uint64_t p = va + static_cast<std::uint64_t>(st.ptrs[i].off) * 4;
            user[st.ptrs[i].ud] = static_cast<std::uint32_t>(p);
            user[st.ptrs[i].ud + 1] = static_cast<std::uint32_t>(p >> 32);
        }
    }
    return true;
}

// The last Scaleform token drawn on this (CP) thread, for a line that asks
// why its user data came out as it did (the glitch hunt).
struct SfLast {
    std::uint32_t n[2] = {}, nptrs[2] = {}, named[2] = {}, direct[2] = {};
    std::uint8_t ptr_ud[2][7] = {};
    std::uint32_t ptr_off[2][7] = {};
    std::uint32_t ps_user[4] = {};
};
thread_local SfLast t_sf_last;

// S7.4: the command processor takes a Scaleform draw's records from its token's
// slot. Its uniform blocks - kept at the call beside the slot (sf_obj::
// UniformSlot) - go into GX's tables ring here, as sf_place_tables puts them,
// and the records' slot-13 V#s point there (memory GX's ring holds: known at
// the draw).
void hle_gx_scaleform_prefetch(std::uint64_t id) {
    const sf_obj::UniformSlot& u = sf_obj::uniform_slot(id);
    const auto* lines = reinterpret_cast<const char*>(&u);
    for (std::size_t off = 0; off < sizeof(sf_obj::UniformSlot); off += 64) __builtin_prefetch(lines + off);
}

const GpuDrawInputs* hle_gx_scaleform_take(std::uint64_t id) {
    NativeSlot& slot = native_slot(id);
    int expect = slot.state.load(std::memory_order_acquire);
    if (expect != 2 || slot.id != id || slot.fed) return nullptr;
    if (!slot.state.compare_exchange_strong(expect, 4, std::memory_order_acquire, std::memory_order_relaxed)) return nullptr;
    if (slot.id != id) {
        slot.state.store(2, std::memory_order_release);
        return nullptr;
    }
    NativeDraw& draw = slot.draw;
    t_native_slot = &slot;  // (released by hle_gx_native_release, also on the way out below)
    const sf_obj::UniformSlot& u = sf_obj::uniform_slot(id);  // (the slot's: stored before it read ready)
    GxDrawRecords* const rec = draw.records.get();
    if (!rec) {
        sf_obj::g_unmatched.fetch_add(1, std::memory_order_relaxed);
        hle_gx_native_release();
        return nullptr;
    }
    for (int k = 0; k < 2; ++k) {
        GxStageRecords& s = rec->stage[k ? kGxRecordPixel : kGxRecordSet0];
        const int us = u.rec_slot[k];
        if (us < 0 || !((s.obj_cb_set >> us) & 1)) continue;
        const std::uint64_t va = u.dwords[k] ? host_gpu_ring_place(u.data(k), 4ull * u.dwords[k], 256) : 0;
        if (!va) {
            sf_obj::g_place_failed.fetch_add(1, std::memory_order_relaxed);
            hle_gx_native_release();
            return nullptr;
        }
        std::uint32_t v[4];
        std::memcpy(v, s.obj_cb + 16 * us, 16);
        v[0] = static_cast<std::uint32_t>(va);
        v[1] = (v[1] & ~0xfffu) | (static_cast<std::uint32_t>(va >> 32) & 0xfff);
        std::memcpy(s.obj_cb + 16 * us, v, 16);
        sf_obj::g_placed.fetch_add(1, std::memory_order_relaxed);
    }
    draw.objects.records = rec;
    t_native_objects = &draw.objects;
    sf_obj::g_taken.fetch_add(1, std::memory_order_relaxed);
    return &draw.in;
}

const GpuDrawInputs* hle_gx_scaleform_token(std::uint64_t id) {
    ScaleformDraw d;
    {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        const auto it = g_sf_draws.find(id);
        if (it == g_sf_draws.end()) {
            g_sf_unmatched.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        d = std::move(it->second);
        g_sf_draws.erase(it);
    }
    if (!sf_place_tables(d)) {
        g_sf_placed_failed.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    static thread_local GpuDrawInputs t_sf_in;
    t_sf_in = d.in;
    static const bool glitch = [] {
        const char* e = std::getenv("BBHOST_GLITCH");
        return e && e[0] == '1';
    }();
    for (int k = 0; glitch && k < 2; ++k) {
        const SfStage& st = d.stage[k];
        t_sf_last.n[k] = static_cast<std::uint32_t>(st.table.size());
        t_sf_last.nptrs[k] = static_cast<std::uint32_t>(st.nptrs);
        t_sf_last.named[k] = st.named;
        t_sf_last.direct[k] = st.direct;
        for (int i = 0; i < st.nptrs && i < 7; ++i) {
            t_sf_last.ptr_ud[k][i] = st.ptrs[i].ud;
            t_sf_last.ptr_off[k][i] = st.ptrs[i].off;
        }
    }
    if (glitch) std::memcpy(t_sf_last.ps_user, d.in.ps_user, sizeof(t_sf_last.ps_user));
    t_objects = d.obj;
    t_objects.records = nullptr;
    t_objects_valid = true;
    g_sf_drawn.fetch_add(1, std::memory_order_relaxed);
    return &t_sf_in;
}


// At exit (main.cpp's exit_reports), not in the periodic report.
void report_scaleform() {
    sf_census::report();
    {
        std::string why;
        for (int k = 0; k < sf_obj::kWhys; ++k)
            if (const std::uint64_t n = sf_obj::g_why[k].load()) appendf(why, " %s %llu;", sf_obj::kWhyName[k], static_cast<ull>(n));
        host_log("gx-scaleform: by identity (S7.4):%s taken by the CP %llu (uniform blocks placed %llu, not %llu; "
                 "no record in the map %llu); textures by an id %llu (a plane's or a GX texture's), by their words %llu; "
                 "colour targets by generation %llu, "
                 "not %llu; depth-stencil by generation %llu, not %llu", why.empty() ? " none;" : why.c_str(),
                 static_cast<ull>(sf_obj::g_taken.load()), static_cast<ull>(sf_obj::g_placed.load()), static_cast<ull>(sf_obj::g_place_failed.load()),
                 static_cast<ull>(sf_obj::g_unmatched.load()), static_cast<ull>(sf_obj::g_tex_by_id.load()),
                 static_cast<ull>(sf_obj::g_tex_by_words.load()), static_cast<ull>(sf_obj::g_rt_by_gen.load()),
                 static_cast<ull>(sf_obj::g_rt_no_gen.load()), static_cast<ull>(sf_obj::g_ds_by_gen.load()),
                 static_cast<ull>(sf_obj::g_ds_no_gen.load()));
        host_log("gx-scaleform:   textures %s", gx_scaleform_view_report().c_str());
    }
    std::uint64_t calls = 0;
    for (const auto& c : g_sf_calls) calls += c.load();
    if (!calls && !g_sf_tokens.load()) return;
    std::string refused;
    for (int k = 0; k < kSfRefusals; ++k) {
        if (const std::uint64_t n = g_sf_refused[k].load()) appendf(refused, " %s %llu;", kSfRefusalName[k], static_cast<ull>(n));
    }
    std::size_t pending;
    {
        std::lock_guard<std::mutex> lk(g_sf_mu);
        pending = g_sf_draws.size();
    }
    host_log("gx-scaleform: HAL draws hooked %llu (indexed %llu, instanced %llu, non-indexed %llu), tokens %llu, not written %llu, "
             "refused:%s draws with direct-SGPR slots %llu, no viewport flag %llu; walked but unmatched %llu, tables not placed %llu, drawn %llu, pending %zu",
             static_cast<ull>(calls), static_cast<ull>(g_sf_calls[0].load()), static_cast<ull>(g_sf_calls[1].load()),
             static_cast<ull>(g_sf_calls[2].load()), static_cast<ull>(g_sf_tokens.load()), static_cast<ull>(g_sf_unwritten.load()),
             refused.empty() ? " none;" : refused.c_str(), static_cast<ull>(g_sf_direct_layouts.load()), static_cast<ull>(g_sf_no_viewport.load()),
             static_cast<ull>(g_sf_unmatched.load()), static_cast<ull>(g_sf_placed_failed.load()), static_cast<ull>(g_sf_drawn.load()), pending);
}
std::string hle_gx_scaleform_last() {
    const SfLast& l = t_sf_last;
    std::string out;
    for (int k = 0; k < 2; ++k) {
        appendf(out, "%s: table %u dwords, named %08x, direct %08x, pointers", k ? "PS" : "VS", l.n[k], l.named[k], l.direct[k]);
        for (std::uint32_t i = 0; i < l.nptrs[k] && i < 7; ++i) appendf(out, " s[%u]->+%u", l.ptr_ud[k][i], l.ptr_off[k][i]);
        out += k ? "; " : "; ";
    }
    appendf(out, "PS user 0-3 %08x %08x %08x %08x", l.ps_user[0], l.ps_user[1], l.ps_user[2], l.ps_user[3]);
    return out;
}

// The exit report's line on GX's clears, fills and copies (the periodic
// gx-fill / gx-copy lines stop at the last 100,000th draw).
void report_clears_and_copies() {
    host_log("gx-clears-copies: fill calls %llu (colour clears by slice %llu, CMASK fast clears %llu), fill tokens %llu; buffer-copy calls %llu, "
             "tokens %llu; image-copy calls %llu, tokens %llu; upload calls %llu, tokens %llu; depth-stencil clear-pass tokens %llu",
             static_cast<ull>(g_fill_calls.load()), static_cast<ull>(g_fill_rtv_calls.load()), static_cast<ull>(g_fill_rtv_whole.load()),
             static_cast<ull>(g_fill_tokens.load()), static_cast<ull>(g_copy_calls.load()), static_cast<ull>(g_copy_tokens.load()),
             static_cast<ull>(g_icopy_calls.load()), static_cast<ull>(g_icopy_tokens.load()), static_cast<ull>(g_upload_calls.load()),
             static_cast<ull>(g_upload_tokens.load()), static_cast<ull>(g_wd_clear_tokens.load()));
    if (g_count_copies) {
        host_log("gx-count-copy: BBHOST_GX_COUNT_COPIES=%d: CopyStructureCount calls %llu, tokens %llu, refused %llu, not written %llu, "
                 "unmatched %llu", g_count_copies, static_cast<ull>(g_cc_calls.load()), static_cast<ull>(g_cc_tokens.load()),
                 static_cast<ull>(g_cc_refused.load()), static_cast<ull>(g_cc_unwritten.load()), static_cast<ull>(g_cc_unmatched.load()));
    }
    if (!g_clear_views) return;
    std::string refused;
    {
        std::lock_guard<std::mutex> lk(g_cv_refused_mu);
        for (const auto& [why, n] : g_cv_refused) appendf(refused, " %s %llu;", why.c_str(), static_cast<ull>(n));
    }
    host_log("gx-clear: BBHOST_GX_CLEAR_VIEWS=%d: colour clears %llu (tokens %llu), depth-stencil clears %llu (tokens %llu); views the "
             "registry did not see made %llu, extents from the resource %llu; depth clears by flags: none %llu, depth %llu, stencil %llu, "
             "both %llu; HTILE clears whose argument differs from the output merger's depth %llu; kept on the fill path:%s not written "
             "%llu, unmatched %llu, found no image %llu",
             g_clear_views, static_cast<ull>(g_cv_calls[0].load()), static_cast<ull>(g_cv_tokens[0].load()), static_cast<ull>(g_cv_calls[1].load()),
             static_cast<ull>(g_cv_tokens[1].load()), static_cast<ull>(g_cv_no_id.load()), static_cast<ull>(g_cv_extent_from_resource.load()),
             static_cast<ull>(g_cv_aspects[0].load()), static_cast<ull>(g_cv_aspects[1].load()), static_cast<ull>(g_cv_aspects[2].load()),
             static_cast<ull>(g_cv_aspects[3].load()), static_cast<ull>(g_cv_depth_differs.load()), refused.empty() ? " none;" : refused.c_str(),
             static_cast<ull>(g_cv_unwritten.load()), static_cast<ull>(g_cv_unmatched.load()), static_cast<ull>(g_cv_failed.load()));
    host_log("gx-clear: %s", host_gpu_clear_view_report().c_str());
}

std::uint64_t hle_menu_cover_flip() { return g_menu_cover_flip.load(std::memory_order_relaxed); }

void hle_gx_scaleform_report() {
    if (g_sf_uniforms_placed.load()) {
        host_log("gx-scaleform: %llu uniform blocks taken at the call and read from there (BBHOST_SF_UNIFORMS)",
                 static_cast<unsigned long long>(g_sf_uniforms_placed.load()));
    }
    if (g_menu_layer_draws.load()) {
        host_log("menus: full-screen layers brought to the screen's edges in %llu draws (%llu layers, %llu bands, %llu tiles of a picture; %llu of a "
                 "movie left in its shape; BBHOST_MENU_LAYERS=0: as large as the 16:9 stage)",
                 static_cast<unsigned long long>(g_menu_layer_draws.load()), static_cast<unsigned long long>(g_menu_layer_done[0].load()),
                 static_cast<unsigned long long>(g_menu_layer_done[1].load()), static_cast<unsigned long long>(g_menu_layer_done[2].load()),
                 static_cast<unsigned long long>(g_menu_layer_movies.load()));
    }
    if (g_view_check) {
        using ull = unsigned long long;
        host_log("gx: bound views' T#s as made %llu, changed since %llu, not registered %llu; samplers' S#s as made %llu, changed %llu, "
                 "not registered %llu",
                 static_cast<ull>(g_view_words[0][0].load()), static_cast<ull>(g_view_words[0][1].load()), static_cast<ull>(g_view_words[0][2].load()),
                 static_cast<ull>(g_view_words[1][0].load()), static_cast<ull>(g_view_words[1][1].load()), static_cast<ull>(g_view_words[1][2].load()));
    }
    report_scaleform();
    report_wrapper_draws();
    report_dispatch_tokens();
    report_state_packets();
    report_cp_writers();
    report_clears_and_copies();
}
const GpuDispatch* hle_gx_dispatch_token(std::uint64_t id) { return dispatch_token_impl(id); }


const GpuDrawInputs* hle_gx_native_token(std::uint64_t id) {
    count_own(g_native_seen);
    report_gx_costs();
    GxCostTimer timer(kCostToken);
    GxCostStamp stamp;
    // The call's record: in its ring slot, or in the overflow map.
    NativeSlot* slot = &native_slot(id);
    NativeDraw overflow;
    NativeDraw* draw = nullptr;
    // With stage 4b.1a's pool on, the slot is taken (4) once a pool thread
    // reading it has given it back: the pool reads it no more.
    // A slot the pool was never given is read by none of its threads: taken
    // as with the pool off.
    const bool pooled = gxvk_lists::pool() && (!skip_unfed() || slot->fed || slot->id != id);
    int expect = pooled ? native_unpinned(slot->state) : slot->state.load(std::memory_order_acquire);
    // Stage 4b.1b: a draw the pool has committed is read by no pool thread
    // again (each token is fed once, and its commit is published after the
    // slot was given back): taken with the load above, no CAS.
    if (expect == 2 && pooled && gxvk_lists::splice() && slot->id == id && host_gpu_list_committed(id)) {
        count_own(g_native_plain_takes);
    } else if (expect == 2 && pooled && slot->id == id) {
        while (expect == 2 && !slot->state.compare_exchange_weak(expect, 4, std::memory_order_acquire, std::memory_order_acquire)) {
            if (expect == 3) expect = native_unpinned(slot->state);
        }
    }
    if ((expect == 2 || expect == 4) && slot->id == id) {
        draw = &slot->draw;
    } else {
        slot = nullptr;
        std::lock_guard<std::mutex> lk(g_native_mu);
        const auto it = g_native_draws.find(id);
        if (it == g_native_draws.end()) {
            g_native_unmatched.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        overflow = std::move(it->second);
        g_native_draws.erase(it);
        draw = &overflow;
    }
    stamp.to(kCostTokenLookup);
    // The draw's inputs and objects are read where the call
    // left them - its slot, held until the draw is done
    // (hle_gx_native_release) - instead of copied out of it.
    if (!slot) {
        t_native_overflow = std::move(*draw);
        draw = &t_native_overflow;
    }
    // The slot was streamed past the caches, so every line of it is a
    // miss: ask for all of them at once, so the misses overlap instead of
    // coming one field at a time as the draw reads them (a copy used to
    // do that by walking the record in order).
    {
        const auto* in_lines = reinterpret_cast<const char*>(&draw->in);
        for (std::size_t off = 0; off < sizeof(GpuDrawInputs); off += 64) __builtin_prefetch(in_lines + off);
        const auto* obj_lines = reinterpret_cast<const char*>(&draw->objects);
        for (std::size_t off = 0; off < sizeof(GxDrawObjects); off += 64) __builtin_prefetch(obj_lines + off);
        // And the lines of the draw's records it will read: each stage's
        // header, descriptors and the view, sampler and constant-buffer
        // slots that are set. They were written on the recording thread and
        // are just as cold; whichever phase of the draw touched them first
        // paid for them one at a time.
        if (const GxDrawRecords* rec = draw->records.get()) {
            if (g_packed_records == 1) {
                prefetch_packed(rec, draw->records_bytes);
            } else {
                prefetch_records(*rec);
            }
        }
    }
    t_native_slot = slot;
    // BBHOST_GX_PACKED_RECORDS: the readers read the records unpacked
    // into this thread's own set (=2: and checked against the made ones).
    if (g_packed_records == 1 && draw->records) {
        draw->objects.records = unpack_records(draw->records.get());
    } else if (g_packed_records == 2 && draw->records && draw->packed) {
        const GxDrawRecords* unpacked = unpack_records(draw->packed.get());
        compare_unpacked(*draw->records, *unpacked);
        draw->objects.records = unpacked;
    } else {
        draw->objects.records = draw->records.get();
    }
    t_native_objects = &draw->objects;
    GpuDrawInputs& t_native_in = draw->in;
    // A token draw takes nothing from a register file: DB_RENDER_CONTROL 0, no
    // generic scissor, the depth and stencil clears captured at the HTILE fill
    // that asks for them (render.cpp); the PS input table, viewport scissor and
    // PA_SC_MODE_CNTL_0 as GX builds them. User data in slots no descriptor
    // names is 0 (the renderer builds the named slots from the records).
    std::memset(t_native_in.vs_user, 0, sizeof(t_native_in.vs_user));
    std::memset(t_native_in.ps_user, 0, sizeof(t_native_in.ps_user));
    const std::uint64_t drawn = g_native_drawn.load(std::memory_order_relaxed);  // (this thread's alone)
    g_native_drawn.store(drawn + 1, std::memory_order_relaxed);
    if (drawn % 100000 == 99999 && host_tooling()) {
        std::size_t pending = 0;
        std::string stale;
        {
            // Calls whose token has not come back within 20,000 later tokens, by caller.
            std::lock_guard<std::mutex> lk(g_native_mu);
            pending = g_native_draws.size() + g_native_slot_pending.load();
            std::map<std::tuple<std::uint64_t, int, std::uint64_t>, std::uint64_t> old;
            for (const auto& [key, draw] : g_native_draws) {
                if (key + 20000 < id) ++old[{bn(draw.ret), draw.kind, draw.ctx}];
            }
            for (const auto& [k, n] : old) {
                if (stale.size() > 600) break;
                appendf(stale, " %s from 0x%llx ctx 0x%llx: %llu;", kKindName[std::get<1>(k)], static_cast<ull>(std::get<0>(k)),
                        static_cast<ull>(std::get<2>(k)), static_cast<ull>(n));
            }
        }
        if (!stale.empty()) host_log("gx-native: calls whose token did not come back:%s", stale.c_str());
        {
            host_log("yebis: draws %llu, tokens written %llu (not written %llu), taken by the command processor %llu, a token "
                     "without its draw %llu",
                     static_cast<ull>(g_yebis_calls.load()), static_cast<ull>(g_yebis_tokens.load()),
                     static_cast<ull>(g_yebis_unwritten.load()), static_cast<ull>(g_yebis_walked.load()),
                     static_cast<ull>(g_yebis_lost.load()));
            if (const std::uint64_t n = g_yebis_ns_n.load()) {
                host_log("yebis: a flipped draw costs %llu ns reading the state and %llu ns building it, of which "
                         "%llu ns is ours and %llu ns the guest's calls (sub_15f7840 itself %llu ns)",
                         static_cast<ull>(g_yebis_ns_host.load() / n), static_cast<ull>(g_yebis_ns_builders.load() / n),
                         static_cast<ull>(g_yebis_ns_native.load() / n), static_cast<ull>((g_yebis_ns_builders.load() - g_yebis_ns_native.load()) / n),
                         static_cast<ull>(g_yebis_ns_build_only.load() / n));
                std::string per;
                for (int k = 0; k < 6; ++k) {
                    appendf(per, " %s %llu;", kYebisCallName[k], static_cast<ull>(g_yebis_ns_call[k].load() / n));
                }
                host_log("yebis:   ns a draw by call:%s", per.c_str());
                yebis_bind::report();
            }
            if (g_yebis_flipped.load() || g_yebis_flip_failed.load()) {
                host_log("yebis: draws run from their token %llu, left to the method %llu",
                         static_cast<ull>(g_yebis_flipped.load()), static_cast<ull>(g_yebis_flip_failed.load()));
            }
            yebis_obj::report();
            if (g_yebis_inventory) {
                std::string stages;
                for (int k = 0; k < 8; ++k) {
                    if (const std::uint64_t n = g_yebis_stage_seen[k].load()) {
                        appendf(stages, " stage %d %llu", k, static_cast<ull>(n));
                    }
                }
                host_log("yebis: stages bound:%s", stages.empty() ? " none" : stages.c_str());
                for (int w = 0; w < 2; ++w) {
                    std::string types, slots;
                    for (int k = 0; k < 32; ++k) {
                        if (const std::uint64_t n = g_yebis_desc[w][k].load()) {
                            appendf(types, " 0x%x:%llu", k, static_cast<ull>(n));
                        }
                    }
                    for (int k = 0; k < 16; ++k) {
                        if (const std::uint64_t n = g_yebis_slots[w][k].load()) {
                            appendf(slots, " s[%d]:%llu", k, static_cast<ull>(n));
                        }
                    }
                    if (!types.empty()) {
                        host_log("yebis: %s descriptors by type:%s; by user-data slot:%s", w ? "PS" : "VS and the rest",
                                 types.c_str(), slots.c_str());
                    }
                }
            }
        }
        if (const std::uint64_t n = g_clear_calls.load()) {
            host_log("gx: deferred colour clears %llu, %llu slices", static_cast<ull>(n),
                     static_cast<ull>(g_clear_slices.load()));
        }
        if (const std::uint64_t on_stack = g_safe_reads_stack.load()) {
            host_log("gx: guest reads served from the reading thread's own stack %llu", static_cast<ull>(on_stack));
        }
        if (const std::uint64_t slow = g_safe_reads_slow.load()) {
            host_log("gx: guest reads that needed host_read_safe %llu, %llu ms in them, %llu ns each, %.1f MiB",
                     static_cast<ull>(slow), static_cast<ull>(g_safe_slow_ns.load() / 1000000),
                     static_cast<ull>(g_safe_slow_ns.load() / slow), static_cast<double>(g_safe_slow_bytes.load()) / (1 << 20));
            std::vector<std::pair<std::uint64_t, std::uint64_t>> where;
            for (int i = 0; i < kSlowBuckets; ++i) {
                if (const std::uint64_t mb = g_slow_where[i].load()) {
                    where.push_back({g_slow_count[i].load(), mb - 1});
                }
            }
            std::sort(where.rbegin(), where.rend());
            std::string top;
            for (std::size_t i = 0; i < where.size() && i < 12; ++i) {
                appendf(top, " 0x%llx:%llu", static_cast<ull>(where[i].second << 20), static_cast<ull>(where[i].first));
            }
            host_log("gx: those reads by megabyte (%zu distinct), most first:%s", where.size(), top.c_str());
            std::vector<std::pair<std::uint64_t, std::uint64_t>> sites;
            for (int i = 0; i < kSlowBuckets; ++i) {
                if (const std::uint64_t at = g_slow_from[i].load()) sites.push_back({g_slow_from_n[i].load(), at});
            }
            std::sort(sites.rbegin(), sites.rend());
            // Offsets from safe_read itself, so addr2line can name them
            // whatever the image was loaded at.
            const std::uint64_t anchor = reinterpret_cast<std::uint64_t>(&safe_read);
            std::string who;
            for (std::size_t i = 0; i < sites.size() && i < 10; ++i) {
                appendf(who, " safe_read%+lld:%llu", static_cast<long long>(sites[i].second - anchor),
                        static_cast<ull>(sites[i].first));
            }
            host_log("gx: those reads by caller (%zu sites, offsets from safe_read):%s", sites.size(), who.c_str());
            // What those megabytes are, from the process's own map: the
            // point is to name the region so the read can stop being a
            // system call, not to guess from the address. Each megabyte
            // once: this report runs on the command processor every
            // 100,000 draws, and reading the whole map each time (~4,000
            // lines, 5-12 ms, every ~1.2 s in the world) said the same
            // lines again.
#if !defined(_WIN32)
            static std::mutex named_mu;
            static std::set<std::uint64_t> named;  // megabytes already named (or in no mapping)
            std::lock_guard<std::mutex> nl(named_mu);
            std::vector<std::size_t> todo;
            for (std::size_t i = 0; i < where.size() && i < 6; ++i) {
                if (!named.count(where[i].second)) todo.push_back(i);
            }
            if (!todo.empty()) {
                if (FILE* f = std::fopen("/proc/self/maps", "r")) {
                    char line[512];
                    while (std::fgets(line, sizeof(line), f)) {
                        unsigned long long lo = 0, hi = 0;
                        if (std::sscanf(line, "%llx-%llx", &lo, &hi) != 2) continue;
                        for (const std::size_t i : todo) {
                            const std::uint64_t at = where[i].second << 20;
                            if (at >= lo && at < hi) {
                                std::string t(line);
                                while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
                                host_log("gx:   0x%llx (%llu reads) is in %s", static_cast<ull>(at),
                                         static_cast<ull>(where[i].first), t.c_str());
                            }
                        }
                    }
                    std::fclose(f);
                }
                for (const std::size_t i : todo) named.insert(where[i].second);
            }
#endif
        }
        host_log("gx-native: tokens %llu, drawn from tokens %llu, awaiting their token %llu, not qualified %llu, token not "
                 "written after the flushes %llu, token without a draw %llu, tokens failed %llu, stored past the ring %llu",
                 static_cast<ull>(g_native_tokens.load()), static_cast<ull>(g_native_drawn.load()), static_cast<ull>(pending),
                 static_cast<ull>(g_native_ineligible.load()), static_cast<ull>(g_native_late.load()),
                 static_cast<ull>(g_native_unmatched.load()), static_cast<ull>(g_native_failed.load()),
                 static_cast<ull>(g_native_overflow.load()));
        if (gxvk_lists::pool()) {
            host_log("gx-native: slots the command processor waited for while the pool read them: %llu; taken without a CAS "
                     "(committed by the pool) %llu",
                     static_cast<ull>(g_native_pinned_waits.load()), static_cast<ull>(g_native_plain_takes.load()));
        }
        if (g_packed_records) {
            const std::uint64_t n = g_packed_sum.load(0);
            std::string differ;
            for (int f = 0; f < kPackedFields; ++f) appendf(differ, " %s %llu;", kPackedFieldName[f], static_cast<ull>(g_packed_differ[f].load()));
            host_log("gx-native: records packed at the call (BBHOST_GX_PACKED_RECORDS=%d): %llu draws, %.0f bytes a draw on average, "
                     "%llu at most; compared with the records as made after unpacking: %llu draws, differing:%s",
                     g_packed_records, static_cast<ull>(n), n ? static_cast<double>(g_packed_sum.load(1)) / static_cast<double>(n) : 0.0,
                     static_cast<ull>(g_packed_most.load()), static_cast<ull>(g_packed_compared.load()), differ.c_str());
        }
        host_log("gx-native: stage records' shader fields from the per-shader cache %llu, read from the object %llu; inputs' "
                 "shader linkage from the per-thread cache %llu, worked out %llu (checked %llu, differing %llu)",
                 static_cast<ull>(g_shader_info.load(0)), static_cast<ull>(g_shader_info.load(1)), static_cast<ull>(g_link_info.load(0)),
                 static_cast<ull>(g_link_info.load(1)), static_cast<ull>(g_link_checked.load()), static_cast<ull>(g_link_differ.load()));
        {
            std::string why;
            for (int k = 0; k < kNativeSkips; ++k) {
                if (const std::uint64_t n = g_native_skipped.load(k)) appendf(why, " %s %llu;", kNativeSkipName[k], static_cast<ull>(n));
            }
            host_log("gx-native: GX draws never offered a token:%s", why.empty() ? " none" : why.c_str());
            std::string not_qualified;
            for (int k = 0; k < kWhyCount; ++k) {
                if (const std::uint64_t n = g_native_ineligible_why[k].load()) appendf(not_qualified, " %s %llu;", kIneligibleWhyName[k], static_cast<ull>(n));
            }
            host_log("gx-native: GX draws not qualified for a token:%s", not_qualified.empty() ? " none" : not_qualified.c_str());
        }
        const double tokens = static_cast<double>(std::max<std::uint64_t>(1, g_native_tokens.load()));
        const auto per = [&](NativeCall c) { return static_cast<double>(g_native_call_dwords.load(c)) / tokens; };
        host_log("gx-fill: fill calls %llu (colour clears by slice %llu, whole-resource %llu, layout refused %llu), tokens %llu, fills run %llu "
                 "(%.1f MiB), tokens unmatched %llu, not written %llu%s",
                 static_cast<ull>(g_fill_calls.load()), static_cast<ull>(g_fill_rtv_calls.load()), static_cast<ull>(g_fill_rtv_whole.load()),
                 static_cast<ull>(g_fill_rtv_layout_failed.load()), static_cast<ull>(g_fill_tokens.load()), static_cast<ull>(g_fill_ranges.load()),
                 static_cast<double>(g_fill_bytes.load()) / (1 << 20), static_cast<ull>(g_fill_unmatched.load()),
                 static_cast<ull>(g_fill_unwritten.load()), g_native_fills ? "" : " (BBHOST_GX_NATIVE_FILLS=0)");
        host_log("gx-upload: texture upload calls %llu, tokens %llu (%.1f MiB of rows), not 2D %llu, no T# in the registry %llu, refused %llu, "
                 "unmatched %llu, not written %llu%s",
                 static_cast<ull>(g_upload_calls.load()), static_cast<ull>(g_upload_tokens.load()), static_cast<double>(g_upload_bytes.load()) / (1 << 20),
                 static_cast<ull>(g_upload_not_2d.load()), static_cast<ull>(g_upload_no_tsharp.load()), static_cast<ull>(g_upload_bad_args.load()),
                 static_cast<ull>(g_upload_unmatched.load()), static_cast<ull>(g_upload_unwritten.load()), g_native_uploads ? "" : " (BBHOST_GX_NATIVE_UPLOADS=0)");
        host_log("gx-copy-image: texture copy calls %llu, tokens %llu, not 1D/2D %llu, no T# %llu, formats differ %llu, refused %llu, "
                 "unmatched %llu, not written %llu%s",
                 static_cast<ull>(g_icopy_calls.load()), static_cast<ull>(g_icopy_tokens.load()), static_cast<ull>(g_icopy_not_2d.load()),
                 static_cast<ull>(g_icopy_no_tsharp.load()), static_cast<ull>(g_icopy_format.load()), static_cast<ull>(g_icopy_bad.load()),
                 static_cast<ull>(g_icopy_unmatched.load()), static_cast<ull>(g_icopy_unwritten.load()),
                 g_native_image_copies ? "" : " (BBHOST_GX_NATIVE_IMAGE_COPIES=0)");
        host_log("gx-upload: calls not taken by resource type: 1D %llu, 3D %llu, buffers %llu, other %llu", static_cast<ull>(g_upload_by_type[2].load()),
                 static_cast<ull>(g_upload_by_type[4].load()), static_cast<ull>(g_upload_by_type[1].load()),
                 static_cast<ull>(g_upload_by_type[0].load() + g_upload_by_type[5].load() + g_upload_by_type[6].load() + g_upload_by_type[7].load()));
        host_log("gx-native: dwords a native draw writes to its command buffer: bookkeeping %.2f, token 4, post-draw %.2f, bookkeeping "
                 "after %.2f; calls that moved to another chunk %llu",
                 per(kNcBookkeeping), per(kNcPostDraw), per(kNcBookkeepingAfter), static_cast<ull>(g_native_call_switches.load()));
    }
    if (draw_digest_on()) draw_digest_note(t_native_in, draw->objects);  // BBHOST_DRAW_DIGEST
    return &t_native_in;
}

const GxDrawObjects* hle_gx_trace_objects() {
    if (t_native_objects) return t_native_objects;
    return t_objects_valid ? &t_objects : nullptr;
}

// A draw token some packets ahead of the one being drawn (the
// command processor's lookahead, gnm_exec.cpp). `next`: the very next draw,
// whose slot the previous lookahead asked for - its records now; otherwise
// the one after it - its slot. The lines then arrive while this draw is drawn.

bool hle_gx_native_fed(std::uint64_t id) {
    if (!skip_unfed()) return true;
    NativeSlot& slot = native_slot(id);
    const int st = slot.state.load(std::memory_order_acquire);
    return st >= 2 && slot.id == id && slot.fed;
}

// The command processor's lookahead three tokens deep (hle_gx_native_prefetch_at): each step reads only lines
// the step before it asked for a draw earlier. Depth 2: the slot's lines. 1: from the slot, the records' headers
// (the bit masks and counts the records are found by) - or, packed, the records whole. 0: from those headers, the
// lines of the records the draw will read. At two deep (BBHOST_TOKEN_PREFETCH_DEPTH=2: hle_gx_native_prefetch's
// `next`) the headers were asked for and read in the same step, and that read stood on lines a GX thread's core had
// just written: 4-6% of bb-cp0's samples uncapped at Central Yharnam.
void hle_gx_native_prefetch_at(std::uint64_t id, int depth) {
    NativeSlot& slot = native_slot(id);
    if (depth >= 2) {
        const auto* lines = reinterpret_cast<const char*>(&slot);
        for (std::size_t off = 0; off < sizeof(NativeSlot); off += 64) __builtin_prefetch(lines + off);
        return;
    }
    if (slot.state.load(std::memory_order_acquire) != 2 || slot.id != id) return;
    const GxDrawRecords* rec = slot.draw.records.get();
    if (!rec) return;
    if (g_packed_records == 1) {
        if (depth == 1) prefetch_packed(rec, slot.draw.records_bytes);
        return;
    }
    if (depth == 1) {
        for (const GxStageRecords& s : rec->stage) __builtin_prefetch(&s);
        return;
    }
    prefetch_records(*rec);
}

void hle_gx_native_prefetch(std::uint64_t id, bool next) {
    NativeSlot& slot = native_slot(id);
    if (!next) {
        const auto* lines = reinterpret_cast<const char*>(&slot);
        for (std::size_t off = 0; off < sizeof(NativeSlot); off += 64) __builtin_prefetch(lines + off);
        return;
    }
    if (slot.state.load(std::memory_order_acquire) != 2 || slot.id != id) return;
    if (const GxDrawRecords* rec = slot.draw.records.get()) {
        if (g_packed_records == 1) {
            prefetch_packed(rec, slot.draw.records_bytes);  // its size is in the slot: nothing to read first
            return;
        }
        for (const GxStageRecords& s : rec->stage) __builtin_prefetch(&s);  // the headers the bit masks below are read from
        prefetch_records(*rec);
    }
}

// Stored: ready (2), or taken by the command processor (4, the pool on); a
// slot a pool thread reads (3) is waited for.
bool native_stored(NativeSlot& slot, std::uint64_t id) {
    const int s = gxvk_lists::pool() ? native_unpinned(slot.state) : slot.state.load(std::memory_order_acquire);
    return (s == 2 || s == 4) && slot.id == id;
}

const GpuDrawInputs* hle_gx_native_peek(std::uint64_t id, const GxDrawObjects** objects) {
    NativeSlot& slot = native_slot(id);
    if (!native_stored(slot, id)) return nullptr;
    if (objects) *objects = &slot.draw.objects;
    return &slot.draw.in;
}

bool hle_gx_native_copy(std::uint64_t id, GpuDrawInputs& in, GxDrawObjects& objects) {
    NativeSlot& slot = native_slot(id);
    if (!native_stored(slot, id)) return false;
    const NativeDraw& draw = slot.draw;
    in = draw.in;
    objects = draw.objects;
    // As hle_gx_native_token sets them at the take.
    if (g_packed_records == 1 && draw.records) {
        objects.records = unpack_records(draw.records.get());
    } else if (g_packed_records == 2 && draw.records && draw.packed) {
        objects.records = unpack_records(draw.packed.get());
    } else {
        objects.records = draw.records.get();
    }
    std::memset(in.vs_user, 0, sizeof(in.vs_user));
    std::memset(in.ps_user, 0, sizeof(in.ps_user));
    return true;
}

// Stage 4b.1a's pool (host/gxvk_lists_pool.cpp): token `id`'s slot held for
// reading (2 -> 3) while it is ready and still that token's - its inputs, its
// objects (`objects`, records set: unpacked into the calling thread's own set
// when packed, as the command processor's take does) - until
// hle_gx_native_unpin. Null when it is not stored, taken or another token's.
const GpuDrawInputs* hle_gx_native_pin(std::uint64_t id, GxDrawObjects* objects) {
    NativeSlot& slot = native_slot(id);
    int expect = 2;
    if (!slot.state.compare_exchange_strong(expect, 3, std::memory_order_acquire, std::memory_order_relaxed)) return nullptr;
    if (slot.id != id) {
        slot.state.store(2, std::memory_order_release);
        return nullptr;
    }
    const NativeDraw& draw = slot.draw;
    *objects = draw.objects;
    if (g_packed_records == 1 && draw.records) {
        objects->records = unpack_records(draw.records.get());
    } else if (g_packed_records == 2 && draw.records && draw.packed) {
        objects->records = unpack_records(draw.packed.get());
    } else {
        objects->records = draw.records.get();
    }
    return &draw.in;
}

// Stage 4b.1b's pool (render.cpp lists_commit): token `id`'s slot held for
// reading as hle_gx_native_pin holds it, its inputs copied into `in` with the
// user data a token draw has at the take (hle_gx_native_copy's), its objects
// into `objects` (records set as the take sets them). Null when it is not
// stored, taken or another token's. Given back with hle_gx_native_unpin(id).
const GpuDrawInputs* hle_gx_native_pin_copy(std::uint64_t id, GpuDrawInputs& in, GxDrawObjects& objects, bool* own_records) {
    const GpuDrawInputs* stored = hle_gx_native_pin(id, &objects);
    if (!stored) return nullptr;
    // The records unpacked into this thread's own set: nothing of the slot is read after the copy.
    if (own_records) *own_records = !objects.records || (g_packed_records == 1) || (g_packed_records == 2 && native_slot(id).draw.packed);
    in = *stored;
    std::memset(in.vs_user, 0, sizeof(in.vs_user));
    std::memset(in.ps_user, 0, sizeof(in.ps_user));
    return &in;
}

void hle_gx_native_unpin(std::uint64_t id) {
    NativeSlot& slot = native_slot(id);
    slot.state.store(2, std::memory_order_release);
}

bool hle_gx_native_skip(std::uint64_t id) {
    // (A segment's member: committed, so no pool thread holds or reads its slot - as the take's plain load.)
    NativeSlot& slot = native_slot(id);
    if (slot.state.load(std::memory_order_acquire) != 2 || slot.id != id) return false;
    count_own(g_native_seen);
    slot.draw.records.reset();  // back to the pool here, as the release does
    slot.draw.packed.reset();
    slot.state.store(0, std::memory_order_release);
    g_native_slot_pending.add(~0ull);
    return true;
}

void hle_gx_native_release() {
    t_native_objects = nullptr;
    if (NativeSlot* slot = t_native_slot) {
        t_native_slot = nullptr;
        slot->draw.records.reset();  // back to the pool here, as before, not on a recording thread
        slot->draw.packed.reset();
        slot->state.store(0, std::memory_order_release);
        g_native_slot_pending.add(~0ull);
    } else {
        t_native_overflow.records.reset();
        t_native_overflow.packed.reset();
    }
}
