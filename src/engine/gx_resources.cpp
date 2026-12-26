// The GX resource registry; see the header.
//
// Hooks (hash-gated through the eboot check the caller makes, prologue hooks
// of engine/graphics_patch.h):
//   creators  0x2565c10 CreateBuffer, 0x2565f90 CreateTexture (1D/2D),
//             0x2566300 CreateTexture3D - (ctx, holder** out, desc*,
//             initial data*, ...). The holder exists only when the method
//             returns, so the hook swaps the return address for gx_res_ret,
//             which reads *out and registers it. CreateBuffer is on the
//             decomp list (decomp/gx/resources.cpp): ours tells the registry
//             itself (buffer_made_entry), and the hook goes on only when
//             ours is not in place (gx_resources_install_late).
//   Map       0x2569c30 (ctx, ?, holder, subresource, type, mapped*): a CPU
//             write is coming. Type 1/2 return the memory itself after a GPU
//             wait; for a buffer, 3 hands out a new renamed copy from the
//             context's allocator (0x2ad0d30) and 4 the copy the context
//             renamed it to last (0x2ad0ff0; error 4 when there is none) -
//             the return hook re-reads +0x20 all the same.
//   shaders   the four shader creators (hooked by gx_trace.cpp) and the
//             input-layout creator 0x25657a0 - (ctx, object** out, ...):
//             the object gets an id at the return.
//   views     0x25667a0 render target, 0x2566610 depth-stencil (ctx, view**
//             out, texture holder, description, ...): an id, and the
//             texture's extent at the view's mip. The view keeps the holder
//             at +0x08 (a reference); the description is D3D11's - a render
//             target's format / dimension / mip / first slice / slices at
//             +0x3c..+0x4c, a depth-stencil view's format / dimension / flags
//             / mip at +0x44..+0x50.
//   destruct  the deleting and the in-place destructors of a texture holder
//             (0x256d1a0 / 0x256d1e0, 3D 0x256d310 / 0x256d350; their
//             prologue starts with a rip-relative lea of the vtable, run in
//             the stub as a movabs), and a buffer's resource release
//             0x256d690 (rdi = holder + 0x18).
#include "engine/gx_resources.h"
#include "engine/gx_written.h"

#include "core/elf.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "core/tls_rewrite.h"
#include "core/write_watch.h"
#include "decomp/decomp.h"
#include "decomp/gx/resources.h"
#include "decomp/gx/upload_heap.h"
#include "engine/addr.h"
#include "engine/buffers_at.h"
#include "engine/graphics_patch.h"
#include "engine/live_table.h"
#include "engine/loading.h"
#include "engine/texture_origin.h"
#include "guest_abi.h"
#include "hle/hle.h"
#include "hle/modules.h"
#include "host/cb_capture.h"
#include "host/gpu.h"
#include "host/gpu_internal.h"
#include "host/gxvk.h"
#include "host/gxvk_homes.h"
#include "host/held_memory.h"
#include "host/mw_native.h"
#include "host/rt_extent.h"
#include "host/run_lookups.h"
#include "log.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#include <link.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" void gx_res_ret();
extern "C" GUEST_ABI std::uint64_t gx_res_after(std::uint64_t result, std::uint64_t* regs);

namespace {

constexpr std::uint64_t kCreateBuffer = 0x2565c10, kCreateTexture = 0x2565f90, kCreateTexture3D = 0x2566300;
constexpr std::uint64_t kMap = 0x2569c30;
constexpr std::uint64_t kCreateInputLayout = 0x25657a0;
constexpr std::uint64_t kCreateRtv = 0x25667a0, kCreateDsv = 0x2566610;
// Shader-resource views (the T# GX built at +0x10) and samplers
// (the S# at +0x0), (ctx, object** out, ...).
constexpr std::uint64_t kCreateSrv = 0x25669a0, kCreateSampler = 0x2565b40;
// BBHOST_GXVK_CENSUS (host/gxvk.h): the unordered-access view creator (ctx,
// view** out, holder, description, ...: the shader-resource view's prologue),
// the block pool's initialisation 0x2aa9b50(pool, allocator, base, bytes) -
// GX's upload heap, the device's one region (0x256b0f0) - and its aligned
// hand-out 0x2aa9fa0(pool, bytes, alignment), beside 0x2aa9d50.
constexpr std::uint64_t kCreateUav = 0x2566b60, kPoolInit = 0x2aa9b50, kPoolAligned = 0x2aa9fa0;
// The pool's other end. Each GX context reaches the pool through a memory
// interface: a deferred context's (vtable 0x575f350) hands out with
// 0x2aa9d50 and 0x2aa9fa0, first fit from the heap's start; the immediate
// context's (0x575f300) with 0x2aaa010(pool, bytes) and 0x2aaa270(pool,
// bytes, alignment), first fit from the free list's tail - the heap's top.
// Its Map discards rename there: the dynamic ring of its user-primitive draws
// takes a 256 KiB copy a frame. One free list serves both ends, so after a
// large load they meet.
constexpr std::uint64_t kPoolTopBlock = 0x2aaa010, kPoolTopAligned = 0x2aaa270;
// push rbp; mov rbp, rsp; push r15, r14, r13, r12, rbx; push rax
constexpr std::uint8_t kPoolInitPrologue[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50};
// push rbp; mov rbp, rsp; push r15, r14, r12, rbx; mov rbx, rdx
constexpr std::uint8_t kPoolAlignedPrologue[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x89, 0xd3};
// push rbp; mov rbp, rsp; push r15; push r14; push rbx; sub rsp, 0x48; mov rbx, rcx
constexpr std::uint8_t kSamplerPrologue[16] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
                                               0x53, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89, 0xcb};
// push rbp; mov rbp, rsp; push r15; push r14; push r12; push rbx; sub rsp, 0x70
constexpr std::uint8_t kInputLayoutPrologue[15] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
                                                   0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x70};
constexpr std::uint64_t kRing = 0x2adb1b0;  // the dynamic ring allocator: (ring, out*, ctx, bytes) -> *out
// Where the ring allocator's two Maps of its buffer return (no-overwrite at
// 0x2adb23f, discard at 0x2adb28b when it wraps or no copy is left): each
// allocation maps the ring's whole renamed copy, though the CPU writes only
// [*out, + bytes) of it.
constexpr std::uint64_t kRingMapReturn1 = 0x2adb244, kRingMapReturn2 = 0x2adb290;
// The upload pool's block source: (allocator, bytes = 0x10000) -> a block
// whose memory is at +8. Its one caller is the context's upload pool
// 0x2aaddc0 (pool, ctx, bytes), which carves allocations of up to 64 KiB out
// of these blocks for UpdateSubresource's dynamic copies (0x2aadb90) and some
// 200 sites of the draw-state code.
constexpr std::uint64_t kPoolBlock = 0x2aa9d50;
// GX's UpdateSubresource (0x2568a20) renames only a constant buffer (bind
// flags +0x3b & 4, which D3D11 lets no other flag join): 0x2aadb90 copies the
// bytes into a fresh copy from the upload pool (0x2aaddc0). Every other
// buffer is updated by a compute copy in command order - a GPU write. So the
// pool's memory takes constants from updates and draw tables from the
// commits, neither ever read as vertex data, and the buffer shadow hears only
// of the renamed copies of buffers a draw can read: Maps of buffers that are
// not constant buffers.
// push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax; mov r14, rsi; mov rbx, rdi
constexpr std::uint8_t kPoolBlockPrologue[16] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
                                                 0x53, 0x50, 0x49, 0x89, 0xf6, 0x48, 0x89, 0xfb};
constexpr std::uint64_t kBufferRelease = 0x256d690;
constexpr std::uint64_t kTexDelete = 0x256d1a0, kTexDestroy = 0x256d1e0, kTexVtable = 0x575f3e0;
constexpr std::uint64_t kTex3dDelete = 0x256d310, kTex3dDestroy = 0x256d350, kTex3dVtable = 0x575f400;
// The T# builder the 1D/2D creator runs (0x2571d60 -> 0x2fa6af0(size*, tsharp*,
// desc, subresource info, scratch)): its rsi is the T# GX gives the texture,
// before the memory is allocated, so the base is 0 until we fill it in.
constexpr std::uint64_t kTsharpBuild = 0x2fa6af0;
// 1D textures have no holder creator of their own: 0x2ad5e90 builds the
// holder inline around the 1D resource creator 0x2571790(resource* out, ctx,
// desc, initial data, ...), whose T# builder is 0x2fa64a0 (rsi = T# out).
// The resource struct is registered from the creator's return under a key
// made from its memory; the holder's destructors (0x256d030 / 0x256d070,
// vtable 0x575f3c0) find it by the memory at holder+0x20.
constexpr std::uint64_t kCreate1D = 0x2571790, kTsharpBuild1D = 0x2fa64a0;
constexpr std::uint64_t kTex1dDelete = 0x256d030, kTex1dDestroy = 0x256d070, kTex1dVtable = 0x575f3c0;
constexpr std::uint64_t kMemoryKey = 0x8000000000000000ull;
constexpr std::uint8_t kTsharpBuildPrologue[20] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                                   0x41, 0x54, 0x53, 0x48, 0x81, 0xe4, 0xe0, 0xff, 0xff, 0xff};
constexpr std::uint8_t kCreate1DPrologue[20] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                                0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00};

#define BB_PUSH6 0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53
constexpr std::uint8_t kPrologue58[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x58};  // the three creators and Map
constexpr std::uint8_t kRingPrologue[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x28};
// GX's UpdateSubresource of a buffer that is not a constant buffer starts its
// compute copy here (ctx, resource = holder + 0x18, data, offset, bytes); a
// constant buffer's update never reaches it (0x2568a20 renames those).
constexpr std::uint64_t kStaticBufferUpdate = 0x2ab3560;
constexpr std::uint8_t kStaticUpdatePrologue[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x18};
constexpr std::uint8_t kDsvPrologue[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x68};  // the render-target view creator's is kPrologue58
// YEBIS's own D3D11-shaped device and context (vtables 0x5708810 / 0x570a380),
// which keep its textures and buffers out of GX: CreateTexture2D (slot 5 ->
// 0x15df570(device, device, initial data, desc, 0, out)), CreateTexture1D /
// 3D (0x15dea90 / 0x15e1750, the same arguments), CreateBuffer (slot 3 ->
// 0x15ecb70(device, initial data, desc, out)), Map (0x15d92c0(ctx, resource,
// subresource, type, flags, mapped*)), UpdateSubresource (0x15d8d70(ctx,
// resource, subresource, box, data, ...)) and the 2D texture's deleting
// destructor (0x2e4b090, vtable 0x570bbf0). An object keeps its memory at
// +0x98, its kind at +0x80 (3 a 2D texture, written by the creator; 2D's
// size at +0x150 and its D3D11 description from +0x188). Census only
// (BBHOST_RESOURCE_CENSUS=1) for now.
constexpr std::uint64_t kYebisCreate2D = 0x15df570, kYebisCreate1D = 0x15dea90, kYebisCreate3D = 0x15e1750, kYebisCreateBuffer = 0x15ecb70;
constexpr std::uint64_t kYebisMap = 0x15d92c0, kYebisUpdate = 0x15d8d70, kYebisTex2DDelete = 0x2e4b090, kYebisTex2DVtable = 0x570bbf0;
constexpr std::uint8_t kYebisCreate2DPrologue[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x18};      // sub rsp, 0x18
constexpr std::uint8_t kYebisCreate13Prologue[17] = {BB_PUSH6, 0x50, 0x4d, 0x89, 0xce};      // push rax; mov r14, r9
constexpr std::uint8_t kYebisCreateBufferPrologue[17] = {BB_PUSH6, 0x50, 0x49, 0x89, 0xce};  // push rax; mov r14, rcx
constexpr std::uint8_t kYebisMapPrologue[20] = {BB_PUSH6, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00};
constexpr std::uint8_t kYebisUpdatePrologue[20] = {BB_PUSH6, 0x48, 0x81, 0xec, 0x58, 0x01, 0x00, 0x00};
// Unmap (slot 15) is a thunk: mov rdi, [rdi + 0xaa0]; mov esi, 0x38; xor edx, edx; xor ecx, ecx; jmp
// - a cache-flush command; the writes after Map went to the memory itself.
constexpr std::uint64_t kYebisUnmap = 0x15d99c0;
constexpr std::uint8_t kYebisUnmapPrologue[16] = {0x48, 0x8b, 0xbf, 0xa0, 0x0a, 0x00, 0x00, 0xbe, 0x38, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x31, 0xc9};
// Scaleform's PS4 Texture::Initialize (0x7a1d30, slot 2 of vtable 0x55bbf20;
// its prologue is kPrologue58's): true when it made the hardware texture, an
// array (+0x60) of +0x45 planes of 0x58 bytes - size (+0), T# (+4), memory
// (+0x50, from the HAL's memory manager); an image to start from is copied in
// before it returns. Its CPU writes after that all end in the texture
// manager's unmapTexture (0x7a3270, slot +0xd8 of vtable 0x55bc030:
// (manager, texture, ...)): Texture::Update (0x7a24e0, slot +0x90 - the glyph
// cache's) maps through mapTexture (+0xc8, 0x7a3140: pointers into the planes'
// own memory, from the T#) and unmaps there, as Texture::Unmap (0x7a24b0)
// does. ReleaseHWTextures (0x7a2160, slot +0x60) gives the planes' memory to
// the manager's deferred free (+0x108) and zeroes the planes.
constexpr std::uint64_t kScaleformTexInit = 0x7a1d30, kScaleformUnmap = 0x7a3270, kScaleformRelease = 0x7a2160;
// push rbp; mov rbp, rsp; push r14; push rbx; mov r14, rdi; mov rbx, [rsi + 0x50]
constexpr std::uint8_t kScaleformUnmapPrologue[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xfe, 0x48, 0x8b, 0x5e, 0x50};
// push rbp; mov rbp, rsp; push r15; push r14; push r12; push rbx; sub rsp, 0x60
constexpr std::uint8_t kScaleformReleasePrologue[15] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x60};
// Stage 7 (host/mw_native.h): YEBIS's view creators, each (device, resource, description, view** out) -
// CreateShaderResourceView (device slot 7 -> 0x15dd890), CreateRenderTargetView
// (slot 9 -> 0x15dc040), CreateDepthStencilView (slot 10 -> 0x15ed550): a
// 0xf8-byte view, its resource at +0x80, a shader-resource view's T# at +0x94
// (what YEBIS's binds copy into its stage arrays), a render-target view's mip
// at +0x9c - and the wrapper YEBIS makes of a GX texture (0x15e0280(device, ?,
// Gnm texture, ?, texture** out): the frame's colour and depth PPFX hands it):
// a 0x1c0-byte YEBIS texture over the GX texture's memory (+0x98), with a view
// of its own at +0x1b8 when it has one mip. A view is registered as GX's are
// (register_object): an id, the T#'s hash, its resource's generation.
constexpr std::uint64_t kYebisCreateSrv = 0x15dd890, kYebisCreateRtv = 0x15dc040, kYebisCreateDsv = 0x15ed550, kYebisWrapTexture = 0x15e0280;
constexpr std::uint8_t kYebisSrvPrologue[17] = {BB_PUSH6, 0x48, 0x83, 0xec, 0x38};                    // sub rsp, 0x38
constexpr std::uint8_t kYebisRtvPrologue[20] = {BB_PUSH6, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00};  // sub rsp, 0xa8
#undef BB_PUSH6
// push rbp; mov rbp, rsp; push r15; push r14; push rbx; push rax; mov r14, rdi; mov rdi, [r14]
constexpr std::uint8_t kBufferReleasePrologue[16] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
                                                     0x53, 0x50, 0x49, 0x89, 0xfe, 0x49, 0x8b, 0x3e};
// push rbp; mov rbp, rsp; push rbx; push rax; mov rbx, rdi; lea rax, [rip + vtable]
constexpr std::uint8_t kDtorHead[9] = {0x55, 0x48, 0x89, 0xe5, 0x53, 0x50, 0x48, 0x89, 0xfb};

enum Kind : std::uint8_t {
    kBuffer = 1, kTexture = 2, kTexture3D = 3, kMapCall = 4, kTsharp = 5, kResource1D = 6, kObject = 7, kPoolCall = 8,
    kYebisCreate = 9, kYebisMapCall = 10, kScaleformInit = 11, kYebisUpdateCall = 12, kScaleformUnmapCall = 13, kYebisView = 14
};

struct Pending {
    std::uint64_t ret;
    Kind kind;
    std::uint64_t out;      // creators: holder**; Map: mapped* (the address the caller gets)
    std::uint64_t holder;   // Map: the holder; creators: the description
    std::uint64_t type;     // Map: the map type; creators: initial data pointer
    bool ring = false;
    std::uint64_t ring_bytes = 0;
    std::uint64_t extra = 0;  // YEBIS: what was created (1 buffer, 2 1D, 3 2D, 4 3D); its Map's resource
    // The hooked creators: their arguments as called (rdi..r9, then the two on the stack), for a creation that failed
    // for room to be made once more (room_retry).
    std::uint64_t args[8] = {};
};
// Creators that returned an error (0 is success; 9 an allocation that failed):
// a render target that did not fit is the one live_resolution.cpp watches for.
std::atomic<std::uint64_t> g_create_failures{0};
thread_local std::vector<Pending> t_pending;
// The T# the builder produced on this thread, for the creator's return.
thread_local std::uint32_t t_tsharp[8];
thread_local bool t_tsharp_valid = false;
thread_local std::uint8_t t_new_cpu = 0;  // the CPU access of the texture being registered (1 write, 2 read)
// BBHOST_GX_TEX_AHEAD=0: do not create textures ahead of their first bind.
const bool g_tex_ahead = [] {
    const char* e = std::getenv("BBHOST_GX_TEX_AHEAD");
    return !e || e[0] != '0';
}();
std::atomic<std::uint64_t> g_ahead_created{0}, g_ahead_bytes{0}, g_ahead_refused{0}, g_ahead_no_tsharp{0}, g_ahead_dropped{0},
    g_ahead_gone{0};
std::atomic<std::uint64_t> g_retire_queued{0};

struct Entry {
    GxResourceInfo info;
    std::uint64_t holder = 0;
    std::uint64_t created_flip = 0;
    std::uint32_t tsharp[8] = {};
    bool has_tsharp = false;
    // A YEBIS texture's object as gx_texture_extent last read it, and the
    // flip it read it at: read again at most once a flip (on Windows each
    // read is a system call, and a chain's targets are asked every draw).
    std::uint64_t yebis_flip = ~0ull;
    bool yebis_live = false;
    std::uint32_t yebis_w = 0, yebis_h = 0, yebis_pitch = 0;
};

std::uint64_t g_slide = 0;
std::mutex g_mu;
std::unordered_map<std::uint64_t, Entry> g_by_holder;      // under g_mu
std::map<std::uint64_t, std::uint64_t> g_by_memory;        // memory base -> holder, live entries only
// The registry's shape (host/run_lookups.h): its memory index, its holders,
// and each entry's memory, size, type and liveness - what gx_buffer_end's
// answer is made of. Moved under g_mu after each change of it, before anything
// else in that change (run_lookups' helpers), with release order; read with
// acquire. A line of its own: every vertex record whose extent is asked reads
// it, and the counters beside the maps are written at every Map and lookup.
alignas(64) std::atomic<std::uint64_t> g_shape_gen{1};
alignas(64) std::atomic<std::uint64_t> g_write_seq{1};
std::atomic<std::uint64_t> g_gen_next{1};  // GxResourceInfo::gen

// GX's buffers by where their memory starts, for what the threads that record
// the frame ask at every copy back to one, without g_mu (engine/buffers_at.h):
// written with g_by_memory, which changes through memory_taken and memory_left
// alone.
constinit buffers_at::Table g_buffer_at{1u << 17};
const int g_buffer_table = buffers_at::mode_of(std::getenv("BBHOST_GX_BUFFER_TABLE"));
std::atomic<std::uint64_t> g_buffer_at_checked{0}, g_buffer_at_differed{0};  // compare
buffers_at::Word buffer_word(const GxResourceInfo& r) { return buffers_at::word_of(r.alive, r.type, r.usage, r.bind, r.bytes); }
void memory_taken(std::uint64_t memory, std::uint64_t key, const GxResourceInfo& r) {
    buffers_at::taken(g_by_memory, g_buffer_at, memory, key, buffer_word(r), g_shape_gen, !loading_in_world());
}
void memory_left(std::map<std::uint64_t, std::uint64_t>::iterator m) {
    buffers_at::left(g_by_memory, g_buffer_at, m, g_shape_gen, !loading_in_world());
}

// Counters.
std::atomic<std::uint64_t> g_created[5] = {}, g_created_with_data[5] = {}, g_created_bytes[5] = {};
std::atomic<std::uint64_t> g_destroyed{0}, g_destroyed_unknown{0}, g_replaced_holder{0}, g_memory_reused{0};
std::atomic<std::uint64_t> g_released_under_holder{0}, g_release_events{0}, g_protected{0}, g_protect_events{0};
std::atomic<std::uint64_t> g_maps[5][5] = {};  // [resource type][map type]
std::atomic<std::uint64_t> g_map_unknown{0}, g_map_moved{0};
// Where a buffer's Map that succeeded hands the CPU its writes, by map type:
// [0] the buffer's own memory, [1] another live GX buffer's, [2] a live GX
// texture's, [3] no live resource's; and the maps that failed.
std::atomic<std::uint64_t> g_map_where[5][4] = {}, g_map_failed[5] = {};
// The shadow's: Maps whose renamed copy it hears of, constant buffers' it does
// not, and copies freed by a later discard Map of their buffer in the same
// context (0x2ad0d30 frees the old block: never written back, its CPU writes
// long over) - settled then. The last copy each buffer has in each context,
// under g_mu, dropped with the holder.
std::atomic<std::uint64_t> g_maps_told{0}, g_maps_constant{0}, g_copies_freed{0};
// The ring allocator's Maps (BBHOST_SHADOW_RING_EXACT, on unless 0, with the
// shadow acting on hand-outs): not told as the ring's whole copy - each
// allocation is, when the allocator returns (ring_hook): ring Maps passed
// over, allocations told, of a constant-buffer ring not told. The Map's
// constant flag reaches the allocator's return through t_ring_map (the same
// thread, inside the allocator).
bool g_ring_exact = false;
std::atomic<std::uint64_t> g_ring_maps_passed{0}, g_ring_allocs_told{0}, g_ring_allocs_constant{0};
struct RingMap {
    bool valid = false, constant = false;
};
thread_local RingMap t_ring_map;
struct LastCopy {
    std::uint64_t ctx = 0, va = 0;
    std::uint32_t bytes = 0;
};
std::unordered_map<std::uint64_t, std::vector<LastCopy>> g_last_copy;
std::atomic<int> g_map_where_logged{0};
// BBHOST_RESOURCE_CENSUS=1: the ring allocator is hooked too, and what it
// hands out told to the buffer shadow's census (host_gpu_shadow_gx_handed).
bool g_census = false;
std::atomic<std::uint64_t> g_ring_calls{0}, g_ring_bytes{0}, g_pool_calls{0}, g_pool_bytes{0};
// The census of YEBIS's own textures and buffers: what its device made, by
// kind ([1] buffers, [2] 1D, [3] 2D, [4] 3D), and the live ones by memory
// (under g_mu) for the buffer shadow's and the texture cache's censuses.
struct YebisObject {
    std::uint64_t object = 0, bytes = 0;
    std::uint32_t kind = 0;  // YEBIS's kind (1-4); 8 a Scaleform texture plane
};
std::map<std::uint64_t, YebisObject> g_yebis_by_memory;     // under g_mu
std::unordered_map<std::uint64_t, std::uint64_t> g_yebis_by_object;  // object -> memory, under g_mu
std::atomic<std::uint64_t> g_yebis_made[5] = {}, g_yebis_made_bytes[5] = {}, g_yebis_made_data[5] = {}, g_yebis_failed[5] = {};
std::atomic<std::uint64_t> g_yebis_rt{0}, g_yebis_depth{0}, g_yebis_destroyed{0}, g_yebis_destroyed_unknown{0};
std::atomic<std::uint64_t> g_yebis_maps[5][6] = {}, g_yebis_map_own{0}, g_yebis_map_other{0}, g_yebis_updates[5] = {};
std::atomic<std::uint64_t> g_yebis_renamed[5] = {};  // Maps that moved the resource's memory, by kind
std::atomic<int> g_yebis_logged[5] = {}, g_yebis_map_logged{0};
// YEBIS's 2D textures are registered as resources from its creator and
// destructor (key kYebisKey | the object), and its Map, Unmap and
// UpdateSubresource of one tell the texture cache it was written. On unless
// BBHOST_RES_YEBIS=0: a 12-place tour's images on YEBIS's memory then had
// no identity, and the address rule retired ~145 targets and ~140
// shader-written textures a pass as newer objects took their memory; known,
// YEBIS's re-created targets keep their images (taken by the texture made
// over their memory without data, ~400 a pass) and a destroyed one's goes
// once idle.
bool g_res_yebis = true;
constexpr std::uint64_t kYebisKey = 0x4000000000000000ull;
std::atomic<std::uint64_t> g_yebis_registered{0}, g_yebis_unregistered{0}, g_yebis_told{0};
// The sizes of YEBIS's textures for its draws' targets (gx_texture_extent,
// render.cpp target_image): read from the object at a lookup, once a flip -
// its T# (host/rt_extent.h, yebis_texture) - the object first checked to be
// the live texture registered there (yebis_live). The 2D texture's vtable
// (0x570bc00, slid: the creator's last store); reads that found an object
// no longer that texture; textures made on the memory of another live one;
// render targets registered, and of them ones whose T# gave another size than
// their D3D11 description.
std::uint64_t g_yebis_texture_vtable = 0;
std::atomic<std::uint64_t> g_yebis_stale{0}, g_yebis_shared{0}, g_yebis_rt_registered{0}, g_yebis_desc_differ{0};
std::atomic<int> g_yebis_rt_logged{0}, g_yebis_stale_logged{0};
// The object's T# (rt_extent::kYebisTsharp) and its vtable, and whether they
// are the live texture registered on `memory`: one read from the vtable to
// the T#'s end (a system call on Windows).
bool yebis_read(std::uint64_t object, std::uint64_t memory, rt_extent::YebisTexture* out) {
    std::uint8_t b[rt_extent::kYebisTsharp + 32];
    if (!host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object)), b, sizeof(b))) return false;
    std::uint64_t vtable = 0;
    std::uint32_t t[8];
    std::memcpy(&vtable, b, sizeof(vtable));
    std::memcpy(t, b + rt_extent::kYebisTsharp, sizeof(t));
    *out = rt_extent::yebis_texture(t);
    return rt_extent::yebis_live(vtable, g_yebis_texture_vtable, *out, memory);
}
// Scaleform's textures (census): initialized, their planes and bytes, failed.
std::atomic<std::uint64_t> g_sf_inits{0}, g_sf_planes{0}, g_sf_bytes{0}, g_sf_failed{0};
std::atomic<int> g_sf_logged{0};
// Scaleform's texture planes are registered as 2D resources from Initialize
// (key kScaleformKey | texture << 2 | plane), told of the CPU's writes when
// the manager's unmapTexture returns, and dropped at ReleaseHWTextures - but
// for a plane on memory a live GX resource already holds (a texture Scaleform
// wraps), which stays that resource's. Almost every Scaleform texture wraps
// one of the game's (Initialize takes its T#: no memory of its own); the few
// it allocates - the glyph cache (1024x1024, 8-bit) among them - the write
// watch and the hashes followed before. On unless BBHOST_RES_SCALEFORM=0.
bool g_res_scaleform = true;
constexpr std::uint64_t kScaleformKey = 0x2000000000000000ull;
std::uint64_t scaleform_key(std::uint64_t texture, unsigned plane) { return kScaleformKey | (texture << 2) | plane; }
std::atomic<std::uint64_t> g_sf_registered{0}, g_sf_unregistered{0}, g_sf_told{0}, g_sf_wrapped{0};
std::atomic<std::uint64_t> g_lookups{0}, g_lookup_hits{0};
std::atomic<std::uint64_t> g_peak_live{0};
// New resources made over part of a live one's memory: [old type][new type].
std::atomic<std::uint64_t> g_overlapped[5][5] = {};
std::atomic<int> g_overlap_logged{0};

// The generations (GxResourceInfo::gen) that count as alive: a resource's from
// its making to 64 frames past its end - the command processor asks for a
// draw's views by id, after the game's thread recorded it. Written under g_mu.
Lifetimes g_gens{64};
// GX's shaders, input layouts, views and samplers by their address: an id each,
// a view's extent, words and generation. Written at creation (area loads,
// streaming) under g_obj_mu, read at every draw on the GX threads without a
// lock (engine/live_table.h); a re-created object's new id is there before
// the creator returns - before the game can hand the object to a draw. A view
// holds a reference on its resource, so one whose resource has ended has
// ended too, and a sweep lets it go: an area's views leave with the area's
// textures. (They all stayed once, in a table of 131,072 slots: some thirty
// loading screens filled it, every look-up passed dozens of slots, and what
// was made after had no id - its draws went by address.) Nothing tells of a
// shader's end: those stay, some sixty a loading screen.
struct ObjEntry {
    std::uint32_t id = 0;
    std::uint32_t extent = 0;  // views: gx_view_extent
    std::uint64_t words = 0;   // shader-resource views and samplers: their T#/S# hashed at creation
    std::uint64_t gen = 0;     // views: their resource's generation (gx_view_gen)
};
constinit LiveTable<3> g_obj{1u << 18};
// A view's resource generation by the view's id (gx_view_gen_by_id): what a
// draw's records name a shader-resource view by. Written at the view's
// creation, read lock-free by the command processor.
constinit LiveTable<1> g_id_gen{1u << 17};
std::mutex g_obj_mu;  // both tables' writers; nothing else is taken with it held
std::atomic<std::uint32_t> g_obj_next{1};
// No counter on the lookup: six GX threads look up three objects a draw, and
// a shared one would be a contended line; the renderer counts draws without ids.
std::atomic<std::uint64_t> g_obj_created{0}, g_obj_recreated{0};
bool find_object(std::uint64_t object, ObjEntry* out) {
    LiveTable<3>::Value v;
    if (!g_obj.find(object, &v)) return false;
    *out = {static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[0] >> 32), v[1], v[2]};
    return true;
}
void set_id_gen_locked(std::uint32_t id, std::uint64_t gen) {
    g_id_gen.put(id, {gen}, [](const LiveTable<1>::Value& v) { return g_gens.alive(v[0]); }, !loading_in_world());
}
// (Once the resource is registered: a sweep keeps what g_gens knows.)
void set_id_gen(std::uint32_t id, std::uint64_t gen) {
    std::lock_guard<std::mutex> lk(g_obj_mu);
    set_id_gen_locked(id, gen);
}
void register_object(std::uint64_t object, std::uint32_t extent = 0, std::uint64_t words = 0, std::uint64_t gen = 0) {
    if (!object) return;
    const std::uint32_t id = g_obj_next.fetch_add(1, std::memory_order_relaxed);
    g_obj_created.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_obj_mu);
    if (gen) set_id_gen_locked(id, gen);
    const bool again = g_obj.put(object, {id | static_cast<std::uint64_t>(extent) << 32, words, gen},
                                 [](const LiveTable<3>::Value& v) { return !v[2] || g_gens.alive(v[2]); }, !loading_in_world());
    if (again) g_obj_recreated.fetch_add(1, std::memory_order_relaxed);
}

// Stage 7 (host/mw_native.h): YEBIS's views by object, apart from GX's table
// above. They come and go every frame - PPFX wraps the frame's colour and
// depth anew each frame, a view of its own with each, and YEBIS's passes make
// views over them - GX makes its views at area loads, and for these its table
// would be swept every few minutes, in play. Here a view's slot is its
// address's, direct-mapped: the newest view at a slot replaces the one before,
// and a lookup checks the slot still holds it after reading it. A view
// replaced while it is still in use is put back by the next draw that binds it
// (gx_yebis_bound_view): before, its draws went by address from there on until
// YEBIS made it again.
//
// A view's id is stable across those re-creations: the same kind of view of
// the same resource (its generation) with the same T# (its words' hash) and
// size is given the id it had - so stage 2's entry by id (the renderer's
// texture_view_by_id, direct-mapped by id) is made once, not once a frame,
// and the ids the views take stay few.
struct YebisViewSlot {
    std::atomic<std::uint64_t> object{0};  // stored last; 0 while it is written
    std::atomic<std::uint32_t> id{0}, extent{0};
    std::atomic<std::uint64_t> gen{0};
};
constexpr std::uint32_t kYebisViewSlots = 1u << 16;
YebisViewSlot g_yebis_view[kYebisViewSlots];
std::mutex g_yebis_ids_mu;
std::unordered_map<std::uint64_t, std::uint32_t> g_yebis_ids;  // (kind, generation, T# hash, size) -> id, under g_yebis_ids_mu
std::atomic<std::uint64_t> g_yebis_ids_new{0}, g_yebis_ids_reused{0}, g_yebis_ids_reset{0};
std::uint32_t yebis_view_slot(std::uint64_t view) {
    return static_cast<std::uint32_t>(((view >> 4) * 0x9e3779b97f4a7c15ull) >> 48) & (kYebisViewSlots - 1);
}
void register_yebis_view(std::uint32_t what, std::uint64_t view, std::uint32_t extent, std::uint64_t words, std::uint64_t gen) {
    if (!view) return;
    std::uint64_t key = 1469598103934665603ull;
    for (const std::uint64_t v : {static_cast<std::uint64_t>(what), gen, words, static_cast<std::uint64_t>(extent)}) key = (key ^ v) * 1099511628211ull;
    key |= 1;
    std::uint32_t id = 0;
    std::lock_guard<std::mutex> lk(g_yebis_ids_mu);  // (the slot's writers too: two threads' views may share one)
    if (const auto it = g_yebis_ids.find(key); it != g_yebis_ids.end()) {
        id = it->second;
        g_yebis_ids_reused.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (g_yebis_ids.size() >= 32768) {  // (descriptions that never come back: let go, their views get new ids)
            g_yebis_ids.clear();
            g_yebis_ids_reset.fetch_add(1, std::memory_order_relaxed);
        }
        id = g_obj_next.fetch_add(1, std::memory_order_relaxed);
        g_yebis_ids.emplace(key, id);
        g_yebis_ids_new.fetch_add(1, std::memory_order_relaxed);
        if (gen) set_id_gen(id, gen);
    }
    YebisViewSlot& s = g_yebis_view[yebis_view_slot(view)];
    s.object.store(0, std::memory_order_relaxed);
    s.id.store(id, std::memory_order_relaxed);
    s.extent.store(extent, std::memory_order_relaxed);
    s.gen.store(gen, std::memory_order_relaxed);
    s.object.store(view, std::memory_order_release);
}

bool g_trace = false;  // BBHOST_GX_MAP_TRACE
std::map<std::uint64_t, std::uint64_t> g_trace_callers;  // return address (Binary Ninja) -> calls, under g_mu
std::atomic<int> g_trace_logged{0};

template <typename T>
bool rd(std::uint64_t at, T* out) {
    return host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), out, sizeof(T));
}

std::uint64_t bn(std::uint64_t host_va) { return host_va - g_slide + kPreferredGuestSlide; }

// `key` names the entry (the holder, or kMemoryKey | memory for a 1D
// resource registered from its struct); `holder` is where the fields are
// read from as a holder lays them out (the struct at +0x18).
// BBHOST_GX_RATE=1: a line for each wall-clock second resources were made
// in, with how many and how many bytes - when a warp's or a walk's
// streaming settles. The second is the epoch's (the map probe's clock).
const bool g_rate_log = std::getenv("BBHOST_GX_RATE") != nullptr;
std::mutex g_rate_mu;
std::int64_t g_rate_sec = 0;
std::uint64_t g_rate_n = 0, g_rate_bytes = 0;
void note_rate(std::uint32_t bytes) {
    const std::int64_t sec =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::lock_guard<std::mutex> lk(g_rate_mu);
    if (sec != g_rate_sec) {
        if (g_rate_n) {
            host_log("gx-resources: rate: %llu made (%llu KiB) in second %lld, flip %llu", static_cast<unsigned long long>(g_rate_n),
                     static_cast<unsigned long long>(g_rate_bytes >> 10), static_cast<long long>(g_rate_sec),
                     static_cast<unsigned long long>(hle_video_flip_count()));
        }
        g_rate_sec = sec;
        g_rate_n = 0;
        g_rate_bytes = 0;
    }
    ++g_rate_n;
    g_rate_bytes += bytes;
}

void register_entry(std::uint64_t key, Entry& e);

// The memory of a resource the game lets go while a GPU write recorded into it is still to run is not handed back to
// GX's heap until that write has run (BBHOST_GX_HOLD_WRITTEN=0: handed back at once, as before). The game lets a
// resource go on the console's schedule - a character's dynamic vertex buffers a few flips after their last update -
// and GX gives its memory back to the heap at once (the buffer release 0x256d690 and the texture destructor 0x256d1e0
// call holder +0x18's free, slot 0x70, on holder +0x20); on the console the GPU has run that update long before. Here
// the GPU can be further behind (15 submissions, a few hundred ms in an area's load), and a write that lands after
// the memory went to a new resource writes over it: at the Grand Cathedral the textures GX made next over those
// vertex buffers took the vertex data 0.1-0.6 s after GX copied their texels in - in most loads of the area - and the
// pillars' reflectance map (m24_00_ornament_025_r) was drawn as rainbow noise whenever the texture cache made its
// image after the write had landed - an update recorded by the command processor only after the buffers' release.
// Held, the holder's +0x20 is cleared as the release is entered, so GX frees nothing, and the heap's free is called
// from the next creation or release on a game thread once the GPU has run the submissions that write there - and once
// the command processor has walked every job the game had submitted before the release, when the memory is asked
// about once more: a write such a job makes there, not yet recorded at the release, holds it on until it has run too.
// A buffer the GPU can write (not immutable) is held at every release, and then waits for everything recorded by the
// time the command processor has walked past its release: its write may not be in the tables at all (they go by page
// and kind), so it waits for the GPU to have run every job the game submitted before it let the buffer go. A texture
// with a GPU write pending beside it in a page is held too, for as long. Over 128 MiB held, the GPU is caught up with
// (host_gpu_catch_up) first; that much the heap can spare: the stock one leaves about 750 MiB at 1080p, and one grown
// for a larger picture has 256 MiB over at the largest size it is grown for (live_resolution.cpp gfx_heap_more_mib).
// Runs through twelve places held 26 to 102 MiB at most.
// Only memory GX frees through the heap router (holder +0x18 slot 0x70 a copy of the
// router's code - 0x23bebb0 for GX's default allocator, 0x25b34f0 for the constant buffers' - which finds the heap by
// address when it runs, on whichever thread) is held; it goes back through that free, and only when the game's lookup
// by address (0x247b720, the router's own) names the heap it named at the release: a heap gone or replaced in between
// keeps the memory (counted) rather than free it into another.
// The list, the rules and the lock-free table the releases ask first are host/held_memory.h's
// (tests/held_memory_test.cpp).
const bool g_hold_written = [] {
    const char* e = std::getenv("BBHOST_GX_HOLD_WRITTEN");
    return !(e && e[0] == '0');
}();
constexpr std::uint64_t kHeldCatchUpBytes = 128ull << 20;
constexpr std::uint64_t kHeldCatchUpNs = 2'000'000'000ull;
constexpr std::uint64_t kHeldWalkNs = 500'000'000ull;  // give_back_for_room
std::mutex g_held_mu;
held_memory::HeldList* const g_held = new held_memory::HeldList;  // under g_held_mu; never destroyed
std::atomic<std::uint64_t> g_held_catch_ups{0}, g_held_catch_ups_left{0}, g_held_bad_heap{0}, g_held_heap_changed{0}, g_held_no_heap{0},
    g_held_own_allocator{0};
// Creations that failed for room (a creator's 9: an allocation that failed) with memory held: those asked about, those
// whose give-back caught the GPU up first, those made once more after memory went back, and those then made.
constexpr std::uint32_t kAllocationFailed = 9;
std::atomic<std::uint64_t> g_room_asked{0}, g_room_caught_up{0}, g_room_again{0}, g_room_made{0};
thread_local bool t_room_again = false;  // a creation made once more is under way on this thread (no second one inside it)
thread_local bool t_room_buffer = false;  // ours of CreateBuffer makes its resource once more: its answer is counted
// The game's heap lookup by address (0x247b720: the thread's temporary heap if the address is in it, else the heap
// registry's entry over it under the registry's lock; 0 if none), slid; 0 when its prologue is not the one expected.
constexpr std::uint64_t kHeapOf = 0x247b720;
constexpr std::uint8_t kHeapOfPrologue[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x48, 0x89, 0xfb};
std::uint64_t g_heap_of = 0;
// Only a holder whose allocator frees through the heap router is held: a free that finds its heap by address when
// it runs (0x247b720), whichever thread runs it, and calls that heap's free (slot 0x70). The eboot has four copies of
// it - GX's default allocator's (0x23bebb0) and the constant buffers' (0x25b34f0) among them - so an allocator's free
// is recognized by its code as loaded (held_memory::is_heap_router: the TLS hint read through 0x57e44a8 - the thread
// block's read moved to GS as the loader leaves it - the call to the lookup, the jump to the heap's slot 0x70), each
// one once; the answers are kept by address.
constexpr std::uint64_t kRouterTlsVar = 0x57e44a8;
std::uint64_t g_router_tls_var = 0;  // slid
constexpr int kFreeFns = 8;
std::atomic<std::uint64_t> g_free_fns[kFreeFns];  // a free function's address, | 1 when it is a router; 0 free
std::mutex g_free_fns_mu;                          // to add one
bool frees_by_address(std::uint64_t free_fn) {
    for (const auto& f : g_free_fns) {
        const std::uint64_t v = f.load(std::memory_order_acquire);
        if (!v) break;
        if ((v & ~1ull) == free_fn) return v & 1;
    }
    std::uint8_t code[held_memory::kRouterBytes];
    const bool router = host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(free_fn)), code, sizeof(code)) &&
                        held_memory::is_heap_router(code, free_fn, g_router_tls_var, g_heap_of,
                                                    tls_gs_mode() ? static_cast<std::int64_t>(tls_gs_disp()) : -1);
    std::lock_guard<std::mutex> lk(g_free_fns_mu);
    for (auto& f : g_free_fns) {
        const std::uint64_t v = f.load(std::memory_order_relaxed);
        if ((v & ~1ull) == free_fn) break;
        if (v) continue;
        f.store(free_fn | (router ? 1 : 0), std::memory_order_release);
        host_log("gx-resources: an allocator's free at %#llx %s", static_cast<unsigned long long>(gx_guest_to_bn(free_fn)),
                 router ? "finds its heap by address (the heap router's code): the memory it frees may be held" : "is not the heap router's: left to GX");
        break;
    }
    return router;
}
std::uint64_t heap_of(std::uint64_t memory) {
    return hle_call_guest<std::uint64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_heap_of)), memory);
}
std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::uint64_t give_back_ready(std::uint64_t done, std::uint64_t walked);

// The held memory the GPU has caught up with given back to its heaps. A game thread only - the heap's free is the
// game's, called as GX's own release would have called it: the hooks on GX's creators and releases, which game
// threads run (each heap takes its own lock in its free), and a live change's quiet point.
void free_held() {
    if (!g_hold_written) return;
    bool over = false;
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        if (!g_held->size()) return;
        over = g_held->over(kHeldCatchUpBytes);
    }
    std::uint64_t done = host_gpu_submissions_completed(), walked = hle_gnm_walked_floor();
    if (over) {
        // So much held that the GPU is caught up with now (the recording under way submitted, everything through it
        // run), as GX's block reclaim does when its pool is empty - when that can give some of it back: memory the
        // command processor has not walked past waits for the walk, which the catch-up does not move.
        std::uint64_t held = 0;
        bool catch_up = false;
        {
            std::lock_guard<std::mutex> lk(g_held_mu);
            catch_up = g_held->catch_up_first(kHeldCatchUpBytes, done, walked);
            held = g_held->bytes();
        }
        if (catch_up) {
            if (g_held_catch_ups.fetch_add(1, std::memory_order_relaxed) < 16)
                host_log("gx-resources: %llu MiB held for GPU writes still to run - catching the GPU up", static_cast<unsigned long long>(held >> 20));
            host_gpu_catch_up(kHeldCatchUpNs);
            done = host_gpu_submissions_completed();
            walked = hle_gnm_walked_floor();
        } else if (g_held_catch_ups_left.fetch_add(1, std::memory_order_relaxed) < 4) {
            host_log("gx-resources: %llu MiB held, none of it memory a GPU catch-up would give back (its releases not walked past by "
                     "the command processor yet, or ready now): not caught up",
                     static_cast<unsigned long long>(held >> 20));
        }
    }
    give_back_ready(done, walked);
}

// What is ready given back (`done` GPU submissions run, `walked` of the game's walked by the command processor), each
// asked about once more first: the bytes given back.
std::uint64_t give_back_ready(std::uint64_t done, std::uint64_t walked) {
    std::vector<held_memory::Held> ready;
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        g_held->take_ready(done, walked, &ready);
    }
    std::uint64_t given = 0;
    for (held_memory::Held& h : ready) {
        // Asked about once more, now that the command processor has walked every job submitted before the release: a
        // GPU write such a job makes into it was not recorded at the release, and holds it on until it has run too.
        const std::uint64_t asked =
            h.asked_again ? 0 : held_memory::ask_need(h, host_gpu_writes_need(h.memory, h.bytes), h.drain ? host_gpu_work_needs() : 0);
        if (!held_memory::give_back(&h, asked, done)) {
            std::lock_guard<std::mutex> lk(g_held_mu);
            g_held->keep(h);
            continue;
        }
        std::uint64_t vtable = 0, free_fn = 0;
        if (!rd(h.heap, &vtable) || !vtable || !rd(vtable + 0x70, &free_fn) || !free_fn) {
            g_held_bad_heap.fetch_add(1, std::memory_order_relaxed);  // (not called: a heap that cannot be read)
            continue;
        }
        if (const std::uint64_t owner = heap_of(h.memory); owner != h.owner) {
            // The heap over it is not the one the game named at the release (gone, or another registered since): kept.
            if (g_held_heap_changed.fetch_add(1, std::memory_order_relaxed) < 4)
                host_log("gx-resources: held memory [0x%llx, +0x%x) not given back: its heap was 0x%llx at the release, 0x%llx now",
                         static_cast<unsigned long long>(h.memory), h.bytes, static_cast<unsigned long long>(h.owner),
                         static_cast<unsigned long long>(owner));
            continue;
        }
        hle_call_guest<std::int64_t>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(free_fn)), h.heap, h.memory);
        given += h.bytes;
        std::lock_guard<std::mutex> lk(g_held_mu);
        g_held->given_back(h, now_ns());
    }
    return given;
}

// A creation that failed for room with memory held: all of it that can go back given back - the command processor
// waited for until it has walked past every release (what it has not walked past cannot go back, and the creator is
// called once more only once; kHeldWalkNs at most, as it may wait for a label this thread has yet to write), the GPU
// caught up with when that can give some of it back (catch_up_first, any amount held), then what is ready. The bytes
// held before (`held`; 0: nothing held, the heap's own failure) and the bytes given back. Where the creator's own
// entry gives back - its return, or ours of CreateBuffer between its two calls of the resource maker - holding no lock
// of the creator's (it has let its device lock go) nor of ours: both waits are for threads that need nothing held here.
std::uint64_t give_back_for_room(std::uint64_t* held, bool* caught_up) {
    *held = 0;
    *caught_up = false;
    if (!g_hold_written) return 0;
    std::uint64_t need = 0;
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        *held = g_held->bytes();
        need = g_held->walk_of_all();
    }
    if (!*held) return 0;
    std::uint64_t walked = hle_gnm_walked_floor();
    for (const std::uint64_t t0 = now_ns(); walked < need && now_ns() - t0 < kHeldWalkNs; walked = hle_gnm_walked_floor())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::uint64_t done = host_gpu_submissions_completed();
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        *caught_up = g_held->catch_up_first(0, done, walked);
    }
    if (*caught_up) {
        host_gpu_catch_up(kHeldCatchUpNs);
        done = host_gpu_submissions_completed();
        walked = hle_gnm_walked_floor();
    }
    return give_back_ready(done, walked);
}

// Counted and the first few logged: a `what` (buffer, texture) of the description's first two words not made for room
// with `held` bytes held, `given` given back. True when any went back: the creator is then called once more.
bool room_asked(const char* what, std::uint64_t desc, std::uint64_t held, std::uint64_t given, bool caught_up) {
    const std::uint64_t n = g_room_asked.fetch_add(1, std::memory_order_relaxed);
    if (caught_up) g_room_caught_up.fetch_add(1, std::memory_order_relaxed);
    if (given) g_room_again.fetch_add(1, std::memory_order_relaxed);
    if (n < 8) {
        std::uint32_t wh[2] = {0, 0};
        if (desc) rd(desc, &wh);
        host_log("gx-resources: a %s of %ux%u was not made for room with %llu KiB held past releases: %llu KiB given back%s%s", what, wh[0],
                 wh[1], static_cast<unsigned long long>(held >> 10), static_cast<unsigned long long>(given >> 10),
                 caught_up ? " (the GPU caught up with first)" : "", given ? ", made once more" : "");
    }
    return given != 0;
}

// As GX's release of `holder` (a 2D or 3D texture's, or a buffer's at holder + 0x18) is entered: its memory held
// instead of freed - a buffer the GPU can write always, a texture when a GPU write recorded into it is still to run.
// The release runs on: it frees nothing (its free is skipped for a cleared memory field, as when the memory was
// never made).
void hold_if_written(std::uint64_t holder) {
    if (!g_hold_written || !g_heap_of || !holder) return;
    std::uint64_t heap = 0, memory = 0;
    std::uint32_t bytes = 0;
    std::uint8_t type = 0, usage = 0;
    if (!rd(holder + 0x18, &heap) || !rd(holder + 0x20, &memory) || !rd(holder + 0x2c, &bytes) || !heap || !memory || !bytes) return;
    if (std::uint64_t vtable = 0, free_fn = 0; !rd(heap, &vtable) || !vtable || !rd(vtable + 0x70, &free_fn) || !free_fn || !frees_by_address(free_fn)) {
        g_held_own_allocator.fetch_add(1, std::memory_order_relaxed);  // (an allocator of its own: freed by GX as before)
        return;
    }
    rd(holder + 0x38, &type);
    rd(holder + 0x39, &usage);
    const std::uint64_t submitted = hle_gnm_submitted_total();
    const std::uint64_t need = host_gpu_writes_need(memory, bytes), done = host_gpu_submissions_completed();
    const bool writable_buffer = type == 1 && usage != 1;  // (usage 1: immutable)
    if (!held_memory::hold_at_release(need, done, writable_buffer)) return;
    held_memory::Held h{heap, memory, need > done ? need : 0, now_ns(), bytes, submitted, false};
    h.drain = writable_buffer;
    // The heap GX's free would reach, named as it would name it - on this thread, so a thread's temporary heap is
    // seen as the free would see it: memory no heap claims (the free would stop the game) is left to GX.
    h.owner = heap_of(memory);
    if (!h.owner) {
        g_held_no_heap.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    bool held = false, first = false;
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        first = !g_held->count();
        held = g_held->hold(h);
    }
    // Cleared either way: GX's release frees nothing. Memory already held (another holder released over it, a
    // mistake the list counts) is given back once, by us.
    auto* field = reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(holder + 0x20));
    write_watch_release(field, sizeof(*field));
    *field = 0;
    if (held && first) {
        std::uint64_t vtable = 0, free_fn = 0, owner_vtable = 0, owner_free = 0;
        rd(heap, &vtable);
        if (vtable) rd(vtable + 0x70, &free_fn);
        rd(h.owner, &owner_vtable);
        if (owner_vtable) rd(owner_vtable + 0x70, &owner_free);
        host_log("gx-resources: the memory of a resource let go with a GPU write into it still to run is held until the GPU has run it "
                 "(BBHOST_GX_HOLD_WRITTEN=0: given back at once); first: heap 0x%llx (vtable %#llx, free %#llx), [0x%llx, +0x%x) "
                 "in heap 0x%llx (vtable %#llx, free %#llx)",
                 static_cast<unsigned long long>(heap), static_cast<unsigned long long>(gx_guest_to_bn(vtable)),
                 static_cast<unsigned long long>(gx_guest_to_bn(free_fn)), static_cast<unsigned long long>(memory), bytes,
                 static_cast<unsigned long long>(h.owner), static_cast<unsigned long long>(gx_guest_to_bn(owner_vtable)),
                 static_cast<unsigned long long>(gx_guest_to_bn(owner_free)));
    }
}

void register_holder(std::uint64_t key, std::uint64_t holder, Kind kind, bool initial_data, std::uint64_t data = 0) {
    if (!holder) return;
    Entry e;
    e.holder = key;
    e.created_flip = hle_video_flip_count();
    e.info.created_flip = e.created_flip;
    std::uint32_t id = 0;
    if (!rd(holder + 0x20, &e.info.memory) || !rd(holder + 0x28, &id) || !rd(holder + 0x2c, &e.info.bytes) ||
        !rd(holder + 0x38, &e.info.type) || !rd(holder + 0x39, &e.info.usage)) {
        return;
    }
    rd(holder + 0x3b, &e.info.bind);
    t_new_cpu = 0;
    rd(holder + 0x3a, &t_new_cpu);
    e.info.gen = g_gen_next.fetch_add(1, std::memory_order_relaxed);
    e.info.created_submit = hle_gnm_submitted_total();
    e.info.id = id & 0xffffff;
    e.info.initial_data = initial_data;
    // A texture's texels, from the first subresource's data (D3D11_SUBRESOURCE_DATA::pSysMem): the file they came from.
    std::uint64_t texels = 0;
    if (kind == kTexture && data && rd(data, &texels)) e.info.origin = texture_origin_of(texels, &e.info.name);
    if (kind == kTexture && !initial_data && gx_nodata_census()) e.info.nodata_hash = gx_memory_hash(e.info.memory, e.info.bytes);
    e.info.write_seq = initial_data ? g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    const unsigned t = e.info.type < 5 ? e.info.type : 0;
    g_created[t].fetch_add(1, std::memory_order_relaxed);
    if (initial_data) g_created_with_data[t].fetch_add(1, std::memory_order_relaxed);
    g_created_bytes[t].fetch_add(e.info.bytes, std::memory_order_relaxed);
    if (g_rate_log) note_rate(e.info.bytes);
    (void)kind;
    // With window imports (BBHOST_IMPORT_WINDOWS=1) the memory of a buffer the
    // GPU reads in place soon is imported ahead, off the command processor;
    // gpu.cpp picks which by its usage and D3D11 bind flags (+0x3b). Nothing
    // without window imports.
    if (e.info.type == 1 && e.info.memory && e.info.bytes) {
        std::uint8_t bind = 0;
        rd(holder + 0x3b, &bind);
        host_gpu_import_prefetch(e.info.memory, e.info.bytes, e.info.usage, bind);
        // BBHOST_GX_TWINS=1: one the GPU writes gets a device-local twin at its first use. +0x30: what its allocation
        // took (0x256d420), its append counter's word in the last 8 bytes of it.
        std::uint32_t allocated = 0;
        rd(holder + 0x30, &allocated);
        host_gpu_gx_buffer_made(e.info.memory, e.info.bytes, e.info.usage, bind, e.info.gen, allocated);
    }
    // Stage 4b.3c (host/gxvk_homes.h): its memory is this resource's now - a home over it (its buffer's end unseen)
    // ends, before this resource's own home, if it gets one, is made.
    if (e.info.memory && e.info.bytes) host_gpu_home_covered(e.info.memory, e.info.bytes, gxvk_homes::kEndReplaced);
    // GX on Vulkan (host/gxvk.h): a buffer the host keeps gets its entry and
    // its handle at +0x14; BBHOST_GXVK_CENSUS: the class word and canaries in
    // the holder's spare bytes. Not a 1D texture's, whose holder GX builds
    // inline.
    if (!(key & kMemoryKey)) {
        if (e.info.type == 1) {
            std::uint8_t cpu = 0;
            std::uint32_t misc = 0;
            rd(holder + 0x3a, &cpu);
            rd(holder + 0x3c, &misc);
            // (The holder's +0x14 as GX left it: a home's handle there is an older buffer's, ended unheard of.)
            std::uint32_t spare = 0;
            rd(holder + gxvk::kHolderSpareA, &spare);
            gxvk::buffer_made(holder, e.info.memory, e.info.bytes, e.info.usage, cpu, e.info.bind, misc, initial_data);
            gxvk::census_buffer_made(holder, initial_data);
            // Stage 4b.3c (host/gxvk_homes.h): a constant buffer's device-local home, its handle at +0x14.
            host_gpu_home_made(holder, e.info.memory, e.info.bytes, e.info.usage, cpu, e.info.bind, spare);
        } else if (e.info.type == 3 || e.info.type == 4) {
            gxvk::census_texture_made(holder);
        }
    }
    if (key & kMemoryKey) key = kMemoryKey | e.info.memory;
    register_entry(key, e);
}

// BBHOST_TEX_POISON=1 (checks): a texture GX or YEBIS makes without data
// starts with 0xff in every byte of its memory - what memory nothing wrote
// often holds (YEBIS's private heap starts so, yebis_startup's fill): NaN in a
// float texture, white in an 8-bit one - so a texture read before anything
// writes it reads the same in every run. Not one the CPU reads back (staging,
// or CPU-read access: the game's own reads would change).
const bool g_tex_poison = [] {
    const char* e = std::getenv("BBHOST_TEX_POISON");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_tex_poisoned{0};
void poison_new_texture(const GxResourceInfo& r, std::uint8_t cpu) {
    if (!g_tex_poison || r.type < 2 || r.type > 4 || r.initial_data || !r.memory || !r.bytes || r.usage == 3 || (cpu & 2) ||
        !hle_kernel_va_mapped(r.memory, r.bytes))
        return;
    std::memset(reinterpret_cast<void*>(static_cast<std::uintptr_t>(r.memory)), 0xff, r.bytes);
    if (g_tex_poisoned.fetch_add(1, std::memory_order_relaxed) == 0)
        host_log("gx-resources: textures made without data start as 0xff in memory (BBHOST_TEX_POISON)");
}
// The registry takes a resource under `key`: indexed by its memory, a live
// one there before it dead as far as the memory goes, the mirrors told.
void register_entry(std::uint64_t key, Entry& e) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (auto old = g_by_holder.find(key); old != g_by_holder.end()) {
        // The holder's address reused before its destructor was seen.
        g_replaced_holder.fetch_add(1, std::memory_order_relaxed);
        if (auto m = g_by_memory.find(old->second.info.memory); m != g_by_memory.end() && m->second == key)
            memory_left(m);
        g_gens.ended(old->second.info.gen, e.created_flip);
        run_lookups::erase_moved(g_by_holder, old, g_shape_gen);
    }
    if (e.info.memory && e.info.bytes) {
        // The census: live resources the new one's memory overlaps other than
        // at its own base (the same base is the reuse below), by the old one's
        // type - memory the game gave to something new without a destructor
        // or an unmap the registry saw.
        auto o = g_by_memory.lower_bound(e.info.memory);
        if (o != g_by_memory.begin()) --o;
        for (; o != g_by_memory.end() && o->first < e.info.memory + e.info.bytes; ++o) {
            if (o->first == e.info.memory || o->second == key) continue;
            const auto h = g_by_holder.find(o->second);
            if (h == g_by_holder.end()) continue;
            const GxResourceInfo& old = h->second.info;
            if (old.memory + old.bytes <= e.info.memory) continue;
            g_overlapped[old.type < 5 ? old.type : 0][e.info.type < 5 ? e.info.type : 0].fetch_add(1, std::memory_order_relaxed);
            // A buffer the host keeps a copy of ended with this (host/gxvk.h;
            // its lock is never held while the registry's is taken).
            if (old.type == 1) gxvk::buffer_replaced(o->second);
            if (g_overlap_logged.fetch_add(1, std::memory_order_relaxed) < 12) {
                host_log("gx-resources: resource %u (type %u) [0x%llx, +0x%x) made at flip %llu over live resource %u (type %u) [0x%llx, +0x%x) "
                         "made at flip %llu",
                         e.info.id, e.info.type, static_cast<unsigned long long>(e.info.memory), e.info.bytes,
                         static_cast<unsigned long long>(e.created_flip), old.id, old.type, static_cast<unsigned long long>(old.memory), old.bytes,
                         static_cast<unsigned long long>(old.created_flip));
            }
        }
    }
    if (e.info.memory) {
        if (auto m = g_by_memory.find(e.info.memory); m != g_by_memory.end() && m->second != key) {
            // The memory of a resource whose destructor was not seen, now a
            // new resource's: the old one is dead as far as the memory goes.
            if (g_memory_reused.fetch_add(1, std::memory_order_relaxed) < 8) {
                const auto old = g_by_holder.find(m->second);
                host_log("gx-resources: 0x%llx reused by resource %u (type %u) at flip %llu while resource %u (type %u, created at flip %llu, "
                         "holder 0x%llx) still held it",
                         static_cast<unsigned long long>(e.info.memory), e.info.id, e.info.type, static_cast<unsigned long long>(e.created_flip),
                         old != g_by_holder.end() ? old->second.info.id : 0u, old != g_by_holder.end() ? old->second.info.type : 0u,
                         static_cast<unsigned long long>(old != g_by_holder.end() ? old->second.created_flip : 0), static_cast<unsigned long long>(m->second));
            }
            if (const auto old = g_by_holder.find(m->second); old != g_by_holder.end() && old->second.info.type == 1) gxvk::buffer_replaced(m->second);
            if (const auto old = g_by_holder.find(m->second); old != g_by_holder.end()) {
                g_gens.ended(old->second.info.gen, e.created_flip);
                run_lookups::erase_moved(g_by_holder, old, g_shape_gen);
            }
        }
        memory_taken(e.info.memory, key, e.info);
    }
    g_gens.born(e.info.gen, e.created_flip);
    run_lookups::emplace_moved(g_by_holder, key, e, g_shape_gen);
    const std::uint64_t live = g_by_memory.size();
    if (live > g_peak_live.load(std::memory_order_relaxed)) g_peak_live.store(live, std::memory_order_relaxed);
    // A resource made: with data, its creator copied the data in before
    // returning, a CPU write the buffer shadow's mirrors are told of rather
    // than finding through the write watch; without, its memory is a
    // resource's from now on - not memory GX hands out any more, if it was -
    // and a mirror page over it decides again whether it needs watching
    // (host_gpu_shadow_gx_created takes a lock of its own, never the
    // registry's).
    if (e.info.memory && e.info.bytes) host_gpu_shadow_gx_created(e.info.memory, e.info.bytes);
    poison_new_texture(e.info, t_new_cpu);
}

// Textures made ahead of their first bind are made on a thread of their own,
// not the one that created them: that is the game's main loop while it
// streams, and making the image takes the render lock, which the command
// processor holds through every draw. A lock profile over a soak had the main
// loop wait 449 ms for it (1,952 times) and hold it 127 ms more, in the
// frames that stream. A texture a draw binds before its turn here is made by
// that draw, as it was before textures were made ahead; this one then finds it.
struct AheadJob {
    std::array<std::uint32_t, 8> tsharp;
    std::uint64_t memory = 0, bytes = 0;
    std::uint64_t gen = 0;  // the resource's generation: its image, not another's at the same memory
};
constexpr std::size_t kAheadQueue = 4096;
std::mutex g_ahead_mu;
std::condition_variable g_ahead_cv;
std::deque<AheadJob>* const g_ahead_jobs = new std::deque<AheadJob>;  // under g_ahead_mu; never destroyed

void ahead_thread() {
    host_thread_set_name("bb-tex-ahead");
    for (;;) {
        AheadJob job;
        {
            std::unique_lock<std::mutex> lk(g_ahead_mu);
            g_ahead_cv.wait(lk, [] { return !g_ahead_jobs->empty(); });
            job = g_ahead_jobs->front();
            g_ahead_jobs->pop_front();
        }
        // Destroyed while it waited: its memory may be another resource's by now.
        GxResourceInfo live;
        if (!gx_resource_at(job.memory, std::max<std::uint64_t>(job.bytes, 1), &live) || live.gen != job.gen) {
            g_ahead_gone.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (host_gpu_texture_create_ahead(job.tsharp.data(), job.gen)) {
            g_ahead_created.fetch_add(1, std::memory_order_relaxed);
            g_ahead_bytes.fetch_add(job.bytes, std::memory_order_relaxed);
        } else {
            g_ahead_refused.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

// A 2D texture created with initial data: its image is made off this thread,
// from the T# GX built for it (the command processor asks the registry while
// it holds the render lock, so the job takes neither lock here).
void create_ahead(const Entry& e) {
    if (!g_tex_ahead || (e.info.type != 3 && e.info.type != 2) || !e.info.initial_data || !e.info.memory) return;
    if (!t_tsharp_valid) {
        g_ahead_no_tsharp.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    AheadJob job;
    std::memcpy(job.tsharp.data(), t_tsharp, sizeof(t_tsharp));
    job.tsharp[0] = static_cast<std::uint32_t>(e.info.memory >> 8);
    job.tsharp[1] = (job.tsharp[1] & ~0xffu) | static_cast<std::uint32_t>((e.info.memory >> 40) & 0xff);
    job.memory = e.info.memory;
    job.bytes = e.info.bytes;
    job.gen = e.info.gen;
    static std::once_flag started;
    std::call_once(started, [] { std::thread(ahead_thread).detach(); });
    {
        std::lock_guard<std::mutex> lk(g_ahead_mu);
        if (g_ahead_jobs->size() >= kAheadQueue) {
            g_ahead_dropped.fetch_add(1, std::memory_order_relaxed);  // made at its first bind instead
            return;
        }
        g_ahead_jobs->push_back(job);
    }
    g_ahead_cv.notify_one();
}

// A resource's memory is going: its surfaces retire once the command
// processor has retired everything submitted so far.
// The memory goes back to GX's heap and the next resource made there writes
// it at once (the internal creators 0x256d420 and 0x2571d60 copy a buffer's
// or a texture's initial data in): with the dead resource's pages still
// write-protected - by the texture cache until its surface retires behind the
// GPU, by the buffer shadow until its mirror pages are next checked - each of
// them faulted on the game's thread, the main loop's when it streams. The
// resource's whole pages are released now (writable, and counted as written,
// so any watch on them sees the change); the pages it shares with its
// neighbours keep their protection.
void release_pages(std::uint64_t memory, std::uint32_t bytes) {
    const std::uint64_t lo = (memory + 0xfff) & ~0xfffull, hi = (memory + bytes) & ~0xfffull;
    if (hi > lo) write_watch_release(reinterpret_cast<void*>(static_cast<std::uintptr_t>(lo)), hi - lo);
}

// `gen`: the resource that died (its images go, and only its), or 0 for a
// range whose resources the registry no longer tells apart (an unmap).
void retire_memory(std::uint64_t memory, std::uint32_t bytes, std::uint64_t gen) {
    if (!memory || !bytes) return;
    g_retire_queued.fetch_add(1, std::memory_order_relaxed);
    release_pages(memory, bytes);
    host_gpu_texture_retire(memory, bytes, hle_gnm_submitted_total(), gen);
}

void unregister_holder(std::uint64_t holder) {
    std::uint64_t memory = 0, buffer_memory = 0, gen = 0, buffer_gen = 0;
    std::uint32_t bytes = 0, buffer_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_by_holder.find(holder);
        if (it == g_by_holder.end()) {
            g_destroyed_unknown.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        g_destroyed.fetch_add(1, std::memory_order_relaxed);
        if (it->second.info.type != 1 && it->second.info.alive) {
            memory = it->second.info.memory;
            bytes = it->second.info.bytes;
            gen = it->second.info.gen;
        } else if (it->second.info.type == 1 && it->second.info.alive) {
            buffer_memory = it->second.info.memory;
            buffer_bytes = it->second.info.bytes;
            buffer_gen = it->second.info.gen;
        }
        if (auto m = g_by_memory.find(it->second.info.memory); m != g_by_memory.end() && m->second == holder)
            memory_left(m);
        g_gens.ended(it->second.info.gen, hle_video_flip_count());
        run_lookups::erase_moved(g_by_holder, it, g_shape_gen);
        g_last_copy.erase(holder);
    }
    retire_memory(memory, bytes, gen);
    if (buffer_memory && buffer_bytes) {
        release_pages(buffer_memory, buffer_bytes);
        // The buffer's memory is no longer a buffer's: whatever writes it next
        // may not tell the mirrors, so their pages over it are copied again -
        // and decide again whether to be watched - before they are read.
        host_gpu_shadow_gx_write(buffer_memory, buffer_bytes);
        host_gpu_gx_buffer_gone(buffer_memory, buffer_gen);
    }
    if (buffer_memory) gxvk::buffer_gone(holder);
    if (buffer_memory) host_gpu_home_end(holder, gxvk_homes::kEndGone);
}

// A Map on the holder: the resource is about to be written by the CPU. Its
// memory may have been renamed (type 3/4): re-read +0x20 and re-index.
void note_map(std::uint64_t holder, std::uint64_t type, std::uint64_t mapped_out, std::uint32_t result, std::uint64_t ctx,
              bool ring_map = false) {
    std::uint64_t memory = 0;
    rd(holder + 0x20, &memory);
    std::uint64_t mapped = 0;
    if (result == 0 && mapped_out) rd(mapped_out, &mapped);
    std::uint64_t texture_memory = 0;
    std::uint32_t texture_bytes = 0;
    std::uint32_t buffer_bytes = 0, moved_bytes = 0;
    std::uint64_t moved_from = 0;
    bool constant = false;
    LastCopy freed;
    std::uint64_t own_memory = 0, own_bytes = 0, own_gen = 0;  // a Map handing out the buffer's own memory
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_by_holder.find(holder);
        if (it == g_by_holder.end()) {
            g_map_unknown.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        Entry& e = it->second;
        const unsigned rt = e.info.type < 5 ? e.info.type : 0, mt = type < 5 ? static_cast<unsigned>(type) : 0;
        g_maps[rt][mt].fetch_add(1, std::memory_order_relaxed);
        e.info.write_seq = g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        if (memory && memory != e.info.memory) {
            g_map_moved.fetch_add(1, std::memory_order_relaxed);
            if (e.info.type == 1) {
                moved_from = e.info.memory;
                moved_bytes = e.info.bytes;
            }
            if (auto m = g_by_memory.find(e.info.memory); m != g_by_memory.end() && m->second == holder)
                memory_left(m);
            e.info.memory = memory;
            run_lookups::shape_moved(g_shape_gen);
            memory_taken(memory, holder, e.info);
        }
        if (e.info.type >= 2 && e.info.type <= 4) {
            texture_memory = e.info.memory;
            texture_bytes = e.info.bytes;
        }
        if (e.info.type == 1) {
            buffer_bytes = e.info.bytes;
            constant = e.info.bind == 0x4;
            // A discard (type 3) renames the buffer again in this context:
            // the copy it had there is freed, its writes over.
            if (result == 0 && mapped && !constant && type == 3) {
                std::vector<LastCopy>& v = g_last_copy[holder];
                LastCopy* slot = nullptr;
                for (LastCopy& c : v) {
                    if (c.ctx == ctx) slot = &c;
                }
                if (!slot) {
                    v.push_back(LastCopy{ctx, 0, 0});
                    slot = &v.back();
                }
                if (slot->va && slot->va != mapped) freed = *slot;
                *slot = LastCopy{ctx, mapped, e.info.bytes};
            }
            if (result != 0 || !mapped) {
                g_map_failed[mt].fetch_add(1, std::memory_order_relaxed);
            } else {
                unsigned where = 3;  // (which resource's it is, BBHOST_RESOURCE_CENSUS says: a walk of the whole index)
                std::uint32_t other_bytes = 0;
                std::uint8_t other_bind = 0;
                if (mapped >= e.info.memory && mapped < e.info.memory + e.info.bytes) {
                    where = 0;
                    own_memory = e.info.memory;
                    own_bytes = e.info.bytes;
                    own_gen = e.info.gen;
                } else if (auto c = g_census ? g_by_memory.upper_bound(mapped) : g_by_memory.begin(); c != g_by_memory.begin()) {
                    --c;
                    if (auto h = g_by_holder.find(c->second); h != g_by_holder.end() && h->second.info.alive &&
                                                              mapped < h->second.info.memory + h->second.info.bytes) {
                        where = h->second.info.type == 1 ? 1 : 2;
                        other_bytes = h->second.info.bytes;
                        other_bind = h->second.info.bind;
                    }
                }
                g_map_where[mt][where].fetch_add(1, std::memory_order_relaxed);
                if (where != 3 && g_map_where_logged.fetch_add(1, std::memory_order_relaxed) < 6) {
                    host_log("gx-resources: a map (type %u) of a %u-byte buffer at 0x%llx hands out 0x%llx, in %s (%u bytes, bind 0x%x)",
                             mt, e.info.bytes, static_cast<unsigned long long>(e.info.memory), static_cast<unsigned long long>(mapped),
                             where == 0 ? "its own memory" : where == 1 ? "another live buffer" : "a live texture", other_bytes, other_bind);
                }
            }
        }
    }
    // A buffer mapped: the CPU writes the range the caller got next - a
    // renamed copy, which GX copies back to the buffer's own memory on the
    // GPU when the rename resolves (the buffer shadow sees that copy as a GPU
    // write). The copy's memory is handed out again and again: the buffer
    // shadow is told so (it is written without a call to say when).
    if (buffer_bytes && mapped) {
        // A constant buffer's copy holds constants, never vertex data: the
        // shadow need not hear of it (D3D11 joins no other bind flag to it).
        if (ring_map && g_ring_exact) t_ring_map = RingMap{true, constant};
        if (constant) {
            g_maps_constant.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_maps_told.fetch_add(1, std::memory_order_relaxed);
            if (freed.va && freed.bytes) {
                g_copies_freed.fetch_add(1, std::memory_order_relaxed);
                host_gpu_shadow_gx_settled(freed.va, freed.bytes);
            }
            // The ring allocator's: its allocation is told at its return.
            if (ring_map && g_ring_exact) g_ring_maps_passed.fetch_add(1, std::memory_order_relaxed);
            else host_gpu_shadow_gx_handed(mapped, buffer_bytes, 0);
        }
    }
    // A discard moved the buffer: the memory it leaves is no buffer's now.
    if (moved_from && moved_bytes) host_gpu_shadow_gx_write(moved_from, moved_bytes);
    // The CPU writes the buffer in place: gx twins keep no device-local copy of it.
    if (own_memory) host_gpu_gx_buffer_mapped_own(own_memory, own_bytes, own_gen);
    if (own_memory) host_gpu_recorded_mapped_own(own_memory, own_bytes);  // (host/vertex_recorded.h)
    // ...nor a home (stage 4b.3c): it is copied back there, and the buffer takes today's path from now on.
    if (own_memory) host_gpu_home_end(holder, gxvk_homes::kEndCpuMapped);
    // A texture mapped (none is, in any run so far): the CPU writes it next,
    // and its image is no longer what its memory holds - the texture cache,
    // which does not watch a GX resource's memory, is told (host textures).
    if (texture_memory && texture_bytes) host_gpu_texture_written(texture_memory, texture_bytes);
    if (buffer_bytes) gxvk::census_buffer_mapped(holder, static_cast<std::uint32_t>(type), mapped, buffer_bytes, result == 0 && mapped, own_memory != 0);
    // A buffer the CPU writes is not one the host keeps a copy of (host/gxvk.h).
    if (buffer_bytes) gxvk::buffer_written(holder, gxvk::kRetireMap);
}

// The creators: rsi = holder**, rcx = initial data. The holder exists at the return.
GUEST_ABI std::int64_t create_hook(std::uint64_t id, const std::uint64_t* saved) {
    free_held();
    Pending p{saved[6], static_cast<Kind>(id), saved[4], saved[3], saved[2]};
    // The arguments as called - rdi..r9, then the two past the return address (the textures' creators take eight,
    // the buffers' seven) - for a creation that fails for room to be made once more.
    const std::uint64_t args[8] = {saved[5], saved[4], saved[3], saved[2], saved[1], saved[0], saved[7], saved[8]};
    std::memcpy(p.args, args, sizeof(args));
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// GX on Vulkan (host/gxvk.h): a buffer's update by a GPU copy - a kept
// default buffer's entry is retired (a lock only for a holder with a handle).
GUEST_ABI std::int64_t static_update_hook(std::uint64_t, const std::uint64_t* saved) {
    if (saved[4]) gxvk::buffer_written(saved[4] - 0x18, gxvk::kRetireUpdate);
    return 0;
}

// GX's CreateBuffer as ours (decomp/gx/resources.cpp) tells the registry
// what it made or why it made nothing: what gx_res_after does at the hooked
// creator's return (the failure counted - the first eight logged with the
// description's first two words, as there - and a new holder registered).
GUEST_ABI void buffer_made_entry(std::uint64_t holder, std::uint64_t desc, std::uint64_t initial_data, std::uint64_t result) {
    if (t_room_buffer) {  // its resource made once more after memory went back (buffer_room_entry)
        t_room_buffer = false;
        if (static_cast<std::uint32_t>(result) == 0) g_room_made.fetch_add(1, std::memory_order_relaxed);
    }
    if (static_cast<std::uint32_t>(result) != 0) {
        const std::uint64_t n = g_create_failures.fetch_add(1, std::memory_order_relaxed);
        std::uint32_t wh[2] = {0, 0};
        if (n < 8 && desc && rd(desc, &wh))
            host_log("gx-resources: a buffer of %ux%u was not made (error %u)", wh[0], wh[1], static_cast<std::uint32_t>(result));
        return;
    }
    if (holder) register_holder(holder, holder, kBuffer, initial_data != 0);
}

// GX's CreateBuffer as ours calls this first (decomp/gx/resources.h): the memory held past its release that the GPU
// has caught up with goes back to its heap before the creator allocates, as the hooked creators' entry gives it back.
GUEST_ABI void buffer_entry() { free_held(); }

// Ours of CreateBuffer calls this when its resource was not made for room (decomp/gx/resources.h): the memory a GPU
// catch-up can give back given back, as for a hooked creator that failed (room_retry) - 1 when any went back, and ours
// makes the resource once more.
GUEST_ABI std::uint32_t buffer_room_entry(std::uint64_t desc) {
    std::uint64_t held = 0;
    bool caught_up = false;
    const std::uint64_t given = give_back_for_room(&held, &caught_up);
    if (!held || !room_asked("buffer", desc, held, given, caught_up)) return 0;
    t_room_buffer = true;
    return 1;
}

// A render-target or depth-stencil view just made: its 2D texture's extent at
// the view's mip (0 for anything else).
std::atomic<std::uint64_t> g_views[4] = {}, g_views_extent[2] = {};  // render target, depth-stencil, shader resource, sampler
std::atomic<int> g_views_logged{0};
std::uint32_t view_extent(std::uint64_t view, bool depth) {
    std::uint64_t holder = 0;
    std::uint8_t type = 0;
    std::uint16_t w = 0, h = 0;
    std::uint32_t format = 0, dim = 0, mip = 0;
    if (!rd(view + 0x08, &holder) || !holder || !rd(holder + 0x38, &type) || !rd(holder + 0x44, &w) || !rd(holder + 0x46, &h) ||
        !rd(view + (depth ? 0x44 : 0x3c), &format) || !rd(view + (depth ? 0x48 : 0x40), &dim) || !rd(view + (depth ? 0x50 : 0x44), &mip)) {
        return 0;
    }
    // D3D11's dimensions: render target 4 TEXTURE2D, 5 2D array; depth-stencil
    // 3 TEXTURE2D, 4 2D array.
    const bool two_d = type == 3 && (depth ? dim == 3 || dim == 4 : dim == 4 || dim == 5);
    const std::uint32_t mw = mip < 16 ? std::max<std::uint32_t>(1, w >> mip) : 0, mh = mip < 16 ? std::max<std::uint32_t>(1, h >> mip) : 0;
    if (g_views_logged.fetch_add(1, std::memory_order_relaxed) < 24) {
        std::uint32_t regs[6] = {};
        for (int k = 0; k < 6; ++k) rd(view + 0x10 + 4 * static_cast<std::uint64_t>(k), &regs[k]);
        host_log("gx-resources: %s view 0x%llx of texture 0x%llx (type %u, %ux%u): format %u, dimension %u, mip %u -> %ux%u; "
                 "registers %08x %08x %08x %08x %08x %08x",
                 depth ? "depth-stencil" : "render-target", static_cast<unsigned long long>(view), static_cast<unsigned long long>(holder), type,
                 w, h, format, dim, mip, mw, mh, regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]);
    }
    return two_d && mw && mh ? (mw << 16) | mh : 0;
}

// BBHOST_LOG_TESS_CREATIONS=1 (checks): each input layout GX makes, with its
// vertex shader's name and the flip - when a hull draw's LS can first be
// built, beside the shaders' creations (render.cpp record_shader_created).
const bool g_log_layout_creations = [] {
    const char* e = std::getenv("BBHOST_LOG_TESS_CREATIONS");
    return e && e[0] == '1';
}();
void log_layout_creation(std::uint64_t vs_object, std::uint64_t elements) {
    std::uint64_t gnm = 0;
    std::uint32_t pgm[2] = {};
    if (vs_object && hle_kernel_va_mapped(vs_object + 0x100, 8)) std::memcpy(&gnm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(vs_object + 0x100)), 8);
    if (gnm && hle_kernel_va_mapped(gnm + 8, 8)) std::memcpy(pgm, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(gnm + 8)), 8);
    const std::uint64_t code = (static_cast<std::uint64_t>(pgm[1] & 0xff) << 40) | (static_cast<std::uint64_t>(pgm[0]) << 8);
    std::vector<std::uint32_t> words;
    std::string name;
    if (code) gpu::extract_program(code, words, name);
    host_log("render: GX created an input layout for VS %s (%llu elements) at flip %llu", name.empty() ? "?" : name.c_str(),
             static_cast<unsigned long long>(elements), static_cast<unsigned long long>(hle_video_flip_count()));
}

// The input-layout creator: rsi = object**, r8 the vertex shader's object,
// rcx its element count. (The shader creators come through
// gx_objects_watch_creator.)
GUEST_ABI std::int64_t object_create_hook(std::uint64_t, const std::uint64_t* saved) {
    if (g_log_layout_creations) log_layout_creation(saved[1], saved[2]);
    Pending p{saved[6], kObject, saved[4], 0, 0};
    p.extra = saved[1];       // the vertex shader's object: the layout is copied for its program on the return (gpu::note_input_layout)
    p.holder = saved[3];      // its element descriptions (7 dwords each) ...
    p.ring_bytes = saved[2];  // ... and their count
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// The view creators: rsi = view**; `id` 1 render target, 2 depth-stencil.
GUEST_ABI std::int64_t view_create_hook(std::uint64_t id, const std::uint64_t* saved) {
    t_pending.push_back({saved[6], kObject, saved[4], 0, id});
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// Map: rdx = holder, r8 = type, r9 = mapped*.
GUEST_ABI std::int64_t map_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kMapCall, saved[0], saved[3], saved[1]};
    p.extra = saved[5];  // the context
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// The T# builder: rsi = the T# out.
GUEST_ABI std::int64_t tsharp_hook(std::uint64_t, const std::uint64_t* saved) {
    t_pending.push_back({saved[6], kTsharp, saved[4], 0, 0});
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// The upload pool's block source: rdi = the pool, rsi = bytes, the block
// comes back in rax. The pool's aligned hand-out (0x2aa9fa0) has the same
// first two arguments, and so do the top end's two. `top`: 1 for those.
// Once the arena's proof has failed and no census counts, the hand-out runs
// as if not hooked.
GUEST_ABI std::int64_t pool_hook(std::uint64_t top, const std::uint64_t* saved) {
    if (!gxvk::arena_recording() && (top || !(g_census || gxvk::census()))) {
        gxvk::arena_unrecorded();
        return 0;
    }
    Pending p{saved[6], kPoolCall, 0, saved[5], saved[4]};
    p.extra = top;
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// The block pool's initialisation (BBHOST_GXVK_CENSUS), the game's: rdi = the
// pool, rdx = its region, rcx = the region's bytes.
GUEST_ABI std::int64_t pool_init_hook(std::uint64_t, const std::uint64_t* saved) {
    gxvk::census_heap(saved[5], saved[3], saved[2]);
    return 0;
}

// The same, ours (decomp/gx/upload_heap.cpp): it tells us of the pool and its
// region - the census, and GX on Vulkan's arena (host/gxvk.h), which binds
// the heap in place - and keeps the game's region (0).
GUEST_ABI std::uint64_t upload_region_entry(std::uint64_t pool, std::uint64_t region, std::uint64_t bytes, std::uint64_t bytes_out) {
    (void)bytes_out;
    gxvk::arena_region(pool, region, bytes);
    gxvk::census_heap(pool, region, bytes);
    return 0;
}

// YEBIS's device's creators (census): the object comes back through `out`.
template <std::uint64_t What>
GUEST_ABI std::int64_t yebis_create_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kYebisCreate, What == 1 ? saved[2] : saved[0], What == 1 ? saved[3] : saved[2], What == 1 ? saved[4] : saved[3]};
    p.extra = What;
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}
std::uint32_t yebis_kind(std::uint64_t object) {
    std::uint32_t kind = 0;
    if (!object || !rd(object + 0x80, &kind) || kind > 4) return 0;
    return kind;
}
// Without the census only a 2D texture's Map, Unmap or update matters (the
// registry's): YEBIS maps its buffers ~3,000 times a second, its 2D textures
// never, and those return at once.
bool yebis_skip(std::uint64_t object) { return !g_census && yebis_kind(object) != 3; }
GUEST_ABI std::int64_t yebis_map_hook(std::uint64_t, const std::uint64_t* saved) {
    if (yebis_skip(saved[4])) return 0;
    // The resource's memory before the Map: a discard (type 4) renames it -
    // new memory from YEBIS's ring (ctx + 0x3458 + 0x120, 0x15e5950) at
    // +0x90 and +0x98, the T# (+0xc4) and its views' rebased.
    std::uint64_t before = 0;
    rd(saved[4] + 0x98, &before);
    Pending p{saved[6], kYebisMapCall, saved[0], before, saved[2]};
    p.extra = saved[4];
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}
// UpdateSubresource of a YEBIS 2D texture (0x15d8d70: ctx, resource,
// subresource, box*, data, row pitch): the texels are copied by a compute
// copy YEBIS records, which some of its starts never run - the texture cache
// keeps them for the texture made for this resource (host/tex_update.h). The
// D3D11 description at +0x188: width, height, mips, array, format; block-
// compressed formats (BC1-5 70-84, BC6H/BC7 94-99) are left to the copy.
void yebis_written(std::uint64_t object, bool after_map, bool tell_cache);  // below
bool keep_yebis_update(const std::uint64_t* saved) {
    const std::uint64_t object = saved[4], box = saved[2], data = saved[1];
    const std::uint32_t subresource = static_cast<std::uint32_t>(saved[3]), pitch = static_cast<std::uint32_t>(saved[0]);
    std::uint32_t d[5] = {};
    if (!g_res_yebis || !object || !data || !pitch || yebis_kind(object) != 3 ||
        !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + 0x188)), d, sizeof(d)))
        return false;
    if ((d[4] >= 70 && d[4] <= 84) || (d[4] >= 94 && d[4] <= 99)) return false;
    std::uint64_t memory = 0, gen = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_by_holder.find(kYebisKey | object);
        if (it == g_by_holder.end() || !it->second.info.alive) return false;
        memory = it->second.info.memory;
        gen = it->second.info.gen;
    }
    const std::uint32_t mips = std::max(1u, d[2]), mip = subresource % mips, slice = subresource / mips;
    const std::uint32_t mw = std::max(1u, d[0] >> std::min(mip, 31u)), mh = std::max(1u, d[1] >> std::min(mip, 31u));
    std::uint32_t x = 0, y = 0, w = mw, h = mh;
    if (box) {
        std::uint32_t b[6] = {};  // D3D11_BOX: left, top, front, right, bottom, back
        if (!host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(box)), b, sizeof(b)) || b[3] <= b[0] || b[4] <= b[1]) return false;
        x = b[0];
        y = b[1];
        w = b[3] - b[0];
        h = b[4] - b[1];
    }
    const std::size_t bytes = static_cast<std::size_t>(pitch) * h;
    if (bytes > (4u << 20)) return false;
    std::vector<std::uint8_t> rows(bytes);
    if (!host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(data)), rows.data(), bytes)) return false;
    return host_gpu_yebis_texture_update(memory, gen, mip, slice, x, y, w, h, rows.data(), pitch, hle_gnm_submitted_total());
}
GUEST_ABI std::int64_t yebis_update_hook(std::uint64_t, const std::uint64_t* saved) {
    if (yebis_skip(saved[4])) return 0;
    Pending p{saved[6], kYebisUpdateCall, 0, 0, 0};
    p.extra = saved[4];
    p.type = keep_yebis_update(saved) ? 1 : 0;  // kept: its texels reach the texture without the memory
    // BBHOST_TEST_DROP_YEBIS_UPLOADS=1 (checks): the update does not run - no copy is recorded, as when one of
    // YEBIS's starts loses its copies - so the texture has only what the cache kept (or nothing).
    static const bool drop = [] {
        const char* e = std::getenv("BBHOST_TEST_DROP_YEBIS_UPLOADS");
        return e && e[0] == '1';
    }();
    if (drop) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) host_log("gx-resources: YEBIS's texture updates are not run (BBHOST_TEST_DROP_YEBIS_UPLOADS)");
        yebis_written(p.extra, false, p.type == 0);
        return 1;
    }
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}
// A registered YEBIS texture was written by the CPU (BBHOST_RES_YEBIS): its
// write sequence moves and the texture cache uploads it again at its next use.
// After a Map its memory is read again: a discard renames it (YEBIS's Map
// hands out new memory from its ring and rebases the T#), and the registry
// follows, as it does a GX holder's.
void yebis_written(std::uint64_t object, bool after_map = false, bool tell_cache = true) {
    if (!g_res_yebis || !object) return;
    std::uint64_t memory = 0, now = 0;
    std::uint32_t bytes = 0;
    if (after_map) rd(object + 0x98, &now);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const std::uint64_t key = kYebisKey | object;
        auto it = g_by_holder.find(key);
        if (it == g_by_holder.end() || !it->second.info.alive) return;
        Entry& e = it->second;
        if (now && now != e.info.memory) {
            g_map_moved.fetch_add(1, std::memory_order_relaxed);
            if (auto m = g_by_memory.find(e.info.memory); m != g_by_memory.end() && m->second == key)
                memory_left(m);
            e.info.memory = now;
            run_lookups::shape_moved(g_shape_gen);
            memory_taken(now, key, e.info);
            e.yebis_flip = ~0ull;  // (its object read again on the new memory)
        }
        memory = e.info.memory;
        bytes = e.info.bytes;
        e.info.write_seq = g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    g_yebis_told.fetch_add(1, std::memory_order_relaxed);
    // An update the texture cache keeps (host/tex_update.h) never reaches the
    // memory: an upload from it would only bring the old texels back.
    if (memory && bytes && tell_cache) host_gpu_texture_written(memory, bytes);
}
GUEST_ABI std::int64_t yebis_unmap_hook(std::uint64_t, const std::uint64_t* saved) {
    if (yebis_skip(saved[4])) return 0;
    yebis_written(saved[4]);
    return 0;
}
// The wrappers YEBIS makes of the frame's colour and depth (kYebisWrapTexture,
// two a frame), released late. The engine keeps each with the shader-resource
// view it makes over it, and lets both go when the frame's passes are done
// (0x2a12730: the view, then the texture). YEBIS's Release (0x2e489a0 a
// view's, 0x2e4ada0 a texture's) destroys an object as its last reference
// goes only if the GPU has run the flush that used it last - its +0x10 against
// the count a label writes behind each flush (**0x58b9eb0), one flush behind
// let pass. A view let go sooner is left, and nothing looks at it again: no
// list, no second try. Left, it holds its texture (+0xc, the references
// YEBIS's own objects hold; +8 are the ones outside), so the texture stays
// too. The PS4's GPU keeps close enough; here it runs two or three frames
// behind, and in busy places every wrapper stayed - its 0x1c0 bytes, two views
// and a mutex each, two a frame - until the sync arena was full after two
// hours and the game stopped on a mutex it could not make (#280).
//
// So the wrappers and the views over them are noted as they are made, and as
// the next wrapper is made the ones nothing refers to any more, whose last
// flush has run, are destroyed: by the destructors the releases would have
// called, on the thread that makes them. The texture is held through its
// view's destructor, which would otherwise find it unreferenced and destroy it
// without freeing it (0x2e48d70 calls slot 11, as for a class with one method
// fewer; a texture's deleting destructor is slot 12).
// BBHOST_YEBIS_LATE_RELEASE=0: they are left, as before.
constexpr std::uint64_t kYebisFlushDone = 0x58b9eb0;
// CreateShaderResourceView's class (0xf8 bytes): its vtable, its deleting
// destructor and the vtable that stores first (its base's).
constexpr std::uint64_t kYebisSrvVtable = 0x570b5b0, kYebisSrvDelete = 0x2e48ca0, kYebisSrvBaseVtable = 0x570b620;
struct YebisWrapper {
    std::uint64_t texture = 0;
    std::vector<std::uint64_t> views;  // made over it and alive (its own view, +0x1b8, is not one: it holds nothing)
};
std::mutex g_wrap_mu;
std::vector<YebisWrapper> g_wrappers;  // alive, oldest first; under g_wrap_mu
std::size_t g_wrap_at = 0;             // where the next look goes on, past kWrapLook of them
constexpr std::size_t kWrapLook = 64;
std::atomic<std::uint64_t> g_wrap_made{0}, g_wrap_gone{0}, g_wrap_late{0}, g_wrap_most{0};
bool g_late_release = false;  // both destructors' hooks are in place: a list that missed one would hold a dead object (set at install)
bool late_release_asked() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_YEBIS_LATE_RELEASE");
        return !(e && e[0] == '0');
    }();
    return on;
}
template <typename T>
T* live(std::uint64_t at) {  // a field of an object known to be alive
    return reinterpret_cast<T*>(static_cast<std::uintptr_t>(at));
}
template <typename T>
T live_load(std::uint64_t at) {
    return __atomic_load_n(live<T>(at), __ATOMIC_ACQUIRE);
}
void wrapper_view_made(std::uint64_t view) {
    const std::uint64_t texture = live_load<std::uint64_t>(view + 0x80);
    std::lock_guard<std::mutex> lk(g_wrap_mu);
    const auto it = std::find_if(g_wrappers.rbegin(), g_wrappers.rend(), [&](const YebisWrapper& w) { return w.texture == texture; });
    if (it != g_wrappers.rend()) it->views.push_back(view);
}
GUEST_ABI std::int64_t yebis_srv_dtor_hook(std::uint64_t, const std::uint64_t* saved) {
    std::lock_guard<std::mutex> lk(g_wrap_mu);
    for (auto w = g_wrappers.rbegin(); w != g_wrappers.rend(); ++w) {
        const auto v = std::find(w->views.begin(), w->views.end(), saved[5]);
        if (v == w->views.end()) continue;
        w->views.erase(v);
        break;
    }
    return 0;
}
void wrapper_gone(std::uint64_t texture) {
    std::lock_guard<std::mutex> lk(g_wrap_mu);
    const auto it = std::find_if(g_wrappers.rbegin(), g_wrappers.rend(), [&](const YebisWrapper& w) { return w.texture == texture; });
    if (it == g_wrappers.rend()) return;  // a texture of YEBIS's own
    g_wrappers.erase(std::next(it).base());
    g_wrap_gone.fetch_add(1, std::memory_order_relaxed);
}
void wrapper_made(std::uint64_t texture) {
    std::vector<YebisWrapper> done;
    {
        const std::uint64_t count = live_load<std::uint64_t>(g_slide + (kYebisFlushDone - kPreferredGuestSlide));
        const std::uint64_t flushed = count ? live_load<std::uint64_t>(count) : 0;
        // Referenced by nobody outside, by `inside` of YEBIS's own, and run.
        const std::uint64_t srv_class = g_slide + (kYebisSrvVtable + 0x10 - kPreferredGuestSlide);
        const auto unused = [&](std::uint64_t o, std::size_t inside) {
            return !live_load<std::uint32_t>(o + 8) && live_load<std::uint32_t>(o + 0xc) == inside && live_load<std::uint64_t>(o + 0x10) <= flushed;
        };
        std::lock_guard<std::mutex> lk(g_wrap_mu);
        const std::size_t n = g_wrappers.size();
        for (std::size_t k = 0; k < std::min(n, kWrapLook); ++k) {
            const YebisWrapper& w = g_wrappers[(g_wrap_at + k) % n];
            if (!unused(w.texture, w.views.size())) continue;
            if (const std::uint64_t own = live_load<std::uint64_t>(w.texture + 0x1b8); own && !unused(own, 0)) continue;
            if (std::all_of(w.views.begin(), w.views.end(), [&](std::uint64_t v) { return live_load<std::uint64_t>(v) == srv_class && unused(v, 0); }))
                done.push_back(w);
        }
        g_wrap_at = n > kWrapLook ? (g_wrap_at + kWrapLook) % n : 0;
        g_wrappers.push_back({texture, {}});
        g_wrap_made.fetch_add(1, std::memory_order_relaxed);
        if (n + 1 > g_wrap_most.load(std::memory_order_relaxed)) g_wrap_most.store(n + 1, std::memory_order_relaxed);
    }
    // Outside the lock: the destructors' hooks take each off its list.
    const auto destroy = [](std::uint64_t destructor, std::uint64_t object) {
        hle_call_guest(reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + (destructor - kPreferredGuestSlide))), object);
    };
    for (const YebisWrapper& w : done) {
        __atomic_fetch_add(live<std::uint32_t>(w.texture + 8), 1u, __ATOMIC_ACQ_REL);
        for (const std::uint64_t v : w.views) destroy(kYebisSrvDelete, v);
        __atomic_fetch_sub(live<std::uint32_t>(w.texture + 8), 1u, __ATOMIC_ACQ_REL);
        destroy(kYebisTex2DDelete, w.texture);
        g_wrap_late.fetch_add(1, std::memory_order_relaxed);
    }
}

GUEST_ABI std::int64_t yebis_tex2d_dtor_hook(std::uint64_t, const std::uint64_t* saved) {
    if (g_late_release) wrapper_gone(saved[5]);
    // The destructor runs for far more 2D objects than the creator makes
    // (37,450 against 2,261 in a 12-place tour): only those it made count.
    bool registered = false;
    if (g_res_yebis) {
        std::lock_guard<std::mutex> lk(g_mu);
        registered = g_by_holder.count(kYebisKey | saved[5]) != 0;
    }
    if (registered) {
        unregister_holder(kYebisKey | saved[5]);
        g_yebis_unregistered.fetch_add(1, std::memory_order_relaxed);
    }
    if (!g_census) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_yebis_by_object.find(saved[5]);
    if (it == g_yebis_by_object.end()) {
        g_yebis_destroyed_unknown.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    g_yebis_destroyed.fetch_add(1, std::memory_order_relaxed);
    if (auto m = g_yebis_by_memory.find(it->second); m != g_yebis_by_memory.end() && m->second.object == saved[5]) g_yebis_by_memory.erase(m);
    g_yebis_by_object.erase(it);
    return 0;
}

// Stage 7: YEBIS's view creators and its wrapper of a GX texture (above): the
// object comes back through `out` (rcx; r8 for the wrapper).
std::atomic<std::uint64_t> g_yebis_views[5] = {}, g_yebis_views_gen[5] = {}, g_yebis_views_extent[5] = {}, g_yebis_wrap_no_view{0};
std::atomic<std::uint64_t> g_yebis_views_again[4] = {};  // put back at a draw or a clear, a newer view having taken their slot
// One of YEBIS's views (1 shader resource, 2 render target, 3 depth-stencil) registered as GX's are, by its resource's
// generation - a YEBIS 2D texture's own (the registry keeps them, BBHOST_RES_YEBIS), a wrapped GX texture's GX resource's -
// found by the resource's memory (view +0x80, resource +0x98).
struct YebisViewFacts {
    std::uint64_t gen = 0;
    std::uint32_t extent = 0;
};
YebisViewFacts note_yebis_view(std::uint32_t what, std::uint64_t view) {
    YebisViewFacts f;
    std::uint64_t resource = 0, memory = 0, words = 0;
    if (rd(view + 0x80, &resource) && resource) rd(resource + 0x98, &memory);
    GxResourceInfo info;
    if (memory && gx_resource_at(memory, 1, &info) && info.memory == memory) f.gen = info.gen;
    if (what == 1) {  // its T#, as the binds copy it
        std::uint8_t w[32];
        if (host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(view + 0x94)), w, sizeof(w))) words = gx_words_hash(w);
    } else {  // a target's size at its mip, as gx_view_extent gives GX's
        GxTextureExtent t;
        std::uint32_t mip = 0;
        if (memory && gx_texture_extent(memory, &t) && t.width && t.height && (what == 3 || rd(view + 0x9c, &mip)) && mip < 16) {
            f.extent = std::max<std::uint32_t>(1, t.width >> mip) << 16 | std::max<std::uint32_t>(1, t.height >> mip);
        }
    }
    register_yebis_view(what, view, f.extent, words, f.gen);
    return f;
}
template <std::uint64_t What>  // 1 shader-resource view, 2 render-target view, 3 depth-stencil view, 4 a GX texture's wrapper
GUEST_ABI std::int64_t yebis_view_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kYebisView, What == 4 ? saved[1] : saved[2], What == 4 ? 0 : saved[4], 0};
    p.extra = What;
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

GUEST_ABI std::int64_t scaleform_init_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kScaleformInit, 0, saved[5], 0};
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// A Scaleform texture plane as a resource of the registry's
// (BBHOST_RES_SCALEFORM): a 2D texture over [memory, +size) with its data in,
// a new generation - unless a live GX resource holds that memory already.
void register_scaleform_plane(std::uint64_t texture, unsigned plane, std::uint64_t memory, std::uint32_t size, const std::uint32_t* tsharp) {
    const std::uint64_t key = scaleform_key(texture, plane);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto m = g_by_memory.upper_bound(memory);
        if (m != g_by_memory.begin() && (--m)->second != key) {
            const auto h = g_by_holder.find(m->second);
            if (h != g_by_holder.end() && h->second.info.alive && h->second.info.memory + h->second.info.bytes >= memory + size) {
                g_sf_wrapped.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    Entry e;
    e.holder = key;
    e.created_flip = hle_video_flip_count();
    e.info.created_flip = e.created_flip;
    e.info.memory = memory;
    e.info.bytes = size;
    e.info.type = 3;
    e.info.gen = g_gen_next.fetch_add(1, std::memory_order_relaxed);
    e.info.created_submit = hle_gnm_submitted_total();
    e.info.initial_data = true;
    e.info.write_seq = g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    // S7.4: its T#'s view by an id of its own, the id's generation the plane's (targets and views by generation).
    if (tsharp) {
        e.info.view_words = gx_words_hash(reinterpret_cast<const std::uint8_t*>(tsharp));
        e.info.view_id = g_obj_next.fetch_add(1, std::memory_order_relaxed);
    }
    g_sf_registered.fetch_add(1, std::memory_order_relaxed);
    register_entry(e.holder, e);
    if (e.info.view_id) set_id_gen(e.info.view_id, e.info.gen);
}

// A Scaleform texture made its hardware planes: each one's memory and size.
void note_scaleform_texture(std::uint64_t texture) {
    std::uint8_t planes = 0;
    std::uint64_t array = 0;
    if (!rd(texture + 0x45, &planes) || !rd(texture + 0x60, &array) || !array || planes > 4) return;
    g_sf_inits.fetch_add(1, std::memory_order_relaxed);
    for (unsigned i = 0; i < planes; ++i) {
        const std::uint64_t rec = array + i * 0x58ull;
        std::uint32_t size = 0, t[8] = {};
        std::uint64_t memory = 0;
        if (!rd(rec, &size) || !rd(rec + 0x50, &memory)) continue;
        host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(rec + 4)), t, sizeof(t));
        g_sf_planes.fetch_add(1, std::memory_order_relaxed);
        g_sf_bytes.fetch_add(size, std::memory_order_relaxed);
        if (g_sf_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            // T# word 2: width - 1 in bits 0-13, height - 1 in 14-27; word 1: data format in bits 20-25.
            host_log("gx-resources: Scaleform texture 0x%llx plane %u: %ux%u, format %u, memory 0x%llx, %u bytes", static_cast<unsigned long long>(texture),
                     i, (t[2] & 0x3fff) + 1, ((t[2] >> 14) & 0x3fff) + 1, (t[1] >> 20) & 0x3f, static_cast<unsigned long long>(memory), size);
        }
        if (!memory || memory == ~0ull || !size) continue;
        if (g_res_scaleform) register_scaleform_plane(texture, i, memory, size, t);
        if (!g_census) continue;
        std::lock_guard<std::mutex> lk(g_mu);
        g_yebis_by_memory[memory] = YebisObject{texture, size, 8};
    }
}

// The planes of a texture the registry holds (BBHOST_RES_SCALEFORM), by key.
std::vector<std::uint64_t> scaleform_registered(std::uint64_t texture) {
    std::vector<std::uint64_t> keys;
    std::lock_guard<std::mutex> lk(g_mu);
    for (unsigned i = 0; i < 4; ++i) {
        if (g_by_holder.count(scaleform_key(texture, i))) keys.push_back(scaleform_key(texture, i));
    }
    return keys;
}

// The manager's unmapTexture returned: the CPU's writes into the texture's
// planes since its map are in (Update's rectangles, a Map's), and the texture
// cache uploads them again at their next use.
void scaleform_unmapped(std::uint64_t texture) {
    if (!texture) return;
    for (const std::uint64_t key : scaleform_registered(texture)) {
        std::uint64_t memory = 0;
        std::uint32_t bytes = 0;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            auto it = g_by_holder.find(key);
            if (it == g_by_holder.end() || !it->second.info.alive) continue;
            it->second.info.write_seq = g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
            memory = it->second.info.memory;
            bytes = it->second.info.bytes;
        }
        g_sf_told.fetch_add(1, std::memory_order_relaxed);
        if (memory && bytes) host_gpu_texture_written(memory, bytes);
    }
}

GUEST_ABI std::int64_t scaleform_unmap_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kScaleformUnmapCall, 0, saved[4], 0};
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// ReleaseHWTextures: the planes' memory goes back to Scaleform's manager.
GUEST_ABI std::int64_t scaleform_release_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t texture = saved[5];
    if (!texture) return 0;
    if (g_res_scaleform) {
        for (const std::uint64_t key : scaleform_registered(texture)) {
            unregister_holder(key);
            g_sf_unregistered.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!g_census) return 0;
    std::uint8_t planes = 0;
    std::uint64_t array = 0;
    if (!rd(texture + 0x45, &planes) || !rd(texture + 0x60, &array) || !array || planes > 4) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    for (unsigned i = 0; i < planes; ++i) {
        std::uint64_t memory = 0;
        if (!rd(array + i * 0x58ull + 0x50, &memory) || !memory) continue;
        if (auto m = g_yebis_by_memory.find(memory); m != g_yebis_by_memory.end() && m->second.object == texture && m->second.kind == 8)
            g_yebis_by_memory.erase(m);
    }
    return 0;
}

// A YEBIS 2D texture as a resource of the registry's (BBHOST_RES_YEBIS): its
// memory and size, a new generation, D3D11's usage and bind flags.
void register_yebis_2d(std::uint64_t object, bool initial_data) {
    Entry e;
    e.holder = kYebisKey | object;
    e.created_flip = hle_video_flip_count();
    e.info.created_flip = e.created_flip;
    std::uint32_t bytes = 0, d[11] = {};
    if (!rd(object + 0x98, &e.info.memory) || !rd(object + 0x150, &bytes) ||
        !host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + 0x188)), d, sizeof(d)) || !e.info.memory || !bytes)
        return;
    e.info.bytes = bytes;
    e.info.type = 3;
    e.info.usage = static_cast<std::uint8_t>(d[7]);
    e.info.bind = static_cast<std::uint8_t>(d[8]);
    t_new_cpu = static_cast<std::uint8_t>((d[9] >> 16) & 3);  // D3D11_CPU_ACCESS_WRITE/READ
    e.info.gen = g_gen_next.fetch_add(1, std::memory_order_relaxed);
    e.info.created_submit = hle_gnm_submitted_total();
    e.info.initial_data = initial_data;
    e.info.write_seq = initial_data ? g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
    if (!initial_data && gx_nodata_census()) e.info.nodata_hash = gx_memory_hash(e.info.memory, e.info.bytes);
    g_yebis_registered.fetch_add(1, std::memory_order_relaxed);
    {
        // Two live textures of YEBIS's on one memory: the registry keeps the
        // newer, and the older's draws are sized from their scissors.
        std::lock_guard<std::mutex> lk(g_mu);
        if (const auto m = g_by_memory.find(e.info.memory); m != g_by_memory.end() && (m->second & kYebisKey) && m->second != e.holder) {
            const auto h = g_by_holder.find(m->second);
            rt_extent::YebisTexture old;
            if (h != g_by_holder.end() && h->second.info.alive && yebis_read(m->second & ~kYebisKey, e.info.memory, &old) &&
                g_yebis_shared.fetch_add(1, std::memory_order_relaxed) < 8) {
                host_log("gx-resources: YEBIS made a %ux%u texture (object 0x%llx) on memory 0x%llx its live %ux%u texture (object 0x%llx) holds",
                         d[0], d[1], static_cast<unsigned long long>(object), static_cast<unsigned long long>(e.info.memory), old.w, old.h,
                         static_cast<unsigned long long>(m->second & ~kYebisKey));
            }
        }
    }
    if (d[8] & 0x20) {
        // A render target: the size its T# gives against the description it
        // was made from.
        g_yebis_rt_registered.fetch_add(1, std::memory_order_relaxed);
        rt_extent::YebisTexture t;
        const bool live = yebis_read(object, e.info.memory, &t);
        const bool differ = !live || t.w != d[0] || t.h != d[1];
        if (differ) g_yebis_desc_differ.fetch_add(1, std::memory_order_relaxed);
        if (g_yebis_rt_logged.fetch_add(1, std::memory_order_relaxed) < 12 || (differ && g_yebis_desc_differ.load() <= 8)) {
            host_log("gx-resources: YEBIS render target %ux%u (format %u, mips %u, array %u): T# %ux%u, pitch %u, on 0x%llx%s; object 0x%llx, "
                     "memory 0x%llx, %u bytes, flip %llu",
                     d[0], d[1], d[4], d[2], d[3], t.w, t.h, t.pitch, static_cast<unsigned long long>(t.memory), live ? "" : " (not read as live)",
                     static_cast<unsigned long long>(object), static_cast<unsigned long long>(e.info.memory), bytes,
                     static_cast<unsigned long long>(e.created_flip));
        }
    }
    register_entry(kYebisKey | object, e);
}

// What YEBIS's device made: its memory, size, kind and (2D) description.
void note_yebis_created(std::uint64_t object, std::uint32_t what, std::uint64_t desc, bool data) {
    std::uint64_t memory = 0;
    rd(object + 0x98, &memory);
    std::uint64_t bytes = 0;
    std::uint32_t d[11] = {};  // 2D: width height mips array format samples quality usage bind cpu misc
    if (what == 3) {
        std::uint32_t b = 0;
        rd(object + 0x150, &b);
        bytes = b;
        host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + 0x188)), d, sizeof(d));
        if (d[8] & 0x20) g_yebis_rt.fetch_add(1, std::memory_order_relaxed);
        if (d[8] & 0x40) g_yebis_depth.fetch_add(1, std::memory_order_relaxed);
    } else if (what == 1) {
        std::uint32_t b = 0;
        rd(desc, &b);  // D3D11_BUFFER_DESC.ByteWidth
        bytes = b;
        host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(desc)), d, 6 * sizeof(std::uint32_t));
    }
    g_yebis_made[what].fetch_add(1, std::memory_order_relaxed);
    g_yebis_made_bytes[what].fetch_add(bytes, std::memory_order_relaxed);
    if (data) g_yebis_made_data[what].fetch_add(1, std::memory_order_relaxed);
    if (g_yebis_logged[what].fetch_add(1, std::memory_order_relaxed) < (what == 3 ? 24 : 6)) {
        if (what == 3) {
            host_log("gx-resources: YEBIS made a %ux%u 2D texture (mips %u, array %u, format %u, samples %u, usage %u, bind 0x%x, cpu 0x%x, "
                     "misc 0x%x%s): object 0x%llx, memory 0x%llx, %llu bytes",
                     d[0], d[1], d[2], d[3], d[4], d[5], d[7], d[8], d[9], d[10], data ? ", with data" : "", static_cast<unsigned long long>(object),
                     static_cast<unsigned long long>(memory), static_cast<unsigned long long>(bytes));
        } else {
            std::uint64_t f[12] = {};  // the object's fields from +0x80, to place what the census does not know yet
            host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + 0x80)), f, sizeof(f));
            host_log("gx-resources: YEBIS made a %s (desc %08x %08x %08x %08x %08x %08x%s): object 0x%llx, memory 0x%llx; +0x80.. %llx %llx %llx "
                     "%llx %llx %llx %llx %llx %llx %llx %llx %llx",
                     what == 1 ? "buffer" : what == 2 ? "1D texture" : "3D texture", d[0], d[1], d[2], d[3], d[4], d[5], data ? ", with data" : "",
                     static_cast<unsigned long long>(object), static_cast<unsigned long long>(memory), static_cast<unsigned long long>(f[0]),
                     static_cast<unsigned long long>(f[1]), static_cast<unsigned long long>(f[2]), static_cast<unsigned long long>(f[3]),
                     static_cast<unsigned long long>(f[4]), static_cast<unsigned long long>(f[5]), static_cast<unsigned long long>(f[6]),
                     static_cast<unsigned long long>(f[7]), static_cast<unsigned long long>(f[8]), static_cast<unsigned long long>(f[9]),
                     static_cast<unsigned long long>(f[10]), static_cast<unsigned long long>(f[11]));
        }
    }
    if (!memory || !bytes) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (auto old = g_yebis_by_object.find(object); old != g_yebis_by_object.end()) g_yebis_by_memory.erase(old->second);
    g_yebis_by_memory[memory] = YebisObject{object, bytes, what};
    g_yebis_by_object[object] = memory;
}

// The ring allocator (trace and census only): rsi = out*, rcx = bytes.
GUEST_ABI std::int64_t ring_hook(std::uint64_t, const std::uint64_t* saved) {
    Pending p{saved[6], kMapCall, saved[4], 0, 0};
    p.ring = true;
    p.ring_bytes = saved[2];
    t_pending.push_back(p);
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// A texture holder's destructor: rdi = holder.
GUEST_ABI std::int64_t texture_dtor_hook(std::uint64_t, const std::uint64_t* saved) {
    gxvk::census_texture_gone(saved[5]);
    unregister_holder(saved[5]);
    free_held();
    hold_if_written(saved[5]);
    return 0;
}

// A 1D texture holder's destructor: its entry is keyed by the memory.
GUEST_ABI std::int64_t texture1d_dtor_hook(std::uint64_t, const std::uint64_t* saved) {
    std::uint64_t memory = 0;
    if (rd(saved[5] + 0x20, &memory) && memory) unregister_holder(kMemoryKey | memory);
    return 0;
}

// The 1D resource creator: rdi = the resource struct out, rcx = initial data.
GUEST_ABI std::int64_t create1d_hook(std::uint64_t, const std::uint64_t* saved) {
    t_pending.push_back({saved[6], kResource1D, saved[5], 0, saved[2]});
    const_cast<std::uint64_t*>(saved)[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
    return 0;
}

// A buffer's resource release: rdi = holder + 0x18.
GUEST_ABI std::int64_t buffer_release_hook(std::uint64_t, const std::uint64_t* saved) {
    gxvk::census_buffer_gone(saved[5] - 0x18);
    unregister_holder(saved[5] - 0x18);
    free_held();
    hold_if_written(saved[5] - 0x18);
    return 0;
}

void trace_map(const Pending& p) {
    if (p.ring) {
        std::uint64_t ptr = 0;
        if (p.out) rd(p.out, &ptr);
        // The 128-byte constant-buffer allocations are thousands a frame, and
        // the menus' quads come before the world: the log starts at
        // BBHOST_GX_MAP_FROM_FLIP (default 3000) and takes 600 of the rest.
        static const std::uint64_t from_flip = [] {
            const char* e = std::getenv("BBHOST_GX_MAP_FROM_FLIP");
            return e && e[0] ? std::strtoull(e, nullptr, 10) : 3000ull;
        }();
        if (p.ring_bytes != 128 && hle_video_flip_count() >= from_flip) {
            static std::mutex mu;
            static std::map<std::uint64_t, int> per_caller;  // the first eight calls of each caller
            const std::uint64_t caller = bn(p.ret);
            int n;
            {
                std::lock_guard<std::mutex> lk(mu);
                n = per_caller[caller]++;
            }
            if (n < 8) {
                host_log("gx-ring: caller 0x%llx takes %llu bytes -> 0x%llx", static_cast<unsigned long long>(caller),
                         static_cast<unsigned long long>(p.ring_bytes), static_cast<unsigned long long>(ptr));
            }
        }
        return;
    }
    std::uint64_t data = 0;
    if (p.out) rd(p.out, &data);
    const std::uint64_t caller = bn(p.ret);
    bool first = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        first = g_trace_callers[caller]++ == 0;
    }
    if (first && g_trace_logged.fetch_add(1) < 64) {
        char who[160] = "";
#if !defined(_WIN32)
        if (p.ret > 0x100000000000ull) {  // a host caller: name it
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(static_cast<std::uintptr_t>(p.ret)), &info) && info.dli_sname) {
                std::snprintf(who, sizeof(who), " (host %s+0x%llx)", info.dli_sname,
                              static_cast<unsigned long long>(p.ret - reinterpret_cast<std::uintptr_t>(info.dli_saddr)));
            } else {
                struct Find { std::uint64_t a; std::uint64_t base; const char* name; bool hit; } f{p.ret, 0, nullptr, false};
                dl_iterate_phdr(
                    [](dl_phdr_info* i, std::size_t, void* d) {
                        auto* f = static_cast<Find*>(d);
                        for (int k = 0; k < i->dlpi_phnum; ++k) {
                            const auto& ph = i->dlpi_phdr[k];
                            const std::uint64_t lo = i->dlpi_addr + ph.p_vaddr;
                            if (ph.p_type == PT_LOAD && f->a >= lo && f->a < lo + ph.p_memsz) {
                                *f = {f->a, i->dlpi_addr, i->dlpi_name, true};
                                return 1;
                            }
                        }
                        return 0;
                    },
                    &f);
                if (f.hit) std::snprintf(who, sizeof(who), " (host %s+0x%llx)", f.name && f.name[0] ? f.name : "bbhost",
                                         static_cast<unsigned long long>(p.ret - f.base));
                else std::snprintf(who, sizeof(who), " (host, generated code)");
            }
        }
#endif
        host_log("gx-map: caller 0x%llx%s maps resource 0x%llx type %llu -> 0x%llx", static_cast<unsigned long long>(caller), who,
                 static_cast<unsigned long long>(p.holder), static_cast<unsigned long long>(p.type),
                 static_cast<unsigned long long>(data));
    }
}

// A hooked creator's creation that failed for room (its 9) with memory held: what a GPU catch-up can give back given
// back (give_back_for_room) and, when any went back, the creator called once more with the arguments it had - once,
// never inside a call made once more. Its answer is the creation's (`result`); what it made, the hooks at its own
// return registered. At the creator's return, as its entry gives back: nothing of the creator's or of ours held.
bool room_retry(const Pending& p, std::uint64_t* result) {
    if (static_cast<std::uint32_t>(*result) != kAllocationFailed || t_room_again || !g_slide) return false;
    std::uint64_t held = 0;
    bool caught_up = false;
    const std::uint64_t given = give_back_for_room(&held, &caught_up);
    if (!held || !room_asked(p.kind == kBuffer ? "buffer" : "texture", p.holder, held, given, caught_up)) return false;
    const std::uint64_t va = p.kind == kBuffer ? kCreateBuffer : p.kind == kTexture ? kCreateTexture : kCreateTexture3D;
    GuestCallRegs r{};
    r.fn = reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + (va - kPreferredGuestSlide)));
    std::memcpy(r.ints, p.args, sizeof(r.ints));
    r.stack[0] = p.args[6];
    r.stack[1] = p.args[7];
    t_room_again = true;
    hle_call_guest_regs(&r);
    t_room_again = false;
    *result = static_cast<std::uint32_t>(r.ret);
    if (static_cast<std::uint32_t>(*result) == 0) g_room_made.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

// `regs`: the creator's rdx and rax as it returned them (gx_res_ret), rax rewritten for a creation made once more.
extern "C" GUEST_ABI std::uint64_t gx_res_after(std::uint64_t result, std::uint64_t* regs) {
    const Pending p = t_pending.back();
    t_pending.pop_back();
    if ((p.kind == kBuffer || p.kind == kTexture || p.kind == kTexture3D) && static_cast<std::uint32_t>(result) != 0) {
        if (room_retry(p, &result)) {
            regs[1] = result;  // the call made once more counted a failure of its own and registered what it made
        } else {
            const std::uint64_t n = g_create_failures.fetch_add(1, std::memory_order_relaxed);
            std::uint32_t wh[2] = {0, 0};
            if (n < 8 && p.holder && rd(p.holder, &wh))
                host_log("gx-resources: a %s of %ux%u was not made (error %u)", p.kind == kBuffer ? "buffer" : "texture", wh[0], wh[1],
                         static_cast<std::uint32_t>(result));
        }
        // Nothing made by this call: nothing registered (its out pointer holds what the caller had there).
        t_tsharp_valid = false;
        return p.ret;
    }
    if (p.kind == kMapCall) {
        if (!p.ring) {
            const std::uint64_t caller = bn(p.ret);
            note_map(p.holder, p.type, p.out, static_cast<std::uint32_t>(result), p.extra,
                     caller == kRingMapReturn1 || caller == kRingMapReturn2);
        } else {
            std::uint64_t ptr = 0;
            const bool got = static_cast<std::uint32_t>(result) == 0 && p.out && rd(p.out, &ptr) && ptr && p.ring_bytes;
            if (g_ring_exact) {
                // What this allocation's Map said of its buffer (a constant
                // buffer's copy is never told); none seen: told, to be safe.
                const RingMap m = t_ring_map;
                t_ring_map = RingMap{};
                if (got && m.valid && m.constant) {
                    g_ring_allocs_constant.fetch_add(1, std::memory_order_relaxed);
                } else if (got) {
                    g_ring_allocs_told.fetch_add(1, std::memory_order_relaxed);
                    host_gpu_shadow_gx_handed(ptr, p.ring_bytes, 0);
                }
            }
            if (g_census && got) {
                g_ring_calls.fetch_add(1, std::memory_order_relaxed);
                g_ring_bytes.fetch_add(p.ring_bytes, std::memory_order_relaxed);
                host_gpu_shadow_gx_handed(ptr, p.ring_bytes, 2);
            }
            if (got) gxvk::census_ring(ptr, p.ring_bytes);
        }
        if (g_trace) trace_map(p);
    } else if (p.kind == kYebisCreate) {
        const std::uint32_t what = static_cast<std::uint32_t>(p.extra);
        std::uint64_t object = 0;
        if (static_cast<std::uint32_t>(result) == 0 && p.out && rd(p.out, &object) && object) {
            if (g_census) note_yebis_created(object, what, p.holder, p.type != 0);
            if (g_res_yebis && what == 3) register_yebis_2d(object, p.type != 0);
        } else {
            g_yebis_failed[what].fetch_add(1, std::memory_order_relaxed);
        }
    } else if (p.kind == kScaleformInit) {
        if (result & 0xff) note_scaleform_texture(p.holder);
        else g_sf_failed.fetch_add(1, std::memory_order_relaxed);
    } else if (p.kind == kScaleformUnmapCall) {
        scaleform_unmapped(p.holder);
    } else if (p.kind == kYebisUpdateCall) {
        g_yebis_updates[yebis_kind(p.extra)].fetch_add(1, std::memory_order_relaxed);
        yebis_written(p.extra, false, p.type == 0);
    } else if (p.kind == kYebisMapCall) {
        if (static_cast<std::uint32_t>(result) == 0) yebis_written(p.extra, true);
        const std::uint32_t kind = yebis_kind(p.extra);
        g_yebis_maps[kind][p.type < 6 ? p.type : 0].fetch_add(1, std::memory_order_relaxed);
        std::uint64_t data = 0, memory = 0;
        if (static_cast<std::uint32_t>(result) == 0 && p.out && rd(p.out, &data) && rd(p.extra + 0x98, &memory)) {
            (data == memory ? g_yebis_map_own : g_yebis_map_other).fetch_add(1, std::memory_order_relaxed);
            if (memory != p.holder) {
                g_yebis_renamed[kind].fetch_add(1, std::memory_order_relaxed);
                // The census's: what YEBIS's ring hands out, as the shadow's hand-outs.
                std::uint32_t size = 0, pitch = 0;
                if (kind >= 2) rd(p.extra + 0x150, &size);
                else if (rd(p.out + 8, &pitch)) size = pitch;
                if (g_census) host_gpu_shadow_gx_handed(memory, size ? size : 0x10000, 3);
            }
            if (g_yebis_map_logged.fetch_add(1, std::memory_order_relaxed) < 12)
                host_log("gx-resources: YEBIS maps a kind-%u resource 0x%llx (type %llu): 0x%llx handed out, its memory 0x%llx (0x%llx before)", kind,
                         static_cast<unsigned long long>(p.extra), static_cast<unsigned long long>(p.type),
                         static_cast<unsigned long long>(data), static_cast<unsigned long long>(memory), static_cast<unsigned long long>(p.holder));
        }
    } else if (p.kind == kPoolCall) {
        std::uint64_t block = 0;
        if (g_census && !p.extra && result && p.type && rd(result + 8, &block) && block) {
            g_pool_calls.fetch_add(1, std::memory_order_relaxed);
            g_pool_bytes.fetch_add(p.type, std::memory_order_relaxed);
            host_gpu_shadow_gx_handed(block, p.type, 1);
        }
        if (result && p.type) {
            if (!p.extra) gxvk::census_handout(p.holder, result, p.type);
            gxvk::arena_handout(p.holder, result, p.extra != 0);
        }
    } else if (p.kind == kYebisView) {
        // A YEBIS view made (or a GX texture wrapped, whose own view is a shader-resource view).
        const std::uint32_t what = static_cast<std::uint32_t>(p.extra);
        std::uint64_t object = 0, view = 0;
        if (static_cast<std::uint32_t>(result) == 0 && p.out && rd(p.out, &object) && object && what >= 1 && what <= 4) {
            if (g_late_release && (what == 1 || what == 4)) (what == 4 ? wrapper_made : wrapper_view_made)(object);
            view = object;
            if (what == 4 && (!rd(object + 0x1b8, &view) || !view)) {
                g_yebis_wrap_no_view.fetch_add(1, std::memory_order_relaxed);  // more than one mip: no view of its own
                view = 0;
            }
        }
        if (view) {
            const YebisViewFacts f = note_yebis_view(what == 4 ? 1 : what, view);
            g_yebis_views[what].fetch_add(1, std::memory_order_relaxed);
            if (f.gen) g_yebis_views_gen[what].fetch_add(1, std::memory_order_relaxed);
            if (f.extent) g_yebis_views_extent[what].fetch_add(1, std::memory_order_relaxed);
        }
    } else if (p.kind == kObject) {
        std::uint64_t object = 0;
        if (p.type == 5) {
            // An unordered-access view (BBHOST_GXVK_CENSUS's hook alone): its canaries.
            if (static_cast<std::uint32_t>(result) == 0 && p.out && rd(p.out, &object) && object) gxvk::census_view_made(object, 5);
        } else if (p.out && rd(p.out, &object) && object) {
            if (p.type == 3 && static_cast<std::uint32_t>(result) == 0) gxvk::census_view_made(object, 3);
            std::uint32_t extent = 0;
            std::uint64_t words = 0;
            if (p.type == 1 || p.type == 2) {  // a view
                const bool depth = p.type == 2;
                extent = view_extent(object, depth);
                g_views[depth].fetch_add(1, std::memory_order_relaxed);
                if (extent) g_views_extent[depth].fetch_add(1, std::memory_order_relaxed);
            } else if (p.type == 3 || p.type == 4) {  // a shader-resource view's T#, a sampler's S#
                std::uint8_t w[32];
                if (host_read_safe(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(object + (p.type == 3 ? 0x10 : 0))), w, 32)) {
                    words = gx_words_hash(w);
                }
                g_views[p.type - 1].fetch_add(1, std::memory_order_relaxed);
            }
            // A view's resource, by its holder: what the view's draws name.
            GxResourceInfo viewed;
            const std::uint64_t gen = p.type >= 1 && p.type <= 3 && gx_view_resource(object, &viewed) ? viewed.gen : 0;
            register_object(object, extent, words, gen);
            if (p.type == 0 && p.extra && static_cast<std::uint32_t>(result) == 0) gpu::note_input_layout(object, p.extra, p.holder, p.ring_bytes);
        }
    } else if (p.kind == kTsharp) {
        t_tsharp_valid = p.out && rd(p.out, &t_tsharp);
    } else {
        // The holder (creators write it through their out pointer), or the 1D
        // resource struct itself, read as if it sat in a holder.
        std::uint64_t holder = 0, key = 0;
        if (p.kind == kResource1D) {
            std::uint8_t type = 0;
            if (p.out && rd(p.out + 0x20, &type) && type == 2) {
                holder = p.out - 0x18;
                key = kMemoryKey;
            }
        } else if (p.out && rd(p.out, &holder)) {
            key = holder;
        }
        if (holder) {
            register_holder(key, holder, p.kind, p.type != 0, p.type);
            if (key & kMemoryKey) {
                std::uint64_t memory = 0;
                rd(holder + 0x20, &memory);
                key = kMemoryKey | memory;
            }
            Entry e;
            bool found = false;
            {
                std::lock_guard<std::mutex> lk(g_mu);
                if (auto it = g_by_holder.find(key); it != g_by_holder.end()) {
                    if (t_tsharp_valid && (it->second.info.type == 2 || it->second.info.type == 3)) {
                        std::memcpy(it->second.tsharp, t_tsharp, sizeof(t_tsharp));
                        it->second.has_tsharp = true;
                    }
                    e = it->second;
                    found = true;
                }
            }
            if (found) create_ahead(e);
        }
        t_tsharp_valid = false;
    }
    return p.ret;
}

extern "C" void* g_gx_res_after_thunk = nullptr;
#if defined(_WIN32)
#define GR_TYPE_(n)
#else
#define GR_TYPE_(n) ".type " #n ", @function\n"
#endif
asm(".text\n.globl gx_res_ret\n" GR_TYPE_(gx_res_ret) "gx_res_ret:\n"
    "push %rax\n push %rdx\n mov %rax, %rdi\n mov %rsp, %rsi\n call *g_gx_res_after_thunk(%rip)\n"
    "mov %rax, %r11\n pop %rdx\n pop %rax\n jmp *%r11\n");

std::uint64_t gx_resources_create_failures() { return g_create_failures.load(std::memory_order_relaxed); }

void gx_resources_give_back_held() { free_held(); }

void gx_resources_install(ElfImage* image) {
    g_slide = image->mem.slide;
    g_trace = [] {
        const char* e = std::getenv("BBHOST_GX_MAP_TRACE");
        return e && e[0] == '1';
    }();
    if (const char* e = std::getenv("BBHOST_GX_RESOURCES"); e && e[0] == '0') {
        host_log("gx-resources: off (BBHOST_GX_RESOURCES=0)");
        return;
    }
    g_gx_res_after_thunk = hle_wrap_fn(reinterpret_cast<void*>(&gx_res_after));
    const auto at = [&](std::uint64_t bn_va) { return image->mem.slide + (bn_va - kPreferredGuestSlide); };
    int hooked = 0, refused = 0;
    const auto hook = [&](std::uint64_t va, const std::uint8_t* prologue, std::size_t n, void* host, std::uint64_t id) {
        if (engine_prologue_hook(image, at(va), prologue, n, host, id)) ++hooked;
        else {
            ++refused;
            host_log("gx-resources: 0x%llx is not the prologue expected; not hooked", static_cast<unsigned long long>(va));
        }
    };
    hook(kCreateTexture, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&create_hook), kTexture);
    if (gxvk::buffers_on())
        hook(kStaticBufferUpdate, kStaticUpdatePrologue, sizeof(kStaticUpdatePrologue), reinterpret_cast<void*>(&static_update_hook), 0);
    hook(kCreateTexture3D, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&create_hook), kTexture3D);
    hook(kMap, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&map_hook), 0);
    if (g_tex_ahead) hook(kTsharpBuild, kTsharpBuildPrologue, sizeof(kTsharpBuildPrologue), reinterpret_cast<void*>(&tsharp_hook), 0);
    hook(kBufferRelease, kBufferReleasePrologue, sizeof(kBufferReleasePrologue), reinterpret_cast<void*>(&buffer_release_hook), 0);
    if (const std::uint64_t f = at(kHeapOf); std::memcmp(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(f)), kHeapOfPrologue,
                                                         sizeof(kHeapOfPrologue)) == 0) {
        g_heap_of = f;
        g_router_tls_var = at(kRouterTlsVar);
    } else if (g_hold_written) {
        host_log("gx-resources: 0x%llx is not the heap lookup expected; resources' memory is given back at once",
                 static_cast<unsigned long long>(kHeapOf));
    }
    // The texture destructors: the prologue's lea of the vtable is
    // rip-relative, so the stub runs a movabs of the slid vtable instead.
    const auto dtor_with = [&](std::uint64_t va, std::uint64_t vtable, void* handler) {
        std::uint8_t prologue[16], exec[19];
        std::memcpy(prologue, kDtorHead, sizeof(kDtorHead));
        prologue[9] = 0x48;
        prologue[10] = 0x8d;
        prologue[11] = 0x05;
        const std::uint32_t disp = static_cast<std::uint32_t>(vtable - (va + 16));
        std::memcpy(prologue + 12, &disp, 4);
        std::memcpy(exec, kDtorHead, sizeof(kDtorHead));
        exec[9] = 0x48;
        exec[10] = 0xb8;  // movabs rax, imm64
        const std::uint64_t slid = at(vtable);
        std::memcpy(exec + 11, &slid, 8);
        if (engine_prologue_hook_exec(image, at(va), prologue, sizeof(prologue), exec, sizeof(exec), handler, 0)) {
            ++hooked;
        } else {
            ++refused;
            host_log("gx-resources: 0x%llx is not the destructor prologue expected; not hooked", static_cast<unsigned long long>(va));
        }
    };
    const auto dtor = [&](std::uint64_t va, std::uint64_t vtable) { dtor_with(va, vtable, reinterpret_cast<void*>(&texture_dtor_hook)); };
    const auto dtor1d = [&](std::uint64_t va) { dtor_with(va, kTex1dVtable, reinterpret_cast<void*>(&texture1d_dtor_hook)); };
    dtor(kTexDelete, kTexVtable);
    dtor(kTexDestroy, kTexVtable);
    dtor(kTex3dDelete, kTex3dVtable);
    dtor(kTex3dDestroy, kTex3dVtable);
    hook(kCreate1D, kCreate1DPrologue, sizeof(kCreate1DPrologue), reinterpret_cast<void*>(&create1d_hook), kResource1D);
    if (g_tex_ahead) hook(kTsharpBuild1D, kTsharpBuildPrologue, sizeof(kTsharpBuildPrologue), reinterpret_cast<void*>(&tsharp_hook), 0);
    dtor1d(kTex1dDelete);
    dtor1d(kTex1dDestroy);
    g_census = [] {
        const char* e = std::getenv("BBHOST_RESOURCE_CENSUS");
        return e && e[0] == '1';
    }();
    g_ring_exact = host_gpu_shadow_hands_out() && [] {
        const char* e = std::getenv("BBHOST_SHADOW_RING_EXACT");
        return !(e && e[0] == '0');
    }();
    if (g_trace || g_census || g_ring_exact || gxvk::census()) hook(kRing, kRingPrologue, sizeof(kRingPrologue), reinterpret_cast<void*>(&ring_hook), 0);
    g_res_yebis = [] {
        const char* e = std::getenv("BBHOST_RES_YEBIS");
        return !(e && e[0] == '0');
    }();
    if (g_census || g_res_yebis) {
        if (g_res_yebis) hook(kYebisUnmap, kYebisUnmapPrologue, sizeof(kYebisUnmapPrologue), reinterpret_cast<void*>(&yebis_unmap_hook), 0);
        hook(kYebisCreate2D, kYebisCreate2DPrologue, sizeof(kYebisCreate2DPrologue), reinterpret_cast<void*>(&yebis_create_hook<3>), 0);
        if (g_census) {  // the registry takes YEBIS's 2D textures only
            hook(kYebisCreate1D, kYebisCreate13Prologue, sizeof(kYebisCreate13Prologue), reinterpret_cast<void*>(&yebis_create_hook<2>), 0);
            hook(kYebisCreate3D, kYebisCreate13Prologue, sizeof(kYebisCreate13Prologue), reinterpret_cast<void*>(&yebis_create_hook<4>), 0);
            hook(kYebisCreateBuffer, kYebisCreateBufferPrologue, sizeof(kYebisCreateBufferPrologue),
                 reinterpret_cast<void*>(&yebis_create_hook<1>), 0);
        }
        hook(kYebisMap, kYebisMapPrologue, sizeof(kYebisMapPrologue), reinterpret_cast<void*>(&yebis_map_hook), 0);
        hook(kYebisUpdate, kYebisUpdatePrologue, sizeof(kYebisUpdatePrologue), reinterpret_cast<void*>(&yebis_update_hook), 0);
        const int refused_before = refused;
        dtor_with(kYebisTex2DDelete, kYebisTex2DVtable, reinterpret_cast<void*>(&yebis_tex2d_dtor_hook));
        g_late_release = g_res_yebis && refused == refused_before && late_release_asked();
        g_yebis_texture_vtable = at(kYebisTex2DVtable) + 0x10;  // (the vtable's address point, as the destructor stores it)
    }
    // Stage 7: YEBIS's views by id, the wrapped GX textures' views by the GX
    // resource. Their ids come from the creators, as GX's do: a view made later
    // at the same address gets a new one.
    if (g_res_yebis) {
        hook(kYebisCreateSrv, kYebisSrvPrologue, sizeof(kYebisSrvPrologue), reinterpret_cast<void*>(&yebis_view_hook<1>), 0);
        hook(kYebisCreateRtv, kYebisRtvPrologue, sizeof(kYebisRtvPrologue), reinterpret_cast<void*>(&yebis_view_hook<2>), 0);
        hook(kYebisCreateDsv, kYebisRtvPrologue, sizeof(kYebisRtvPrologue), reinterpret_cast<void*>(&yebis_view_hook<3>), 0);
        hook(kYebisWrapTexture, kYebisSrvPrologue, sizeof(kYebisSrvPrologue), reinterpret_cast<void*>(&yebis_view_hook<4>), 0);
        if (g_late_release) {
            // push rbp; mov rbp, rsp; push r14; push rbx; mov rbx, rdi; lea rax, [rip + vtable]
            std::uint8_t head[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x48, 0x89, 0xfb, 0x48, 0x8d, 0x05}, exec[20];
            const std::uint32_t disp = static_cast<std::uint32_t>(kYebisSrvBaseVtable - (kYebisSrvDelete + sizeof(head)));
            std::memcpy(head + 13, &disp, 4);
            std::memcpy(exec, head, 10);
            exec[10] = 0x48;
            exec[11] = 0xb8;  // movabs rax, imm64
            const std::uint64_t vtable = at(kYebisSrvBaseVtable);
            std::memcpy(exec + 12, &vtable, 8);
            if (engine_prologue_hook_exec(image, at(kYebisSrvDelete), head, sizeof(head), exec, sizeof(exec), reinterpret_cast<void*>(&yebis_srv_dtor_hook), 0)) {
                ++hooked;
            } else {
                ++refused;
                g_late_release = false;
                host_log("gx-resources: 0x%llx is not the view destructor expected; not hooked", static_cast<unsigned long long>(kYebisSrvDelete));
            }
        }
    }
    g_res_scaleform = [] {
        const char* e = std::getenv("BBHOST_RES_SCALEFORM");
        return !(e && e[0] == '0');
    }();
    if (g_census || g_res_scaleform) {
        hook(kScaleformTexInit, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&scaleform_init_hook), 0);
        hook(kScaleformRelease, kScaleformReleasePrologue, sizeof(kScaleformReleasePrologue), reinterpret_cast<void*>(&scaleform_release_hook), 0);
        if (g_res_scaleform)
            hook(kScaleformUnmap, kScaleformUnmapPrologue, sizeof(kScaleformUnmapPrologue), reinterpret_cast<void*>(&scaleform_unmap_hook), 0);
    }
    // The block pool's hand-outs: for the census, and for GX on Vulkan's arena's
    // release proof (host/gxvk_arena.cpp).
    // (The arena's records are wanted for its in-place bindings or for the
    // copy-backs' check: gxvk::arena_proof_wanted.)
    if (g_census || gxvk::census() || gxvk::arena_proof_wanted())
        hook(kPoolBlock, kPoolBlockPrologue, sizeof(kPoolBlockPrologue), reinterpret_cast<void*>(&pool_hook), 0);
    if (gxvk::census() || gxvk::arena_proof_wanted())
        hook(kPoolAligned, kPoolAlignedPrologue, sizeof(kPoolAlignedPrologue), reinterpret_cast<void*>(&pool_hook), 0);
    // Its top end: the arena's records must hold both ends' hand-outs, or the
    // memory one end reuses reads as the other end's stale record once they meet.
    if (gxvk::arena_proof_wanted()) {
        hook(kPoolTopBlock, kPoolBlockPrologue, sizeof(kPoolBlockPrologue), reinterpret_cast<void*>(&pool_hook), 1);
        hook(kPoolTopAligned, kPoolAlignedPrologue, sizeof(kPoolAlignedPrologue), reinterpret_cast<void*>(&pool_hook), 1);
    }
    if (gxvk::census()) hook(kCreateUav, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&view_create_hook), 5);
    hook(kCreateInputLayout, kInputLayoutPrologue, sizeof(kInputLayoutPrologue), reinterpret_cast<void*>(&object_create_hook), 0);
    hook(kCreateRtv, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&view_create_hook), 1);
    hook(kCreateDsv, kDsvPrologue, sizeof(kDsvPrologue), reinterpret_cast<void*>(&view_create_hook), 2);
    hook(kCreateSrv, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&view_create_hook), 3);
    hook(kCreateSampler, kSamplerPrologue, sizeof(kSamplerPrologue), reinterpret_cast<void*>(&view_create_hook), 4);
    host_log("gx-resources: registry on: %d hooks (creators, Map, destructors)%s%s", hooked, refused ? ", some refused" : "",
             g_trace ? "; Map and ring callers logged" : "");
}

// After the decomp list is placed: GX's CreateBuffer is ours (it calls the
// registry's entry itself), the compare run's stand-in (which calls the
// entry's host function), or the game's - hooked at its prologue as the
// other creators are.
void gx_resources_install_late(ElfImage* image) {
    if (!g_gx_res_after_thunk) return;
    texture_origin_prepare();  // the map folders' texture names, before the first texture is made
    // The upload heap's pool, for the heap's snapshots, the census and GX on
    // Vulkan's arena: ours of its init tells the host of it (the entry above);
    // the game's is hooked at its prologue for the census (the arena then has
    // no heap: today's path).
    if (decomp_placed("gx_upload_pool_init") == 1) {
        decomp_gx::g_upload_region_entry = hle_wrap_fn(reinterpret_cast<void*>(&upload_region_entry));
    } else if (gxvk::census()) {
        const std::uint64_t at = image->mem.slide + (kPoolInit - kPreferredGuestSlide);
        if (!engine_prologue_hook(image, at, kPoolInitPrologue, sizeof(kPoolInitPrologue), reinterpret_cast<void*>(&pool_init_hook), 0))
            host_log("gx-resources: 0x%llx is not the prologue expected; not hooked", static_cast<unsigned long long>(kPoolInit));
    }
    const int placed = decomp_placed("gx_create_buffer");
    if (placed) {
        decomp_gx::g_buffer_made_host = reinterpret_cast<void*>(&buffer_made_entry);
        decomp_gx::g_buffer_made_entry = hle_wrap_fn(reinterpret_cast<void*>(&buffer_made_entry));
        decomp_gx::g_buffer_entry_host = reinterpret_cast<void*>(&buffer_entry);
        decomp_gx::g_buffer_entry = hle_wrap_fn(reinterpret_cast<void*>(&buffer_entry));
        decomp_gx::g_buffer_room_host = reinterpret_cast<void*>(&buffer_room_entry);
        decomp_gx::g_buffer_room_entry = hle_wrap_fn(reinterpret_cast<void*>(&buffer_room_entry));
        return;
    }
    const std::uint64_t at = image->mem.slide + (kCreateBuffer - kPreferredGuestSlide);
    if (!engine_prologue_hook(image, at, kPrologue58, sizeof(kPrologue58), reinterpret_cast<void*>(&create_hook), kBuffer))
        host_log("gx-resources: 0x%llx is not the prologue expected; not hooked", static_cast<unsigned long long>(kCreateBuffer));
}

std::uint64_t gx_guest_to_bn(std::uint64_t va) { return g_slide ? bn(va) : va; }

void gx_objects_watch_creator(std::uint64_t* frame) {
    if (!g_gx_res_after_thunk) return;
    t_pending.push_back({frame[6], kObject, frame[4], 0, 0});
    frame[6] = reinterpret_cast<std::uint64_t>(&gx_res_ret);
}

std::uint32_t gx_view_extent(std::uint64_t view) {
    ObjEntry e;
    return find_object(view, &e) ? e.extent : 0;
}

std::uint32_t gx_view_extent_gen(std::uint64_t view, std::uint64_t* gen) {
    ObjEntry e;
    find_object(view, &e);
    *gen = e.gen;
    return e.extent;
}

std::uint64_t gx_view_gen_by_id(std::uint32_t id) {
    LiveTable<1>::Value gen;
    return g_id_gen.find(id, &gen) ? gen[0] : 0;
}

std::uint64_t gx_view_gen(std::uint64_t view) {
    ObjEntry e;
    return find_object(view, &e) ? e.gen : 0;
}

std::uint64_t gx_words_hash(const std::uint8_t* w) {
    std::uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < 32; i += 8) {
        std::uint64_t v;
        std::memcpy(&v, w + i, 8);
        h = (h ^ v) * 1099511628211ull;
    }
    return h | 1;
}

std::uint32_t gx_object_lookup(std::uint64_t object, std::uint64_t* words) {
    ObjEntry e;
    if (!find_object(object, &e)) return 0;
    if (words) *words = e.words;
    return e.id;
}

// (Called by a leaf too, decomp/yebis/clear.cpp: no lock, no thread-local, no stack protector.)
__attribute__((no_stack_protector)) bool gx_yebis_view(std::uint64_t view, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen) {
    if (!view) return false;
    const YebisViewSlot& s = g_yebis_view[yebis_view_slot(view)];
    if (s.object.load(std::memory_order_acquire) != view) return false;
    const std::uint32_t i = s.id.load(std::memory_order_relaxed), e = s.extent.load(std::memory_order_relaxed);
    const std::uint64_t g = s.gen.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (s.object.load(std::memory_order_relaxed) != view) return false;  // (another view took the slot meanwhile)
    if (id) *id = i;
    if (extent) *extent = e;
    if (gen) *gen = g;
    return true;
}

bool gx_yebis_bound_view(std::uint64_t view, std::uint32_t what, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen) {
    if (gx_yebis_view(view, id, extent, gen)) return true;
    if (!view || what < 1 || what > 3) return false;
    note_yebis_view(what, view);
    g_yebis_views_again[what].fetch_add(1, std::memory_order_relaxed);
    return gx_yebis_view(view, id, extent, gen);
}

std::uint32_t gx_object_id(std::uint64_t object) {
    ObjEntry e;
    return find_object(object, &e) ? e.id : 0;
}

bool gx_resource_tsharp(std::uint64_t memory, std::uint32_t out[8]) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto m = g_by_memory.find(memory);
    if (m == g_by_memory.end()) return false;
    const auto h = g_by_holder.find(m->second);
    if (h == g_by_holder.end() || !h->second.has_tsharp) return false;
    std::memcpy(out, h->second.tsharp, 32);
    out[0] = static_cast<std::uint32_t>(memory >> 8);
    out[1] = (out[1] & ~0xffu) | static_cast<std::uint32_t>((memory >> 40) & 0xff);
    return true;
}

bool gx_texture_extent(std::uint64_t memory, GxTextureExtent* out) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto m = g_by_memory.find(memory);
    if (m == g_by_memory.end()) return false;
    const auto h = g_by_holder.find(m->second);
    if (h == g_by_holder.end() || !h->second.info.alive) return false;
    Entry& e = h->second;
    *out = GxTextureExtent{};
    out->gen = e.info.gen;
    if (e.has_tsharp) {
        out->width = (e.tsharp[2] & 0x3fff) + 1;
        out->height = ((e.tsharp[2] >> 14) & 0x3fff) + 1;
        return true;
    }
    if (!(m->second & kYebisKey) || (m->second & kMemoryKey)) return false;
    const std::uint64_t object = m->second & ~kYebisKey;
    if (const std::uint64_t flip = hle_video_flip_count(); e.yebis_flip != flip) {
        rt_extent::YebisTexture t;
        e.yebis_flip = flip;
        e.yebis_live = yebis_read(object, memory, &t);
        e.yebis_w = t.w;
        e.yebis_h = t.h;
        e.yebis_pitch = t.pitch;
        if (!e.yebis_live) {
            g_yebis_stale.fetch_add(1, std::memory_order_relaxed);
            if (g_yebis_stale_logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                host_log("gx-resources: the YEBIS texture registered on 0x%llx (object 0x%llx, generation %llu, made at flip %llu) is no "
                         "longer there at flip %llu: it sizes nothing",
                         static_cast<unsigned long long>(memory), static_cast<unsigned long long>(object),
                         static_cast<unsigned long long>(e.info.gen), static_cast<unsigned long long>(e.created_flip),
                         static_cast<unsigned long long>(flip));
            }
        }
    }
    if (!e.yebis_live) return false;
    out->width = e.yebis_w;
    out->height = e.yebis_h;
    out->yebis = true;
    out->pitch = e.yebis_pitch;
    return true;
}

void gx_resources_memory_protected(std::uint64_t va, std::size_t len, int prot) {
    if (!g_gx_res_after_thunk || !len) return;
    std::lock_guard<std::mutex> lk(g_mu);
    std::uint64_t n = 0;
    std::uint32_t first_id = 0;
    std::uint8_t first_type = 0;
    for (auto it = g_by_memory.lower_bound(va); it != g_by_memory.end() && it->first < va + len; ++it) {
        if (auto h = g_by_holder.find(it->second); h != g_by_holder.end() && !n) {
            first_id = h->second.info.id;
            first_type = h->second.info.type;
        }
        ++n;
    }
    if (!n) return;
    g_protected.fetch_add(n, std::memory_order_relaxed);
    if (g_protect_events.fetch_add(1, std::memory_order_relaxed) < 6) {
        host_log("gx-resources: mprotect of [0x%llx, +0x%zx) to %d at flip %llu covers %llu live resources (first: id %u type %u)",
                 static_cast<unsigned long long>(va), len, prot, static_cast<unsigned long long>(hle_video_flip_count()),
                 static_cast<unsigned long long>(n), first_id, first_type);
    }
}

void gx_resources_memory_released(std::uint64_t va, std::size_t len) {
    gxvk::heap_written(gxvk::kHeapGuardUnmap, va, len);  // GX's upload heap is mapped for the session (stage 1d.1)
    if (len) host_gpu_home_covered(va, len, gxvk_homes::kEndUnmapped);  // the homes over it end (stage 4b.3c)
    if (!g_gx_res_after_thunk || !len) return;
    std::uint64_t n = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (g_by_memory.empty()) return;
        for (auto it = g_by_memory.lower_bound(va); it != g_by_memory.end() && it->first < va + len;) {
            auto h = g_by_holder.find(it->second);
            if (h != g_by_holder.end()) {
                h->second.info.alive = false;  // the holder may still be destroyed later
                run_lookups::shape_moved(g_shape_gen);
            }
            const auto here = it++;
            memory_left(here);
            ++n;
        }
    }
    retire_memory(va, static_cast<std::uint32_t>(std::min<std::size_t>(len, 0xffffffffu)), 0);
    gxvk::memory_released(va, len);  // (whatever `n`: a buffer that starts before the range may reach into it)
    // The mirrors keep pages by their physical memory, which this range no
    // longer names: they hear of it as a write, and a range their map of the
    // guest's mappings no longer has copies every told page again.
    if (n) host_gpu_shadow_gx_write(va, len);
    if (n) {
        g_released_under_holder.fetch_add(n, std::memory_order_relaxed);
        if (g_release_events.fetch_add(1, std::memory_order_relaxed) < 6) {
            host_log("gx-resources: unmap of [0x%llx, +0x%zx) at flip %llu released the memory of %llu live resources", static_cast<unsigned long long>(va),
                     len, static_cast<unsigned long long>(hle_video_flip_count()), static_cast<unsigned long long>(n));
        }
    }
}

bool gx_resource_at(std::uint64_t va, std::size_t bytes, GxResourceInfo* out) {
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_by_memory.upper_bound(va);
    if (it == g_by_memory.begin()) return false;
    --it;
    auto h = g_by_holder.find(it->second);
    if (h == g_by_holder.end()) return false;
    const GxResourceInfo& r = h->second.info;
    if (va + bytes > r.memory + r.bytes) return false;
    g_lookup_hits.fetch_add(1, std::memory_order_relaxed);
    if (out) *out = r;
    return true;
}

// As gx_buffer_end's memo below (its argument holds here too: an origin is
// written once, at the creation, and every change of what an address answers
// moves g_shape_gen on under g_mu), a small table by address: a hit answers
// without the registry's lock, which every pool thread's draws and the game's
// own creations take. With the Bloodborne PS1's unfiltered textures each
// texture of each camera draw asked through gx_resource_at - the lock, the
// map's walk and a copy of the entry, thousands of times a frame.
bool gx_resource_lighting_at(std::uint64_t va) {
    struct Memo {
        std::uint64_t va = 0, gen = 0;  // gen 0: empty (the generation starts at 1)
        bool lighting = false;
    };
    thread_local Memo memo[256];
    Memo& m = memo[(va * 0x9e3779b97f4a7c15ull) >> 56];
    if (m.va == va && m.gen == g_shape_gen.load(std::memory_order_acquire)) return m.lighting;
    g_lookups.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_mu);
    bool lighting = false;
    auto it = g_by_memory.upper_bound(va);
    if (it != g_by_memory.begin()) {
        --it;
        const auto h = g_by_holder.find(it->second);
        if (h != g_by_holder.end() && va + 1 <= h->second.info.memory + h->second.info.bytes) {
            g_lookup_hits.fetch_add(1, std::memory_order_relaxed);
            lighting = h->second.info.origin == kOriginLighting;
        }
    }
    m.va = va;
    m.gen = g_shape_gen.load(std::memory_order_relaxed);
    m.lighting = lighting;
    return lighting;
}

namespace {
// Why a Scaleform texture binding found no plane's id: no plane starts at its memory (a GX resource's, a plane laid
// over one, inside a plane), or one does with another T#.
std::atomic<std::uint64_t> g_sfv_gx{0}, g_sfv_none{0}, g_sfv_words{0}, g_sfv_found{0};
// The game's own textures Scaleform draws (a GX resource's memory: they never pass Texture::Initialize, so no plane
// of Scaleform's is made over them): each T# over a live GX texture by an id of its own, made at its first binding
// and good while the resource there is the one it was made over (its generation) - a later resource at that memory,
// or another T# over it, has another id. Under g_mu; by memory and the T#'s words.
struct GxTextureView {
    std::uint64_t memory = 0, words = 0, gen = 0;
    std::uint32_t id = 0;
};
std::unordered_map<std::uint64_t, GxTextureView> g_sf_gx_views;
constexpr std::size_t kSfGxViewsMax = 8192;  // (T#s that never come back: let go, their next bindings get new ids)
std::atomic<std::uint64_t> g_sfv_gx_id{0}, g_sfv_gx_made{0}, g_sfv_gx_reset{0}, g_sfv_gx_buffer{0};
// S7.4: the render thread's answers for Scaleform's draws - a binding's view id and a target's generation and extent -
// remembered while the registry's shape (g_shape_gen) stands, as gx_buffer_end's memo is (host/run_lookups.h: each
// change of the shape moves it before the lock is let go): a binding or target met since the shape last moved takes
// no lock and walks no map. Direct-mapped, each entry tagged with the shape it was answered at.
struct SfViewMemo {
    std::uint64_t shape = 0, memory = 0, words = 0;
    std::uint32_t id = 0;
};
struct SfExtentMemo {
    std::uint64_t shape = 0, memory = 0;
    GxTextureExtent ext{};
};
thread_local SfViewMemo t_sf_view_memo[64];
thread_local SfExtentMemo t_sf_extent_memo[16];
std::atomic<std::uint64_t> g_sfv_memo{0}, g_sfe_memo{0}, g_sfe_looked{0};
}  // namespace
std::uint32_t gx_scaleform_view_id(std::uint64_t memory, const std::uint32_t* words) {
    if (!memory || !words) return 0;
    const std::uint64_t hash = gx_words_hash(reinterpret_cast<const std::uint8_t*>(words));
    const std::uint64_t shape = g_shape_gen.load(std::memory_order_acquire);
    SfViewMemo& memo = t_sf_view_memo[((memory ^ hash) * 0x9e3779b97f4a7c15ull) >> 58];
    if (memo.shape == shape && memo.memory == memory && memo.words == hash) {
        g_sfv_memo.fetch_add(1, std::memory_order_relaxed);
        return memo.id;
    }
    const std::uint32_t id = gx_scaleform_view_id_locked(memory, hash);
    memo.shape = shape;
    memo.memory = memory;
    memo.words = hash;
    memo.id = id;
    return id;
}
// A Scaleform target's generation and extent (gx_texture_extent), remembered as above while the shape stands; only
// an answer with a generation is kept (a texture's extent never changes, its generation only with a new resource).
bool gx_scaleform_target_extent(std::uint64_t memory, GxTextureExtent* out) {
    const std::uint64_t shape = g_shape_gen.load(std::memory_order_acquire);
    // (Targets lie on large alignments: their low bits say nothing. A draw asks for its colour and its depth target, so
    // an index of the low bits alone put both in one entry, each evicting the other.)
    SfExtentMemo& memo = t_sf_extent_memo[(memory * 0x9e3779b97f4a7c15ull) >> 60];
    if (memo.shape == shape && memo.memory == memory) {
        g_sfe_memo.fetch_add(1, std::memory_order_relaxed);
        *out = memo.ext;
        return true;
    }
    g_sfe_looked.fetch_add(1, std::memory_order_relaxed);
    if (!gx_texture_extent(memory, out)) return false;
    if (out->gen) {
        memo.shape = shape;
        memo.memory = memory;
        memo.ext = *out;
    }
    return true;
}
std::uint32_t gx_scaleform_view_id_locked(std::uint64_t memory, std::uint64_t hash) {
    std::lock_guard<std::mutex> lk(g_mu);
    const auto it = g_by_memory.find(memory);
    if (it != g_by_memory.end() && !(it->second & kScaleformKey)) {
        const auto h = g_by_holder.find(it->second);
        if (h == g_by_holder.end() || !h->second.info.alive || h->second.info.type < 2) {
            (h != g_by_holder.end() && h->second.info.alive ? g_sfv_gx_buffer : g_sfv_gx).fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        const std::uint64_t gen = h->second.info.gen;
        const std::uint64_t key = memory ^ (hash * 0x9e3779b97f4a7c15ull);
        auto v = g_sf_gx_views.find(key);
        if (v == g_sf_gx_views.end()) {
            if (g_sf_gx_views.size() >= kSfGxViewsMax) {
                g_sf_gx_views.clear();
                g_sfv_gx_reset.fetch_add(1, std::memory_order_relaxed);
            }
            v = g_sf_gx_views.emplace(key, GxTextureView{}).first;
        }
        GxTextureView& gv = v->second;
        if (!gv.id || gv.memory != memory || gv.words != hash || gv.gen != gen) {
            gv.memory = memory;
            gv.words = hash;
            gv.gen = gen;
            gv.id = g_obj_next.fetch_add(1, std::memory_order_relaxed);
            set_id_gen(gv.id, gen);
            g_sfv_gx_made.fetch_add(1, std::memory_order_relaxed);
        }
        g_sfv_gx_id.fetch_add(1, std::memory_order_relaxed);
        return gv.id;
    }
    if (it == g_by_memory.end() || !(it->second & kScaleformKey)) {
        (it != g_by_memory.end() ? g_sfv_gx : g_sfv_none).fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const auto h = g_by_holder.find(it->second);
    if (h == g_by_holder.end() || !h->second.info.alive || !h->second.info.view_id || h->second.info.view_words != hash) {
        g_sfv_words.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    g_sfv_found.fetch_add(1, std::memory_order_relaxed);
    return h->second.info.view_id;
}
std::string gx_scaleform_view_report() {
    using ull = unsigned long long;
    char b[480];
    std::snprintf(b, sizeof(b),
                  "answered by the render thread's memo %llu; looked up: by a plane's id %llu, by the id of a T# over a GX texture %llu "
                  "(ids made %llu, let go %llu times); not: a GX resource's memory, no live texture there %llu (a buffer's %llu), no "
                  "plane there %llu, the plane's T# another %llu; targets' generations: from the memo %llu, looked up %llu",
                  static_cast<ull>(g_sfv_memo.load()), static_cast<ull>(g_sfv_found.load()), static_cast<ull>(g_sfv_gx_id.load()),
                  static_cast<ull>(g_sfv_gx_made.load()), static_cast<ull>(g_sfv_gx_reset.load()), static_cast<ull>(g_sfv_gx.load()),
                  static_cast<ull>(g_sfv_gx_buffer.load()), static_cast<ull>(g_sfv_none.load()), static_cast<ull>(g_sfv_words.load()),
                  static_cast<ull>(g_sfe_memo.load()), static_cast<ull>(g_sfe_looked.load()));
    return b;
}

namespace {
// gx_buffer_end's memo (BBHOST_RUN_LOOKUPS, host/run_lookups.h): this thread's
// last answer, the addresses that answer the same, and the shape's generation
// it was worked out at - under g_mu, the generation read there, where no move
// can come between the lookup and the read (every move is made under g_mu).
//
// A hit answers without the lock. It cannot answer older than a change of the
// registry the calling thread has synchronised with: each change is followed
// at once by a release move of g_shape_gen, before anything in its change that
// could release a lock or free memory (run_lookups' helpers: an erased node
// is freed after the move). Whatever the thread synchronised with the change
// through - g_mu, another lock, an atomic, the submission that brought it the
// draw - was released after the change in the changing thread, so after the
// move: the move happens before the thread's acquire load of the generation,
// which then reads that move's value or a later one (coherence), never the
// generation of a memo made before the change (a memo's generation is read
// under g_mu, and every change after it moves the generation on). Such a
// lookup misses and takes the lock. A change the thread has not synchronised
// with is one its lookup may come before, which is what a hit answers. Each
// thread's memo is its own; BBHOST_RUN_LOOKUPS=compare looks every hit up
// under the lock as well and counts the differences.
thread_local run_lookups::ExtentMemo t_extent_memo;
// Lookups and memo answers on this thread, added to the totals every 256
// lookups (a shared counter at every lookup would be a line the command
// processor and the run commit's workers pass between them); compare mode's
// checks, differences, and checks a change of the shape came between (the
// memo's shape gone: not comparable), counted as made.
struct ExtentCounts {
    std::uint64_t asked = 0, hits = 0;
};
thread_local ExtentCounts t_extent_counts;
std::atomic<std::uint64_t> g_extent_asked{0}, g_extent_hits{0}, g_extent_checked{0}, g_extent_differed{0}, g_extent_raced{0};
std::atomic<int> g_extent_logs{0};
const GxResourceInfo* resource_of_key(std::uint64_t key) {
    const auto h = g_by_holder.find(key);
    return h == g_by_holder.end() ? nullptr : &h->second.info;
}
}  // namespace

std::uint64_t gx_buffer_end(std::uint64_t va) {
    const int mode = run_lookups::g_mode;
    ExtentCounts& c = t_extent_counts;
    if ((++c.asked & 255) == 0) {
        g_extent_asked.fetch_add(256, std::memory_order_relaxed);
        g_extent_hits.fetch_add(c.hits, std::memory_order_relaxed);
        c.hits = 0;
    }
    run_lookups::ExtentMemo& memo = t_extent_memo;
    const bool hit = mode && run_lookups::extent_hit(memo, g_shape_gen.load(std::memory_order_acquire), va);
    if (hit) {
        ++c.hits;
        if (mode == 1) return memo.end;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    run_lookups::ExtentMemo m;
    const std::uint64_t end = run_lookups::extent_lookup(g_by_memory, resource_of_key, va, &m);
    m.gen = g_shape_gen.load(std::memory_order_relaxed);
    if (hit) {  // compare: the memo's answer against the lookup's, the shape the same
        g_extent_checked.fetch_add(1, std::memory_order_relaxed);
        if (m.gen != memo.gen) {
            g_extent_raced.fetch_add(1, std::memory_order_relaxed);
        } else if (end != memo.end) {
            g_extent_differed.fetch_add(1, std::memory_order_relaxed);
            if (g_extent_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
                host_log("run-lookups: compare: the GX buffer extent at 0x%llx: the memo answered 0x%llx ([0x%llx, 0x%llx) at shape %llu), "
                         "the lookup 0x%llx ([0x%llx, 0x%llx)) at flip %llu",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(memo.end), static_cast<unsigned long long>(memo.lo),
                         static_cast<unsigned long long>(memo.hi), static_cast<unsigned long long>(memo.gen), static_cast<unsigned long long>(end),
                         static_cast<unsigned long long>(m.lo), static_cast<unsigned long long>(m.hi),
                         static_cast<unsigned long long>(hle_video_flip_count()));
            }
        }
    }
    if (mode) memo = m;
    return end;
}

bool gx_buffers_cover(std::uint64_t va, std::uint64_t bytes) {
    if (!bytes) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_by_memory.upper_bound(va);
    if (it == g_by_memory.begin()) return false;
    --it;
    std::uint64_t covered = va;
    for (; it != g_by_memory.end() && it->first <= covered; ++it) {
        auto h = g_by_holder.find(it->second);
        if (h == g_by_holder.end() || !h->second.info.alive || h->second.info.type != 1) return false;
        const GxResourceInfo& r = h->second.info;
        if (r.memory + r.bytes > covered) covered = r.memory + r.bytes;
        if (covered >= va + bytes) return true;
    }
    return false;
}

bool gx_resource_by_holder(std::uint64_t holder, GxResourceInfo* out) {
    if (!holder) return false;
    std::uint64_t memory = 0;
    const bool have_memory = rd(holder + 0x20, &memory);
    std::lock_guard<std::mutex> lk(g_mu);
    auto h = g_by_holder.find(holder);
    if (h == g_by_holder.end() && have_memory && memory) h = g_by_holder.find(kMemoryKey | memory);
    if (h == g_by_holder.end() || !h->second.info.alive) return false;
    if (out) *out = h->second.info;
    return true;
}

bool gx_view_resource(std::uint64_t view, GxResourceInfo* out) {
    std::uint64_t holder = 0;
    return view && rd(view + 0x08, &holder) && gx_resource_by_holder(holder, out);
}

std::uint64_t gx_buffer_at(std::uint64_t memory) {
    buffers_at::Word w = 0;
    if (g_buffer_table != buffers_at::kLocked) w = buffers_at::at(g_buffer_at, memory);
    if (g_buffer_table == buffers_at::kTable) return w;
    std::lock_guard<std::mutex> lk(g_mu);
    const auto m = g_by_memory.find(memory);
    const auto h = m == g_by_memory.end() ? g_by_holder.end() : g_by_holder.find(m->second);
    const buffers_at::Word locked = h == g_by_holder.end() ? 0 : buffer_word(h->second.info);
    if (g_buffer_table == buffers_at::kCompare) {
        g_buffer_at_checked.fetch_add(1, std::memory_order_relaxed);
        if (w != locked && g_buffer_at_differed.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("gx-resources: compare: the buffer at 0x%llx is 0x%llx by the table, 0x%llx by the registry", static_cast<unsigned long long>(memory),
                     static_cast<unsigned long long>(w), static_cast<unsigned long long>(locked));
        }
    }
    return locked;
}

int gx_middleware_at(std::uint64_t va, std::size_t bytes) {
    if (!bytes) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_yebis_by_memory.empty()) return 0;
    auto it = g_yebis_by_memory.upper_bound(va + bytes - 1);
    if (it == g_yebis_by_memory.begin()) return 0;
    --it;
    if (it->first + it->second.bytes <= va) return 0;
    return it->second.kind == 8 ? 2 : 1;
}

bool gx_resource_overlapping(std::uint64_t va, std::size_t bytes, GxResourceInfo* out) {
    if (!bytes) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    // Live resources do not overlap each other: the one before the range if
    // it reaches in, else the first that starts inside it.
    auto it = g_by_memory.lower_bound(va);
    const auto take = [&](std::map<std::uint64_t, std::uint64_t>::const_iterator m) {
        auto h = g_by_holder.find(m->second);
        if (h == g_by_holder.end()) return false;
        const GxResourceInfo& r = h->second.info;
        if (r.memory >= va + bytes || r.memory + r.bytes <= va) return false;
        if (out) *out = r;
        return true;
    };
    if (it != g_by_memory.begin() && take(std::prev(it))) return true;
    for (; it != g_by_memory.end() && it->first < va + bytes; ++it) {
        if (take(it)) return true;
    }
    return false;
}

void gx_resources_bytes_by_kind(std::uint64_t va, std::uint64_t bytes, std::uint64_t out[kGxBytesKinds]) {
    if (!bytes) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_by_memory.lower_bound(va);
    if (it != g_by_memory.begin()) --it;
    for (; it != g_by_memory.end() && it->first < va + bytes; ++it) {
        auto h = g_by_holder.find(it->second);
        if (h == g_by_holder.end() || !h->second.info.alive) continue;
        const GxResourceInfo& r = h->second.info;
        const std::uint64_t lo = std::max<std::uint64_t>(r.memory, va), hi = std::min<std::uint64_t>(r.memory + r.bytes, va + bytes);
        if (hi <= lo) continue;
        int k = 5;
        if (r.type == 1) {
            if (r.usage == 2) k = 1;
            else if (r.bind & 0x90) k = 2;
            else if (r.bind & 0x4) k = 3;
            else if ((r.usage == 1 || (r.usage == 0 && r.initial_data)) && (r.bind & 0x3)) k = 0;
            else k = 4;
        }
        out[k] += hi - lo;
    }
}

std::uint64_t gx_memory_hash(std::uint64_t va, std::uint64_t bytes) {
    if (!va || !bytes || !hle_kernel_va_mapped(va, bytes)) return 0;
    const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va));
    std::uint64_t h = 1469598103934665603ull ^ bytes;
    auto mix = [&](const std::uint8_t* q, std::size_t n) {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t v;
            std::memcpy(&v, q + i, 8);
            h = (h ^ v) * 1099511628211ull;
        }
        for (; i < n; ++i) h = (h ^ q[i]) * 1099511628211ull;
    };
    if (bytes <= (256u << 10)) {
        mix(p, bytes);
    } else {
        const std::uint64_t step = bytes / 4096;
        for (std::uint64_t off = 0; off + 64 <= bytes; off += step) mix(p + off, 64);
    }
    return h ? h : 1;
}

bool gx_nodata_census() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_TEX_NODATA");
        return e && std::strcmp(e, "census") == 0;
    }();
    return on;
}

std::uint64_t gx_write_seq_now() { return g_write_seq.load(std::memory_order_relaxed); }

std::uint64_t gx_write_seq_overlapping(std::uint64_t va, std::size_t bytes, bool* any_resource) {
    if (any_resource) *any_resource = false;
    if (!bytes) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    std::uint64_t seq = 0;
    auto it = g_by_memory.lower_bound(va);
    const auto take = [&](std::map<std::uint64_t, std::uint64_t>::const_iterator m) {
        auto h = g_by_holder.find(m->second);
        if (h == g_by_holder.end()) return;
        const GxResourceInfo& r = h->second.info;
        if (r.memory >= va + bytes || r.memory + r.bytes <= va) return;
        if (any_resource) *any_resource = true;
        seq = std::max(seq, r.write_seq);
    };
    if (it != g_by_memory.begin()) take(std::prev(it));
    for (; it != g_by_memory.end() && it->first < va + bytes; ++it) take(it);
    return seq;
}

std::atomic<std::uint64_t> g_cp_written_textures{0}, g_cp_written_writes{0};
int gx_note_memory_written(std::uint64_t va, std::size_t bytes) {
    if (!bytes) return 0;
    int n = 0;
    std::lock_guard<std::mutex> lk(g_mu);
    gx_written::each_candidate(g_by_memory, va, bytes, [&](std::uint64_t key) {
        auto h = g_by_holder.find(key);
        if (h == g_by_holder.end()) return;
        GxResourceInfo& r = h->second.info;
        if (!gx_written::reaches_texture(r.alive, r.type, r.memory, r.bytes, va, bytes)) return;
        r.write_seq = g_write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        ++n;
    });
    if (n) {
        g_cp_written_textures.fetch_add(static_cast<std::uint64_t>(n), std::memory_order_relaxed);
        g_cp_written_writes.fetch_add(1, std::memory_order_relaxed);
    }
    return n;
}

void gx_memory_written_counts(std::uint64_t* textures, std::uint64_t* writes) {
    *textures = g_cp_written_textures.load(std::memory_order_relaxed);
    *writes = g_cp_written_writes.load(std::memory_order_relaxed);
}

bool gx_resource_newer_overlapping(std::uint64_t va, std::size_t bytes, std::uint64_t after_flip) {
    if (!bytes) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    // Live resources do not overlap each other: those that start inside the
    // range, and the one before it if it reaches in.
    auto it = g_by_memory.lower_bound(va);
    const auto newer = [&](std::map<std::uint64_t, std::uint64_t>::const_iterator m) {
        auto h = g_by_holder.find(m->second);
        if (h == g_by_holder.end()) return false;
        const GxResourceInfo& r = h->second.info;
        return r.alive && r.created_flip > after_flip && r.memory < va + bytes && r.memory + r.bytes > va;
    };
    if (it != g_by_memory.begin() && newer(std::prev(it))) return true;
    for (; it != g_by_memory.end() && it->first < va + bytes; ++it) {
        if (newer(it)) return true;
    }
    return false;
}

void gx_resources_report() {
    {
        const unsigned long long asked = g_extent_asked.load(), hits = g_extent_hits.load();
        if (asked || run_lookups::compare()) {
            std::string compared;
            if (run_lookups::compare())
                compared = "; compare: memo answers checked " + std::to_string(g_extent_checked.load()) + ", differed " +
                           std::to_string(g_extent_differed.load()) + ", a change of the registry between " + std::to_string(g_extent_raced.load());
            host_log("run-lookups: GX buffer extents (%s): %llu asked (whole 256s a thread), %llu answered by the memo (%.1f%%)%s",
                     run_lookups::compare() ? "compare" : run_lookups::on() ? "on" : "off", asked, hits,
                     asked ? 100.0 * static_cast<double>(hits) / static_cast<double>(asked) : 0.0, compared.c_str());
        }
    }
    if (!g_gx_res_after_thunk) return;
    std::size_t live = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        live = g_by_memory.size();
    }
    using ull = unsigned long long;
    static const char* const kType[5] = {"other", "buffers", "1D textures", "2D textures", "3D textures"};
    std::string created;
    for (unsigned t = 0; t < 5; ++t) {
        if (!g_created[t].load()) continue;
        char buf[160];
        std::snprintf(buf, sizeof(buf), " %s %llu (%llu with initial data, %llu MiB)", kType[t], static_cast<ull>(g_created[t].load()),
                      static_cast<ull>(g_created_with_data[t].load()), static_cast<ull>(g_created_bytes[t].load() >> 20));
        created += buf;
    }
    host_log("gx-resources: created%s; destroyed %llu (%llu unknown, %llu holders reused before their destructor, %llu memories reused "
             "before their holder's); memory unmapped under a live holder %llu resources in %llu unmaps, re-protected %llu in %llu mprotects; "
             "live %zu, peak %llu",
             created.c_str(), static_cast<ull>(g_destroyed.load()), static_cast<ull>(g_destroyed_unknown.load()),
             static_cast<ull>(g_replaced_holder.load()), static_cast<ull>(g_memory_reused.load()), static_cast<ull>(g_released_under_holder.load()),
             static_cast<ull>(g_release_events.load()), static_cast<ull>(g_protected.load()), static_cast<ull>(g_protect_events.load()), live,
             static_cast<ull>(g_peak_live.load()));
    std::string maps;
    for (unsigned t = 0; t < 5; ++t) {
        ull n[5];
        ull sum = 0;
        for (unsigned m = 0; m < 5; ++m) sum += n[m] = g_maps[t][m].load();
        if (!sum) continue;
        char buf[200];
        std::snprintf(buf, sizeof(buf), " %s: read %llu, write %llu, no-overwrite %llu, discard %llu;", kType[t], n[1], n[2], n[3], n[4]);
        maps += buf;
    }
    host_log("gx-resources: Map by resource and type%s unknown holders %llu, memory moved by a map %llu; lookups %llu (%llu hits)",
             maps.empty() ? " none;" : maps.c_str(), static_cast<ull>(g_map_unknown.load()), static_cast<ull>(g_map_moved.load()),
             static_cast<ull>(g_lookups.load()), static_cast<ull>(g_lookup_hits.load()));
    {
        std::string where;
        for (unsigned m = 0; m < 5; ++m) {
            ull w[4], sum = g_map_failed[m].load();
            for (unsigned k = 0; k < 4; ++k) sum += w[k] = g_map_where[m][k].load();
            if (!sum) continue;
            char buf[200];
            if (g_census) {
                std::snprintf(buf, sizeof(buf), " type %u: its own memory %llu, another buffer's %llu, a texture's %llu, no resource's %llu, failed %llu;",
                              m, w[0], w[1], w[2], w[3], static_cast<ull>(g_map_failed[m].load()));
            } else {
                std::snprintf(buf, sizeof(buf), " type %u: its own memory %llu, elsewhere %llu, failed %llu;", m, w[0], w[3],
                              static_cast<ull>(g_map_failed[m].load()));
            }
            where += buf;
        }
        host_log("gx-resources: buffer Maps told to the shadow %llu, constant buffers' not %llu; a renamed copy freed by its buffer's next "
                 "discard Map in the same context, settled %llu",
                 static_cast<ull>(g_maps_told.load()), static_cast<ull>(g_maps_constant.load()), static_cast<ull>(g_copies_freed.load()));
        host_log("gx-resources: the ring allocator's Maps%s: passed over as the ring's whole copy %llu, its allocations told %llu, of a "
                 "constant-buffer ring not told %llu",
                 g_ring_exact ? "" : " (not told by allocation: BBHOST_SHADOW_RING_EXACT=0 or the shadow off)",
                 static_cast<ull>(g_ring_maps_passed.load()), static_cast<ull>(g_ring_allocs_told.load()),
                 static_cast<ull>(g_ring_allocs_constant.load()));
        std::string compared;
        if (g_buffer_table == buffers_at::kCompare) {
            char buf[120];
            std::snprintf(buf, sizeof(buf), "; compare: %llu answers checked against the registry's, %llu differing",
                          static_cast<ull>(g_buffer_at_checked.load()), static_cast<ull>(g_buffer_at_differed.load()));
            compared = buf;
        }
        host_log("gx-resources: buffers by where their memory starts (BBHOST_GX_BUFFER_TABLE=%d): %s; %u in a table of %u, swept %u times%s",
                 g_buffer_table, g_buffer_table == buffers_at::kLocked ? "asked under the registry's lock" : "asked without the registry's lock",
                 g_buffer_at.used(), g_buffer_at.slots(), g_buffer_at.sweeps(), compared.c_str());
        host_log("gx-resources: where a buffer's Map hands the CPU its writes:%s ring allocations seen %llu (%llu MiB), upload pool "
                 "blocks %llu (%llu MiB)",
                 where.empty() ? " none;" : where.c_str(), static_cast<ull>(g_ring_calls.load()), static_cast<ull>(g_ring_bytes.load() >> 20),
                 static_cast<ull>(g_pool_calls.load()), static_cast<ull>(g_pool_bytes.load() >> 20));
        static const char* const kYebisKind[5] = {"other", "buffers", "1D textures", "2D textures", "3D textures"};
        std::string made, maps;
        for (unsigned k = 1; k < 5; ++k) {
            char buf[200];
            if (g_yebis_made[k].load() || g_yebis_failed[k].load()) {
                std::snprintf(buf, sizeof(buf), " %s %llu (%llu MiB, %llu with data, %llu failed);", kYebisKind[k], static_cast<ull>(g_yebis_made[k].load()),
                              static_cast<ull>(g_yebis_made_bytes[k].load() >> 20), static_cast<ull>(g_yebis_made_data[k].load()),
                              static_cast<ull>(g_yebis_failed[k].load()));
                made += buf;
            }
        }
        for (unsigned k = 0; k < 5; ++k) {
            ull n[6], sum = 0;
            for (unsigned t = 0; t < 6; ++t) sum += n[t] = g_yebis_maps[k][t].load();
            if (!sum && !g_yebis_updates[k].load()) continue;
            char buf[200];
            std::snprintf(buf, sizeof(buf), " %s: Map types 1-5 %llu/%llu/%llu/%llu/%llu (memory moved %llu), UpdateSubresource %llu;", kYebisKind[k], n[1],
                          n[2], n[3], n[4], n[5], static_cast<ull>(g_yebis_renamed[k].load()), static_cast<ull>(g_yebis_updates[k].load()));
            maps += buf;
        }
        std::size_t live = 0;
        std::uint64_t live_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            live = g_yebis_by_memory.size();
            for (const auto& [m, o] : g_yebis_by_memory) live_bytes += o.bytes;
        }
        if (g_res_yebis)
            host_log("gx-resources: YEBIS's 2D textures as resources (BBHOST_RES_YEBIS): registered %llu, destroyed %llu, told of CPU writes %llu; "
                     "render targets %llu (%llu of them with a T# of another size than their description); made on the "
                     "memory of another live one %llu; asked for a size, the object no longer the texture registered %llu",
                     static_cast<ull>(g_yebis_registered.load()), static_cast<ull>(g_yebis_unregistered.load()), static_cast<ull>(g_yebis_told.load()),
                     static_cast<ull>(g_yebis_rt_registered.load()), static_cast<ull>(g_yebis_desc_differ.load()),
                     static_cast<ull>(g_yebis_shared.load()), static_cast<ull>(g_yebis_stale.load()));
        host_log("gx-resources: Scaleform's textures initialized %llu (%llu planes, %llu MiB), failed %llu", static_cast<ull>(g_sf_inits.load()),
                 static_cast<ull>(g_sf_planes.load()), static_cast<ull>(g_sf_bytes.load() >> 20), static_cast<ull>(g_sf_failed.load()));
        if (g_res_scaleform)
            host_log("gx-resources: Scaleform's texture planes as resources (BBHOST_RES_SCALEFORM): registered %llu (%llu on a GX resource's memory, "
                     "left to it), released %llu, told of CPU writes at an unmap %llu",
                     static_cast<ull>(g_sf_registered.load()), static_cast<ull>(g_sf_wrapped.load()), static_cast<ull>(g_sf_unregistered.load()),
                     static_cast<ull>(g_sf_told.load()));
        host_log("gx-resources: YEBIS's own device made%s 2D render targets %llu, depth %llu; 2D destroyed %llu (%llu it had not seen made); live "
                 "YEBIS and Scaleform objects %zu (%llu MiB); by resource:%s Map's pointer its memory %llu, elsewhere %llu",
                 made.empty() ? " nothing;" : made.c_str(), static_cast<ull>(g_yebis_rt.load()), static_cast<ull>(g_yebis_depth.load()),
                 static_cast<ull>(g_yebis_destroyed.load()), static_cast<ull>(g_yebis_destroyed_unknown.load()), live,
                 static_cast<ull>(live_bytes >> 20), maps.empty() ? " none;" : maps.c_str(), static_cast<ull>(g_yebis_map_own.load()),
                 static_cast<ull>(g_yebis_map_other.load()));
    }
    if (g_yebis_views[1].load() || g_yebis_views[2].load() || g_yebis_views[3].load() || g_yebis_views[4].load()) {
        // Stage 7.
        host_log("gx-resources: YEBIS's views registered (stage 7): shader-resource %llu (%llu by a resource's generation), render-target "
                 "%llu (%llu, %llu with their size), depth-stencil %llu (%llu); GX textures wrapped %llu (%llu by the GX resource's "
                 "generation; %llu without a view of their own)",
                 static_cast<ull>(g_yebis_views[1].load()), static_cast<ull>(g_yebis_views_gen[1].load()),
                 static_cast<ull>(g_yebis_views[2].load()), static_cast<ull>(g_yebis_views_gen[2].load()),
                 static_cast<ull>(g_yebis_views_extent[2].load()), static_cast<ull>(g_yebis_views[3].load()),
                 static_cast<ull>(g_yebis_views_gen[3].load()), static_cast<ull>(g_yebis_views[4].load()),
                 static_cast<ull>(g_yebis_views_gen[4].load()), static_cast<ull>(g_yebis_wrap_no_view.load()));
        host_log("gx-resources:   their ids: %llu made, %llu the same description's again (%llu times the descriptions were let go); put back at "
                 "a draw or a clear, a newer view in their slot: shader-resource %llu, render-target %llu, depth-stencil %llu",
                 static_cast<ull>(g_yebis_ids_new.load()), static_cast<ull>(g_yebis_ids_reused.load()), static_cast<ull>(g_yebis_ids_reset.load()),
                 static_cast<ull>(g_yebis_views_again[1].load()), static_cast<ull>(g_yebis_views_again[2].load()),
                 static_cast<ull>(g_yebis_views_again[3].load()));
        if (g_late_release && g_wrap_made.load()) {
            const std::uint64_t made = g_wrap_made.load(), gone = g_wrap_gone.load(), late = g_wrap_late.load();
            host_log("gx-resources:   the wrappers' release: %llu made, %llu destroyed by YEBIS's own release, %llu late, with their views, once the GPU "
                     "had run their last flush (BBHOST_YEBIS_LATE_RELEASE=0: left for good); alive now %llu, at most %llu",
                     static_cast<ull>(made), static_cast<ull>(gone - late), static_cast<ull>(late), static_cast<ull>(made - gone),
                     static_cast<ull>(g_wrap_most.load()));
        }
    }
    {
        std::string ov;
        for (unsigned a = 0; a < 5; ++a) {
            for (unsigned b = 0; b < 5; ++b) {
                if (const ull n = g_overlapped[a][b].load()) {
                    char buf[96];
                    std::snprintf(buf, sizeof(buf), " %s over %s %llu;", kType[b], kType[a], n);
                    ov += buf;
                }
            }
        }
        host_log("gx-resources: made over part of a live resource's memory:%s", ov.empty() ? " none" : ov.c_str());
    }
    {
        std::lock_guard<std::mutex> lk(g_held_mu);
        const held_memory::HeldList& h = *g_held;
        host_log("gx-resources: memory held past its release for GPU writes still to run: %llu resources (%.1f MiB at most at once), "
                 "%llu given back after %.1f ms on average (%.1f ms at most), %zu still held (%llu KiB); held on at the give-back %llu, "
                 "releases seen twice %llu, catch-ups over %llu MiB %llu (left out with nothing a catch-up could give back %llu), heaps "
                 "not read %llu, kept for a heap changed %llu, "
                 "left to GX for no heap %llu and for an allocator of their own %llu; creations that failed for room with memory held %llu "
                 "(the GPU caught up with first %llu, made once more after memory went back %llu, %llu of them made)%s",
                 static_cast<ull>(h.count()), static_cast<double>(h.most()) / (1 << 20), static_cast<ull>(h.freed()),
                 h.freed() ? static_cast<double>(h.total_ns()) / static_cast<double>(h.freed()) / 1e6 : 0.0, static_cast<double>(h.longest_ns()) / 1e6,
                 h.size(), static_cast<ull>(h.bytes() >> 10), static_cast<ull>(h.kept()), static_cast<ull>(h.twice()),
                 static_cast<ull>(kHeldCatchUpBytes >> 20),
                 static_cast<ull>(g_held_catch_ups.load()), static_cast<ull>(g_held_catch_ups_left.load()), static_cast<ull>(g_held_bad_heap.load()),
                 static_cast<ull>(g_held_heap_changed.load()), static_cast<ull>(g_held_no_heap.load()), static_cast<ull>(g_held_own_allocator.load()),
                 static_cast<ull>(g_room_asked.load()), static_cast<ull>(g_room_caught_up.load()), static_cast<ull>(g_room_again.load()),
                 static_cast<ull>(g_room_made.load()),
                 g_hold_written ? (g_heap_of ? "" : " (the heap lookup not found: off)") : " (BBHOST_GX_HOLD_WRITTEN=0)");
    }
    host_log("gx-resources: objects made (shaders, input layouts, views, samplers) %llu, %llu of them at the address of one still known; "
             "known now %u in a table of %u, swept %u times, %llu let go with their resources; views' generations by id: %u in %u, swept "
             "%u times, %llu let go; %llu KiB in all",
             static_cast<ull>(g_obj_created.load()), static_cast<ull>(g_obj_recreated.load()), g_obj.used(), g_obj.slots(), g_obj.sweeps(),
             static_cast<ull>(g_obj.dropped()), g_id_gen.used(), g_id_gen.slots(), g_id_gen.sweeps(), static_cast<ull>(g_id_gen.dropped()),
             static_cast<ull>((g_obj.bytes() + g_id_gen.bytes()) >> 10));
    host_log("gx-resources: views made: render target %llu (%llu of a 2D texture with its extent), depth-stencil %llu (%llu), shader "
             "resource %llu; samplers %llu",
             static_cast<ull>(g_views[0].load()), static_cast<ull>(g_views_extent[0].load()), static_cast<ull>(g_views[1].load()),
             static_cast<ull>(g_views_extent[1].load()), static_cast<ull>(g_views[2].load()), static_cast<ull>(g_views[3].load()));
    host_log("gx-resources: textures created ahead of their first bind %llu (%llu MiB), refused by the cache %llu, no T# seen %llu, "
             "destroyed before their turn %llu, queue full %llu; retirements queued %llu%s",
             static_cast<ull>(g_ahead_created.load()), static_cast<ull>(g_ahead_bytes.load() >> 20), static_cast<ull>(g_ahead_refused.load()),
             static_cast<ull>(g_ahead_no_tsharp.load()), static_cast<ull>(g_ahead_gone.load()), static_cast<ull>(g_ahead_dropped.load()),
             static_cast<ull>(g_retire_queued.load()), g_tex_ahead ? "" : " (BBHOST_GX_TEX_AHEAD=0)");
    if (g_trace) {
        std::lock_guard<std::mutex> lk(g_mu);
        host_log("gx-map: %zu distinct callers", g_trace_callers.size());
        for (const auto& [caller, n] : g_trace_callers) {
            host_log("gx-map:   0x%llx x%llu", static_cast<ull>(caller), static_cast<ull>(n));
        }
    }
    gxvk::census_report();
    gxvk::buffers_report();
    gxvk::arena_report();
    gxvk::heap_snap_report();
    cb_capture::report();
}
