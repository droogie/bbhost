// The GX resource registry: what GX creates, maps and
// destroys, as the host's record of resource identity.
//
// GX's resource holders are 0x50-byte objects (0x58 for a buffer): a vtable,
// the object allocator (+0x08), a reference count (+0x10, which views take,
// 0x25669a0 etc.), then the resource itself at +0x18: its memory allocator,
// the memory (+0x20), a 24-bit id from one counter (+0x28, 0x2abaef0), the
// byte size (+0x2c), type (+0x38: 1 buffer, 2/3/4 textures), usage (+0x39),
// CPU access (+0x3a), bind flags (+0x3b), misc flags (+0x3c), and for a
// texture its width/height/array/mips/format (+0x44/+0x46/+0x48/+0x4a/+0x4b).
// The creators are 0x2565c10 (buffer), 0x2565f90 (1D/2D texture) and
// 0x2566300 (3D); the reference count falling to 0 runs the deleting
// destructor (0x256d1a0 / 0x256d310, memory freed through the allocator's
// slot +0x70; a buffer's 0x256ce10 through 0x256d690), and a resource made
// over the same memory later gets a new id: the id is the identity, the
// address a lookup key.
//
// The registry is keyed by holder and indexed by memory. The texture cache
// asks it (gx_resource_at) what covers a surface's memory and whether GX
// wrote it since the cache last uploaded (the write sequence: creation with
// initial data and every Map), which is the census that decides whether the
// content hashes can go for covered resources.
//
// BBHOST_GX_MAP_TRACE=1 (reconnaissance) still logs Map's callers
// and the ring allocator's from here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ElfImage;

struct GxResourceInfo {
    std::uint32_t id = 0;
    std::uint8_t type = 0;  // 1 buffer, 2 1D, 3 2D, 4 3D
    std::uint8_t usage = 0;
    std::uint64_t memory = 0;
    std::uint32_t bytes = 0;
    // The registry's write sequence when GX last wrote this resource
    // (creation with initial data, Map), and whether it did at creation.
    std::uint64_t write_seq = 0;
    bool initial_data = false;
    bool alive = true;
    std::uint64_t created_flip = 0;
    // The resource's generation: a host number given at registration, one
    // counter for every resource, never reused (GX's 24-bit id is unique too,
    // but wraps). A resource made later over the same memory has another, so
    // (memory, generation) names one resource across destruction and reuse.
    std::uint64_t gen = 0;
    std::uint8_t bind = 0;  // GX's bind flags (+0x3b), as the creator stored them
    // A texture made with data: the folder its texels were loaded from (engine/texture_origin.h's GxTextureOrigin).
    std::uint8_t origin = 0;
    // The submissions made when it was created (hle_gnm_submitted_total): a
    // host image something wrote in a later one is this resource's.
    std::uint64_t created_submit = 0;
    // S7.4: a Scaleform plane's view - an id of its own (stage 2's entries by id) for its T# as Texture::Initialize
    // wrote it (the words' hash): one T#, one id, never reused for other words.
    std::uint32_t view_id = 0;
    std::uint64_t view_words = 0;
    // The census of BBHOST_TEX_NODATA=census: a texture made without data, its memory's hash (gx_memory_hash) as it
    // was made - what the texture cache compares at its first upload; 0 otherwise.
    std::uint64_t nodata_hash = 0;
    // A texture made with data from a TPF: its entry's name and the pack it is in (texture_origin's names, by
    // texture_name_of); 0 when not known.
    std::uint32_t name = 0;
};
// D3D11_BIND_DEPTH_STENCIL: drawn into and cleared as depth, and nothing without it ever is (the game's and YEBIS's
// textures alike).
inline bool gx_bound_as_depth(const GxResourceInfo& r) { return (r.bind & 0x40) != 0; }
// A sampled hash of guest memory [va, va + bytes): whole up to 256 KiB, else 4096 runs of 64 bytes spread over it. Never
// 0; 0 when not mapped.
std::uint64_t gx_memory_hash(std::uint64_t va, std::uint64_t bytes);
// BBHOST_TEX_NODATA=census: the registry hashes textures made without data as they are made.
bool gx_nodata_census();
// A guest address as Binary Ninja shows it (the preferred slide).
std::uint64_t gx_guest_to_bn(std::uint64_t va);

void gx_resources_install(ElfImage* image);
// After decomp_install: GX's CreateBuffer hooked for the registry unless
// ours (decomp/gx/resources.cpp), which tells it itself, is in place.
void gx_resources_install_late(ElfImage* image);
// How many buffer and texture creations have returned an error so far (an
// allocation that did not fit: engine/live_resolution.cpp checks it around a
// change). 0 when the registry is off.
std::uint64_t gx_resources_create_failures();
// The memory held past its release that the command processor and the GPU are done with given back to its heaps
// now: for a live change, after its drain and flush and before it checks the heaps for room. A game thread holding no
// lock (the live change's quiet point on the main thread).
void gx_resources_give_back_held();
// The live resource whose memory covers [va, va + bytes), if any.
bool gx_resource_at(std::uint64_t va, std::size_t bytes, GxResourceInfo* out);
// S7.4: the view id of the Scaleform plane whose memory starts at `memory` when `words` (its 8-dword T#) are the ones
// it was registered with; 0 otherwise (a wrapped plane, another T#, none).
std::uint32_t gx_scaleform_view_id(std::uint64_t memory, const std::uint32_t* words);
std::uint32_t gx_scaleform_view_id_locked(std::uint64_t memory, std::uint64_t words_hash);  // (the memo's miss)
std::string gx_scaleform_view_report();  // what gx_scaleform_view_id answered, by why
// Whether the live resource at `va` is one of the areas' baked lighting
// textures (its origin kOriginLighting, set as it is created): gx_resource_at's
// answer to that alone, from this thread's memo while the registry's shape has
// not changed - a plugin's unfiltered textures ask it for every texture of
// every camera draw (host/render.cpp look_samplers).
bool gx_resource_lighting_at(std::uint64_t va);
// Whether live GX buffers (type 1) cover every byte of [va, va + bytes): the
// CPU writes such memory through GX's Map or a creation with data, which the
// buffer shadow's mirrors are told of (host_gpu_shadow_gx_write).
bool gx_buffers_cover(std::uint64_t va, std::uint64_t bytes);
// The end of the live GX buffer whose memory holds `va` (0: none) - how far a
// vertex record that starts in it can be read (render.cpp's records whose
// V# counts past the buffer).
std::uint64_t gx_buffer_end(std::uint64_t va);
// The first live resource whose memory overlaps [va, va + bytes) at all, if
// any (the census of surfaces no resource covers whole).
bool gx_resource_overlapping(std::uint64_t va, std::size_t bytes, GxResourceInfo* out);
// BBHOST_RESOURCE_CENSUS=1: whether a live texture or buffer YEBIS's own
// device made (1) or a Scaleform texture's plane (2) - not GX's - holds any
// of [va, va + bytes); 0 for neither, and without the census.
int gx_middleware_at(std::uint64_t va, std::size_t bytes);
// The live GX buffer whose memory starts at `memory` as a word
// (engine/buffers_at.h: a constant buffer, whose renamed copies hold constants
// only; vertex data the CPU rewrites), 0 when none does. Any thread, without the
// registry's lock.
std::uint64_t gx_buffer_at(std::uint64_t memory);
// The registry's write sequence now (bumped by every creation with data and
// every Map), and the latest of the live resources overlapping [va, va +
// bytes) (0: none overlaps) - whether GX wrote any of them since a moment
// (the buffer shadow's census of what its write watch catches).
std::uint64_t gx_write_seq_now();
std::uint64_t gx_write_seq_overlapping(std::uint64_t va, std::size_t bytes, bool* any_resource);
// A write the command processor or the GPU makes into [va, va + bytes) (a copy
// token, a copy dispatch): every live GX texture whose memory it reaches is
// written, as by a Map - its write sequence moves (engine/gx_written.h). The
// number of textures it reached.
int gx_note_memory_written(std::uint64_t va, std::size_t bytes);
// Those textures noted since the start, and the writes that reached any.
void gx_memory_written_counts(std::uint64_t* textures, std::uint64_t* writes);
// The live resource a GX holder (the object GX's methods take: CopyResource's,
// a view's +0x08) stands for, if the registry has it - by identity, not by
// address. A 1D texture's holder is found by its memory (+0x20).
bool gx_resource_by_holder(std::uint64_t holder, GxResourceInfo* out);
// The live resource behind a render-target, depth-stencil or shader-resource
// view (its holder at +0x08).
bool gx_view_resource(std::uint64_t view, GxResourceInfo* out);
// Whether a live resource made after flip `after_flip` holds memory in
// [va, va + bytes): the game gave that memory to something newer.
bool gx_resource_newer_overlapping(std::uint64_t va, std::size_t bytes, std::uint64_t after_flip);
// The kernel unmapped [va, va + len): resources whose memory lay there are
// dead for the registry's purposes, holder or no holder (the game releases
// an area's texture pool under holders it keeps).
void gx_resources_memory_released(std::uint64_t va, std::size_t len);
// The guest changed the protection of [va, va + len): counted for the
// resources it covers (a forgotten watch reads as written, which is not a
// write).
void gx_resources_memory_protected(std::uint64_t va, std::size_t len, int prot);
// The T# GX built for the live 2D texture whose memory begins at `memory`,
// base filled in; false when the registry has none.
bool gx_resource_tsharp(std::uint64_t memory, std::uint32_t out[8]);
// The size of the live 2D texture whose memory begins at `memory`, as what
// made it describes it: GX's T# for one of GX's, the T# YEBIS's device built
// for one of YEBIS's (BBHOST_RES_YEBIS), with that T#'s pitch - read from
// YEBIS's object at a lookup (once a flip), and nothing when that object is
// no longer the live texture registered there (host/rt_extent.h,
// yebis_live). False when the registry has neither.
struct GxTextureExtent {
    std::uint32_t width = 0, height = 0;
    bool yebis = false;
    std::uint32_t pitch = 0;  // YEBIS's: its T#'s pitch
    std::uint64_t gen = 0;
};
bool gx_texture_extent(std::uint64_t memory, GxTextureExtent* out);
// gx_texture_extent for Scaleform's targets, remembered on the calling thread while the registry's shape stands.
bool gx_scaleform_target_extent(std::uint64_t memory, GxTextureExtent* out);
// The bytes of [va, va + bytes) that live resources hold, by kind, added to `out` (the import census, gpu.cpp,
// BBHOST_IMPORT_CENSUS=1): [0] vertex or index buffers stage 1b can keep (immutable, or default made with data; no
// constant, unordered-access or stream-output bind), [1] dynamic buffers, [2] buffers the GPU writes (unordered access,
// stream output), [3] constant buffers, [4] other buffers, [5] textures.
constexpr int kGxBytesKinds = 6;
void gx_resources_bytes_by_kind(std::uint64_t va, std::uint64_t bytes, std::uint64_t out[kGxBytesKinds]);
// The exit report.
void gx_resources_report();

// Shader and input-layout objects. GX's shader creators
// (0x2566d00, 0x2566f20, 0x25672d0, 0x25673e0 - hooked in gx_trace.cpp, which
// hands its frame here) and its input-layout creator (0x25657a0) write the
// new object through rsi; when they return, the object gets an id, never
// reused. The objects do not change after creation, so an id stands for
// what its object holds - a program, a fetch shader - for as long as the
// object lives, and a new object at the same address gets a new id. `frame`
// is the prologue hook's (r9 r8 rcx rdx rsi rdi, then the return address).
void gx_objects_watch_creator(std::uint64_t* frame);
// The id of the object at `object`; 0 for one the registry did not see
// created (made before the hooks).
std::uint32_t gx_object_id(std::uint64_t object);
// Render-target and depth-stencil views (0x25667a0 / 0x2566610,
// (ctx, view** out, texture holder, D3D11-shaped description, ...)) are
// registered the same way, with the extent of the 2D texture they view at
// the view's mip - which the register words GX builds give only padded to the
// tiling. (width << 16) | height, 0 when not known (not a 2D texture view, or
// a view the registry did not see made).
std::uint32_t gx_view_extent(std::uint64_t view);
// The generation of the resource a render-target, depth-stencil or
// shader-resource view was made of (GxResourceInfo::gen), read lock-free at a
// draw as gx_view_extent is; 0 when the registry did not see the view made or
// did not know its resource.
std::uint64_t gx_view_gen(std::uint64_t view);
// The same by the view's id (gx_object_id: what a draw's records carry), for
// the command processor; 0 when not known, or its resource ended a second ago
// and more.
std::uint64_t gx_view_gen_by_id(std::uint32_t id);
// gx_view_extent and gx_view_gen in one lookup: a draw's targets take both.
std::uint32_t gx_view_extent_gen(std::uint64_t view, std::uint64_t* gen);
// Stage 7 (host/mw_native.h): a YEBIS view's id, size (gx_view_extent's form)
// and resource generation, from the views YEBIS made (a table apart from GX's
// objects; ids stable across re-creations of the same description). False:
// not known (made before the hooks, or its slot taken by a newer view).
bool gx_yebis_view(std::uint64_t view, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen);
// The same for a view a draw has bound or a clear names, where a lock may be
// taken: one whose slot a newer view took is registered again, from the view
// itself as at its creation, and found from then on. `what`: 1 a
// shader-resource view, 2 a render-target view, 3 a depth-stencil view.
bool gx_yebis_bound_view(std::uint64_t view, std::uint32_t what, std::uint32_t* id, std::uint32_t* extent, std::uint64_t* gen);
// Shader-resource views (0x25669a0) and samplers (0x2565b40)
// are registered too, with their T# (at +0x10) or S# (at +0x0) hashed at
// creation (gx_words_hash of the 32 bytes). The id of `object` and that hash.
std::uint32_t gx_object_lookup(std::uint64_t object, std::uint64_t* words);
std::uint64_t gx_words_hash(const std::uint8_t* w);
