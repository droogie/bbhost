#pragma once

#include "host/import_straddle.h"
#include "host/vertex_recorded.h"
#include "host/gpu_mutex.h"
#include <cstdio>

// Shared state of the host GPU executor (gpu.cpp: device, guest memory,
// compute; render.cpp: graphics). Everything is guarded by Gpu::mu.

#include "gcn/translate.h"
#include "hle/modules.h"
#include "host/gpu.h"
#include "host/clear_parts.h"
#include "host/copy_elide.h"
#include "host/depth_first.h"
#include "host/draw_runs.h"
#include "host/frame_rules.h"
#include "host/list_resolve.h"
#include "host/moving_meshes.h"
#include "host/cache_rw.h"
#include "host/gxvk_homes.h"
#include "host/gxvk_lists.h"
#include "host/staged_rings.h"
#include "host/stream_ops.h"

#include <vulkan/vulkan.h>

// Every vkAllocateMemory/vkFreeMemory in the files that include this header
// is tagged with its site (gpu_memtrack.cpp), so a VRAM report can say which
// allocation holds what - the question when several instances share a GPU -
// and with its owner where a MemOwner names one (host/gpu_memtrack.h).
#include <chrono>
#include <string>

#include "host/gpu_memtrack.h"
#include "host/slow_calls.h"
// A static site for the slow-call registry at each place the macro below
// expands (host/slow_calls.h): the file and line name it.
#define BB_SLOW_CALL_SITE(call) \
    ([]() -> const ::slow_calls::Site& { static constexpr ::slow_calls::Site s{(call), __FILE__, __LINE__}; return s; }())
VkResult bb_alloc_memory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* cb,
                         VkDeviceMemory* out, const char* file, int line, const slow_calls::Site& site);
// vkMapMemory, timed as a slow call (host/slow_calls.h).
VkResult bb_map_memory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags,
                       void** data, const slow_calls::Site& site);
void bb_free_memory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* cb, const slow_calls::Site& site);
std::string bb_memory_sites_report();
// BBHOST_TEST_VRAM_MB: allocations in the memory types of `types` (a bit each)
// fail with VK_ERROR_OUT_OF_DEVICE_MEMORY once they would hold more than
// `bytes` together - a smaller card's video memory acted out on a bigger one.
void bb_memory_test_limit(std::uint32_t types, std::uint64_t bytes);
// The memory types of the device-local heap: what our allocations hold in
// them is counted (bb_memory_local_bytes), and the report's sites outside it
// are marked "@bar" (another device-local heap: bb_memory_set_heap_classes)
// or "@host".
void bb_memory_set_local_types(std::uint32_t types);
std::uint64_t bb_memory_local_bytes();
// Whether BBHOST_TEST_VRAM_MB acts out a smaller card: its limit, and what
// our allocations hold against it.
bool bb_memory_test_limited(std::uint64_t* limit, std::uint64_t* used);
#define vkAllocateMemory(d, i, a, m) bb_alloc_memory((d), (i), (a), (m), __FILE__, __LINE__, BB_SLOW_CALL_SITE(::slow_calls::kAllocateMemory))
#define vkFreeMemory(d, m, a) bb_free_memory((d), (m), (a), BB_SLOW_CALL_SITE(::slow_calls::kFreeMemory))
#define vkMapMemory(dev, mem, off, size, flags, out) \
    bb_map_memory((dev), (mem), (off), (size), (flags), (out), BB_SLOW_CALL_SITE(::slow_calls::kMapMemory))
// BBHOST_TRANSFER_CENSUS=1 (host/transfer_census.cpp): buffers by the memory they are bound to, and every transfer
// command by whether it reads or writes host memory, in all and by its call site (`file`, `line`). Off, each wrapper
// calls straight through.
VkResult bb_bind_buffer_memory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset);
void bb_destroy_buffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* cb);
void bb_cmd_copy_buffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, std::uint32_t n, const VkBufferCopy* regions, const char* file, int line);
void bb_cmd_fill_buffer(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, std::uint32_t data, const char* file, int line);
void bb_cmd_update_buffer(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const void* data, const char* file, int line);
void bb_cmd_copy_buffer_to_image(VkCommandBuffer cmd, VkBuffer src, VkImage image, VkImageLayout layout, std::uint32_t n,
                                 const VkBufferImageCopy* regions, const char* file, int line);
void bb_cmd_copy_image_to_buffer(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, VkBuffer dst, std::uint32_t n,
                                 const VkBufferImageCopy* regions, const char* file, int line);
void bb_cmd_pipeline_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep, std::uint32_t nm,
                             const VkMemoryBarrier* m, std::uint32_t nb, const VkBufferMemoryBarrier* b, std::uint32_t ni,
                             const VkImageMemoryBarrier* i);
#define vkBindBufferMemory(d, b, m, o) bb_bind_buffer_memory((d), (b), (m), (o))
#define vkDestroyBuffer(d, b, a) bb_destroy_buffer((d), (b), (a))
#define vkCmdCopyBuffer(c, s, d, n, r) bb_cmd_copy_buffer((c), (s), (d), (n), (r), __FILE__, __LINE__)
#define vkCmdFillBuffer(c, d, o, s, v) bb_cmd_fill_buffer((c), (d), (o), (s), (v), __FILE__, __LINE__)
#define vkCmdUpdateBuffer(c, d, o, s, p) bb_cmd_update_buffer((c), (d), (o), (s), (p), __FILE__, __LINE__)
#define vkCmdCopyBufferToImage(c, s, i, l, n, r) bb_cmd_copy_buffer_to_image((c), (s), (i), (l), (n), (r), __FILE__, __LINE__)
#define vkCmdCopyImageToBuffer(c, i, l, d, n, r) bb_cmd_copy_image_to_buffer((c), (i), (l), (d), (n), (r), __FILE__, __LINE__)
#define vkCmdPipelineBarrier(c, s, d, f, nm, m, nb, b, ni, i) bb_cmd_pipeline_barrier((c), (s), (d), (f), (nm), (m), (nb), (b), (ni), (i))

#include <array>
#include <emmintrin.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "host/heap_compact.h"  // the compaction's blocks and items (global namespace)
#include "host/gpu_markers.h"   // the ops between the draws, for a device-loss report (OpWindow below)
#include "host/particle_path.h"  // which stages draw the GPU particles
#include "host/glow_regions.h"   // the glow drawn only where something glows
#include "host/heap_drain.h"    // the targets' drain and the keeper while the vertex copies are refused room

namespace motion_tiles {  // host/motion_tiles.h: the motion blur drawn only where something moves
struct Blur;
struct Grid;
struct Shares;
}  // namespace motion_tiles

namespace gpu {

// BBHOST_RUN_COMMIT (render.cpp run_commit): a run worker's counters, kept
// apart while it commits its part and added to the shared ones by the command
// processor at the join - the shared counters' lines would otherwise pass
// between the cores at every draw, and their adds race. Open addressing by
// the counter's address; a full table adds the rest with a locked add.
struct BumpSink {
    static constexpr std::size_t kSlots = 512;
    std::atomic<std::uint64_t>* key[kSlots] = {};
    std::uint64_t n[kSlots] = {};
    std::uint16_t used[kSlots] = {};
    std::size_t nused = 0;
    void add(std::atomic<std::uint64_t>* c, std::uint64_t v) {
        std::size_t i = static_cast<std::size_t>((static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(c)) >> 3) * 0x9E3779B97F4A7C15ull >> 55);
        for (std::size_t probe = 0; probe < 8; ++probe, i = (i + 1) & (kSlots - 1)) {
            if (key[i] == c) {
                n[i] += v;
                return;
            }
            if (!key[i]) {
                key[i] = c;
                n[i] = v;
                used[nused++] = static_cast<std::uint16_t>(i);
                return;
            }
        }
        c->fetch_add(v, std::memory_order_relaxed);
    }
    // Stage 4b.1b's pool, beside the command processor: the counts added with
    // locked adds (a statistic the command processor bumps meanwhile may lose
    // one of them), and the table emptied.
    void merge_atomic() {
        for (std::size_t k = 0; k < nused; ++k) {
            const std::uint16_t i = used[k];
            key[i]->fetch_add(n[i], std::memory_order_relaxed);
            key[i] = nullptr;
        }
        nused = 0;
    }
    // At the join, under g.mu: the counts into the counters, and the table emptied.
    void merge() {
        for (std::size_t k = 0; k < nused; ++k) {
            const std::uint16_t i = used[k];
            key[i]->store(key[i]->load(std::memory_order_relaxed) + n[i], std::memory_order_relaxed);
            key[i] = nullptr;
        }
        nused = 0;
    }
};
extern thread_local constinit BumpSink* t_bump_sink;

// A statistics counter only ever written under g.mu: incremented without a
// locked instruction. A locked one waits for every earlier store to drain -
// on the draw path, the params block just written - and the draw path bumps
// dozens of counters. On a run worker, into its sink (BumpSink) - looked for
// only with BBHOST_RUN_COMMIT on: a thread-local read is several loads where
// the bump is one add, and the draw path bumps at a hundred places.
inline void bump(std::atomic<std::uint64_t>& c, std::uint64_t n = 1) {
    if (list_resolve::sinks()) [[unlikely]] {
        if (BumpSink* s = t_bump_sink) {
            s->add(&c, n);
            return;
        }
    }
    c.store(c.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}

// A texture's memory: a range of an image-heap block, or (block < 0) an
// allocation of its own.
struct ImageMemory {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, size = 0;
    std::int32_t block = -1;
    std::uint32_t type = UINT32_MAX;  // the memory type it is in (image_memory_in_vram); UINT32_MAX: not known
};
// Whether an image's memory is in video memory (the device-local heap; true
// when that is not known), and not in host memory for want of it.
bool image_memory_in_vram(const ImageMemory& m);

constexpr std::uint64_t kChunkBytes = 1ull << gcn::kDmemChunkShift;
// How far a whole-span import runs on into the next chunk (gpu.cpp map setup).
constexpr std::uint64_t kChunkOverlap = 64ull << 20;
constexpr std::uint32_t kMaxImages = 32;
// A frame with more draws than this takes a mid-frame submit (render.cpp).
// Measured 2026-09-26: 354 flips of ~11,000 in a combat soak, and 45 of 60 in
// the worst seconds - but those submits wait on nothing (`gpu-wait` 0-1 ms a
// window), so the ring is a symptom of a heavy frame, not its cost. Raising it
// doubles the descriptor pools as well; do not without a measurement.
constexpr std::uint32_t kMaxQueued = 2048;    // dispatches + draws per flush
constexpr std::uint32_t kParamsStride = 512;  // bytes per StageParams slot in the ring (352 bytes, a multiple of 256)
constexpr std::uint32_t kStageSlots = 2;      // VS + PS descriptor sets per draw
// Command buffers in flight, at most (BBHOST_GPU_SLOTS picks fewer, Gpu::slot_count).
// The command processor submits after every game command buffer - about 11 a
// frame in the world - so 8 let it run less than a frame ahead of the GPU: on
// the laptop it waited 1.1-1.9 s of every 5 s for a slot in heavy views, and
// the frame rate fell to 53-56 there. 16: 6-10 ms, 60 fps (2026-10-04).
constexpr int kSlots = 16;
// Upload staging's chunk size: 64 MiB, BBHOST_STAGING_CHUNK_MB=<4..64> smaller
// (each chunk given back in play is one vkFreeMemory, which on an RTX 4070
// took 22-29 ms for 64 MiB and stalled the frame behind it; gpu.cpp).
std::uint64_t staging_chunk_bytes();
constexpr std::uint64_t kStagingKeepBytes = 1024ull << 20;  // free upload staging chunks kept for reuse
// BBHOST_GPU_PROFILE timestamp queries per slot: a pair per draw/dispatch,
// the last pair spans the whole command buffer.
constexpr std::uint32_t kQueriesPerSlot = kMaxQueued * kStageSlots * 2;

// An import of host memory into Vulkan: [lo, lo + size) of a direct-memory
// chunk (offsets in its 1 GiB), or a whole flexible mapping (lo 0).
struct Chunk {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;  // of byte `lo` of the chunk
    std::uint64_t size = 0;
    std::uint64_t lo = 0;
    std::vector<VkDeviceMemory> pieces;  // dma-buf imports bound into a sparse `buffer` (gpu.cpp, dmabuf_span)
    // The idle census (BBHOST_IMPORT_IDLE_CENSUS=1, gpu.cpp): when it was made
    // and last found by dmem_import (steady ms, flip).
    std::uint64_t made_ms = 0, used_ms = 0, used_flip = 0;
    // Window imports (host/import_table.h): the serial of the recording open
    // when it was put in place - the submissions before it may not see its
    // addresses - and when (steady ns), for the page table's view.
    std::uint64_t made_serial = 0, made_ns = 0;
};
// SCE_KERNEL_PROT_GPU_READ | SCE_KERNEL_PROT_GPU_WRITE: a mapping the GPU can reach.
constexpr int kGuestProtGpu = 0x30;
// Whether [in, in + bytes) of a direct-memory chunk is in this import.
inline bool chunk_covers(const Chunk& c, std::uint64_t in, std::uint64_t bytes) {
    return c.buffer && in >= c.lo && in - c.lo + bytes <= c.size;
}
// Direct memory is imported a 16 MiB window at a time, when the GPU side
// first resolves a range in it (a binding, a copy, a mirror page, what a
// dispatch reads), and only inside the span the chunk's
// GPU-visible mappings cover (gpu_span): the game's CPU-only heaps, the
// never-allocated tail and the GPU heaps' untouched parts stay out of the
// driver's pinned memory - what Windows counts as the process's shared GPU
// memory. A range across a window's border gets a straddling import beside the
// windows' (host/import_straddle.h). With BBHOST_IMPORT_STRADDLE=0 it gets one
// import of every window it touches, widened to the whole of every import it
// overlaps, which it replaces: those retire (their windows move to the new one
// at once, their page-table entries once every submission made before it has
// run - host/import_table.h - and they are freed once the work recorded with
// them has run). Either may run on past its chunk's end into the next chunk's
// span (kChunkOverlap), so a buffer across the seam lies in one import, as the
// whole spans' overlap gives. Only with BBHOST_IMPORT_WINDOWS=1 (the counted
// fallback of the native path, gpu.cpp); otherwise each span is imported whole
// when the mappings are made.
constexpr std::uint32_t kImportWindowShift = 24;
constexpr std::uint32_t kImportWindows = 1u << (gcn::kDmemChunkShift - kImportWindowShift);  // per chunk
static_assert(kImportWindowShift == import_straddle::kWindowShift);
using ImportStraddles = import_straddle::Table<Chunk, kImportWindows + 1>;
struct DmemChunk {
    std::uint64_t span_lo = 0, span_hi = 0;      // what may be imported (gpu_span); empty: nothing
    std::vector<std::unique_ptr<Chunk>> imports;  // the live imports (retired ones go to a slot's dead_imports)
    Chunk* window[kImportWindows] = {};           // the import that covers each window
    // The import each window's page-table entries point into (window imports;
    // nullptr: the sink page). It lags `window` while the window's newest
    // import is one a submission still in the queue may not see
    // (host/import_table.h, gpu.cpp install_import_locked).
    Chunk* table[kImportWindows] = {};
    // When an import over each window last failed (steady ms; 0: never): the
    // window is not asked of the driver again for a while (import_backoff_ms),
    // its draws read through the page table and the sink meanwhile.
    std::uint64_t failed_ms[kImportWindows] = {};
    // Idle windows let go (BBHOST_IMPORT_RETIRE, gpu.cpp): when each window
    // was last used - a binding, a copy, a device address, a walk, its import's
    // making (steady ms, the command processor's clock at its last
    // submission; stored by run parts too) - and when it was let go (0: not
    // since it was last imported), for the windows imported again.
    std::atomic<std::uint64_t> used_ms[kImportWindows] = {};
    std::uint64_t retired_ms[kImportWindows] = {};
    // The imports of ranges across a window's border, beside the windows'
    // (host/import_straddle.h, gpu.cpp straddle_import_locked); no page-table
    // entry names one. When one of a border last failed, as failed_ms.
    ImportStraddles across;
    std::uint64_t across_failed_ms[kImportWindows + 1] = {};
    // Every live import, the straddling ones after the windows'.
    template <class Fn>
    void each_import(Fn fn) const {
        for (const auto& p : imports) fn(*p);
        across.each([&](const ImportStraddles::Entry& e) { fn(*e.import); });
    }
};
// A plain device-addressable buffer (page tables, sink page).
struct DevBuffer {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    void* map = nullptr;
    std::uint64_t size = 0;
    // A device-local buffer that found video memory full and went to host
    // memory (create_dev_buffer): read across the bus until it is made again.
    bool in_host = false;
};

// A compute shader translated with its constant buffers, tables and typed
// loads read through storage buffers the dispatch pushes (set 1 of
// Gpu::cs_buffers_layout) and no page-table fallback for them
// (BBHOST_CS_BUFFERS, gpu.cpp): a dispatch every one of whose buffers binds
// runs it, any other the pipeline beside it.
struct ComputeLean {
    gcn::TranslateResult meta;
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool standin = false;  // unoptimized, the optimized one queued (ComputePipeline::standin)
    std::uint64_t opt_seen = 0;
    bool lifted = false;  // a lifted program's: the lift of the lean translation (gpu.cpp build_compute_lean)
};

struct ComputePipeline {
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    gcn::TranslateResult meta;
    std::shared_ptr<ComputeLean> lean;  // null: none (off, nothing to bind, or it failed)
    // The walking variant (module, pipeline) is built at the first dispatch
    // that needs it - a buffer of the lean one does not bind, or a capture -
    // when there is a lean one (gpu.cpp walking_compute_make): its program and
    // options for that, `meta` holding its module's words already.
    bool walking_deferred = false;
    bool walking_failed = false;  // it could not be made: the dispatches that need it are skipped, the lean one's go on
    std::vector<std::uint32_t> walk_words;
    gcn::TranslateOptions walk_options;
    std::string name;
    bool failed = false;
    // Its pipeline is still in the driver's compiler on a worker, and was not
    // waited for (gpu.cpp, take_precompiled_compute): failed until it is done.
    bool pending = false;
    // The unoptimized pipeline, standing in while the optimized one is built
    // in the background (BBHOST_CS_OPTIMIZE, gpu.cpp): the dispatch takes the
    // optimized one once it is there (adopt_optimized_compute).
    bool standin = false;
    std::uint64_t opt_seen = 0;
    bool untraced_stores_logged = false;
    bool gds_overlap_checked = false;     // GDS counters: whether a V# of the program covers a counter word, looked at once
    // Its module is the program's typed lift (gcn::lift_compute_shader,
    // BBHOST_LIFT_COMPUTE), not its translation; otherwise why not (empty:
    // not asked for), and the dispatches that ran it (under g.mu).
    bool lifted = false;
    std::string lift_why;
    std::uint64_t dispatches = 0;
    bool oob_named = false;  // BBHOST_OOB_COUNT: its counter slot named (note_oob_compute_slot)
};

// Guest VA -> (VkBuffer, offset) for index buffers.

struct Located {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize avail = 0;
};
// A Located, or a VkDescriptorBufferInfo (the same three words), written whole: its buffer and its offset with one
// 16-byte store. Both are copied on with 16-byte loads right after they are made, and such a load is served from the
// store buffer only when one store wrote all of it: after two it waits until both have left the buffer, behind the copy
// of the draw's data made just before (2.4% of the command processor's time in Old Yharnam, at one line).
template <class T>
inline void put_place(T& to, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize length) {
    static_assert(sizeof(T) == 24 && std::is_trivially_copyable_v<T> && sizeof(VkBuffer) == 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&to), _mm_set_epi64x(static_cast<long long>(offset), reinterpret_cast<long long>(buffer)));
    std::memcpy(reinterpret_cast<char*>(&to) + 16, &length, 8);
}

struct Gpu {
    std::uint32_t max_lds_bytes = 32 * 1024;  // maxComputeSharedMemorySize
    float max_anisotropy = 16.0f;             // maxSamplerAnisotropy
    float max_lod_bias = 15.0f;               // maxSamplerLodBias
    bool mirror_clamp = false;                // samplerMirrorClampToEdge, enabled
    bool in_transfer = false;                 // a coalesced run of guest-memory transfers is open
    // The labels made so far in the recording under way
    // (host_gpu_mem_write_serial): the host writes them once its submission has
    // run (label_landing.h).
    struct SmallWrite {
        std::uint64_t va;
        std::uint32_t bytes;
        std::uint8_t data[8];
        std::uint64_t epoch = 0;  // host_gpu_set_write_tag: the command processor's
        std::uint32_t op = 0;
    };
    std::vector<SmallWrite> deferred_writes;
    // CP writes recorded into submissions the GPU has not finished. A draw
    // resolves its T#s and S#s from guest memory while it is recorded, and the
    // resource table it reads was dumped by the constant engine a packet
    // earlier - into the command stream, not yet into memory. Reads made while
    // recording (read_guest_locked) see these on top of guest memory. Disjoint
    // spans by address, each tagged with the submission it was recorded into.
    struct PendingSpan {
        std::vector<std::uint8_t> data;
        std::uint64_t serial = 0;  // value of `flushes` while it was recorded
    };
    std::map<std::uint64_t, PendingSpan> pending_writes;
    // Submissions whose fence has retired, in order: moved under g.mu, read by a draw pool's threads without it.
    std::atomic<std::uint64_t> completed_submits{0};
    bool has_depth_bounds = false;        // VkPhysicalDeviceFeatures::depthBounds
    bool has_depth_bias_clamp = false;    // VkPhysicalDeviceFeatures::depthBiasClamp
    bool has_tessellation = false;        // VkPhysicalDeviceFeatures::tessellationShader
    bool viewport_index = false;          // sixteen viewports or more, and a vertex shader may choose one (glow_regions.cpp)
    std::uint32_t subgroup_stages = 0;    // VkPhysicalDeviceSubgroupProperties::supportedStages
    // Pixel shaders at wave32 (gcn/wave.h):
    // decided at device creation (gpu.cpp), given to each fragment stage by
    // render.cpp's fragment_stage_wave. 0: the device's own subgroup size for
    // every stage, as before (BBHOST_PS_WAVE32=0, or a device whose subgroups
    // are 32 wide already or that cannot be asked); 32: a required size of 32
    // for a program that computes the same in a 32-lane subgroup
    // (TranslateResult::wave64_needs 0), the device's size required of the
    // others; 1: the driver chooses between 32 and its default
    // (BBHOST_PS_WAVE32=driver, ALLOW_VARYING_SUBGROUP_SIZE).
    std::uint32_t ps_wave = 0;
    std::uint32_t subgroup_size = 0;                 // VkPhysicalDeviceSubgroupProperties::subgroupSize: the default
    std::uint32_t subgroup_min = 0, subgroup_max = 0;  // VkPhysicalDeviceSubgroupSizeControlProperties
    std::uint32_t subgroup_required_stages = 0;      // ... ::requiredSubgroupSizeStages
    bool has_gpl = false;                 // VK_EXT_graphics_pipeline_library enabled, with fast linking
    bool has_sparse = false;              // sparseBinding + sparseResidencyBuffer on a queue with SPARSE_BINDING
    // Direct memory imported as dma-bufs of the memfd (/dev/udmabuf) rather
    // than as host pointers, which AMD's Linux driver refuses for it (gpu.cpp,
    // choose_dmem_import). can_dmabuf: VK_KHR_external_memory_fd and
    // VK_EXT_external_memory_dma_buf enabled; dmabuf_sparse: sparseBinding too,
    // for spans longer than one dma-buf.
    bool can_dmabuf = false, dmabuf_sparse = false, dmem_dmabuf = false;
    int udmabuf = -1;
    PFN_vkGetMemoryFdPropertiesKHR get_memory_fd_props = nullptr;
    bool has_memory_budget = false;  // VK_EXT_memory_budget enabled
    bool has_hdr_metadata = false;   // VK_EXT_hdr_metadata (Native+ HDR's swapchain metadata), enabled with a swapchain
    // Video memory: the device-local heap images, targets and the buffer
    // shadow's mirrors are made in, and what this process may hold in it - the
    // driver's budget when the device was made (the card's memory less what
    // other programs held), else the heap's size; BBHOST_TEST_VRAM_MB lowers
    // it. vram_short: an image found no room there and went to host memory
    // (image_memory_alloc); the next submission takes it and has the buffer
    // shadow give its mirrors back (shadow_give_back_locked).
    std::uint32_t local_heap = 0;
    std::uint64_t local_budget = 0;
    std::atomic<bool> vram_short{false};
    // VK_KHR_pipeline_executable_properties enabled, for BBHOST_PIPELINE_STATS (render.cpp)
    bool pipeline_stats = false;
    // Depth targets in layouts of their own (render.cpp, rt_set_layout_locked):
    // on AMD's own drivers without VK_KHR_unified_image_layouts, where GENERAL
    // costs a depth target its compression; BBHOST_DEPTH_LAYOUTS=0/1 decides
    // instead on any device.
    bool depth_layouts = false;
    // A colour target's clear made by a pass of its own in the attachment
    // layout (render.cpp, clear_colours_locked): on a driver that clears an
    // image by its compression data in that layout alone.
    // BBHOST_CLEAR_PASS=0/1 decides instead on any device.
    bool clear_pass = false;
    // shaderFloat16 and shaderInt16 enabled: the host's own shaders may do f16
    // math (the half-precision FSR 1, fsr.cpp).
    bool has_f16_math = false;
    // The game's submissions' timeline (Vulkan 1.2 timeline semaphore): each
    // signals its serial + 1 (Gpu::flushes), so how far the GPU got is one
    // counter read without the renderer's lock, and a wait for a frame is a
    // sleep in the driver, not a poll (host_gpu_wait_completed).
    VkSemaphore timeline = VK_NULL_HANDLE;
    // The presenter's own-queue copies' timeline (host_gpu_present_reads_locked):
    // each signals the value it registered. Made with `timeline`.
    VkSemaphore present_timeline = VK_NULL_HANDLE;
    bool has_device_fault = false;            // VK_EXT_device_fault
    bool has_address_report = false;          // VK_EXT_device_address_binding_report, on for BBHOST_VA_TRACE=2 (gpu.cpp)
    bool has_checkpoints = false;             // VK_NV_device_diagnostic_checkpoints, or AMD's buffer markers
    PFN_vkCmdSetCheckpointNV cmd_checkpoint = nullptr;
    // VK_AMD_buffer_marker: the checkpoint index written as the GPU starts a
    // draw or dispatch (top of pipe, marker 0) and once everything before it
    // has finished (bottom of pipe, marker 1), into host memory that is still
    // readable after a device loss.
    PFN_vkCmdWriteBufferMarkerAMD cmd_buffer_marker = nullptr;
    DevBuffer marker_buf;
    GpuMutex mu;  // host/gpu_mutex.h: BBHOST_LOCK_PROFILE names who holds it
    // The queue's own mutex: the submission thread (gpu.cpp, submit_thread)
    // submits without g.mu, so every use of `queue` takes this - through
    // QueueGuard, which first waits for the thread's pending submissions.
    std::mutex queue_mu;
    bool tried = false;
    bool ok = false;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkQueue present_queue = VK_NULL_HANDLE;  // the family's second queue, the presenter's own; null with one
    VkQueue fg_queues[3] = {};  // queues 2-4 for frame generation's present, image acquire and async work; null under five
    std::uint32_t family_queues = 0;
    // A compute-only queue family (UINT32_MAX: none), and the family of
    // fg_queues[2], frame generation's async work: that one's queue when it
    // was made, else `family` (host/framegen.h).
    std::uint32_t compute_family = UINT32_MAX, fg_async_family = 0;
    // A transfer-only queue family (UINT32_MAX: none) and, where the staged rings' copies run on it (rings_xfer: by
    // default, BBHOST_RINGS_STAGED=graphics not), its queue - used by the submitting thread under xfer_mu.
    std::uint32_t xfer_family = UINT32_MAX;
    VkQueue xfer_queue = VK_NULL_HANDLE;
    std::mutex xfer_mu;
    VkCommandPool pool = VK_NULL_HANDLE;
    // The command buffer being recorded and its fence/pool: aliases of
    // slots[slot] so the recording code does not care about slots. Recording
    // code takes it through g_cmd(), which first lets the draw recorder
    // (recorder.cpp) catch up; only slot changes touch cmd_ directly.
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    // The recording's command buffers ahead of cmd_, once it was cut (Rec::cut), in the order they are submitted in.
    struct {
        VkCommandBuffer ahead[stream::kMostCmds - 2] = {};
        std::uint32_t n = 0;
    } cut;
    VkFence fence = VK_NULL_HANDLE;
    // Submissions in flight. A slot is reused once its fence signalled;
    // staging buffers recorded into it are freed then.
    struct Slot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        // For a recording that is cut (BBHOST_DEPTH_FIRST): the walls', what follows them and, to compare, the pass's without
        // them (stream::Cut's front, rest and whole).
        VkCommandBuffer cut[3] = {};
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        bool in_flight = false;
        std::uint64_t serial = 0;  // Gpu::flushes when this slot was submitted
        // The presenter's own-queue copy recorded while this slot was the one
        // being recorded: its value on Gpu::present_timeline, waited for
        // before the slot retires (0: none).
        std::uint64_t present_target = 0;
        // What the submission holds, for the line a wait for it that runs long
        // writes (fence_wait_locked): the draws, dispatches and tessellated
        // draws recorded since the submission before, and the flip.
        std::uint64_t held_draws = 0, held_dispatches = 0, held_tess = 0, held_flip = 0;
        bool said_stuck = false;  // that line was written for this submission
        std::vector<DevBuffer> garbage;
        std::vector<Chunk> dead_imports;  // window imports a merged one replaced (gpu.cpp retire_import_locked)
        std::vector<DevBuffer> staging_chunks;  // the upload staging chunks this slot's uploads are in, each once (Gpu::staging_users)
        // Images (with their memory and views) whose guest memory was
        // re-purposed. Destroying them takes only the completion of this
        // slot's submission, which is ordered after every earlier one, so
        // nothing in flight can still be reading them.
        std::vector<VkImage> dead_images;
        std::vector<VkDeviceMemory> dead_memory;
        std::vector<ImageMemory> dead_ranges;  // image-heap ranges, released once this slot retired
        std::vector<std::pair<VkDescriptorPool, VkDescriptorSet>> dead_sets;  // cached sets let go (render.cpp set cache)
        std::vector<VkImageView> dead_views;
        // BBHOST_GLITCH=1 (glitch.cpp): an occlusion query around each draw,
        // and the draw record each one belongs to, read once the slot's fence
        // has signalled.
        VkQueryPool cov_pool = VK_NULL_HANDLE;
        std::vector<std::uint64_t> cov_recs;
        bool cov_reset = false;  // this recording reset the pool before its first query
        // BBHOST_GPU_PROFILE=1: timestamp pairs around each draw/dispatch.
        VkQueryPool qpool = VK_NULL_HANDLE;
        std::vector<const std::string*> qnames;  // pipeline name per pair
        // BBHOST_GPU_PROFILE=2: per pair, the recording sites (g_cmd() callers)
        // between it and the pair before - what the gap between them ran -
        // and those after the last pair.
        std::vector<std::array<void*, 4>> qgaps;
        std::array<void*, 4> tail_gap{};
        bool qreset = false;
        bool span = false;  // the command-buffer span pair was written
        VkQueryPool stat_pool = VK_NULL_HANDLE;  // Gpu::profile_stats: one query per pair
        bool stat_open = false;                  // the last pair's statistics query is still active
        // The GPU busy meter (gpu_busy.cpp, on unless BBHOST_GPU_BUSY=0): a
        // timestamp at the command buffer's start and one at its end, read
        // once the slot retired. `busy_written`: this recording wrote both.
        VkQueryPool busy_pool = VK_NULL_HANDLE;
        bool busy_written = false;
        // The buffer shadow's upload command buffer, which runs just ahead of
        // this one in the same submission, wrote its start (query 2).
        bool busy_upload = false;
        // Descriptor sets allocated ahead from this slot's pool, by layout
        // (alloc_set_locked); dropped with the pool's reset.
        std::vector<std::pair<VkDescriptorSetLayout, std::vector<VkDescriptorSet>>> spare_sets;
    };
    Slot slots[kSlots];
    int slot = 0;
    int slot_count = kSlots;  // slots in use (BBHOST_GPU_SLOTS); submission n is in slots[n % slot_count]
    // Upload staging chunks free for reuse (acquire_staging_locked).
    std::vector<DevBuffer> staging_free;
    std::uint64_t staging_free_bytes = 0;
    // The chunk uploads are placed in now, whichever slot records them, and
    // how many slots list each chunk: one is free once no slot does.
    DevBuffer staging_cur;
    std::uint64_t staging_cur_used = 0;
    std::map<VkBuffer, std::uint32_t> staging_users;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;         // compute: one set
    // Compute with its buffers pushed (ComputeLean): set 0 as pipe_layout's,
    // set 1 cb_push_layout. Null without push descriptors.
    VkPipelineLayout cs_buffers_layout = VK_NULL_HANDLE;
    VkPipelineLayout gfx_pipe_layout = VK_NULL_HANDLE;     // graphics: set 0 VS, set 1 PS
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCache side_cache = VK_NULL_HANDLE;  // PipelineCacheUse: creations while a save serializes `cache`
    // The bb-cs-optimize threads' builds (BBHOST_CS_OPTIMIZE): a cache of their
    // own, merged into `cache` where the side cache is, so that a build taking
    // minutes never holds a save waiting for `cache`'s users (gpu.cpp).
    VkPipelineCache opt_cache = VK_NULL_HANDLE;
    // Edited shaders' pipelines (host/shader_overrides.h, RunOnlyCache): a
    // cache for the run alone, never merged into `cache` nor saved.
    VkPipelineCache run_cache = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    bool has_maint8 = false;
    // Vulkan 1.3's pipelineCreationCacheControl: a pipeline can be asked for
    // only if the pipeline cache already has it (VK_PIPELINE_CREATE_FAIL_ON_
    // PIPELINE_COMPILE_REQUIRED_BIT), which answers without compiling.
    bool cache_control = false;
    std::uint32_t vendor_id = 0;  // VkPhysicalDeviceProperties::vendorID (0x10de NVIDIA, 0x1002 AMD)
    VkDriverId driver_id = {};    // VkPhysicalDeviceDriverProperties::driverID (VK_DRIVER_ID_MESA_LLVMPIPE: lavapipe)
    bool integrated = false;      // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: its device-local memory is system RAM
    bool tight = false;           // little memory in all its heaps (gpu.cpp, memory_tight)
    // A discrete GPU with under 7.5 GiB of video memory free at the start
    // (gpu.cpp, small_vram): fewer spares, less scratch, a tessellation ring
    // that grows as it is needed, display buffers no larger than the start.
    bool small_vram = false;
    bool has_push_descriptor = false;       // VK_KHR_push_descriptor enabled
    PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set = nullptr;
    // VK_EXT_extended_dynamic_state3's depth clamp (BBHOST_DYNAMIC_DEPTH_CLAMP=0
    // turns it off): pre-rasterization libraries leave it to the draw.
    bool dynamic_depth_clamp = false;
    PFN_vkCmdSetDepthClampEnableEXT cmd_set_depth_clamp_enable = nullptr;
    // VK_KHR_fragment_shading_rate's pipeline rate, dynamic in the
    // pre-rasterization and fragment libraries (BBHOST_VRS=0 turns it off):
    // Effects shading Half draws the effects' billboards at 2x2
    // (DrawLibraryState::shading_rate). `vrs_depth_writes`: the driver takes a
    // coarse rate with a shader that writes depth or stencil
    // (fragmentShadingRateWithShaderDepthStencilWrites); `vrs_sample_mask`:
    // with one that reads or writes the sample mask
    // (fragmentShadingRateWithShaderSampleMask).
    bool vrs = false, vrs_depth_writes = false, vrs_sample_mask = false;
    PFN_vkCmdSetFragmentShadingRateKHR cmd_set_shading_rate = nullptr;
    // The world's meshes drawn without their runs of triangles outside the view (host/mesh_runs.h; BBHOST_MESH_RUNS): 0 as
    // the game draws them, 1 so, 2 so and checked. `cmd_draw_multi_indexed`: VK_EXT_multi_draw's, null where the device has
    // it not (a draw a range).
    int mesh_runs = 0;
    PFN_vkCmdDrawMultiIndexedEXT cmd_draw_multi_indexed = nullptr;
    // The main geometry pass's walls drawn first, by their depth alone (host/depth_first.h; BBHOST_DEPTH_FIRST): its Mode.
    int depth_first = 0;
    // Whether a draw of the world's meshes may be asked which of its triangles are where, for either.
    bool asks_meshes() const { return mesh_runs || depth_first; }
    // On a graphics card only while it is what the frame rate waits for: whether that goes for the one and for the other, and
    // whether it is now (host/card_limit.cpp). A draw may find it changed in the middle of a pass: the pass takes no more walls
    // from there on.
    bool runs_by_limit = false, walls_by_limit = false;
    std::atomic<bool> card_limit{false};
    bool cuts_now() const { return mesh_runs && (!runs_by_limit || card_limit.load(std::memory_order_relaxed)); }
    bool walls_now() const { return depth_first && (!walls_by_limit || card_limit.load(std::memory_order_relaxed)); }
    // VK_EXT_depth_clip_control (BBHOST_GL_CLIP_SPACE=0 turns it off): a draw
    // in GL's clip space (PA_CL_CLIP_CNTL's DX_CLIP_SPACE_DEF clear) clips z
    // at -w as the PS4 does, not at 0 (GfxFixedState::gl_clip_space).
    bool has_depth_clip_control = false;
    bool compute_derivatives = false;  // VK_KHR_compute_shader_derivatives on, for FSR's shaders (host/upscaler.h)
    bool float8_matrices = false;      // VK_KHR_cooperative_matrix and VK_EXT_shader_float8 on, for FSR 4 on RDNA 4
    // Graphics constant buffers, pushed per draw into set 2 (cb_push_on()):
    // the vertex stage's at bindings 112-127, the pixel stage's at 128-143.
    VkDescriptorSetLayout cb_push_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout cb_push_uniform_layout = VK_NULL_HANDLE;  // the uniform layout's (g.cb_uniform_dwords): a lifted pipeline's
    std::uint32_t ubo_per_stage = 0;                                  // maxPerStageDescriptorUniformBuffers
    // BBHOST_BINDLESS=1 (bindless.cpp): graphics stages read
    // images and samplers from one global set (set 3); their own sets hold the
    // params block alone. gfx_set_layout is the graphics stage sets' layout:
    // set_layout's, or the params block alone when bindless.
    bool bindless = false;
    VkDescriptorSetLayout gfx_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_layout = VK_NULL_HANDLE;
    VkDescriptorPool bindless_pool = VK_NULL_HANDLE;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;
    bool present_capable = false;
    // VK_KHR_present_mode_fifo_latest_ready (or its EXT original) with its
    // feature on: the presenter may ask for FIFO_LATEST_READY (window.cpp).
    // The extension's name, or null.
    const char* fifo_latest_ready_ext = nullptr;
    // VK_GOOGLE_display_timing (gamescope's WSI layer offers it): the display lock's refresh cycle and shown times (host/display_lock.h).
    bool display_timing = false;
    // VK_EXT_full_screen_exclusive on (Windows, with the instance's
    // VK_KHR_get_surface_capabilities2): the presenter's swapchain may say
    // whether the driver can make the window exclusive fullscreen (window.cpp).
    bool full_screen_exclusive = false;
    // Stage parameter ring: one block per queued dispatch/draw stage.
    VkBuffer ubo = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    void* ubo_map = nullptr;
    // Stage 4b.2's segments: the params blocks past the slots' ring that the
    // pool's threads write for the segments they build (the same buffer, so
    // the sets' params descriptor is theirs too), as block
    // indices (kParamsStride each); 0 blocks without the segments.
    std::uint32_t ubo_list_base = 0, ubo_list_blocks = 0;
    std::uint32_t queued = 0;   // params/descriptor slots used in the current command buffer
    bool recording = false;
    std::uint64_t record_serial = 0;  // bumped whenever g.cmd_ starts recording (render.cpp's state cache)
    std::uint64_t flushes = 0;  // submissions
    // Dummy resources for untraceable/unsupported images.
    VkImage dummy_image = VK_NULL_HANDLE;
    VkDeviceMemory dummy_mem = VK_NULL_HANDLE;
    VkImageView dummy_view = VK_NULL_HANDLE;
    // Invalid T# (type&8==0, no r128): GCN returns 0. Opaque black (A=1) on
    // that path scaled YEBIS blur offsets to full strength (smear after the
    // bars went away).
    VkImage dummy_zero_image = VK_NULL_HANDLE;
    VkDeviceMemory dummy_zero_mem = VK_NULL_HANDLE;
    VkImageView dummy_zero_view = VK_NULL_HANDLE;
    // One 1x1 image + view per (spv::Dim, arrayed) pair, so every image
    // binding a shader declares can be written even when the T# resolves to
    // nothing: an unwritten descriptor is undefined, and reading one is a
    // plausible source of a GPU page fault.
    std::map<std::uint32_t, VkImage> dummy_dim_images;
    std::map<std::uint32_t, VkDeviceMemory> dummy_dim_mem;
    std::map<std::uint32_t, VkImageView> dummy_dim_views;
    // 1x1 D32_SFLOAT images at the far plane, by (dim << 1) | arrayed (2D, 2D
    // array, cube, cube array): what a depth-compare binding samples where its
    // colour view cannot compare (depth_dummy_view_for).
    std::map<std::uint32_t, VkImage> dummy_depth_images;
    std::map<std::uint32_t, VkDeviceMemory> dummy_depth_mem;
    std::map<std::uint32_t, VkImageView> dummy_depth_views;
    VkSampler dummy_sampler = VK_NULL_HANDLE;
    // Constant buffers as storage buffers (TranslateOptions::cb_ssbo, BBHOST_CB_SSBO=0 to turn off):
    // the buffer bound where a V# could not be, and the device limits for binding one.
    bool cb_ssbo = true;
    bool cb_lean = true;  // pipelines without the fallback for draws whose constant buffers all bind
    bool exec_known = true;  // translate with static EXEC knowledge (BBHOST_EXEC_KNOWN=0 turns it off)
    VkBuffer dummy_ssbo = VK_NULL_HANDLE;
    VkDeviceMemory dummy_ssbo_mem = VK_NULL_HANDLE;
    VkDeviceSize ssbo_align = 1;
    VkDeviceSize ssbo_max_range = 0;
    // Constant buffers as uniform buffers (BBHOST_CB_UNIFORM; gcn::cb_uniform_mask):
    // the device's uniform-buffer alignment and largest binding, and the largest
    // buffer in dwords a vertex or pixel stage's lift declares as one (0: none -
    // no push descriptors, too few uniform buffers a stage, or switched off).
    VkDeviceSize ubo_align = 256;
    std::uint32_t ubo_max_range = 0;
    std::uint32_t cb_uniform_dwords = 0;
    // Guest memory.
    void* mirror = nullptr;
    std::uint64_t mirror_size = 0;
    DmemChunk dmem[gcn::kDmemChunks];
    DevBuffer l1, sink, sink_l2;
    DevBuffer zeros;  // 64 KiB of zeros, never written after the start: what a constant buffer that is not bound reads (null_buffer)
    DevBuffer oob;  // BBHOST_OOB_COUNT=1: gcn::set_oob_count's counters (gcn::kOobSlots x kOobKinds dwords)
    std::map<std::uint32_t, DevBuffer> l2;          // by va >> 32
    std::map<std::uint64_t, Chunk> anon_imports;    // by va: imported flexible mappings
    std::vector<GuestMapInfo> maps;                 // last snapshot
    std::uint64_t maps_hash = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    std::uint32_t host_pointer_align = 4096;
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_props = nullptr;
    std::map<std::uint64_t, ComputePipeline> pipelines;
    // Stats
    std::atomic<std::uint64_t> dispatches{0}, failures{0}, translated{0}, dummy_images{0};
    // Dispatches that ran a shader, and of them those whose module was the
    // program's typed lift.
    std::atomic<std::uint64_t> shader_dispatches{0}, lifted_dispatches{0};
    std::atomic<std::uint64_t> transfer_batches{0};  // barrier pairs the transfers above needed
    std::atomic<std::uint64_t> rt_replacements{0};   // render targets re-created (each idles the device)
    std::atomic<std::uint64_t> draws{0}, draw_failures{0}, gfx_pipelines{0};
    // The draws by how their pixel shader ran (DrawPs, gpu.h), beside `draws`.
    std::atomic<std::uint64_t> draws_ps[4] = {};
    std::atomic<std::uint64_t> draws_clip_discard{0};  // GpuStats::draws_clip_discard
    std::atomic<std::uint64_t> draws_vs[4] = {};  // ... and by how their vertex shader ran (DrawVs)
    std::atomic<std::uint64_t> draws_vs_why[16] = {};  // kDrawVsOther by why (DrawVsWhy)
    std::atomic<std::uint64_t> draws_tess[6] = {};     // the host tessellator's draws by lifted stages (DrawTess)
    // Why each failed draw failed (DrawFail), reported at exit beside the total.
    std::atomic<std::uint64_t> draw_fail_why[kDrawFailSlots] = {};
    // host_gpu_draw calls, and those that returned without drawing (no target, or no colour and no depth write).
    std::atomic<std::uint64_t> draw_calls{0}, draws_empty{0};
    std::atomic<std::uint64_t> gpu_us{0};
    // What a submission is waiting for, for the hang watchdog (host_gpu_watchdog):
    // the slot whose fence a thread is inside, and when it started.
    std::atomic<int> waiting_slot{-1};
    std::atomic<std::uint64_t> wait_started_ns{0};
    std::atomic<std::uint64_t> transfers{0};  // GPU-side CP memory writes
    // GPU profile (BBHOST_GPU_PROFILE=1): nanoseconds and count by pipeline.
    // =2 also charges the time between pairs to what was recorded in it
    // (profile_gap_ns, by recording sites).
    bool profile = false;
    bool profile_gaps = false;
    bool profile_passes = false;  // BBHOST_GPU_PROFILE=3: a pair a render pass, not a draw (render.cpp)
    // BBHOST_GPU_PROFILE=3 (or =1 with BBHOST_GPU_PROFILE_STATS=1) where the
    // device counts them: a pipeline-statistics query beside each pair (vertices and primitives in, vertex-shader
    // invocations, primitives into and out of clipping, fragment-shader
    // invocations), summed by name like profile_ns.
    bool profile_stats = false;
    std::map<std::string, std::array<std::uint64_t, 6>> profile_stats_sum;
    std::map<std::array<void*, 4>, std::pair<std::uint64_t, std::uint64_t>> profile_gap_ns;
    float timestamp_period_ns = 1.0f;
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> profile_ns;
    // Whole command buffers, first command to last: includes the transfers,
    // barriers and render-pass changes the draw/dispatch pairs miss.
    std::uint64_t cmdbuf_ns = 0, cmdbuf_count = 0;
    // The GPU busy meter (gpu_busy.cpp) is on: the slots and the presenter
    // have their timestamp pairs.
    bool busy = false;
    std::atomic<std::uint64_t> phase_ns[kPhaseCount] = {};
};
extern Gpu g;
// What a constant buffer that is not bound (a null V#) is given: zeros, or the page tables' sink where the shader stores to it.
inline bool null_buffer(VkBuffer b) { return b == g.zeros.buffer || b == g.sink.buffer; }

// Why host_gpu_draw returned without drawing (Gpu::draw_fail_why).
enum DrawFail : int {
    kFailTessOff,           // BBHOST_TESS=0
    kFailTessPlan,          // a tessellated draw's plan
    kFailTessLs,            // its stages: not prepared, a native hull pipeline refused, an LS buffer unbound
    kFailPrimitive,         // a primitive type with no Vulkan topology
    kFailNoVs,              // no vertex shader address
    kFailVsProgram,         // the vertex shader would not translate
    kFailPsProgram,         // the pixel shader would not translate
    kFailFetch,             // the fetch shader is unreadable
    kFailPipeline,          // the pipeline failed to build
    kFailSet,               // a descriptor set from the cache's pool
    kFailSetAlloc,          // a descriptor set allocation
    kFailFallbackBinding,   // the fallback translation binds differently (one draw)
    kFailPipelineCreate,    // creating the (lean-first) pipeline object
    kFailIndexBuffer,       // the index buffer is not in imported memory
    kFailIndirectArgs,      // the indirect arguments are not in imported memory
    kFailGpuGone,           // no GPU to draw with: the device is lost (or never came up)
    kFailState,             // its blend, depth-stencil or rasterizer description unknown (engine/gx_state.h)
    kFailCount
};
static_assert(kFailCount <= kDrawFailSlots, "Gpu::draw_fail_why's slots");
inline void draw_failed(DrawFail why) {
    g.draw_failures.fetch_add(1, std::memory_order_relaxed);
    g.draw_fail_why[why].fetch_add(1, std::memory_order_relaxed);
}

// The cache a pipeline creation passes. Serializing the main cache to save it
// (~1 s at 300 MB, every three minutes once pipelines were created) holds it
// against creation in the driver: the command processor's next pipeline
// waited out the save, a 0.4-1 s stall. Meanwhile creations go to a side
// cache instead, which the save merges into the main one when it is done,
// and merging needs the main cache to itself: `users` counts the creations
// holding it.
extern std::atomic<bool> g_cache_divert;
extern std::atomic<int> g_cache_users;
extern std::atomic<std::uint64_t> g_cache_diverted;  // creations that took the side cache
// render.cpp: the plugins' shader data (host/shader_overrides.h) - an owner's
// buffer made with its first contents (its device address; 0 when it could
// not be), and the latched writes uploaded at a recording's start (gpu.cpp
// begin_recording_locked). Under g.mu for the second.
std::uint64_t shader_data_make(int owner, const std::uint8_t* bytes);
void shader_data_upload_locked();

// While a pipeline holding an edited shader's stages is made on this thread
// (GfxPipeline::hlsl_salted, a salted compute key): its pipelines and
// libraries go into the run's own cache (Gpu::run_cache), not the one saved.
extern thread_local bool t_run_only_cache;
struct RunOnlyCache {
    bool was;
    explicit RunOnlyCache(bool on) : was(t_run_only_cache) {
        if (on) t_run_only_cache = true;
    }
    ~RunOnlyCache() { t_run_only_cache = was; }
    RunOnlyCache(const RunOnlyCache&) = delete;
    RunOnlyCache& operator=(const RunOnlyCache&) = delete;
};
struct PipelineCacheUse {
    VkPipelineCache cache = VK_NULL_HANDLE;
    bool main = false;
    PipelineCacheUse() {
        if (t_run_only_cache && g.run_cache) {
            cache = g.run_cache;  // (not `main`: no save waits for it, and nothing of it is saved)
            return;
        }
        g_cache_users.fetch_add(1);
        main = !g_cache_divert.load() || g.side_cache == VK_NULL_HANDLE;
        if (!main) {
            g_cache_users.fetch_sub(1);
            g_cache_diverted.fetch_add(1, std::memory_order_relaxed);
        }
        cache = main ? g.cache : g.side_cache;
    }
    ~PipelineCacheUse() {
        if (main) g_cache_users.fetch_sub(1);
    }
    PipelineCacheUse(const PipelineCacheUse&) = delete;
    PipelineCacheUse& operator=(const PipelineCacheUse&) = delete;
};

// render.cpp: a program's resource paths, translated off the command processor
// when it was created, for paths_for to take.
void offer_paths(const std::vector<std::uint32_t>& words, const gcn::TranslateResult& paths);

// render.cpp: the stage manifest (stages the draws translated, compiled at the
// next start), kept beside the pipeline cache.
void stage_manifest_load(const std::string& path);
void stage_manifest_save(const std::string& path);
void stage_manifest_save_async(const std::string& path);
std::string stage_manifest_path();
// The pipeline manifest (render.cpp PipelineRecipe): <data root>/bbhost/pipeline-manifest.bin.
void pipeline_manifest_load(const std::string& path, const std::string& list_path);
void pipeline_manifest_save(const std::string& path);
void pipeline_manifest_save_async(const std::string& path);
std::string pipeline_manifest_path();
// The shader sweep (render.cpp): every shader in the game's bundles compiled
// into the caches at the first start for this translator and device, the
// stamp at `stamp_path` (<data root>/bbhost/shader-sweep.txt) saying it ran.
void shader_sweep_start(const std::string& stamp_path, const std::string& eboot_path);
// The compile session (host_gpu_set_compile_session): set before the device
// starts; the sweep then takes the bundles' shaders at once, in full.
inline std::atomic<bool> g_compile_session{false};
void compile_session_progress(std::uint64_t& total, std::uint64_t& done, std::uint64_t& failed, bool& listed, bool& finished,
                              std::string& reasons, std::uint64_t& recipes_total, std::uint64_t& recipes_done);
void compile_session_cancel();
// What it has left while the title or a loading screen is up (else 0).
std::size_t shader_sweep_left();
// render.cpp: the precompile workers run on half the hardware threads until
// the first in-game frame and while a loading screen is up, a quarter of them
// otherwise.
void precompile_set_loading(bool loading);
void precompile_set_world_reached();
// The jobs queued and compiling on the precompile workers.
std::size_t precompile_backlog();
// The same with the predicted variants behind them (the loading screen's wait).
std::size_t precompile_backlog_all();
// The loading screen's wait's end (host_gpu_set_load_hold), or the end of a
// loading screen that did not wait ("wait's end", "loading screen's end"): the
// names still queued, and the minute after it (render.cpp HoldLeftovers).
void precompile_note_hold_leftovers(const char* at);
void precompile_hold_leftovers_report();
void note_hold_leftover_use(const std::string& name);  // a draw's first translation of a program
// A loading screen is up (render.cpp precompile_set_loading): new jobs go ahead of the older ones.
bool precompile_loading_now();
std::uint64_t precompile_load_seq();  // loading screens so far
// The jobs the loading screen now up (or the last) queued: not done yet, and all of them.
// `boot`: of the pending, the start's (BBHOST_LOAD_HOLD_BOOT: the recorded pipelines).
void precompile_own_work(std::size_t& pending, std::size_t& queued, std::size_t& boot);
// The start's compiles were cold (precompile_start_cold): no translation cache, or its pixel shader libraries built over twice as slowly as this device's fastest start yet (over 10 ms without a record).
bool precompile_start_cold();
// A start's first 256 pixel shader library builds' time, the record its cold gate compares the next start with.
void start_pace_note(std::uint64_t n, std::uint64_t us);
// An input layout GX made (gx_resources.cpp's input-layout creator, on its
// return): its fetch shader and its vertex records' format words copied for
// the vertex shader's program, while the objects are alive (render.cpp
// LayoutCopy) - for building a hull draw's LS ahead of the draw.
// `elements`, `count`: the creator's element descriptions (7 dwords each: semantic, index, ..., stream at 3, offset at 4, format at 5).
void note_input_layout(std::uint64_t layout, std::uint64_t vs_object, std::uint64_t elements, std::uint64_t count);
// Fewer precompile workers for that long (a wait's end, a cold start's first frames: BBHOST_LOAD_HOLD_QUIET_S); the
// tick gives them back after. `when`: for the log.
void precompile_quiet(double seconds, const char* when);
void precompile_quiet_tick();

// gpu.cpp
bool init_locked();
// Closes an open run of guest-memory transfers (see transfer_begin_locked).
// Must run before any work that reads what those transfers wrote.
void transfer_flush_locked();
void flush_locked();       // submits and waits for every submission in flight
void submit_locked();      // submits the current command buffer; waits only for the slot it moves to
// Waits for submission `serial` and every one before it (those still in
// flight retire, oldest first); nothing for one not submitted yet.
void retire_through_locked(std::uint64_t serial);
// Waits until submission `serial` has run, retiring nothing: for a recording
// in progress, which slot cleanup in its middle could disturb. A GPU taken
// for stuck meanwhile (fence_wait_locked) ends the wait; nothing recorded
// after that goes to the GPU (submit_locked).
void wait_submission_locked(std::uint64_t serial);
std::uint64_t render_tess_draws();  // the tessellated draws so far (render.cpp)
// submit_locked in the middle of a draw that holds views, buffers or targets it resolved: the recording ended and handed
// over, the staging its uploads read waited for, and every sweep, drain, relocation, compaction, return and
// quality/mods follow-up left to the next ordinary submission (gpu.cpp). Caller holds the lock.
void submit_in_draw_locked();
// Copies guest memory as the work being recorded now will see it: the CP writes
// still queued in unfinished submissions applied on top (Gpu::pending_writes).
void read_guest_locked(std::uint64_t va, std::size_t bytes, void* out);
// A dispatch token's compute-stage user data from its records (render.cpp):
// the dwords its descriptors write, tables in the host ring; `set` says
// which. False when a descriptor is one the builder does not take.
bool render_cs_user_data_locked(const GxStageRecords& st, std::uint32_t user[16], std::uint16_t* set);
void defer_destroy(const DevBuffer& b);  // freed once the current command buffer retired
// Upload staging: `size` bytes placed in a mapped host-visible chunk the current command buffer shares with the ones
// before and after it; the chunk is free for reuse once all of them retired. `b` is the chunk with `map` advanced to
// the span; `offset` is the span's offset in it.
bool acquire_staging_locked(DevBuffer& b, std::uint64_t size, VkDeviceSize& offset);
// A staging span a later command buffer reads (a made-ahead texture's upload, recorded once the prep pool has filled
// its span; textures.cpp): its chunk, which acquire_staging_locked just placed it in, holds one user more until
// staging_hold_end_locked - recorded (`recorded`: the current command buffer reads it, and the chunk goes with that
// one's retirement) or not. Returns the chunk (buffer null if none holds `buffer`).
DevBuffer staging_hold_locked(VkBuffer buffer);
void staging_hold_end_locked(const DevBuffer& chunk, bool recorded);
std::string staging_pool_stats();  // "chunks created N, uploads placed M"
// The same for an image and its views: avoids a vkDeviceWaitIdle per surface
// whose memory the game re-used, which cost most of a world load's GPU time.
void defer_destroy_image(VkImage image, VkDeviceMemory memory);
// Device-local memory for sampled textures (gpu.cpp image heap): carved out
// of 256 MiB blocks instead of one vkAllocateMemory - a kernel call - per
// texture, which was ~10% of the command processor in frames where new
// areas streamed in. Larger images get memory of their own.
// texture: a sampled image or a copy made for one, which the video memory
// reserve keeps out of the last of video memory (vram_reserve_bytes);
// otherwise a render target or snapshot, which may take the reserve.
// cls: the blocks it goes in (HeapClass; -1: kHeapTextures for a texture,
// kHeapTargets otherwise) - render targets, snapshots and what the GPU
// writes live as long as an area does, textures come and go as the game
// streams them, and apart the textures' blocks empty (BBHOST_HEAP_CLASSES).
enum HeapClass : int { kHeapTargets = 0, kHeapTextures = 1 };
bool image_memory_alloc(const VkMemoryRequirements& req, ImageMemory& out, bool texture = false, int cls = -1);
// The class of the block `m` was placed in (-1: none, -2: memory of its own).
int image_memory_class_locked(const ImageMemory& m);
bool image_heap_classes_on();  // BBHOST_HEAP_CLASSES
// The textures' block in video memory with the least in use, not one in
// `skip` (-1: none, or only one texture block), what it has in use, and the
// free room in all the textures' blocks together.
int image_heap_drain_candidate_locked(std::uint64_t* class_free, std::uint64_t* used, const std::vector<int>& skip);
// The textures' blocks drain (textures.cpp, BBHOST_HEAP_DRAIN): see there.
void drain_texture_blocks_locked();
// The targets' blocks drain (render.cpp drain_target_blocks_locked): the
// targets' blocks in video memory, by index with the bytes each holds (the
// drain's choice among them: host/heap_drain.h); a block no image goes in
// while it is emptied (-1: none); a block's bytes in use; and an image's
// memory from room the heap's video memory blocks already have - never a new
// block, never host memory (false when there is none).
void image_heap_target_blocks_locked(std::vector<heap_drain::Block>& out);
void image_heap_avoid_block_locked(int block);
int image_heap_avoided_block_locked();
std::uint64_t image_heap_block_used_locked(int block);
bool image_memory_place_existing_locked(const VkMemoryRequirements& req, ImageMemory& out, int cls);
// BBHOST_HEAP_DRAIN_FINISH (host/heap_drain.h): an image a drain moves out of a block that no other block's hole takes,
// in video memory of its own (false: none); and how many images went in the block being emptied for want of a new
// block, so far (its drain then ends).
bool image_memory_own_vram_locked(const VkMemoryRequirements& req, ImageMemory& out);
std::uint64_t image_heap_avoid_taken_locked();
// textures.cpp: whether the block holds a surface that cannot be made again
// (a shader or a copy wrote it), and letting go of what it holds that can -
// textures, copies of targets' regions, level aliases (made again at their
// next bind); returns the bytes let go.
bool textures_block_pinned_locked(int block);
std::uint64_t textures_drop_block_locked(int block);
void drain_target_blocks_locked();  // render.cpp, once a second from the submission
std::uint64_t image_heap_spare_in_play();  // the memory keeper's spare blocks in play (gpu.cpp)
std::string target_drain_report();  // render.cpp: what the targets' blocks drain did
// The image heap's compaction (render.cpp compact_image_heap_locked,
// host/heap_compact.h; BBHOST_HEAP_COMPACT, on where the image heap is lean,
// in place of the textures' drain and after the targets' drain): its switch
// (gpu.cpp); the heap's blocks as it
// sees them, the memory type of its images and the placement's switches
// (gpu.cpp); the surfaces of each block it would copy and whether a block
// holds one that can neither move nor go (textures.cpp); a turn's textures -
// those that need no copy let go, then copies while `credit` lasts, false
// when one found no room (textures.cpp); the turn, once a second from the
// submission, and what it has done for the census (render.cpp).
bool heap_compact_on();
bool world_reached();  // render.cpp: the first in-game frame has come (a block made before it is the boot's, not the play's)
void image_heap_blocks_locked(std::vector<heap_compact::Block>& out, std::uint32_t* type, bool* classes, bool* overflow, bool* fullest);
void textures_compact_items_locked(std::vector<std::vector<heap_compact::Item>>& items, std::vector<bool>& pinned, std::uint64_t hot_ms);
struct CompactTextureTurn {
    std::uint64_t let_go = 0, let_go_bytes = 0, copied = 0, copied_bytes = 0, busy = 0;
};
bool textures_compact_turn_locked(int block, std::uint64_t hot_ms, std::int64_t& credit, std::size_t& copied_this_turn, CompactTextureTurn& out);
void compact_image_heap_locked();
std::string heap_compact_report();
// The drain so far: blocks emptied, textures and MiB taken out, blocks left
// because a surface the GPU wrote sits in them.
void textures_drain_counts(std::uint64_t out[4]);
// The textures' blocks' pinned surfaces (one a shader or a copy wrote) moved
// into the targets' room, for the block the drain named (textures.cpp): in the
// flush, while its recording is open. And what it has done, for the census.
void textures_relocate_pinned_locked();
std::string textures_relocate_report();
// The targets' drain (render.cpp) asking for block `block`'s pinned surfaces
// to move at the next flush, as the textures' drain does: true when they will
// (BBHOST_HEAP_RELOCATE on, none failed, 32 MiB at most, no other block named).
// Under pressure (BBHOST_HEAP_DRAIN_FINISH) however many there are, and one no hole takes may get video memory of its
// own (host/heap_drain.h leftover_own).
bool textures_relocate_block_locked(int block, bool pressed = false);
// The surfaces the relocation moved so far (the drain's turns tell from it whether any moved since).
std::uint64_t textures_relocated_count_locked();
// The video memory this process may still take, in bytes (negative: over
// budget): BBHOST_TEST_VRAM_MB's limit less what our allocations hold against
// it, else the driver's budget for the heap less its usage
// (VK_EXT_memory_budget, read at most every 100 ms), else the budget at the
// start less what our allocations hold there. Any thread.
std::int64_t vram_headroom();
// The video memory kept for render targets, snapshots and device buffers
// (BBHOST_VRAM_RESERVE_MB; 0: the budget is not followed, as before):
// textures take no new video memory out of it, and the memory keeper makes no
// spare in it.
std::uint64_t vram_reserve_bytes();
// Whether video memory is down to the reserve (headroom under reserve +
// `more` bytes); false when the reserve is off.
bool vram_within_reserve(std::uint64_t more = 0);
// The caches' budget and the lean image heap (gpu.cpp, host/apu_memory.h),
// set with the reserve once the device is chosen: the budget in bytes (0:
// none); whether the video memory we hold, with `more` about to be made, is
// over it; how far over it is (0 under it); whether the image heap is lean -
// no spare block in play, the textures' blocks drained at the lean
// thresholds. Any thread.
void cache_budget_init();
std::uint64_t cache_budget_bytes();
bool cache_over_budget(std::uint64_t more = 0);
std::uint64_t cache_budget_excess();
bool heap_lean_on();
// The world settled: no loading screen, and BBHOST_CACHE_SETTLE_S (30) since
// the last one ended. The budget and the lean heap press only then
// (cache_budget_pressing: settled and over the budget), so an area being
// entered keeps what it makes ahead.
bool world_settled();
bool cache_budget_pressing(std::uint64_t more = 0);
// Textures kept out of the reserve so far (placed in host memory instead).
std::uint64_t vram_reserve_refusals();
// Whether what a shortage put in host memory comes back once video memory has
// room (BBHOST_VRAM_RETURN, on with the reserve): the mirrors, textures,
// render targets and snapshots, device buffers.
bool vram_return_on();
// Whether video memory has `bytes` free above the reserve and `margin`.
bool vram_room_for(std::uint64_t bytes, std::uint64_t margin = 256ull << 20);
// The render targets and snapshots in host memory, one a call at most, moved
// back into video memory (render.cpp; while recording - it records the copy).
void render_return_targets_locked();
// Textures in host memory dropped, at most 64 MiB a call, to be made again in
// video memory at their next bind (textures.cpp).
void textures_return_from_host_locked();
// Textures not bound for a while evicted while video memory is down to the
// reserve and the image heap's blocks are short of room (textures.cpp,
// BBHOST_VRAM_EVICT_S).
void evict_cold_surfaces_locked();
// Free room in the image heap's blocks of video memory (gpu.cpp).
// cls (HeapClass): only the room that class may take - its blocks' and the
// empty ones'; -1 every block's.
std::uint64_t image_heap_vram_free_locked(int cls = -1);
std::string vram_return_report();  // the 5-second report's counts
// What the image heap's images hold by kind, for the video memory report
// (video_memory_report, gpu.cpp). Under g.mu. Bytes in video memory, and
// what a shortage put in host memory apart (rt_host, tex_host).
struct VramKind {
    std::uint64_t bytes = 0, n = 0;
    void add(std::uint64_t b) {
        bytes += b;
        ++n;
    }
};
struct VramCensus {
    // render.cpp: colour and depth targets (g_rts), the display buffers' size
    // apart; of all three, those no draw, clear or copy has written for 10 s
    // (rt_idle); copies' snapshots (RtImage::snapshot), likewise.
    VramKind rt_colour, rt_depth, rt_display, rt_idle, snapshots, snap_idle, rt_host;
    // textures.cpp: surfaces a shader or a copy wrote (and those not written
    // for 10 s), textures made ahead and never bound, textures no bind looked
    // up for 20 s (what the cold eviction takes when video memory is down to
    // the reserve), the rest; copies of targets' regions and level aliases.
    VramKind gpu_written, gpu_written_idle, tex_ahead, tex_cold, tex_bound, regions, tex_host;
    // The image heap's classes (BBHOST_HEAP_CLASSES): surfaces that turned
    // out GPU-written but sit in the textures' blocks, and uploaded ones in
    // the targets' - the guess at creation missed both.
    VramKind gpu_written_in_tex, tex_in_targets;
    // depth_copy.cpp and other images with memory of their own in video
    // memory: counted by gpu_memtrack's owners instead.
    // By image heap block (ImageMemory::block), bytes of each kind: colour
    // targets, depth targets, snapshots, GPU-written surfaces, textures,
    // copies of targets' regions and levels - what keeps a block from emptying.
    enum : int { kBlockColour, kBlockDepth, kBlockSnapshot, kBlockGpuWritten, kBlockTexture, kBlockRegion, kBlockKinds };
    std::vector<std::array<std::uint64_t, kBlockKinds>> by_block;
    void note_block(std::int32_t block, int kind, std::uint64_t bytes) {
        if (block < 0 || block > 4096) return;
        if (by_block.size() <= static_cast<std::size_t>(block)) by_block.resize(static_cast<std::size_t>(block) + 1, {});
        by_block[static_cast<std::size_t>(block)][static_cast<std::size_t>(kind)] += bytes;
    }
};
// display_w x display_h: the display buffers' size (0 x 0: not known).
void render_vram_census_locked(VramCensus& c, std::uint32_t display_w, std::uint32_t display_h);  // render.cpp
void textures_vram_census_locked(VramCensus& c);  // textures.cpp
// The video memory report's lines (gpu.cpp): the driver's count and ours, what
// is held by kind and owner, what caches hold; at exit also each owner's
// highest. BBHOST_VRAM_REPORT=0: vram_report_on() is false and nothing is made.
bool vram_report_on();
std::string video_memory_report_locked(bool at_exit);
// Frees `m` with `image` once the recording in progress has retired.
void defer_destroy_image(VkImage image, const ImageMemory& m);
std::string image_heap_report();
void defer_destroy_view(VkImageView view);
void defer_destroy_private_view(VkImageView view);  // a pass's own view, never in a memo: no epoch bump
// Any direct use of g.queue (a submit, a sparse bind, a wait for idle) holds
// one of these: it waits until the submission thread has submitted all it was
// given - so the work goes behind the game's - then holds g.queue_mu.
void queue_drain();
std::string submit_thread_report();  // for the hang report
std::string submit_merge_report();   // the submission thread's jobs and queue submissions so far (recorder report)
// Writes into write-combined memory the GPU reads (params blocks, constant-
// buffer snapshots) run to the end of their last 64-byte line (gpu.cpp,
// BBHOST_WC_LINES).
extern const bool g_wc_whole_lines;
// `site`: what holds it, for the slow-call registry (host/slow_calls.h): the
// drain and the lock are timed as a wait for the queue's lock.
struct QueueGuard {
    QueueGuard();
    explicit QueueGuard(const slow_calls::Site& site);
    ~QueueGuard();
    QueueGuard(const QueueGuard&) = delete;
    QueueGuard& operator=(const QueueGuard&) = delete;
};
// bindless.cpp: the global descriptor arrays. Under g.mu.
bool bindless_wanted();  // the Bindless descriptors setting or BBHOST_BINDLESS (host/draw_path.h)
bool bindless_create_locked(std::uint32_t max_images, std::uint32_t max_samplers);
void bindless_dummies_locked(VkImageView image, VkImageView storage, VkSampler sampler);  // slot 0 of each array
std::uint32_t bindless_view_slot_locked(VkImageView view, bool storage);
std::uint32_t bindless_sampler_slot_locked(VkSampler sampler);
void bindless_view_retired_locked(VkImageView view);  // defer_destroy_view: its slot comes free with the view
void bindless_slot_done_locked(int slot);              // a submission slot's retired views destroyed: their slots free
std::string bindless_report();
// A timestamp before a draw or a dispatch (profiling only), and its counts (BBHOST_GPU_PROFILE_STATS) - or not yet (`counts`
// false), when what is counted goes on in another command buffer: from profile_counts_locked() on.
void profile_begin_locked(const std::string* name, bool counts = true);
void profile_counts_locked();
void profile_end_locked();
void begin_recording_locked();
std::uint32_t alloc_params_slot_locked(const gcn::StageParams& params, VkDescriptorBufferInfo& out);
// A params block into params-ring memory at `dst` as whole 64-byte lines (gpu.cpp).
void put_params_lines(std::uint8_t* dst, const gcn::StageParams& params);
// Stage 4b.2: the params blocks of the segments' region (Gpu::ubo_list_blocks):
// 8 MiB, ~13 flips of segments. 16 MiB took the params ring past what an
// RTX 4070's 246 MiB window of video memory the CPU writes leaves the
// constant-buffer copies' ring (in host memory then: +11% GPU time a flip).
constexpr std::uint32_t kListParamsBlocks = 16384;
VkDescriptorSet alloc_set_locked(VkDescriptorSetLayout layout = VK_NULL_HANDLE);  // the shared layout when null
bool rebuild_page_tables();
bool create_dev_buffer(DevBuffer& b, std::uint64_t size, bool host_visible, bool cached = false);  // cached: host-cached memory, for readbacks
// BBHOST_OOB_COUNT (gcn::set_oob_count): the counters' totals by slot and kind
// (kOobSlots x kOobKinds) in 64 bits - each 32-bit counter's change since the
// last call added, so one that wraps between calls still adds up; called once
// a second (host_gpu_stats) and at exit. Empty when not counting.
std::vector<std::uint64_t> oob_totals();
// The same: a compute program's slot named for the exit report, as render.cpp
// names a draw's stages (note_oob_slots).
void note_oob_compute_slot(std::uint32_t slot, const std::string& name);
// A host-visible buffer the CPU writes and shaders read every draw: in video
// memory the CPU can write on a discrete GPU (rings_in_vram), else as
// create_dev_buffer(b, size, true). `what` names it in the log, with the
// memory type it took, and in a device-loss report that names its buffer.
// `usage`: more than a ring's own usage (a ring a draw also binds as its vertex or index data); `in_vram`: set to
// whether it went to video memory the CPU writes.
bool create_upload_buffer(DevBuffer& b, std::uint64_t size, const char* what, VkBufferUsageFlags usage = 0, bool* in_vram = nullptr);
// That ring logged with its buffer and memory type, and kept for a device-loss report to name (read without a lock).
// (noexcept, as note_import_memory: a call from code with cleanups to run keeps that code's shape - no unwind edge.)
void note_upload_ring(const DevBuffer& b, const char* what, std::uint32_t type) noexcept;
// A memory type as the log says it: its index, property flags and heap.
std::string memory_type_words(std::uint32_t type);
// Guest memory imported into memory type `type` `how` (0 as host pointers, 1 as dma-bufs, 2 as flexible mappings): logged
// once a type and way - the first at the device's start, its probe of the direct memory - the first type kept for a
// device-loss report.
void note_import_memory(std::uint32_t type, int how) noexcept;
// A buffer of create_dev_buffer's usages in memory type `type` (another type of the same properties where the buffer
// cannot take that one), mapped when host-visible: the constant buffers' homes in host memory
// (gxvk_homes_vk.cpp homes_block_make). False: no such type or no room.
bool create_buffer_in_type(DevBuffer& b, std::uint64_t size, std::uint32_t type);
bool rings_in_vram();
// The rings the CPU writes and the shaders read, staged (host/staged_rings.h): each ring device-local memory nobody
// maps, written by the CPU in a host-memory copy at the same offsets, the ranges a recording wrote copied across at its
// submission before its draws. Off by default: with BBHOST_RINGS_STAGED=1 on a discrete GPU with a transfer queue for
// the copies (=graphics: without one too), BBHOST_RINGS_IN_VRAM not given; where the rings go is settled once the
// device is made (staged_rings_queue_made).
bool rings_staged();
staged_rings::Placement rings_placement();
enum StagedRingId : int { kStagedParams, kStagedCb, kStagedSnap, kStagedMw, kStagedRings };
// Ring `id` made staged, `size` bytes: `out` its device-local buffer (`usage` and transfer usage) with `out.map` the host
// staging the CPU writes. False, `out` untouched, when there is no device-local memory for it or no staging: the caller
// places it as before. `what` names it in the log and in a device-loss report; `owner` tags its memory.
bool create_staged_ring(int id, DevBuffer& out, std::uint64_t size, VkBufferUsageFlags usage, const char* what, const char* owner);
// Whether ring `id` is staged (made so).
bool staged_ring_on(int id);
// [at, at + bytes) of ring `id` written for the open recording: copied across at its submission (nothing unless the
// ring is staged). The command processor's, under g.mu; a draw context's writes go into its own spans instead.
// `exact`: never joined to a span below it across a gap (staged_rings.h Span).
void staged_note(int id, std::uint64_t at, std::uint64_t bytes, bool exact = false);
// The pool arena's: a spliced commit read segment `seg` of the arena (at `base` in the constant-buffer copies' ring,
// `seg_bytes` a segment) at lap `lap` up to `end` in it - what of that lap has not gone across yet goes with the open
// recording (staged_rings.h Marks). Under g.mu.
void staged_note_arena(std::uint64_t base, std::uint64_t seg_bytes, std::uint32_t seg, std::uint64_t lap, std::uint64_t end);
// A spliced commit's own copies in the arena, `bytes` (the report sets what went across against what was read).
void staged_note_arena_read(std::uint64_t bytes);
// submit_locked, the recording ended: its rings' copies recorded - into its upload commands when they are open, whose
// last barrier then serves them (null returned), else into a command buffer of the slot's own, returned, to run first.
// With the copies on the transfer queue (rings_xfer) nothing is returned: `xfer` gets their command buffer and `wait` the
// ring timeline's value the submission's work waits for (0 and null: no copies).
VkCommandBuffer staged_rings_submit_locked(VkCommandBuffer* xfer = nullptr, std::uint64_t* wait = nullptr);
// The staged rings' copies on a transfer-only queue (where the device has one and timeline semaphores, unless
// BBHOST_RINGS_STAGED=graphics; without them the rings are not staged): each submission's copies go to that queue just
// before it, signalling ring_timeline() with the value its work waits for, so they run beside the graphics queue's work
// instead of in its way. rings_xfer_wanted: what the device is made for, before it is.
bool rings_xfer_wanted();
bool rings_xfer();
VkSemaphore ring_timeline();
// A submission's copies to the transfer queue (the submitting thread): true when they went in; false (a failed submission)
// - its work must then not wait for them.
bool rings_xfer_submit(const VkCommandBuffer* cmds, std::uint32_t n, std::uint64_t value);
// A slot retired: compare mode's read-backs checked (BBHOST_RINGS_STAGED=compare).
void staged_rings_retired_locked(int slot);
std::string staged_rings_report();
// Whether ring `id` was staged, in a few words for a device-loss report's memory line (null: not one of them).
const char* staged_ring_owner(VkBuffer b);
// Whether a ring of `bytes` may go in memory type `type` (video memory the CPU
// writes) by its heap's budget (host/ring_budget.h); logs and counts it as left
// in host memory when not. `note` gets the heap's numbers for the caller's log.
bool ring_fits_budget(std::uint32_t type, VkDeviceSize bytes, const char* what, std::string* note);
// Counts a ring placed in video memory the CPU writes (true) or left in host
// memory by the budget (false), for rings_placement_report.
void note_ring_placed(bool vram, VkDeviceSize bytes);
std::string rings_placement_report();
std::uint32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags want);
// vkAllocateMemory in the type `mai` names or, where that has no room - a full card, or the few hundred MiB of its memory
// the CPU writes, which every program on the machine shares - in host memory the CPU writes, which the GPU reads across the
// bus: slower, but there. `mai.memoryTypeIndex` (UINT32_MAX: no such type) becomes the type it went to. False: in neither.
bool allocate_memory_or_host(VkMemoryAllocateInfo& mai, std::uint32_t type_bits, VkDeviceMemory& memory);
bool extract_program(std::uint64_t code_va, std::vector<std::uint32_t>& words, std::string& name);
// A GX shader creator ran (render.cpp; host_gpu_note_shader_created).
void note_shader_created(int stage, const std::uint8_t* container, std::size_t size, std::uint64_t flip);
// Compute shaders compiled when GX creates them (gpu.cpp; on unless
// BBHOST_PRECOMPILE=0): render.cpp registers a creation (true the first time a
// name is seen) and its precompile workers run the job.
bool compute_precompile_enabled();
bool note_compute_created(const std::string& name, std::uint64_t flip);
void precompile_compute(const std::string& name, const std::vector<std::uint8_t>& container, std::uint64_t created_flip);
void compute_precompile_report();
// The pipeline manifest's compute records (render.cpp): a compute pipeline a
// dispatch had to build itself (built_here: a shader GX never created through
// the hook, or one whose bound images differ from the creation's guess) with
// what its key was made from, so a start builds it before the dispatch; a
// dispatch that took one (built_here false) only counts the record's use - the
// shaders GX creates are compiled at their creation already.
void recipe_note_compute(const std::string& name, const std::vector<std::uint32_t>& words, std::uint64_t key, std::uint32_t rsrc1,
                         std::uint32_t rsrc2, const std::uint32_t threads[3], const std::vector<std::pair<std::uint32_t, bool>>& dims,
                         const std::vector<bool>& modes, bool built_here);
// On a precompile worker: a compute record's pipeline, as precompile_compute
// builds one from a container but with the record's images and samplers.
// False when it failed (or another build had its key).
bool precompile_compute_recorded(const std::string& name, const std::vector<std::uint32_t>& words, std::uint32_t rsrc1, std::uint32_t rsrc2,
                                 const std::uint32_t threads[3], const std::vector<std::pair<std::uint32_t, bool>>& dims,
                                 const std::vector<bool>& modes);
// Where guest bytes [va, va + bytes) are, in imported memory: one buffer
// holds them all (imported now when they are direct memory the GPU may reach),
// avail bytes of it from the offset. A null buffer otherwise.
Located locate(std::uint64_t va, std::uint64_t bytes = 1);
// How many window imports have been retired (replaced by a merge, or let go
// while idle; freed once the work recorded with them has run). A Located kept
// past a lookup is good only while this has not moved: after, its buffer may
// be one that is freed (the renderer's lock held).
std::uint64_t imports_retired_locked();
// locate() for a range only read (a vertex record) with the homes' answer for it (homes_read_locked; kHomesUnknown: asked
// here; kHomesInside is the caller's own binding): across the edge of homes that hold their memory's bytes the guest's
// bytes are read as they stand and the homes go on (counted); across one that may differ it is copied back and ended
// first, as locate() does any.
Located locate_read(std::uint64_t va, std::uint64_t bytes, int homes);
extern std::atomic<std::uint64_t> g_reads_across_kept;  // reads across homes kept (render's vertex records line)
// The import of direct-memory chunk `chunk` holding [in, in + bytes) (offsets
// in the chunk), made now when that lies in the chunk's GPU-visible span;
// nullptr when it does not, or the import failed.
// With past_end (and window imports) the range may run on into the next
// chunk's span by up to kChunkOverlap, as one import of this chunk's.
const Chunk* dmem_import(std::uint32_t chunk, std::uint64_t in, std::uint64_t bytes, bool past_end = false);
// Whether direct memory is imported whole (the default on a discrete GPU, and
// under Linux) rather than by window on demand (BBHOST_IMPORT_WINDOWS=1,
// gpu.import_windows in the config, or the default of an integrated GPU under
// Windows; host/import_mode.h). Decided once - at the GPU's
// start, or at an earlier first ask when the environment or config says, else
// once the device is chosen - and read
// inline after that: the command processor asks dozens of times a draw (a
// call to a function-local static was 1.2-1.5% of bb-cp0 at 60 fps).
extern std::atomic<signed char> g_imports_whole;  // -1 until decided, then 1 or 0
bool imports_whole_decide();
inline bool imports_whole() {
    const signed char v = g_imports_whole.load(std::memory_order_relaxed);
    return v >= 0 ? v != 0 : imports_whole_decide();
}
// The windows guest bytes [va, va + bytes) touch, each imported on its own if
// it is not: for what the shaders reach through the page table, which needs
// the pages mapped but no one buffer over them.
void import_windows(std::uint64_t va, std::uint64_t bytes);
// The path whose locate() or import_windows() is under way (a vertex buffer,
// a label's write, a copy token...), for the exit report's census of what
// still takes window imports: set for the call's length, nullptr outside one.
extern thread_local constinit const char* t_import_site;
struct ImportSite {
    const char* prev;
    explicit ImportSite(const char* site) : prev(t_import_site) { t_import_site = site; }
    ~ImportSite() { t_import_site = prev; }
    ImportSite(const ImportSite&) = delete;
    ImportSite& operator=(const ImportSite&) = delete;
};
// The census by window's (gpu.cpp, BBHOST_IMPORT_CENSUS=1): why the binding
// whose locate() is under way did not go by its GX buffer's handle - stage 1b's
// result for it (gxvk::Fallback), -1 for none asked - set for the call's length.
extern thread_local constinit int t_import_fall;
struct ImportFall {
    int prev;
    explicit ImportFall(int fall) : prev(t_import_fall) { t_import_fall = fall; }
    ~ImportFall() { t_import_fall = prev; }
    ImportFall(const ImportFall&) = delete;
    ImportFall& operator=(const ImportFall&) = delete;
};
// BBHOST_IMPORT_AUDIT=1 (gpu.cpp): counts the GPU side's resolutions per guest
// mapping - kind 0 locate, 1 a device address, 2 a vertex/index mirror source.
extern const bool g_import_audit;
void import_audit(const GuestMapInfo& mi, int kind);
// BBHOST_IMPORT_AUDIT=1: a guest range the GPU side reads or writes in place,
// by how (the 64 KiB direct-memory pages, summed per kind and per window).
enum ImportUse { kUseBound, kUsePageTable, kUseAddress, kUseMirror, kUseTransfer, kUseIndex, kImportUses };
void audit_range(std::uint64_t va, std::uint64_t bytes, ImportUse use);
// The device address of guest bytes when they lie in one imported mapping,
// else 0 (gpu.cpp).
VkDeviceAddress guest_device_address(std::uint64_t va, std::size_t bytes);
// locate() without the GX buffers' device-local twins: guest memory's import.
Located locate_guest(std::uint64_t va, std::uint64_t bytes);
// GX buffers the GPU writes, as device resources (BBHOST_GX_TWINS=1; gpu.cpp,
// gx twins). twin_locate_locked: [va, va + bytes) inside one - `out` the twin
// (made and filled from guest memory at its first use), `address` its device
// address when asked; false: guest memory serves it. twin_covers_locked: the
// range overlaps a live twin, whose guest bytes are stale - no CPU copy of
// them. twins_release_locked: a reader of guest memory (`why` 0 a page-table
// walk, 1 a texture) reaches them - copied back and let go.
// GX on Vulkan, stage 1 (host/gxvk.h, gxvk_vk.cpp): GX buffers bound by
// handle. gxvk_resolve_locked: where a vertex record's element or an index
// range [va, va + bytes) of the GX buffer whose holder carried `handle` at
// the call lies in that buffer's device-local copy (placed and filled in this
// recording's uploads at its first binding) - gxvk::kFalls with `out` the
// copy's range, else why not (gxvk::Fallback). A vertex record may count on
// past its buffer's end (its V# counts from the buffer's start, its base an
// offset into it): it is bound all the same, out.avail what the copy holds
// from va - the draw reads only its vertices, inside the buffer (the compare
// mode checks that). gxvk_count_locked counts a
// binding's outcome (kFalls: by handle). gxvk_buffers_bind_mode: whether
// draws bind the copies (BBHOST_GXVK_BUFFERS=1) rather than only check them
// beside today's path (2): gxvk_disagree_locked counts what such a check
// found, and retires the entry.
// Where the game keeps them (BBHOST_GXVK_IN_PLACE, gxvk_in_place()) the
// entries' ranges are the imports' own: `out` names the import that holds the
// buffer's memory. An import that goes (gpu.cpp bury_import_locked) sends its
// entries back first - gxvk_import_gone_locked, each placed again at its next
// binding - and stays until no draw the pool committed can name it
// (host/import_linger.h); gxvk_in_place_used_locked: when one of an import's
// entries was last bound (steady ms, a second's precision; 0 none is placed
// there), for the rule that lets idle imports go - a binding by handle asks
// for no import, so nothing else tells it. g_import_tick: that rule's clock,
// steady ms >> kImportTickShift at the last submission.
constexpr unsigned kImportTickShift = 10;
extern std::atomic<std::uint32_t> g_import_tick;
bool gxvk_in_place();
void gxvk_import_gone_locked(VkBuffer import);
std::uint64_t gxvk_in_place_used_locked(VkBuffer import);
// Whether two places are the same bytes of guest memory: the same place in
// one buffer, or the same place in direct memory in two imports.
bool same_guest_place_locked(const Located& a, const Located& b);
bool gxvk_buffers_bind_mode();
int gxvk_resolve_locked(int use, std::uint32_t handle, std::uint64_t holder, std::uint64_t va, std::uint64_t bytes, Located& out);
// Whether the last resolve bound a buffer after its end (its holder released,
// its memory unmapped or reused): the copy holds what the draw recorded
// before the end reads, and guest memory may not any more.
bool gxvk_last_resolve_ended();
void gxvk_count_locked(int use, int result);
enum GxvkDisagree : int {
    gxvk_kCopyVersion,   // today's path finds a copy version over the bytes
    gxvk_kWindow,        // ... the bytes in one of the draw's CPU-written windows
    gxvk_kSnapshot,      // ... the bytes on a page the game rewrites (a snapshot)
    gxvk_kLayout,        // the vertex input planned from the handles is not today's
    gxvk_kGuestChanged,  // the buffer's bytes no longer hash as they did when copied
    gxvk_kDeviceCopy,    // the device copy, read back, is not those bytes
    gxvk_kPastEnd,       // a draw reads a record past its buffer's end (its V# counted from the buffer's start)
    gxvk_kPlace,         // bound where the game keeps it: not where today's path finds the bytes
    gxvk_kDisagrees,
};
void gxvk_disagree_locked(int kind, std::uint32_t handle);
// At a recording's start: retired entries taken back (their ranges free once
// the work recorded with them has run). At a slot's retirement: the compare
// run's read-backs of the copies its uploads made, checked.
void gxvk_begin_recording_locked();
void gxvk_slot_retired_locked(int slot);
std::string gxvk_report();
std::string gxvk_window_report();  // BBHOST_SLOW_DIAG=1: the GX buffers' counts since the last call (gxvk_vk.cpp)
std::string slow_diag_report();    // BBHOST_SLOW_DIAG=1: the draws' placement census since the last call (render.cpp)
bool twins_on();
// BBHOST_RUN_COMMIT: at a run's fork, true when no twin is owed a drop (a
// buffer gone or mapped by the CPU since the last lookup) - the twins' miss
// filter then made current, so the parts' lookups only read. False: the fork
// is refused, and the next draw's lookup drops it in order.
bool twins_settled_locked();
bool import_census_on();  // BBHOST_IMPORT_CENSUS=1: the exit report's census of guest memory in place
// BBHOST_GX_TWINS: 0 off, 1 the buffers shaders write, 2 also those GPU copies
// write; 3 the GPU particles' buffers alone (BBHOST_PARTICLE_TWINS: on a
// discrete GPU unless set); -1 until the device is chosen.
int twins_level();
// The device is chosen: level 3 on a discrete GPU (or BBHOST_PARTICLE_TWINS=1),
// else 0 - unless BBHOST_GX_TWINS set it.
void twins_decide(bool discrete);
// Level 3: a dispatch that counts in GDS binds [va...]: the candidate holding
// va is armed when the next recording begins (twins_arm_wanted_locked, from
// begin_recording_locked), its twin made at that recording's first use.
void twins_want_locked(std::uint64_t va);
void twins_arm_wanted_locked();
bool twin_locate_locked(std::uint64_t va, std::uint64_t bytes, Located& out, VkDeviceAddress* address = nullptr);
bool twin_covers_locked(std::uint64_t va, std::uint64_t bytes);
// The live twins' shape: moves whenever one is made or let go (twin_covers_locked's answers can change only then).
std::uint64_t twins_shape_locked();
bool twin_candidate_holds(std::uint64_t va, std::uint64_t bytes);  // a twin holds it, or will at its first binding
bool twin_holds_live_locked(std::uint64_t va, std::uint64_t bytes);  // inside a live twin: its stores leave guest memory as it was
// Stage 4b.3a(i): the live twin holding [va, +bytes) whole, its place in `out` - none made, none let go.
bool twin_live_holding_locked(std::uint64_t va, std::uint64_t bytes, Located& out);
// The CPU writes [va, +bytes) in guest memory (`what`: how): where a live twin stands for it, the GPU reads the twin's
// older bytes. The game does this to no buffer known to have a twin; counted in the twins' report, the first 16 logged.
void twin_missed_write_locked(std::uint64_t va, std::uint64_t bytes, const char* what);
// Runs across a candidate's edge - or a home's (`homes`: asked too; false, the caller asked them itself).
bool twin_candidate_straddles(std::uint64_t va, std::uint64_t bytes, bool homes = true);
void twin_note_import_near_locked(std::uint64_t va, std::uint64_t bytes, const char* site);  // logs a few imports over a candidate's kind
// A GPU copy (a copy token, a copy version) about to write [dst, dst + bytes):
// with BBHOST_GX_TWINS=2 the GX buffer it lies in becomes a candidate.
void twin_note_copy_target_locked(std::uint64_t dst, std::uint64_t bytes);
// A counter about to be copied into [dst, dst + bytes), or a count written
// there (indirect arguments: CopyStructureCount, a reset), at levels 1 and 3:
// the GX buffer it lies in has a twin from the next recording on, if it is
// one GX's CPU side never maps (usage default).
void twin_want_count_target_locked(std::uint64_t dst, std::uint64_t bytes);
void twins_release_locked(std::uint64_t va, std::uint64_t bytes, int why);
// [va, va + bytes) is read by the CPU (an occlusion block): twins over it are
// copied back and let go, and candidates over it let go before they are made.
void twins_keep_in_guest_locked(std::uint64_t va, std::uint64_t bytes);
// `allocated`: what the buffer's allocation took (0: not known), which holds the counter word past a buffer's records.
void twins_buffer_made(std::uint64_t memory, std::uint64_t bytes, std::uint8_t usage, std::uint8_t bind, std::uint64_t gen, std::uint64_t allocated);
void twins_buffer_mapped_own(std::uint64_t memory, std::uint64_t gen);
void twins_buffer_gone(std::uint64_t memory, std::uint64_t gen);
std::string twins_report();
// The buffer shadow's command buffer for this recording's uploads, run before
// the recording's own work (buffer_shadow.cpp upload_cmd_locked).
VkCommandBuffer shadow_upload_cmd_locked();
// The `bytes` of guest memory at `va` into upload staging at `dst`, which this
// recording's upload commands copy from: in pieces on the page copies' threads
// while the command processor records on, all of it there before the recording
// is submitted (shadow_end_uploads_locked). The memory keeps its bytes until
// then.
void shadow_staged_copy_locked(void* dst, std::uint64_t va, std::size_t bytes);
// The recording's upload commands when they are open (begun by a copy into the mirrors, a twin's or a home's fill),
// else null: staged_rings_submit_locked's copies join them.
VkCommandBuffer shadow_upload_open_locked();
// A depth target's Z plane into an R32_SFLOAT colour image (STORAGE usage,
// GENERAL layout, both) as one compute pass (depth_copy.cpp); false when it
// could not be recorded and the caller copies through a buffer instead.
bool depth_copy_available_locked();
// `depth_layout`: the layout the depth image is in (rt_set_layout_locked), which its sampled descriptor names.
bool depth_copy_record_locked(VkImage depth, VkFormat depth_format, VkImage dst, std::uint32_t width, std::uint32_t height,
                              VkImageLayout depth_layout = VK_IMAGE_LAYOUT_GENERAL);
// buffer_shadow.cpp: a device-local copy of [va, va+bytes) for reading as
// vertex or index data, into `loc`, when one is valid or can be made so now
// (the copy runs in shadow_end_uploads_locked's buffer, ahead of this
// recording); `loc` keeps the import otherwise. A write over a range makes the
// next read copy it again, or - written by the GPU - bind it from the import.
bool buffer_shadow_on();  // BBHOST_BUFFER_SHADOW, else on except on an integrated GPU or with tight memory
// The lite path instead, on an integrated GPU with room (BBHOST_SHADOW_LITE):
// no mirrors, and vertex data a Map handed out lately copied as its draws record.
bool shadow_lite_on();
// BBHOST_RUN_BATCH: the draw draw_impl is resolving (its number on this
// thread, 0 outside one): the lite path drains GX's notices once for it, at
// its first vertex record, instead of at each.
extern thread_local constinit std::uint64_t t_lite_draw;
// BBHOST_RUN_COMMIT: GX's Map notices drained once for a run's parts at its
// fork (the lite shadow's drain, which its draws then skip).
void shadow_lite_drain_locked();
// And GX's texture notices (textures.cpp), which refresh_surface_locked drains
// in order and a run part's draw does not.
void textures_drain_gx_writes_locked();
// BBHOST_RUN_COMMIT=compare: the ring vertex records are copied into as their
// draws record (its places differ between two commits of one draw).
VkBuffer shadow_snap_buffer();

// BBHOST_DRAW_CONTEXT=chunks (docs/list-resolve.md, committing per run, step
// 1): a draw takes its rings' space from chunks a context owns, the way a
// worker committing part of a run will - the GX ring's tables (gx_ring_place),
// the constant-buffer copies' ring with its snapshot memo
// (resolve_stage_buffers) and the vertex copies' ring (buffer_shadow.cpp
// snap_copy_locked) - each chunk taken from its ring as that ring's own
// allocation would take it, and dropped when the recording it was taken for is
// submitted. Off (the default) nothing goes through one.
struct DrawCtx {
    std::uint64_t flushes = ~0ull;             // the recording (g.flushes) the chunks were taken for
    std::uint64_t gx_next = 0, gx_end = 0;     // the GX ring's chunk: addresses
    VkDeviceSize cb_next = 0, cb_end = 0;      // the constant-buffer copies' ring's chunk: offsets
    VkDeviceSize snap_next = 0, snap_end = 0;  // the vertex copies' ring's chunk
    // Staged rings (host/staged_rings.h): what this context's draws wrote of the two rings in the recording, folded into
    // the rings' own at its submission (staged_rings_submit_locked) - written by the context's thread alone.
    staged_rings::Spans cb_spans, snap_spans;
    // The constant-buffer snapshots this context made in the recording: a
    // buffer snapshotted again binds its copy (resolve_stage_buffers' memo).
    struct CbMemo {
        std::uint64_t base = 0, bytes = 0, at = 0, serial = ~0ull, lap = 0;
    };
    static constexpr std::size_t kCbMemo = 256;
    CbMemo cb_memo[kCbMemo];
    CbMemo& cb_memo_for(std::uint64_t base) { return cb_memo[((base >> 4) ^ (base >> 14)) & (kCbMemo - 1)]; }
    // A new recording: the chunks are its predecessor's.
    void take_recording(std::uint64_t now) {
        if (flushes == now) return;
        flushes = now;
        gx_next = gx_end = 0;
        cb_next = cb_end = 0;
        snap_next = snap_end = 0;
    }
};
// A thread's context, made once and kept (never freed: the submission reads
// every context's spans, whichever thread made it).
DrawCtx* draw_ctx_make();
// The context draw_impl allocates through (null outside one, and with the
// switch off).
extern thread_local constinit DrawCtx* t_draw_ctx;
inline DrawCtx* draw_ctx() { return list_resolve::g_draw_ctx || list_resolve::parts() ? t_draw_ctx : nullptr; }
// BBHOST_RUN_COMMIT=compare (render.cpp run_commit): what a draw resolved -
// what it binds and draws - as it would be the same committed in a part or in
// order: what lives in the rings it copies into (whose places differ) by the
// guest memory it came from, and its params blocks with their ring addresses
// left out. Filled as draw_impl records the draw.
struct RunDigest {
    bool done = false;  // it reached its draw call
    std::uint64_t pipeline = 0;  // its pipeline's key (draw_impl): the fallback, its lean variant and a relink alike
    VkDescriptorSet sets[2] = {};
    VkViewport vp{};
    VkRect2D sc{};
    float bounds[2] = {};
    std::uint32_t stencil[6] = {};
    float blend[4] = {};
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VkDeviceSize index_offset = 0;
    std::uint32_t index_type = 0;
    std::uint32_t call_kind = 0, count = 0, instances = 0;
    std::int32_t vertex_offset = 0;
    std::uint64_t vertex = 0;      // its vertex input: each binding's guest address and stride
    std::uint64_t params[2] = {};  // each stage's params block
    std::uint64_t buffers = 0;     // its constant buffers: each binding's guest base, size and outcome
    // The splice compare's pipeline, vertex input and params, with where copies lie left out. A commit's copies of
    // vertex records (BBHOST_GXVK_LISTS_VERTEX: the pool's arena) and its draw in order's (the snapshot ring, a staged
    // copy) lie apart by construction, and where they lie decides which attributes share a binding at which offset
    // (plan_vertex_input's bind) and which elements may arrive packed (pack_vertex_input: the address's alignment) - so
    // the pipeline's key with the vertex input as its elements, unpacked, and each attribute's location and stride; each
    // attribute's location, stride and the guest address its element reads, and where it reads it but in such a copy;
    // the params with the vertex formats' packing left out. (The copies' bytes: BBHOST_GXVK_LISTS_VERTEX=2.)
    std::uint64_t pipeline_unplaced = 0, vertex_unplaced = 0, params_unplaced[2] = {};
    std::uint64_t first[6][3] = {};  // the first bindings' (base, size, outcome), for the log
    std::uint32_t nbuffers = 0;
    std::uint32_t user[2][16] = {};  // each stage's user data as its params block had it, for the log
    // For the log of a draw whose params differ (run_compare_join_locked): each
    // stage's params block as its digest hashed it (GX-ring pointer pairs and
    // ring-bound buffers' biases cleared), what stood for those biases (the
    // copy's guest base, ~0 for a bias pointing elsewhere, 0 for none), and
    // what names the draw.
    gcn::StageParams pm[2] = {};
    std::uint64_t ring_base[2][16] = {};
    std::uint64_t ring_bytes[2][16] = {};  // and the copy's size
    bool part_first = false;  // a part's draw whose part had bound nothing yet (t_part_recorded empty)
    std::uint64_t flip = 0;   // the flip it was committed at
    char name[48] = {};       // its pipeline's name (its programs' ids)
    char vi[160] = {};        // its vertex input as text (bindings, attributes, served), for the log of a difference
    // The table and user-data read masks each stage built its user data with
    // (BBHOST_GX_SKIP_TABLES: its lean variant's, ~0 while that is not known):
    // the splice compare tells a mask that arrived between the pool's commit
    // and the draw in order from a difference (splice_compare_locked).
    std::uint32_t masks[2][2] = {{~0u, ~0u}, {~0u, ~0u}};
    bool user_skipped[2] = {false, false};  // and whether it built none of a stage's user data (its lean variant reads none)
};
extern thread_local constinit RunDigest t_run_digest;  // the drawing thread's last draw's
// The flip of the world's first frame (host_gpu_world_reached), 0 before it: the
// compare's log counts its draws' flips from there.
std::uint64_t world_first_flip();

// BBHOST_RUN_COMMIT=on (render.cpp run_commit): a draw of a forked run - one
// a run worker (or the command processor, in its own part) commits off the
// order, or one the command processor commits in order at the join after a
// part stopped before it - and what the fork reserved for it. Null outside one.
// A draw in a part (`part`) takes its params slots from its own reservation and
// fills its own packet, and stops - before any shared side effect - wherever
// draw_impl would change what other draws share; the command processor then
// commits it and the rest of its part itself, in order, at the join.
struct RunDraw {
    std::uint32_t params_next = 0, params_end = 0;  // the params slots reserved for it (alloc_params_slot_locked)
    std::uint64_t packet = 0;                        // its packet's number (DrawCmds::start_reserved)
    std::uint64_t record = 0;                        // its draw record's number (g_draw_recs), with records on
    bool part = false;                               // committed in a part, off the order
    bool started = false;                            // its packet was started (a draw that ends before has none)
    int stop = -1;                                   // why a part stopped at it (render.cpp RunStop), -1: it did not
    int part_index = 0;                              // its part (the join's per-part notes)
    std::uint32_t effects = 0;                       // committed in order: the stops a part would have met in it (bit RunStop)
    bool fresh_packet = false;                       // compare mode's commit in order: a packet of its own, not the reserved one
    RunDigest digest;                                // compare mode: what it resolved in its part
    // What its commit leaves for the join to add where the draws share it: the
    // pipeline it bound (its draw counts) and the vertex-shader census.
    void* drew = nullptr;
    bool drew_gx = false;
    const std::string* vs_other = nullptr;
    int vs_other_why = 0;
    // Stage 4b.1b: a draw a pool thread commits ahead of the command
    // processor (render.cpp lists_commit) - `part` too, with what its list mode
    // changes: its params blocks kept as contents (alloc_params_slot_locked),
    // its packet the token slot's list packet, and what only the walk's place
    // answers (the pass, the hazards, the owed clears, the refreshes) noted
    // for the splice rather than read. Null outside one.
    struct ListNotes* list = nullptr;
};
// Stage 4b.1b: the params blocks a list-mode draw keeps (alloc_params_slot_locked
// fills them; the splice copies them into slots of the recording it lands in).
struct ListParams {
    std::uint32_t n = 0;
    gcn::StageParams p[2];
};
// Stage 4b.1b: what a list-mode draw notes for its splice - what in order it
// would have read at its place in the walk: the pass it draws in (its key),
// the images it samples (the owed clears), the
// texture views it binds by id (their refresh in the recording it lands in),
// and the cached sets it binds (still the cache's at the splice).
struct ListNotes {
    static constexpr std::uint32_t kMost = 32;
    ListParams params;
    std::uint64_t pass_key = 0;
    std::uint32_t nsampled = 0;
    std::uint64_t sampled[kMost] = {};
    std::uint32_t nviews = 0;
    std::uint32_t view_id[kMost] = {};
    std::uint8_t view_flags[kMost] = {};
    VkImageView view[kMost] = {};
    // Stage 4b.2: each view's T# words, for its splice to resolve it again as the
    // draw in order would when its entry went stale (the view epoch moves with
    // every view or image let go anywhere).
    std::uint32_t view_words[kMost][8] = {};
    std::uint32_t view_target = 0;    // bit k: view k is a render target's (no texture surface): it may be a managed depth view
    std::uint32_t nhomes = 0;
    std::uint32_t home[kMost] = {};   // constant buffers' homes it binds by handle (none with a copy pending)
    // The homes whose bytes said which of its mesh's triangles are left out, with the numbers those bytes had (host/draw_runs.h):
    // where one has another at the splice, the draw is drawn whole.
    std::uint32_t ncut_homes = 0;
    draw_runs::Cut::Home cut_home[draw_runs::kMostHomes] = {};
    std::uint32_t nsegs = 0;
    std::uint32_t seg[6] = {};        // the list arena's segments its constant-buffer (and S5: vertex) copies went into
    std::uint64_t seg_lap[6] = {};
    std::uint64_t seg_end[6] = {};    // how far into each its copies (and the earlier ones it binds) reach (staged rings)
    std::uint64_t arena_bytes = 0;    // the bytes of its own copies there (the staged rings' report: what spliced commits read)
    std::uint32_t ngx = 0;
    std::uint32_t gx_seg[2] = {};     // the GX tables ring's pool-arena segments its tables went into (host/gx_tables_ring.h)
    std::uint64_t gx_lap[2] = {};
    std::uint64_t packet_index = 0;  // its token slot's list packet (recorder_list_packet)
    std::uint64_t call_flip = 0;     // its GX call's flip (the list arena's copies are shared within one)
    std::uint32_t call_frame = 0;    // the game's frame of its GX call (GxDrawObjects::call_frame: which of two views that take turns)
    frame_rules::Rules rules;        // what it was made by beside its records: the same at its place, or it is drawn in order
    std::uint64_t set_key[2] = {};
    VkDescriptorSet set[2] = {};
    std::uint64_t set_serial[2] = {};  // stage 4b.2: the cached sets' making (a segment binds the very set)
    // Stage 4b.2: its pass's attachments' formats as begin_pass makes the pass
    // (colour slots up to the last bound, a gap UNDEFINED; depth and stencil),
    // for a segment's members, which share them (`formats_ok`: noted).
    std::uint32_t ncolor = 0;
    VkFormat color_fmt[8] = {};
    VkFormat depth_fmt = VK_FORMAT_UNDEFINED, stencil_fmt = VK_FORMAT_UNDEFINED;
    bool formats_ok = false;
    // S5: vertex records copied from GX's upload heap, under 1d.1's guards
    // (gxvk::heap_snap_known): spliced only while none has tripped. With a
    // compare on, the copies' first ranges and their bytes' hashes, which the
    // draw in order checks against the guest bytes it reads (vbytes_*).
    bool heap = false;
    std::uint32_t nvbytes = 0;
    std::uint64_t vbytes_va[4] = {}, vbytes_len[4] = {}, vbytes_hash[4] = {};
    // Vertex data as recorded (host/vertex_recorded.h): a dynamic buffer's vertex records or indices, whose bytes are
    // what the copy-backs before the draw in stream order made them - known only to the command processor at the
    // draw's place - reserved in the list arena at the commit and copied there at the splice (a GPU write over them
    // still to land then: drawn in order).
    struct Fill {
        std::uint64_t va, bytes, at;  // guest [va, va + bytes) into the arena's ring at `at`
    };
    static constexpr std::uint32_t kFills = 4;
    std::uint32_t nfills = 0;
    Fill fill[kFills] = {};
    // What the frame a draw is in has to say to it, or takes from it, at its place there: the upscaler's sub-pixel offset,
    // its notes of the camera and of the velocity map, the reflections' pass. A pool's draw is recorded while the command
    // processor is often still in the frame before, so it does none of that itself: its splice does (render.cpp
    // frame_place_ok_locked, frame_place_note_locked).
    struct Place {
        bool any = false;          // one of those below
        bool offset = false;       // the upscaler's offset moves it: by (dx, dy) as it was recorded, (0, 0) with none running
        bool viewport = false;     // `vp` is the G-buffer's viewport, the offset in it
        bool reflections = false;  // bbhost's own reflections are on: their pass may be due before it
        int velo = 0;              // a pass of the velocity map (upscale_velo_note_locked's kind) into the target at velo_base
        float dx = 0.0f, dy = 0.0f;
        float velo_k[2] = {};
        std::uint64_t velo_base = 0;
        std::uint64_t camera = 0, camera_bytes = 0;  // the camera's view block it reads
        std::uint64_t moving = 0;               // a velocity draw's index buffer, not known yet as a moving mesh's: its splice notes it
        std::uint64_t still = 0, still_at = 0;  // a G-buffer draw's, not known as one when there were `still_at` of them (host/moving_meshes.h)
        VkViewport vp = {};
        void clear() {
            any = offset = viewport = reflections = false;
            velo = 0;
            camera = moving = still = 0;
        }
    } place;
    bool full = false;  // more to note than fits: not committed
    void clear() {
        params.n = 0;
        pass_key = 0;
        ncolor = 0;
        depth_fmt = stencil_fmt = VK_FORMAT_UNDEFINED;
        formats_ok = false;
        heap = false;
        nvbytes = 0;
        nfills = 0;
        nsampled = nviews = 0;
        view_target = 0;
        set_key[0] = set_key[1] = 0;
        set[0] = set[1] = VK_NULL_HANDLE;
        nhomes = nsegs = ngx = 0;
        ncut_homes = 0;
        arena_bytes = 0;
        place.clear();
        full = false;
    }
    bool note_fill(std::uint64_t va, std::uint64_t bytes, std::uint64_t at) {
        if (nfills == kFills) return false;
        fill[nfills++] = {va, bytes, at};
        return true;
    }
    void note_vbytes(std::uint64_t va, std::uint64_t len, std::uint64_t hash) {
        if (nvbytes < 4) {
            vbytes_va[nvbytes] = va;
            vbytes_len[nvbytes] = len;
            vbytes_hash[nvbytes++] = hash;
        }
    }
    // A copy in the list arena's segment `s` (lap `lap`) reaching `end` in it bound: the segment noted, its end kept.
    void note_seg(std::uint32_t s, std::uint64_t lap, std::uint64_t end) {
        for (std::uint32_t k = 0; k < nsegs; ++k) {
            if (seg[k] == s && seg_lap[k] == lap) {
                if (end > seg_end[k]) seg_end[k] = end;
                return;
            }
        }
        if (nsegs == 6) {
            full = true;
            return;
        }
        seg[nsegs] = s;
        seg_lap[nsegs] = lap;
        seg_end[nsegs++] = end;
    }
    void note_gx(std::uint32_t s, std::uint64_t lap) {
        for (std::uint32_t k = 0; k < ngx; ++k) {
            if (gx_seg[k] == s && gx_lap[k] == lap) return;
        }
        if (ngx < 2) {
            gx_seg[ngx] = s;
            gx_lap[ngx++] = lap;
        } else {
            full = true;
        }
    }
    void note_home(std::uint32_t handle) {
        for (std::uint32_t k = 0; k < nhomes; ++k) {
            if (home[k] == handle) return;
        }
        if (nhomes < kMost) home[nhomes++] = handle;
        else full = true;
    }
    void note_sampled(std::uint64_t base) {
        for (std::uint32_t k = 0; k < nsampled; ++k) {
            if (sampled[k] == base) return;
        }
        if (nsampled < kMost) sampled[nsampled++] = base;
        else full = true;
    }
    void note_view(std::uint32_t id, std::uint8_t flags, VkImageView v, bool target = true, const std::uint32_t* w = nullptr) {
        for (std::uint32_t k = 0; k < nviews; ++k) {
            if (view_id[k] == id && view_flags[k] == flags) return;
        }
        if (nviews < kMost) {
            if (target) view_target |= 1u << nviews;
            view_id[nviews] = id;
            view[nviews] = v;
            if (w) {
                for (int i = 0; i < 8; ++i) view_words[nviews][i] = w[i];
            } else {
                view_words[nviews][0] = 0;
                view_words[nviews][1] = 0;  // (none: no resolution again)
            }
            view_flags[nviews++] = flags;
        } else {
            full = true;
        }
    }
};
extern thread_local constinit RunDraw* t_run_draw;
// The most parts a run is split into: the command processor's and a run
// worker's each (BBHOST_RUN_COMMIT_THREADS, at most 16).
constexpr int kRunMostParts = 17;
// Why a run part stopped at a draw (RunDraw::stop): where draw_impl would
// have changed what other draws share, or done something in its order.
enum RunStop : int {
    kRunStopParams,     // more params slots than reserved for it
    kRunStopTargets,    // its targets' inputs differ from the run's first draw's
    kRunStopTables,     // the page tables to rebuild, particle arguments to make, a table outside GX's ring to read
    kRunStopProgram,    // a program, fetch shader, translation or stage plan not made yet, or a lazy field unset
    kRunStopPipeline,   // its pipeline not made, still building, or a variant to queue or create
    kRunStopImages,     // a texture view or sampler not made yet, a region copy
    kRunStopBuffers,    // a constant buffer read through the page table, a vertex record in no import
    kRunStopRefresh,    // a texture not kept fresh in this recording yet (its refresh, maybe an upload)
    kRunStopStore,      // a binding the shader stores to
    kRunStopRing,       // a copy ring's chunk past its lap's segments (a wrap, or a segment whose recording is running)
    kRunStopSets,       // a descriptor set the cache does not hold, or a bindless slot to take
    kRunStopOrder,      // copies to put in place, owed clears, a hazard's barrier, a query, a pass to change
    kRunStopIndex,      // its indices not where the mirrors or the imports already hold them
    kRunStopMirror,     // a mirror's page to copy, its window or the mirror to make, a GX buffer's copy to place, a record to stage
    kRunStopRare,       // anything else off the common path (a table rebuild, a census, a first bind)
    kRunStops
};
// In a run part's draw: stops it for `why` and says so. In a forked run's
// draw committed in order: notes `why` among its effects (what a part would
// have stopped at) and goes on. Outside both: false.
inline bool run_part_stop(int why) {
    if (gxvk_lists::census()) gxvk_lists::t_effects |= 1u << why;  // stage 4's census: what the draw needed in order
    if (!list_resolve::parts()) return false;  // (no thread-local read with it off)
    RunDraw* const r = t_run_draw;
    if (!r) return false;
    if (!r->part) {
        r->effects |= 1u << why;
        return false;
    }
    if (r->stop < 0) r->stop = why;
    return true;
}
// The stops whose work, done in order, changes what no other draw is answered:
// a cache filled (programs, translations, plans, input layouts), a texture
// refreshed (only draws that sample it, which stop there too, read what it
// uploads), a copy ring's segment waited for, a params slot past the
// reservation, a copy into device memory made before the recording's draws
// (a mirror's page, a GX buffer's copy: a draw that reads it stops there too).
// After one of those the run's later parts stand.
constexpr std::uint32_t kRunLocalStops =
    1u << kRunStopParams | 1u << kRunStopProgram | 1u << kRunStopRefresh | 1u << kRunStopRing | 1u << kRunStopMirror;
inline bool run_part() {
    if (!list_resolve::parts()) return false;
    const RunDraw* const r = t_run_draw;
    return r && r->part;
}
// The 'buffers' stops by where they are met (BBHOST_GXVK_LISTS_TIMES counts a
// list-mode draw's first by its site): a constant buffer neither a home, in
// GX's upload heap nor a known heap snapshot; one realigned or not snapshotted
// for the list arena; one read through the page table; a vertex record in no
// import; a twin candidate's range; the vertex copies' ring in host memory.
enum BuffersStop : int { kBsCbLookups, kBsCbArena, kBsCbPageTable, kBsVertexNoImport, kBsTwin, kBsSnapRing, kBuffersStops };
extern thread_local constinit int t_buffers_stop;
inline bool run_part_stop_buffers(int site) {
    if (list_resolve::parts()) {
        if (const RunDraw* const r = t_run_draw; r && r->part && r->stop < 0) t_buffers_stop = site;
    }
    return run_part_stop(kRunStopBuffers);
}
// A run part's draw that has stopped (its first stop kept).
inline bool run_part_stopped() {
    if (!list_resolve::parts()) return false;
    const RunDraw* const r = t_run_draw;
    return r && r->part && r->stop >= 0;
}
// The copy rings' chunks a run part's draws take (the constant buffers' in
// render.cpp resolve_stage_buffers, the vertex records' in buffer_shadow.cpp
// snap_ring_take_locked) are taken under this lock, and only inside the
// segments the ring's lap already holds for the open recording: a wrap round
// the ring or a new segment, which may wait for the GPU, stops the draw.
extern HostLock g_part_ring_mu;
// Whether the shadow reads told pages in place (BBHOST_SHADOW_IN_PLACE and,
// with window imports, BBHOST_SHADOW_IN_PLACE_WINDOWS): only once the device
// is made, which it is decided by.
bool shadow_in_place_on();
void shadow_locate_locked(std::uint64_t va, std::uint64_t bytes, Located& loc);
// Why the last shadow_locate_locked on this thread left its range where it
// was, or that a mirror serves it (BBHOST_VB_RACE's census and lines).
enum : std::uint8_t {
    kLocNotAsked = 0,  // the shadow off, or not asked
    kLocTwin,          // a GX buffer's device-local twin holds it
    kLocNoMirror,      // in no chunk with a mirror
    kLocInPlace,       // read in place on purpose: told pages (BBHOST_SHADOW_IN_PLACE)
    kLocCrossing,      // across two mirror windows
    kLocServed,        // a mirror serves it
    kLocHost,          // a page in host memory for good, or one the GPU writes in this recording
    kLocRoom,          // no room in the mirrors' share for now
    kLocWindow,        // its mirror window is not made
    kLocNoImport,      // no import to copy it from (whole imports)
    kLocGpuPending,    // a GPU write still to land on a page to copy (window imports)
    kLocNoCopy,        // no upload commands or staging for the copy
    kLocKnown,         // not the mirrors' to say: a middleware's bytes copied as known memory (BBHOST_VB_RACE's census)
    kLocWhys
};
std::uint8_t shadow_locate_why();
// Counts a range bound in place that shadow_locate_locked was not asked
// about again (plan_vertex_input: its mirror question answered kLocInPlace
// for the same range in the same draw).
void shadow_count_placed_bind();
// GX's hand-outs over [va]: bit k when a hand-out of kind k was ever over
// its 4 KiB page - 0 Maps' renamed copies, 1 the upload pool's blocks, 2 ring
// allocations, 3 YEBIS's renames (1-3 with BBHOST_RESOURCE_CENSUS=1) - and
// bit 4 while a renamed copy over its 64 KiB page is outstanding.
unsigned shadow_hand_kinds_locked(std::uint64_t va);
// The same without a host location first: true, `out` the mirror, when the
// mirrors serve [va, va+bytes) whole (copying what they must); false when it
// is read from host memory (an import). Window imports bind meshes this way,
// so their memory needs no import (its copies come through staging).
bool shadow_mirror_locked(std::uint64_t va, std::uint64_t bytes, Located& out);
// A copy of [va, va+bytes) - `loc`, its import, which the mirrors keep in host
// memory - made for one draw in device memory, in the same uploads; `loc`
// becomes the copy. False, `loc` unchanged, for a range past 1 MiB, one the
// GPU writes earlier in this recording, or no room left in the staging chunks.
bool shadow_stage_locked(std::uint64_t va, std::uint64_t bytes, Located& loc);
// The bytes [va, va+bytes) of a page the game keeps rewriting, copied on the
// CPU as the draw records into a ring the GPU reads; `loc` becomes the copy.
// False, `loc` unchanged, for a range on no dynamic page, past 1 MiB, or one a
// GPU write is still to land on (BBHOST_VERTEX_SNAPSHOT).
bool shadow_snapshot_locked(std::uint64_t va, std::uint64_t bytes, Located& loc);
// Stage 7 (host/mw_native.h): the same copy for memory whose answers are known (a middleware draw's bytes, final at
// its call and kept until it has run): no question asked of the shadow, the twins or the GPU's pending writes.
// `index`: an index range's, on a 256-byte line (a vertex record's on its own low byte).
bool shadow_snapshot_known_locked(std::uint64_t va, std::uint64_t bytes, Located& loc, bool index = false);
// `bytes` of host memory at `src` copied into the same ring now, for the draw
// recording (a ring in host memory read in place) - the bytes of guest memory
// at `va` once, placed on its low byte; `loc` becomes the copy. False, `loc`
// unchanged, past 1 MiB or with no room.
bool shadow_copy_bytes_locked(const void* src, std::uint64_t bytes, Located& loc, std::uint64_t va);
// Vertex and index data copied as recorded (host/vertex_recorded.h): on every device once the device is made (the
// rings it copies into are the device's).
bool vertex_recorded_on();
// Why a range the switch would copy was left to the old path.
enum : int { kRecTooLong, kRecRingFull, kRecGpuWrite, kRecTwin, kRecUnmapped, kRecRunPart, kRecHeap, kRecVersion, kRecWhys };
// [va, va+bytes) of class `cls` (vtx_recorded::Class) - a vertex record's or (`index`) an index range's bytes the draw
// reads - copied into the snapshot ring for the draw recording now: no page question, never staged per draw (a ring in
// host memory is read across the bus). `loc` becomes the copy. False (counted by why) past 1 MiB, with the ring full of
// the open recording's copies, a dynamic buffer's range a GPU write or a copy version over it is still to land on, or a
// run part's.
bool shadow_copy_recorded_locked(int cls, bool index, std::uint64_t va, std::uint64_t bytes, Located& loc);
void shadow_recorded_fell_locked(int cls, int why);
// The host's pointer for guest [va, va+bytes): the direct memory's mirror mapping while the copy-back watch may hold the
// guest's views closed (core/access_watch.h), else the address.
const std::uint8_t* recorded_source(std::uint64_t va, std::uint64_t bytes);
extern thread_local const char* t_draw_pipeline;  // the draw being resolved (render.cpp), for lines that name it
// A dynamic buffer's [va, va+bytes) left to a draw that reads it in place (its copy refused): a copy-back into it waits
// for the GPU (the old path's copy) until the recording's submission has run.
// A dynamic buffer's [va, va+bytes) the GPU reads in place in the recording under way: copy-backs into it are left to the
// GPU until that recording has run. `why`: vtx_recorded::InPlaceWhy, for the counts and the first few named.
void recorded_read_in_place_locked(std::uint64_t va, std::uint64_t bytes, int why);
bool recorded_read_pending_locked(std::uint64_t va, std::uint64_t bytes);
bool shadow_snap_in_host_memory();
// A copy-back the command processor made: copies of dynamic buffers made before it are not bound again (buffer_shadow.cpp).
void recorded_copyback_made_locked();
// A Map handed out a dynamic buffer's own memory (any thread, no lock): the same.
void recorded_own_mapped();
std::string recorded_report_locked();
// The copy-backs by what made them (gpu.cpp), and the old path's vertex records and index ranges by what holds their
// bytes and how they were served (render.cpp): report lines.
std::string copyback_report_locked();
// A copy-back (GX's map resolve) as the command processor walks its token: true when made here (host/vertex_recorded.h),
// from `captured` (the bytes captured at the resolve) or else the source; false: the old path's copy version or GPU copy.
// `dst_class`: host_gpu_copy_back's (0: GX's registry asked now).
bool copyback_recorded_locked(std::uint64_t dst, std::uint64_t src, std::uint64_t bytes, const void* captured, std::uint8_t dst_class = 0);
// An access watch window (core/access_watch.h) over [va, va+bytes) in every view of the direct memory, from now until
// the labels of the submission recording now are about to land; `key` names the buffer (0: none to name).
void watch_window_open_locked(std::uint64_t va, std::uint64_t bytes, std::uint64_t key);
const std::uint8_t* shadow_snap_map();
std::string vertex_owner_report_locked();
// Whether shadow_snapshot_locked may copy any of [va, va+bytes) - a page of it
// the game rewrites, or a range this cannot tell cheaply - before the caller
// works out how much of it a draw reads.
bool shadow_snapshot_maybe_locked(std::uint64_t va, std::uint64_t bytes);
// A vertex record's or an index range's bytes in no guest-memory import (its
// import failed, or none holds it whole): `out` a copy of them - the mirrors'
// pages copied through staging, else the `read_bytes` the draw reads copied as
// it records into the snapshot ring - so a failed import costs speed, not the
// picture (host/import_fallback.h; BBHOST_IMPORT_COPY=0 leaves such a range).
// Returns the import_fallback::Choice made; import_fallback::served says
// whether `out` holds the range. And its counts, for the imports' exit line.
int shadow_import_fallback_locked(std::uint64_t va, std::uint64_t bytes, std::uint64_t read_bytes, Located& out, bool index);
std::string shadow_import_fallback_report();
// What the pages of [va, va+bytes) are to the buffer shadow now, the least
// placeable page deciding (BBHOST_VB_RACE=2's census): read in place, told
// and never handed out (what in place reads; mirrored), under renamed copies
// GX hands out, write-watched, rewritten (host memory for good), not tracked.
enum : int { kPlaceNone = 0, kPlacePlaced, kPlaceTold, kPlaceHanded, kPlaceWatched, kPlaceDynamic, kPlaceUntracked, kPlaceClasses };
int shadow_place_class_locked(std::uint64_t va, std::uint64_t bytes);
void shadow_written_locked(std::uint64_t va, std::uint64_t bytes, bool by_gpu);
// BBHOST_INDIRECT_STATS=1: an indirect dispatch (kind 0) or draw (1, 2
// indexed) recorded now, whose arguments are read once its submission is
// done - the counts GPU work wrote there (the particles' counter copies). Once
// a second the log says what they held. `counting`: a dispatch whose program
// counts in GDS.
void note_indirect_locked(std::uint64_t args_va, int kind, bool counting);
// ... at a submission's end: those a device-local twin holds copied back into guest memory, for that read.
void indirect_stats_submit_locked();
// indirect_clamp.cpp: an indirect dispatch's arguments (src at src_offset,
// guest `va`) copied into a ring slot and checked on the GPU in stream order,
// a count past 65,535 groups a dimension zeroed; the dispatch then reads
// buffer/offset. False when the check is off (BBHOST_INDIRECT_GUARD=0) or
// unavailable: read the arguments in place. `name`: the program, logged once
// if it is ever clamped (when its submission is done).
bool indirect_clamp_locked(VkBuffer src, VkDeviceSize src_offset, std::uint64_t va, const std::string& name, VkBuffer& buffer,
                           VkDeviceSize& offset);
void indirect_clamp_retired_locked(std::uint64_t serial);
std::string indirect_clamp_report();
// How the GPU particles are drawn on this device (host/particle_path.h). Once the device is known (init_locked).
ParticlePath particle_path();
// render.cpp: the submission `serial` is done: the particles' argument lists
// its passes read may be written again.
void particle_args_retired_locked(std::uint64_t serial);
// render.cpp: makes that pass's pipeline, layout and buffers (init_locked,
// before a pipeline worker runs).
void particle_args_at_start_locked();
// render.cpp: after a dispatch (and its barrier) the particles' draws'
// arguments are stale: the next draw writes them from the game's for
// their live counts (particle_args_before_draw_locked; with
// BBHOST_GX_PARTICLE_ARGS=each, written here).
void particle_args_after_dispatch_locked();
void particle_args_before_draw_locked();
// Diagnostic: describes what the mirror holds for a range and whether a page it
// is still serving has been written since this recording's check of it.
void shadow_probe_locked(std::uint64_t va, std::uint64_t bytes, char* out, std::size_t n);
VkCommandBuffer shadow_end_uploads_locked();
// The sparse page binds this recording's copies need, issued on the queue
// (vkQueueBindSparse); returns the semaphore the submission must wait on - a
// timeline until it has `value`, or (0) a binary one - or VK_NULL_HANDLE when
// there were none. Call after shadow_end_uploads_locked.
struct BindSignal {
    VkSemaphore sem = VK_NULL_HANDLE;
    std::uint64_t value = 0;
};
BindSignal shadow_bind_sparse_locked();
// The video memory the mirrors may hold, from g.local_budget, said once the
// device is made: what is left above the room the images and targets need.
void shadow_budget_locked();
// The room the mirrors keep above the reserve before they grow (the live share's cushion): GX's buffer copies within a
// budget keep it too, and give room back below it (gxvk_vk.cpp).
std::uint64_t shadow_mirror_cushion();
// Video memory ran short (g.vram_short): every mirror goes into `slot` - the
// submission just made, the last whose work can read them - to be freed when
// it retires, and draws read vertex and index data from host memory from
// then on.
void shadow_give_back_locked(Gpu::Slot& slot);
// Mirrors given back come back once video memory has had room for them a
// while (vram_return_on). Called at each submission that gave nothing back.
void shadow_return_locked();
// The mirrors start over (into `slot`) when a load comes after a shortage of
// room (the live share). Called at each submission.
void shadow_flush_at_load_locked(Gpu::Slot& slot);
// Whether a loading screen is up (host_gpu_set_loading).
bool loading_screen_now();
std::string shadow_report();
// The memory keeper (gpu.cpp start_memory_reserve) runs: the mirrors' memory
// is made on its thread from now on (shadow_keeper_work, each of its turns),
// unless BBHOST_SHADOW_ASYNC=0.
void shadow_keeper_started();
void shadow_keeper_work();
// Wakes the memory keeper for a turn now (gpu.cpp).
void keeper_wake();
// What the mirrors hold, for the video memory report: whole mirrors (a guest
// chunk each, where there is no sparse binding) and sparse 64 MiB blocks, and
// how much of either holds a page copy; the share (cap, 0 with the live
// share, which follows the budget), and whether they were given back.
struct ShadowCensus {
    bool live = false, sparse = false, given_back = false;
    std::uint64_t cap = 0;
    std::uint64_t whole_bytes = 0, block_bytes = 0, data_bytes = 0;
    std::uint32_t whole = 0, blocks = 0;
    std::uint32_t windows = 0;  // 64 MiB windows of the chunks that hold a page copy or a bound page
};
void shadow_vram_census_locked(ShadowCensus& c);
// Draws the mirrors' live share refused room so far (refused copies and the
// draws read from host memory while refused): a sign that video memory the
// image heap's blocks hold idle would be better used by the mirrors.
std::uint64_t shadow_room_refusals_locked();
// BBHOST_HEAP_DRAIN_FOR_COPIES (on unless 0; host/heap_drain.h has the rule): while GX's buffer copies or the
// mirrors are refused video memory, the targets' drain and the memory keeper give the image heap's idle room back at
// once, block after block - on a discrete GPU with the reserve. Whether it is on (gpu.cpp).
bool heap_drain_for_copies();
// The GX buffers' copies refused video memory so far (gxvk_vk.cpp).
std::uint64_t gxvk_room_refusals();
// Under g.mu: whether the copies or the mirrors were refused video memory in the last two seconds, where the switch
// applies (gpu.cpp; the drain's turns and the keeper's both ask).
bool copies_pressed_locked();
// BBHOST_HEAP_DRAIN_FINISH (on unless 0; host/heap_drain.h): where the rule above applies, a drain under pressure
// finishes the block it began. Whether it applies here (gpu.cpp).
bool heap_drain_finish();
// Milliseconds since the latest loading screen ended (UINT64_MAX before the first one ended).
std::uint64_t ms_since_load_end();
std::uint64_t fnv1a(const void* data, std::size_t n, std::uint64_t h = 1469598103934665603ull);
void bind_dummy_images(VkDescriptorSet set, const gcn::TranslateResult& meta, std::vector<VkWriteDescriptorSet>& writes,
                       std::vector<VkDescriptorImageInfo>& infos, VkDescriptorImageInfo& smp_info);
// A 1x1 view matching a binding's (spv::Dim, arrayed), for when the T# gives
// nothing usable. Never null for a dimension the translator can emit.
VkImageView dummy_view_for(std::uint32_t dim, bool arrayed, bool zero = false);
// BBHOST_COMPARE_GUARD (on unless 0): a depth-compare binding that resolves to a
// colour view whose format the device cannot compare in (VkFormatProperties3's
// SAMPLED_IMAGE_DEPTH_COMPARISON, which lavapipe's R32F lacks) samples
// a far-plane depth dummy of its shape instead; `view` where the device compares
// in its format, has no such dummy, or the guard is off. tsharp: the binding's T#.
VkImageView compare_guard_view(VkImageView view, const std::uint32_t* tsharp, std::uint32_t dim, bool arrayed);
extern std::atomic<std::uint64_t> g_compare_guarded;

// Guest memory as the translated shaders reach it (draw capture): the host
// bytes and guest address behind a storage-buffer binding over imported
// memory, and whether a 64 KiB guest page is in the GPU page table (pages that
// are not read the sink). Null / false outside imported memory.
const std::uint8_t* imported_bytes_locked(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize bytes, std::uint64_t* guest_va);
bool page_in_gpu_table_locked(std::uint64_t va);

// Fixed-function state of a graphics pipeline, derived from the draw's
// registers (render.cpp): what the pipeline is created with, and what a draw
// capture records.
struct GfxFixedState {
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    VkCullModeFlags cull_mode = 0;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool depth_clamp = false;
    // PA_CL_CLIP_CNTL's DX_RASTERIZATION_KILL (host/clip_control.h): the pipeline
    // takes rasterizer discard as a dynamic state and the draw sets it.
    bool rasterizer_discard = false;
    // PA_CL_CLIP_CNTL's DX_CLIP_SPACE_DEF clear (host/clip_control.h): GL's clip
    // space, z from -w to w - the pipeline's viewport takes [-1, 1]
    // (VK_EXT_depth_clip_control) and the draw its depth range from both ends.
    bool gl_clip_space = false;
    bool depth_test = false, depth_write = false, depth_bounds_test = false, stencil_test = false;
    VkCompareOp depth_compare = VK_COMPARE_OP_NEVER;
    VkStencilOpState front{}, back{};
    // The rasterizer state's depth bias: D3D11's and Vulkan's
    // meaning alike - the constant in the depth format's resolvable units, the
    // slope scale, the clamp (0 none).
    bool depth_bias = false;
    float bias_constant = 0.0f, bias_clamp = 0.0f, bias_slope = 0.0f;
    std::vector<VkPipelineColorBlendAttachmentState> blends;  // one per bound colour target, slot order
    std::vector<VkFormat> color_formats;
    std::vector<int> color_slots;                             // CB slot of each attachment
    VkFormat depth_format = VK_FORMAT_UNDEFINED, stencil_format = VK_FORMAT_UNDEFINED;
};

// What a sampled view is (textures.cpp keeps these for draw capture): the
// image it views, how the image was created and the view's own create info.
struct ViewRecord {
    VkImage image = VK_NULL_HANDLE;
    VkImageCreateInfo image_info{};
    VkImageViewCreateInfo view_info{};
    std::uint64_t guest_base = 0;
    bool render_target = false;  // a view of a render target or snapshot image
};
bool describe_view_locked(VkImageView view, ViewRecord& out);
bool describe_sampler_locked(VkSampler sampler, VkSamplerCreateInfo& out);
void forget_view_locked(VkImageView view);  // the view is queued for destruction

// Render target / depth image keyed by guest base address (render.cpp).
struct RtImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ImageMemory memory;  // from the image heap (rt_image_memory, render.cpp)
    VkFormat format = VK_FORMAT_UNDEFINED;
    // Native+ HDR (host/nativeplus.h): a target of the 16-bit chain is made RGBA16F (`format`) in
    // place of the game's 8-bit format, which is this: what its guest memory holds - its size in
    // memory (rt_guest_bytes_per_pixel) and the channel order its T#s name. UNDEFINED otherwise.
    VkFormat guest = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0;
    std::uint64_t base = 0;
    bool depth = false;
    bool storage = false;      // created with STORAGE usage (a depth snapshot: depth_copy_record_locked writes it)
    bool initialised = false;  // layout moved to GENERAL
    // Made for a copy's destination, and no draw or clear has bound it yet: a
    // colour image of the copied texels whatever the game's texture there is
    // (a depth plane's copy is R32_SFLOAT). The first that binds it in its own
    // shape makes it a target like any other; in another it is replaced as a
    // target is (rt_image).
    bool snapshot = false;
    // Colour targets drawn through CB_COLOR*_VIEW slices (a cube's six faces,
    // array targets): SLICE_MAX + 1 layers, each `slice_bytes` of guest memory
    // from `base`. `view` is layer 0; layer_views are the other attachments.
    std::uint32_t layers = 1;
    std::uint64_t slice_bytes = 0;
    std::map<std::uint32_t, VkImageView> layer_views;
    // Created VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT: a T# that reads it through an
    // integer format gets a view in that format (render_target_view).
    bool mutable_format = false;
    // Its views limited to rt_view_formats(format) (a VkImageFormatListCreateInfo):
    // the formats RADV keeps delta colour compression for.
    bool format_listed = false;
    // A clear token's clear not made yet (render.cpp, lazy clears): the next
    // pass that binds the image whole takes it as its load op;
    // anything else that ends a pass (a copy, a dispatch, a readback, a draw
    // that samples it, the submission) makes it first.
    bool view_clear = false;
    bool view_clear_load = false;  // taken by the pass the current draw begins
    VkImageAspectFlags view_clear_aspects = 0;
    VkClearValue view_clear_value{};
    std::uint32_t view_clear_first = 0, view_clear_count = 0;
    clear_parts::Parts view_clear_parts;  // the parts of a depth target's first layer it covers; none: its layers whole
    // The flip it was made at, and the flip and the time (steady clock, ms) a
    // draw, a clear or a copy last wrote it: its age and order for the reuse
    // retire (image_reuse_sweep_locked). last_write numbers the writes (one
    // counter for every target): what the clear costs compare to tell whether
    // a draw came between two clears.
    std::uint64_t created_flip = 0, written_flip = 0, written_ms = 0, last_write = 0;
    // The submission (hle_gnm_cp_job_seq) that last wrote it, and the
    // generation of the GX resource it is the image of (0: none known) - it
    // goes when that resource does (render_retire_generation_locked).
    std::uint64_t written_seq = 0, gx_gen = 0;
    // Its resource died (steady ms; 0: alive) with this many submissions
    // made, and that resource's memory: retired once idle for the reuse idle
    // time, or taken by the memory's next resource if one draws into it first
    // or is made over it without data (render_retire_reused_locked).
    std::uint64_t dead_ms = 0, dead_after = 0, dead_memory = 0;
    // How its image was made, to make it again elsewhere (a target that went
    // to host memory for want of video memory comes back: render_return_targets_locked).
    VkImageCreateFlags create_flags = 0;
    VkImageUsageFlags usage = 0;
    // A depth target in layouts of its own (Gpu::depth_layouts; render.cpp,
    // rt_set_layout_locked): drawn in DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    // sampled in DEPTH_STENCIL_READ_ONLY_OPTIMAL, cleared by transfer in
    // TRANSFER_DST_OPTIMAL, GENERAL for copies and readbacks - `layout` the one
    // its last use left it in, in recording order. Every other image stays
    // in GENERAL.
    bool managed_layout = false;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};
// The bytes a target covers in guest memory (render.cpp).
std::size_t rt_size_bytes(const RtImage& r);
// Lazy clears (render.cpp): a clear token's clear owed to `r` made now, by
// transfer, before something reads or writes the image; every owed clear
// (a dispatch, the submission, a frame dump). `why` is what made it, for the
// exit report.
enum ViewClearWhy : int {
    kVcwAttachment,  // a draw binds the image, its pass does not cover it whole
    kVcwSampled,     // a draw's vertex or pixel stage samples it
    kVcwTess,        // a tessellated draw (its other stages sample too)
    kVcwOlder,       // a newer clear of the image does not cover the owed one
    kVcwClear,       // another clear of the image (DB_RENDER_CONTROL's)
    kVcwCopy,        // a copy reads or writes it
    kVcwTexture,     // a texture view of it is made (render_target_view, rt_copied_view)
    kVcwReadback,    // read back to memory
    kVcwReplaced,    // its image is replaced by another
    kVcwDispatch,    // a compute dispatch
    kVcwSubmit,      // the submission
    kVcwDump,        // a frame dump or capture
    kVcwOther,
    kVcwCount
};
void view_clear_apply_locked(RtImage& r, int why = kVcwOther);
// A copy wrote the target (render.cpp's rt_written, as a draw or a clear does): its age and order for the reuse retire, and
// RtImage::last_write, which the copied level chain (rt_mip_chain_view) goes by.
void render_rt_written_locked(RtImage& r);
// One of our own passes (the upscaler's, the reflections', frame generation's, a plugin's look) is about to read a target's
// picture, or write into it, by its image, which no draw's bindings tell of: what is owed to the picture goes first - a copy
// into it left unmade (BBHOST_COPY_ELIDE: its image holds an older picture until then), before a write one out of it too
// (it takes the picture as it is now), then a clear (lazy clears).
void target_direct_locked(RtImage& r, bool writes);
void view_clears_flush_locked(int why = kVcwOther);
// Images over memory the game has given to something newer. On the console a
// render target, a copy's snapshot or a shader-written texture is only memory:
// when the game frees it and makes a newer object there, the old contents are
// gone. Here each is an image kept by its guest address, which nothing removed
// but an image of another shape at the same base - so an area's targets and
// compute textures stayed after the game had moved on, and device memory
// climbed with every new place (1080p: +1.5 GiB of image heap over ten
// places, 4K: a 12 GB card full by the fifth). Once a second
// (image_reuse_sweep_locked, from the submit) an image no draw, clear or copy
// has written for BBHOST_IMG_REUSE_IDLE seconds (10), on memory no live GX
// resource holds whole, goes once a GX resource, target or snapshot made after
// its last write holds part of its memory. BBHOST_IMG_RETIRE_REUSED=0 keeps
// them. All under g.mu.
void image_reuse_sweep_locked();
struct ReuseRetired {
    std::uint64_t n = 0, bytes = 0;
    std::uint64_t dead_n = 0;  // targets and snapshots of a dead GX resource retired once idle (counted apart from n)
};
// Each scan goes on from where the last one stopped and stops at `deadline`,
// so a sweep holds g.mu for a bounded time however many images there are.
// `address_rule`: whether the rule by a newer object over an idle image's
// memory applies (BBHOST_IMG_RETIRE_REUSED); the images of dead GX resources
// (marked by render_retire_generation_locked / retire_surfaces_locked) go once
// idle either way, unless the memory's next resource wrote them first.
ReuseRetired render_retire_reused_locked(std::uint64_t now_ms, std::uint64_t idle_ms,
                                         std::chrono::steady_clock::time_point deadline, bool address_rule);  // render.cpp: targets and snapshots
ReuseRetired textures_retire_reused_locked(std::uint64_t now_ms, std::uint64_t idle_ms,
                                           std::chrono::steady_clock::time_point deadline, bool address_rule);  // textures.cpp: shader-written surfaces
// Whether a target or snapshot made after `after_flip` (other than `self`)
// covers part of [va, va + bytes).
bool render_target_newer_overlapping_locked(std::uint64_t va, std::size_t bytes, std::uint64_t after_flip, const RtImage* self);
// The copies made of the target at `base` for regions a texture read (textures.cpp).
void textures_drop_rt_regions_locked(std::uint64_t base);
// The reuse retire's line for the 5-second report.
std::string image_reuse_report_locked();
// The draws' and clears' target lookups by their views' resource generations (render.cpp rt_take_generation).
std::string draw_gen_report_locked();
// The image at `base` - a target's, or a copy's snapshot (RtImage::snapshot) - or null.
RtImage* find_render_target(std::uint64_t base);
// The colour or depth target of lowest base in (after, below), or null (no
// copy's snapshot: textures.cpp's mip chains of targets).
RtImage* next_render_target_locked(std::uint64_t after, std::uint64_t below);
// RtImage::last_write's number as the draw at hand began its target lookups: a
// target numbered above it is one that draw writes (render.cpp; in order only).
std::uint64_t render_writes_before_draw_locked();
// The temporal upscaler at its call point (upscale_pass.cpp): the scene upscaled
// in place, with the G-buffer's depth; false when it did not run. With frame
// generation and no upscaler running, the motion alone, noted for it with the
// depth (false: nothing upscaled, the draws not moved).
bool upscale_pass_run_locked(RtImage& scene, RtImage& depth, float jitter_x, float jitter_y, const RtImage* glow = nullptr);
void upscale_pass_reset_locked();
// The chosen upscaler's passes made at the device's start (init_locked, before a pipeline worker runs).
void upscale_passes_at_start_locked();
// Whether the frame's motion is taken: an upscaler running, or frame generation.
bool upscale_motion_on();
// Whether the game's velocity pass is given last frame's matrices (render.cpp
// velo_previous_locked: rebuilt motion vectors), so a mesh's texel holds its
// whole motion rather than its bones' alone: the matrices kept, and given
// (velo_previous_given: all of those frames but BBHOST_VELO_PREV=alt's odd ones).
bool velo_previous_due();
bool velo_previous_given();
// Whether a cloth's velocity draw is given its records of a frame ago
// (render.cpp velo_cloth_twin_locked): the upscaler's motion on, whatever
// reads the map (the game's blur too), but BBHOST_VELO_PREV=0 and =alt's odd
// frames.
bool velo_cloth_given();
// The upscaler's frames so far, counted at its call point (after the
// velocity pass): a frame's velocity draws share one.
std::uint64_t upscale_velo_frame();
// Frame generation's HUD-less picture (host/framegen.h): whether this frame
// was noted for it and its copy is still to make, and the copy of the display
// buffer `display` as it is now, before the HUD's first draw into it.
bool upscale_pass_hudless_due_locked();
// A plugin's dither (scene_dither) over the HUD's target before the HUD.
void scene_dither_locked(RtImage& t, std::uint32_t bits);
void upscale_pass_hudless_locked(RtImage& display);
// The copy made this frame, and handing it over with the display buffer the
// HUD's target then goes to.
bool upscale_pass_hudless_copied_locked();
void upscale_pass_hudless_bind_locked(std::uint64_t display_va, std::uint32_t display_w, std::uint32_t display_h);
// Plugin API 29's hud_hide (host/scene_look.h scene_look_hud_hidden): the
// picture in the game's 2D's target kept before its first 2D draw, then put
// back before the display buffer's pass reads that target.
void hud_hide_save_locked(RtImage& target);
bool hud_hide_saved_locked();
void hud_hide_restore_locked(RtImage& target);
// The copy is held (made and not yet given back), or this frame's picture kept.
bool hud_hide_held_locked();
// The HUD shown again (no plugin hides it) and nothing kept to put back: the
// copy's video memory given back at the display buffer's pass, so a hidden HUD
// costs it only while hidden.
void hud_hide_release_locked();
// Under render scale: the upscaler's picture, at the output size, for YEBIS's
// copy to sample in place of a scene of scene_w x scene_h; null when there is
// none (no upscale of that size has run, or the picture went back into the
// scene).
VkImageView upscale_pass_output_view_locked(std::uint32_t scene_w, std::uint32_t scene_h);
// What `view` is, when it is that picture (whatever the scene's size); false: another view.
bool upscale_pass_picture_locked(VkImageView view, VkFormat& format, VkExtent2D& extent);
// The texture LOD bias for the camera's draws while the upscaler runs (the
// bridge's for its method, quality and output size); 0 otherwise, or with
// BBHOST_UPSCALE_MIP_BIAS=0.
float upscale_pass_mip_bias_locked();
float upscale_pass_mip_bias_made();  // (as last worked out, for the method that runs or not)
// The camera's view block for the upscaler's motion (upscale_pass.cpp): a
// constant buffer of a camera draw's vertex stage at `base`, `bytes` long;
// true when it is the engine's per-view block (taken once a frame).
bool upscale_camera_note_locked(std::uint64_t base, std::uint64_t bytes);
// Whether a vertex stage's constant buffer at `base` is the camera's view
// block - a camera draw, the upscaler's jitter's (Numity1504's handoff, step
// 3: full-screen passes, which read at 0..1, never) - noting the frame's
// camera from it as upscale_camera_note_locked does, but with `note` false (a
// pool's draw, recorded ahead of its frame: its splice notes it).
bool upscale_camera_block_locked(std::uint64_t base, std::uint64_t bytes, bool note = true);
// The camera's view block as last read: its tangents and depth decode (view
// distance = 1 / (depth_z raw + depth_w)); false before one was read.
bool upscale_view_terms(float* tan_x, float* tan_y, float* depth_z, float* depth_w);
// The characters' capture (upscale_pass.cpp): a skinned G-buffer draw's
// capture address for its vertex shader (StageParams::lds_address), 0 for
// none - from any thread, a run part's draw included: `order` is its place in
// the stream (its packet's number), which the frame's draws are matched in;
// the G-buffer's jittered viewport; whether the capture runs.
std::uint64_t upscale_capture_draw_locked(std::uint64_t key, std::uint64_t order, std::uint64_t index_va, const void* indices, std::uint32_t count,
                                          bool i32, std::int32_t base_vertex);
void upscale_capture_forget_locked(std::uint64_t order);  // a draw given its place that writes nothing there: taken out of the frame's again
std::uint64_t upscale_capture_frame_locked();             // the captured frames before the one being drawn
void upscale_capture_viewport_locked(const VkViewport& vp);
bool upscale_capture_viewport_known();  // one was given since the last frame's capture
bool upscale_capture_on();
void upscale_capture_part_draw();  // a run part's draw captured (counted)
MovingMeshes& upscale_moving_meshes();  // the velocity pass's, whose G-buffer draws are captured (host/moving_meshes.h)
bool upscale_camera_noted();
// The frame's camera for the reflections (host/ssr_pass.cpp): tan_x, tan_y, a, r2w (view distance = r2w / (raw - a))
// and the view-to-world rows (12). False with none noted this frame. Taken (the next frame notes its own) when
// nothing else of the upscaler's path runs to do that.
bool upscale_camera_for_ssr_locked(float out[16]);
// bbhost's own screen space reflections (host/ssr_pass.cpp): on; what the frame's draws say - the deferred ambient
// pass's sampled images, in its order, and its target's size; the light composite's target - whether the scene is
// written and not yet reflected; and the pass, at the first draw after that composite.
bool ssr_pass_on();
// An image retired (defer_destroy_image): a depth view the pass keeps of it
// goes with it. The pass knew its depth by the image's handle alone, and the
// driver hands a freed handle to a later image - 219 times in a six-minute
// run on a Radeon 8060S (the VA trace's driver binding reports) - so a depth
// target freed while the pass was not running (an area loaded, the render
// size changed, the targets' drain) and a new one made under its handle kept
// the old view: the pass read freed memory, a GPU page fault (Kyo,
// 2026-12-18, "read invalid" in no imported region, shortly after a drain).
// Both under g.mu; g_depth_views_ended counts the views so ended.
void ssr_pass_image_gone_locked(VkImage image);
void upscale_pass_image_gone_locked(VkImage image);
extern std::atomic<std::uint64_t> g_depth_views_ended;
// Of the next depth images those passes met, ones under the ended image's handle - each, before, a read of freed memory.
extern std::atomic<std::uint64_t> g_depth_handle_reused;
void ssr_pass_note_ambient(const std::uint64_t* bases, int count, std::uint32_t w, std::uint32_t h);
void ssr_pass_note_gbuffer(std::uint64_t normal, std::uint64_t gloss, std::uint64_t spec, std::uint64_t depth);  // a G-buffer draw's targets, by role
void ssr_pass_note_scene(std::uint64_t base, std::uint32_t w, std::uint32_t h);
bool ssr_pass_due();
bool ssr_pass_run_locked();
// The scene as YEBIS's copy (the post chain's first pass) takes it - its effects, particles and transparency drawn -
// kept for the next frame's reflections (host/ssr_pass.cpp): whether the image at `base` is due, and the capture.
bool ssr_pass_late_due(std::uint64_t base);
void ssr_pass_capture_late_locked(RtImage& scene);
// The game's velocity map (the motion blur's) for the upscaler's motion: a
// pass of it drawn into the target at `base` (`kind` 1: the camera's
// full-screen pass, 2: a mesh's own, 3: the camera's pass with the camera
// still), the scale its velocity is written with.
void upscale_velo_note_locked(int kind, std::uint64_t base, float kx, float ky);
// Before a draw of a velocity pass (render.cpp) into the map at `base`, `kind`
// as above: whether the map is to be cleared first - the frame's first mesh
// pass with no camera pass before it (nothing else clears it: the game does
// only when it is made, and what a mesh drew stayed) - and the clear. Only
// reads, the first (a run part may ask).
bool upscale_velo_clear_due(std::uint64_t base, int kind);
void upscale_velo_clear_locked(RtImage& velo);
// Before the motion blur's dilation reads the image at `base`: whether it is
// the map, not copied yet this frame, and the copy of it as its passes drew
// it, which the motion then reads - the dilation writes its spread back into
// the map, the moving meshes' motion over what is around them.
bool upscale_velo_copy_due(std::uint64_t base);
void upscale_velo_copy_locked(RtImage& velo);
bool upscale_particles_copy_due(std::uint64_t base);
void upscale_particles_copy_locked(RtImage& scene);
std::uint64_t upscale_pass_calls();
// Copies left unmade (render.cpp, BBHOST_COPY_ELIDE; the rule in host/copy_elide.h).
// copy_elide_live and copy_elide_hides only read (a run part may ask); the rest is
// the command processor's, under g.mu.
extern copy_elide::Ledger g_elide;                         // under g.mu
inline bool copy_elide_live() { return g_elide.live(); }    // a copy is pending (none ever with the switch off)
inline bool copy_elide_hides(std::uint64_t base) { return base && g_elide.is_dst(base); }  // `base` is a pending copy's destination
bool copy_elide_hides_tsharp(const std::uint32_t* w);       // the T#'s base or V# base is one
RtImage* copy_elide_source_locked(const RtImage& dst);      // the pending copy's source a sampled binding of `dst` binds, or null
void copy_elide_touch_locked(std::uint64_t base, int touch);  // before `touch` (copy_elide::Touch) reaches the target at `base`
// An in-order draw's attachment at `base` (its target lookup): a pending copy's source or destination noted for the draw's
// decision (render.cpp copy_elide_decide_locked) with phase 2 on, else written now.
void copy_elide_bound_locked(std::uint64_t base);
void copy_elide_flush_locked();                             // every pending copy made now
std::string copy_elide_report_locked();
void copy_elide_decide();                                   // BBHOST_COPY_ELIDE, or the default (render.cpp): said once
extern thread_local bool t_elide_lookup;                    // draw_impl's target lookups are on (an attachment bound is a write)
// The targets at `a` and `b` exchanged their images: their sampled views go with
// them, and what the view memos keep of a T# at either base becomes the other image's (textures.cpp).
void textures_swap_target_views_locked(std::uint64_t a, std::uint64_t b);
// BBHOST_COPY_ELIDE=compare (copy_compare.cpp): `a` and `b` (one shape and
// format) compared texel by texel on the GPU, the differing texels counted
// when the work has run; the counts by `why` for the report.
void copy_compare_record_locked(RtImage& a, RtImage& b, const char* why);
std::string copy_compare_report_locked();
// BBHOST_POST_TILES (host/post_tiles.h: the sun shadow's blur drawn only where a shadow's edge is near; the draws' part is
// in render.cpp, the rest in post_tiles.cpp).
int post_tiles_mode();                                    // post_tiles::Mode
bool post_tiles_prepare();                                // any thread, once: what the functions below use; false: the device refused some of it
VkShaderModule post_tiles_vertex_stage();                 // the stage that places a pass's tiles
const std::vector<std::uint32_t>& post_tiles_vertex_spirv();
const DevBuffer& post_tiles_buffer();                     // the two passes' draw arguments and lists (post_tiles::command_at, list_at)
// The tiles of the image behind `shadow` (its size `width` x `height`, the blur's reach `reach` texels, its passes 1 or 2)
// sorted into that buffer, outside a pass; false: not recorded.
bool post_tiles_sort_locked(VkImageView shadow, std::uint32_t width, std::uint32_t height, int reach, std::uint32_t passes);
// BBHOST_POST_TILES=compare: the image pass `pass` (0, or a blur's only one, and 1; 2 a pass of the glow, 3 a pair of
// draws and 4 the colour grading, below) is drawn whole into, of `like`'s size and format (null: none could be made); `tiles`, the image the passes
// drew by tiles, compared with it, the differing texels counted on the GPU; and the texels the first of two leaves out
// filled with a value no blur gives, so that nothing can read them unnoticed.
RtImage* post_tiles_whole_locked(int pass, const RtImage& like);
void post_tiles_compare_locked(RtImage& tiles, RtImage& whole);
void post_tiles_stain_locked(RtImage& second);
std::string post_tiles_compared_locked();                 // copy_compare.cpp: how many compares, how many differed
std::vector<std::uint32_t> post_tiles_read_locked(int pass);  // a draw capture's: a pass's (post_tiles::Pass) list as its draw finds it, header first; settles the GPU
std::string post_tiles_share_locked(bool all);            // the tiles drawn of the image's, since the last time (all: in the run)
std::string post_tiles_last_locked();                     // the same for the last frame alone, behind a dump's draw list
// BBHOST_GLOW_REGIONS (host/glow_regions.h: the glow drawn only where something glows; the draws' part is in render.cpp,
// the rest in glow_regions.cpp).
int glow_regions_mode();               // glow_regions::Mode
bool glow_regions_prepare();           // any thread, once: what the functions below use; false: the device refused some of it
VkShaderModule glow_regions_vertex_stage();  // the stage that draws the regions (specialized, the others), by the bits at
std::uint64_t glow_regions_address();        // this address
VkShaderModule glow_regions_alpha_stage();   // the pixel stage that writes the picture's alpha in the others
// The regions something of the image behind `light` (its size `width` x `height`) comes to, `reach` texels around it, into
// that buffer, outside a pass; where nothing is, it holds (0, 0, 0, `ground`). False: not recorded.
bool glow_regions_sort_locked(VkImageView light, std::uint32_t width, std::uint32_t height, const glow_regions::Reach& reach, int ground);
// The draw of them over a target `width` x `height` (DrawCall::kRegions): it leaves viewports and scissors of its own set.
void record_glow_regions(VkCommandBuffer cmd, std::uint32_t width, std::uint32_t height);
// BBHOST_GLOW_REGIONS=compare: `regions`, what a pass left by regions, compared with the same pass drawn whole
// (post_tiles_whole_locked), the differing texels counted on the GPU.
void glow_regions_compare_locked(RtImage& regions, RtImage& whole);
std::string glow_regions_compared_locked();     // copy_compare.cpp: how many compares, how many differed
std::string glow_regions_share_locked(bool all);  // how much of the screen was drawn, since the last time (all: in the run)
std::string glow_regions_last_locked();         // the same for the last frame alone, behind a dump's draw list
// BBHOST_MERGE_DRAWS=compare (host/merge_draws.h: two draws of the depth of field made one; the draws' part is in
// render.cpp): `merged`, what the one draw left, compared with what the game's own two leave, as the others are - of the
// scene's copy and its alpha, or (`mix`) of the mix with the scene and its alpha.
void merge_draws_compare_locked(RtImage& merged, RtImage& apart, bool mix);
std::string merge_draws_compared_locked(bool mix);
// BBHOST_GRADING_TABLE (host/grading_table.h: the colour grading's table in a format that filters faster; grading_table.cpp).
int grading_table_mode();  // grading_table::Mode
// What a dispatch does to it: the game's table it writes (0: none), and the small one's view, for the same program to write that
// as well, in a second run right behind it (null: not this one).
struct GradingCopy {
    std::uint64_t table = 0;
    VkImageView small = VK_NULL_HANDLE;
};
struct StageImages;
// ... asked before its sets are made, outside a pass (`as_game`: its program is the game's own, and it is not captured), and
// noted once it is recorded, with whether the second run is.
GradingCopy grading_table_dispatch_locked(const std::vector<std::uint32_t>& words, bool as_game, const GpuDispatch& d, const gcn::TranslateResult& meta,
                                          const StageImages& images);
void grading_table_written_locked(const GradingCopy& c, bool twice);
// The pass, its pixel stage's images resolved: true: the small table's view put in the place of the game's. `keep`: why the
// game's is wanted, or null.
bool grading_table_pass_locked(StageImages& stage, const char* keep);
// BBHOST_GRADING_TABLE=compare: the picture a pass left with the small table compared with the same with the game's, as the
// others are (copy_compare.cpp): the pixels that differ, and those by more than one step of 255.
void grading_table_compare_locked(RtImage& with_small, RtImage& with_game);
// BBHOST_SCREEN_COPY=compare (host/screen_copy.h): the display buffer as the last pass drew it, compared with the picture it
// was drawn from, as the others are.
void screen_copy_compare_locked(RtImage& shown, RtImage& picture);
std::string screen_copy_compared_locked();
std::string grading_table_compared_locked();
void grading_table_not_compared_locked();
// BBHOST_MOTION_TILES (host/motion_tiles.h: the motion blur drawn only where something moves; the draws' part is in
// render.cpp, the rest in motion_tiles.cpp).
int motion_tiles_mode();      // motion_tiles::Mode
int motion_tiles_mutant();    // BBHOST_MOTION_TILES_MUTANT=<n> (checks): one thing done wrongly, which compare must see; 0: none
bool motion_tiles_prepare();  // any thread, once: what the functions below use; false: the device refused some of it
// The tiles of a picture of `grid`'s size that the two passes of a blur have to draw, found in the velocity map (its view, its
// size) and drawn into a depth image, which is returned: the first pass is drawn against it at motion_tiles::kFirstDepth, the
// second at kSecondDepth. Null: not recorded, both are drawn whole. Outside a pass; like the draw below it leaves a pipeline and
// a viewport of its own bound (render.cpp, run_forget_recorded_locked).
RtImage* motion_tiles_sort_locked(VkImageView velocity, const motion_tiles::Blur& first, std::uint32_t steps, const motion_tiles::Grid& grid,
                                  std::uint32_t map_w, std::uint32_t map_h);
// What a first pass drawn against `mask` left out of `between`, put in from the picture it read; false: not recorded.
bool motion_tiles_rest_locked(const RtImage& picture, const RtImage& between, const RtImage& mask);
bool motion_tiles_told_locked(motion_tiles::Shares& s);  // what of the picture the newest sort came to that has run, once each
// BBHOST_MOTION_TILES=compare: `tiles`, what a pass left by tiles, compared with the same pass drawn whole, as the others are.
void motion_tiles_compare_locked(RtImage& tiles, RtImage& whole);
std::string motion_tiles_compared_locked();       // copy_compare.cpp: how many compares, how many differed
std::string motion_tiles_share_locked(bool all);  // how much of the picture was drawn, since the last time (all: in the run)
std::string motion_tiles_last_locked();           // the same for the last frame alone, behind a dump's draw list
bool copy_compare_comparable(VkFormat f);  // a format whose texels a fetch converts the same way for two images
// Stage 7 (mw_copies.cpp): the middleware's known vertex and index bytes copied once each into a buffer of their own,
// found again by their contents (their length and two hashes), wherever they lie now - made by the command processor
// (under g.mu), found by any thread (S7.2: the pool's commits).
namespace mw_copies {
struct Key {
    std::uint64_t h1 = 0, h2 = 0;  // two hashes of the bytes
};
Key key_of(std::uint64_t va, std::uint32_t bytes);                 // the bytes [va, va + bytes) hold now
bool find(std::uint32_t bytes, const Key& key, Located& out);      // any thread
// The command processor, under g.mu: the copy of [va, va + bytes) by its bytes (`index`: an index range's, on a
// 256-byte line; a vertex record's on its own low byte).
bool make_locked(std::uint64_t va, std::uint32_t bytes, Located& out, bool index);
std::string report();
}  // namespace mw_copies
// compare: a coverage canary for a draw proven to write all of target `t` (copy_elide_decide_locked) - `t` filled with the
// canary before the draw, and after it the texels still holding it counted on the GPU (against an image of the canary
// alone); the counts for the report.
void copy_canary_fill_locked(RtImage& t);
void copy_canary_check_locked(RtImage& t, const char* who);
// BBHOST_LAYOUT_FIXES (on unless 0; textures.cpp): a target's every layer and
// level leaves UNDEFINED before it is used as GENERAL - a copy into a target
// nothing has made GENERAL yet, a target carried from a texture - which
// g_layout_fixed[0] counts the first kind of.
bool render_layout_fixes();
extern std::atomic<std::uint64_t> g_layout_fixed[4];
// The view formats a colour target of `format` is created for (at most 5, the
// format first): its channel layout's other numeric kinds, which keep RADV's
// delta colour compression (render.cpp).
std::uint32_t rt_view_formats(VkFormat format, VkFormat* out);
const RtImage* rt_overlapping_locked(std::uint64_t va, std::size_t bytes);  // a drawn target over the range (no copy's snapshot), or null
// Whether a target over the range is still owed a clear (RtImage::view_clear). What the range holds is then not its
// memory's.
bool render_owed_clear_over_locked(std::uint64_t va, std::size_t bytes);

// Clears kept with a resource that has no image yet (host/kept_clears.h, render.cpp): what is about to use the resource
// asks for them first, and says what it is.
enum KeptUse : int {
    kKeptDraw,     // a draw binds it as an attachment: the last clear stays owed to its new image, for the pass's load op
    kKeptTexture,  // a view of it is sampled
    kKeptCopy,     // a copy reads it, or writes a part of it
    kKeptMany,     // no use: it has more clears than are kept
    kKeptUses
};
// The clears kept at `base` for the resource of generation `gen` (0: the one the registry has there now) run on the image
// their own views make. False when there were none.
bool kept_clears_make_locked(std::uint64_t base, std::uint32_t gen, int use);
// A copy of [src, src + bytes) to `dst` comes, by address: the source's kept clears run, the destination's go under it -
// or run too, before it, where it covers a part of their image.
void kept_clears_before_copy_locked(std::uint64_t dst, std::uint64_t src, std::uint64_t bytes, std::uint32_t dst_gen, std::uint32_t src_gen);
// The colour clears kept in [base, base + bytes) for the resource of generation `gen` (0: as above), taken out, each
// place's oldest first: for the texture's own image (textures.cpp, own_image_clears_locked), which a shader's stores and
// an upload's rows go to and a target made for the clears would hide. (Clears of a depth view go, counted: no shader
// stores to such a texture.)
struct KeptColour {
    std::uint64_t place = 0;                // where the clear's view begins in memory
    VkFormat format = VK_FORMAT_UNDEFINED;  // the view's
    std::uint32_t first = 0, count = 1;     // its slices
    float rgba[4] = {};
};
std::vector<KeptColour> kept_clears_for_own_image_locked(std::uint64_t base, std::uint64_t bytes, std::uint32_t gen);
// For the clears' self-test: an image as a texture of this shape has it (RGBA8, its memory from `base` on), made for the
// resource of generation `gen`, given the clears kept there and read back - each of its levels' slices in turn. Empty:
// no image.
struct OwnImageShape {
    std::uint32_t side = 64, slices = 1, levels = 1, drop = 0;  // drop: the levels the image leaves out (Surface::drop)
    bool volume = false;                                       // its slices are its depth
};
std::vector<std::uint32_t> textures_own_clears_selftest_locked(std::uint64_t base, std::uint32_t gen, const OwnImageShape& shape);

// Ring of recent draws (render.cpp writes one per draw, under g.mu): printed
// with a frame dump and a hang, and read by the glitch hunt (glitch.cpp).
struct DrawRec {
    char name[40];
    std::uint32_t count, inst, prim;
    float vp[4];
    std::int32_t sc[4];
    std::uint64_t rt0, depth, tex0;
    std::uint64_t rt[7];   // colour targets 1-7 (MRT), for the F12 draw file
    std::uint64_t tex[8];  // first eight PS image bases (tex0 repeated in tex[0])
    std::uint32_t tsharp[8][8];  // and their T#s, for the F12 dump's texture table
    std::uint32_t blend0, depth_ctl, mask0;
    std::uint32_t shader_mask, col_format;  // CB_SHADER_MASK, SPI_SHADER_COL_FORMAT
    bool indexed;
    bool cut = false;  // its pixel stage the cutaway's twin (host/pixel_cutaway.h)
    bool tiles = false;  // the sun shadow's blur, drawn by tiles (host/post_tiles.h): `count` is the game's quad's
    bool regions = false;  // a pass of the glow, drawn by regions (host/glow_regions.h): the same
    // What the geometry came from: the index buffer, the vertex bindings
    // (vertex-input draws; 0 for a draw that fetches in its shader), the
    // base vertex, and an indirect draw's arguments.
    std::uint32_t index_type;  // 0: 16-bit, 1: 32-bit
    std::int32_t base_vertex;
    std::uint64_t index_va, indirect_va;
    std::uint64_t vb[2];
    std::uint32_t vb_stride[2];
    std::uint32_t dummies;  // images it read that resolved to nothing (a dummy bound instead)
    std::uint16_t cb_uniform[2];  // its vertex and pixel stages' constant buffers read as uniform buffers (by buffer; 0: storage)
};
// Dummy images bound since the draw being recorded began (render.cpp).
extern thread_local constinit std::uint32_t g_draw_dummies;  // the drawing thread's
// ~8 world frames: the glitch hunt compares a frame's draws with its
// neighbours' a few flips after they were recorded.
constexpr std::size_t kDrawRecs = 16384;
extern DrawRec g_draw_recs[kDrawRecs];
// BBHOST_VB_RACE=1 (render.cpp): each non-indexed draw's vertex range hashed
// when recorded and again when its submission retires - memory rewritten while
// the draw waited for the GPU. =2: the ranges the buffer shadow's mirrors
// serve too (`mirrored`), hashed at their ends - what reading them in place
// would have raced - counted by page class (shadow_place_class_locked). =3:
// those the mirrors serve with window imports too (shadow_mirror_locked), and
// mirrored indices. Ranges read in place are counted by why the mirrors left
// them there (`why`, shadow_locate_why); `holder` is the GX buffer the draw
// bound them by, for the lines. BBHOST_VB_RACE_LOG=all: a line for every
// change, not only the first ones. Caller holds the lock.
bool vb_race_on();
bool vb_race_mirrored_on();
void vb_race_note_locked(const char* name, std::uint64_t va, std::uint64_t bytes, bool mirrored = false, std::uint8_t why = 0,
                         std::uint64_t holder = 0);
void vb_race_retired_locked(std::uint64_t serial);
void vb_race_exit_report_locked();  // the counts at exit, by page class too (a short run's only line)
// buffer_shadow.cpp: GPU writes by page (every shadow_written_locked by the
// GPU, the shadow on or off), and whether one over [va, va+bytes) is still to
// land - recorded in a submission that has not retired. Caller holds the lock.
void gpu_writes_note_locked(std::uint64_t va, std::uint64_t bytes);
bool gpu_writes_pending_locked(std::uint64_t va, std::uint64_t bytes);
// The same exactly, by each write's own range (vertex data as recorded, host/vertex_recorded.h, keeps them while it is
// on): `lo`/`hi`, when given, one such write's range; `serial`, the newest such write's recording.
bool gpu_writes_exact_pending_locked(std::uint64_t va, std::uint64_t bytes, std::uint64_t* lo = nullptr, std::uint64_t* hi = nullptr,
                                     std::uint64_t* serial = nullptr);
// The submissions that must have run for every GPU write recorded over [va, va+bytes) that is still to land to have
// landed (the newest one's recording, plus one); 0 when none is. Caller holds the lock.
std::uint64_t gpu_writes_need_locked(std::uint64_t va, std::uint64_t bytes);
// The same by 2 MiB region, without the lock: never less than gpu_writes_need_locked's answer for a write already
// noted (often more: a write anywhere near counts), 0 when no GPU write was ever noted near the range.
std::uint64_t gpu_writes_need_coarse(std::uint64_t va, std::uint64_t bytes);
// Whether a GPU write over [va, va+bytes) was recorded in recording `serial` or later.
bool gpu_wrote_since_locked(std::uint64_t va, std::uint64_t bytes, std::uint64_t serial);
// The newest recording whose GPU writes the tables above have let go of
// (they keep only writes still to land when they fill): gpu_wrote_since_locked
// cannot answer for a serial at or before it.
std::uint64_t gpu_writes_dropped_locked();
// g.completed_submits as published once the homes and imports of what retired are settled (gpu.cpp): for readers
// without the lock that take those as done.
extern std::atomic<std::uint64_t> g_completed_submits_seen;
// The recording under way's submission + 1, 0 while none is open: set where
// begin_recording_locked opens one and cleared where submit_locked ends it, for
// the command processor's host completions (host_gpu_completion_token), which
// read it without the lock.
extern std::atomic<std::uint64_t> g_open_recording;
extern thread_local std::uint64_t t_recorded_serial;  // the submission this thread last recorded into (the strict check)
extern std::uint64_t g_draw_rec_next;

// The words a module of the game's is handed to the driver as (host/fp_contract.h): `spirv` itself, or `own` filled with
// `spirv` less its NoContraction decorations where BBHOST_FP_CONTRACT lets that kind of shader fuse a multiply and an
// add. `compute`: a compute shader of the game's own (never a tessellated draw's vertex work, which makes positions).
const std::vector<std::uint32_t>& driver_words(const std::vector<std::uint32_t>& spirv, std::vector<std::uint32_t>& own, bool compute);
std::string fp_contract_report();  // the exit report's line; empty when off

// A compute shader's pipeline at its first use, with or without the driver's
// optimizer as BBHOST_CS_OPTIMIZE says (gpu.cpp). `standin`: it is the
// unoptimized one, and the optimized one is being built on a bb-cs-optimize
// thread under `opt_key`; adopt_optimized_compute swaps it in. `watch`: the
// name the watchdog lists it under while it compiles. `layout`: null for
// Gpu::pipe_layout.
VkPipeline first_compute_pipeline(VkShaderModule module, std::uint64_t opt_key, const std::string& name,
                                  const std::vector<std::uint32_t>& spirv, bool& standin, const std::string& watch,
                                  VkPipelineLayout layout = VK_NULL_HANDLE);
// A stand-in's optimized pipeline, when it is built: true when `pipeline` now
// is it (and `standin` false). Cheap when nothing new was built since `seen`.
bool adopt_optimized_compute(std::uint64_t opt_key, VkPipeline& pipeline, bool& standin, std::uint64_t& seen);
// The exit report's lines on it, and the shaders whose optimized build was
// still running at exit after a minute (kept unoptimized at the next start).
void compute_optimize_report();
std::string compute_optimize_window();    // the 300-flip report's piece; empty when nothing happened
std::uint64_t compute_optimized_built();  // optimized builds so far: the periodic cache save looks for new ones
// The watchdog's line on compute pipelines still compiling (gpu.cpp), their
// SPIR-V written to the data directory's tmp.
void compute_compiling_report();

// ---- the glitch hunt (glitch.cpp, BBHOST_GLITCH=1) ----
// Finds the frames that flash or stretch and names the draws behind them:
// every presented frame is box-filtered on the GPU and compared with both
// its neighbours, and every draw's covered samples come from an occlusion
// query and are compared with the same draw's in the frames either side.
// The GPU busy meter (gpu_busy.cpp): the union of the time our command
// buffers spent on the GPU, a timestamp at each one's start and end.
void busy_init_locked();                           // after the slots exist: the query pools, or off
void busy_begin_locked(Gpu::Slot& sl);             // a recording's first command
void busy_end_locked(Gpu::Slot& sl);               // its last, before vkEndCommandBuffer
void busy_upload_begin_locked(Gpu::Slot& sl, VkCommandBuffer cmd);  // the uploads ahead of it: their start
void busy_submitted_locked(Gpu::Slot& sl);         // it is on its way to the queue
void busy_retired_locked(Gpu::Slot& sl, bool ok);  // its fence signalled (ok), or it never will
std::string busy_exit_report();                    // the whole run's line, for host_gpu_report
struct DrawCall;
bool glitch_on();
VkQueryControlFlags glitch_query_flags();                     // precise when the device has it
void glitch_device_features(VkPhysicalDeviceFeatures& enable);  // at device creation
void glitch_slot_init_locked(Gpu::Slot& sl);                  // after the device is made
void glitch_begin_recording_locked();                         // a recording's first commands
void glitch_draw_locked(DrawCall& call);                      // a query for draw g_draw_rec_next
void glitch_slot_done_locked(Gpu::Slot& sl);                  // its fence has signalled
std::string glitch_report();

// ---- occlusion queries (occlusion.cpp) ----
// The depth blocks' sample counters behind ZPASS_DONE dumps, from Vulkan
// occlusion queries, written into guest memory behind the submission that
// drew what they count.
// BBHOST_OCCLUSION=0: the old fake (every query reads visible).
bool occlusion_on();
void occlusion_device_features(VkPhysicalDeviceFeatures& enable);  // before vkCreateDevice
void occlusion_device_ready_locked();     // after the slots are made
void occlusion_begin_recording_locked();  // a recording's first commands
void occlusion_draw_entry();              // host_gpu_draw's start: the draw counted as issued
// BBHOST_RUN_COMMIT (render.cpp run_commit): whether a run's parts may commit
// draws - no query interval open that takes queries - and the draws they
// committed, counted as issued at the join (occlusion_draw_entry's).
bool occlusion_run_ok();
// A draw no query would count: one left undrawn changes no count - an interval it would have left unmeasured stays
// unmeasured (copy elision's exact point copies).
bool occlusion_draw_plain();
void occlusion_run_issued(std::uint64_t n);
// `count`: the draw's pipeline with the counting stage (render.cpp, count_pipeline_locked) when the draw may be counted
// by its fragments, `restore` the pipeline the draw bound.
void occlusion_draw_locked(DrawCall& call, VkPipeline count = VK_NULL_HANDLE, VkPipeline restore = VK_NULL_HANDLE);
// The proxies are counted by fragments (occlusion.cpp): a pipeline-statistics query around a draw with the counting stage.
bool occlusion_by_fragments();
// The draw being issued takes a query (occlusion_draw_locked would give it one).
bool occlusion_draw_counted();
// The counting stage's module (shaders/occlusion_count.frag) and its two specialization words (constant ids 0 and 1).
VkShaderModule occlusion_count_stage(std::uint32_t sink[2]);
void occlusion_submit_locked();  // before the submission's labels are handed over
std::string occlusion_report(bool totals);
// BBHOST_GLITCH_WATCH=<pipeline prefix>[,...]: the guest ranges those
// pipelines' draws bind are hashed when recorded and again once the GPU has
// run them, and a spike's report says whether its inputs changed in between.
// BBHOST_GLITCH_SNAPSHOT=1 binds copies taken at record time instead: the
// experiment that says whether a race is what spikes.
void glitch_watch_draw_locked(const std::string& pipeline);  // before a draw's bindings are resolved
bool glitch_watching_draw();                                  // the draw being resolved is watched
bool glitch_snapshot_draw();                                  // ... and its buffers are to be copied
// kind: 0 a buffer binding (constants, storage), 1 the index buffer, 2 a tessellated LS's fetch.
void glitch_watch_read_locked(std::uint64_t base, std::uint64_t bytes, int kind = 0);
// ... and what the watched draw was given, as text for a spike's report: a
// stage's params as the shader sees them, with the tables its user data
// points at, and each buffer binding (render.cpp's resolve_stage_buffers).
void glitch_watch_params_locked(const gcn::StageParams& params, int stage);
void glitch_watch_note_locked(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
// Walks a ResourcePath with the stage's user SGPRs and guest memory;
// `touched`, when given, collects the guest ranges (address, bytes) it read.
bool resolve_resource(const gcn::ResourcePath& path, const std::uint32_t* user, int ndw, std::uint32_t* out,
                      std::vector<std::pair<std::uint64_t, std::uint64_t>>* touched = nullptr);

// Shader liveness (shader_liveness.cpp): bit n set when the translated module
// still reads the user-data table or block at slot n after dead-code
// elimination. False, with every bit set, when that cannot be told.
// `any`, when given: bit n set when the module touches user_sgpr[n] at all,
// as an address or as data (every bit when that cannot be told).
// stage: 0 vertex, 1 pixel (a lift in the uniform layout declares its buffers where that layout numbers them).
bool table_slots_read(const gcn::TranslateResult& meta, std::uint32_t& mask, std::uint32_t* any = nullptr, int stage = -1);
// Rewrites a params slot alloc_params_slot_locked handed out, before the
// draw's sets are bound.
void rewrite_params_slot_locked(const gcn::StageParams& params, const VkDescriptorBufferInfo& slot);

// `gx`: a GX draw's records for the stage; bindings they cover come from
// them instead of user data.
std::vector<bool> sampler_modes_for(const gcn::TranslateResult& meta, const std::uint32_t* user, const GxStageRecords* gx = nullptr);
// A stage's images and samplers, resolved once per draw or dispatch.
struct StageImages {
    struct Image {
        std::uint32_t w[8]{};  // the T# (or r128 V#) words
        VkImageView view = VK_NULL_HANDLE;
        std::uint32_t dim = 0;
        bool arrayed = false;
        bool resolved = false;  // the resource path was readable
        std::uint32_t slot = 0;  // stage 2, bindless: the view's slot from its entry (0: looked up when bound)
        std::uint64_t base = 0;  // stage 2: the T#'s base from the view's entry (0: tsharp_base(w) when wanted)
    };
    std::vector<Image> images;        // parallel to TranslateResult::images
    std::vector<VkSampler> samplers;  // parallel to TranslateResult::samplers; null when unresolved
};
// Resolves and uploads/creates every texture and sampler the stage needs (may
// flush), so that the later bind step never invalidates freshly allocated
// sets. `stage_user` are the stage's 16 user SGPRs.
// One stage's bindings as the pipeline key resolves them, over paths_for's
// lists: the image dimensions and sampler modes a translation depends on, and
// the words each binding resolved to. The prefetch takes the words when the
// pipeline's translation lists the same bindings (key_stage_matches), so a draw
// resolves each binding once.
struct KeyStage {
    struct Words {
        std::uint32_t w[8]{};
        bool resolved = false;
    };
    std::vector<std::pair<std::uint32_t, bool>> dims;  // parallel to paths_for's images
    std::vector<bool> modes;                           // parallel to its samplers
    std::vector<Words> images, samplers;
};
// Fills `out` for a stage; `paths` is null for a stage without a program. The
// vectors keep their storage from draw to draw.
void resolve_key_stage(const gcn::TranslateResult* paths, const std::uint32_t* stage_user, const GxStageRecords* gx, KeyStage& out);
// True when `meta`, a pipeline's translation, lists the image and sampler
// bindings of `paths` in the same order.
bool key_stage_matches(const gcn::TranslateResult& meta, const gcn::TranslateResult& paths);
// `resolved`: the pipeline key's words for these bindings, used instead of
// resolving them again.
void prefetch_stage_images(const gcn::TranslateResult& meta, const std::uint32_t* stage_user, StageImages& out,
                           const GxStageRecords* gx = nullptr, const KeyStage* resolved = nullptr);
// Writes what prefetch_stage_images resolved into the set: real views where
// there are any, a dummy of the right shape otherwise.
void bind_stage_images(VkDescriptorSet set, const gcn::TranslateResult& meta, const StageImages& pre,
                       std::vector<VkWriteDescriptorSet>& writes, std::vector<VkDescriptorImageInfo>& infos,
                       const char* pipeline_name);
// Default translation of a program (resource paths only), cached by code hash.
const gcn::TranslateResult& paths_for(std::uint64_t hash, const std::vector<std::uint32_t>& words, gcn::Stage stage,
                                      std::uint32_t rsrc1, std::uint32_t rsrc2);
// Image dimensions (spv::Dim, arrayed) per binding, from the resolved T#s.
std::vector<std::pair<std::uint32_t, bool>> image_dims_for(const gcn::TranslateResult& meta, const std::uint32_t* stage_user,
                                                           const GxStageRecords* gx = nullptr);

// textures.cpp
VkImageView texture_view(const std::uint32_t* tsharp, bool storage, bool& dims_ok, std::uint32_t& dim, bool& arrayed,
                         bool shader_arrayed = false, bool r128 = false);
// The same for a T# a shader-resource view holds, by the view's
// id (GxStageRecords::obj_tex_id): its T# never changes, so the id stands for
// the words and nothing of them is hashed or compared.
// `slot` and `base`, when given: the view's bindless slot and its T#'s base from its entry (stage 2; 0 when it has
// none).
VkImageView texture_view_by_id(std::uint32_t id, const std::uint32_t* tsharp, bool storage, bool& dims_ok, std::uint32_t& dim,
                               bool& arrayed, bool shader_arrayed = false, bool r128 = false, std::uint32_t* slot = nullptr,
                               std::uint64_t* base = nullptr);
std::string texture_view_by_id_report();
// The binding variant texture_view_by_id keys its entries by, as it works it out from its flags.
inline std::uint8_t texture_view_flags(bool storage, bool shader_arrayed, bool r128) {
    return static_cast<std::uint8_t>((storage ? 1 : 0) | (shader_arrayed ? 2 : 0) | (r128 ? 4 : 0));
}
// Stage 2 (BBHOST_GXVK_IMAGES >= 1): the pipeline key's dims (image_dim_of) for a binding of a GX view, from the view's
// entry when it is live and has them; false: decode the T#, and give a non-depth binding's dims to
// texture_key_dims_note, which keeps them in the entry for the view's later bindings.
bool texture_key_dims_by_id(std::uint32_t id, std::uint8_t flags, bool depth, std::uint32_t& dim, bool& arrayed);
void texture_key_dims_note(std::uint32_t id, std::uint8_t flags, std::uint32_t dim, bool arrayed);
// BBHOST_GXVK_IMAGES as a number: 1 (the default) stage 2's handles, 0 (or census) today's path, 2 both, compared.
int textures_images_mode();
// The command processor recorded a frame's last command: the publications it makes from here are those of frame `next`.
void textures_frame_recorded(std::uint32_t next);
// The frame it is in, by the number its draws carry (GxDrawObjects::call_frame).
std::uint32_t textures_frame();
// Asks for the entry texture_view_by_id will read for `id` (the table is
// larger than the caches; a draw asks for its views' entries together).
void texture_view_by_id_prefetch(std::uint32_t id);
// Stage 2a's census (gxvk::census()): an image binding prefetch_stage_images resolved - source 0 by its
// shader-resource view's id, 1 from its T# in a GX draw, 2 from its T# in another draw - and the view it got (null:
// none), classed by the surface the lookup found; counted, and reported with textures_report.
void textures_census_binding(int source, VkImageView view);
void textures_census_report();
// Stage 2's census (BBHOST_GXVK_IMAGES=census): a target a draw binds, colour or depth, and whether a GX view the
// registry saw made names it (its resource's generation known), and whether target_image's slot memo answered.
void textures_census_target(int depth, bool gx_view, bool memo_hit);
VkSampler sampler_for(const std::uint32_t* ssharp, bool compare);
// Stage 4b.1b's splice (render.cpp host_gpu_splice, under g.mu): whether view
// `id` (its flags) still binds `view` and a bind of it here would refresh
// nothing - the entry unchanged, its surface skipped or refreshed in this
// recording already, no made-ahead upload owed - as texture_view_by_id would
// answer it in order.
bool texture_view_splice_ok(std::uint32_t id, std::uint8_t flags, VkImageView view);
// The surface behind `id`'s view, which that check reads, asked for ahead of it (the submitting thread's).
void texture_view_splice_prefetch(std::uint32_t id);
// Stage 4b.2: a view whose entry texture_view_splice_ok found stale resolved again
// at the splice's place as the draw in order would (texture_view_by_id with its
// T# words `w`): true when that gives the commit's view.
bool texture_view_splice_again(std::uint32_t id, std::uint8_t flags, VkImageView view, const std::uint32_t* w);
// Why texture_view_splice_ok said no: its entry another view's or gone, the view epoch moved since the commit,
// another view made for it, an elided copy's source, a made-ahead upload to record, remade by its refresh.
enum SpliceViewWhy : int { kSpliceViewGone, kSpliceViewEpoch, kSpliceViewOther, kSpliceViewElided, kSpliceViewPending, kSpliceViewRemade, kSpliceViewWhys };
extern std::atomic<std::uint64_t> g_splice_view_why[kSpliceViewWhys];
extern std::atomic<std::uint64_t> g_splice_view_again[2];  // resolved again: the commit's view, another
// Stage 4b.1b's list mode: its draws' image stops, by kind (textures.cpp) - a view by its T#'s words, a view by
// id not made yet, a sampler not made yet.
extern std::atomic<std::uint64_t> g_list_image_stops[3];
extern std::atomic<std::uint64_t> g_list_view_stop_why[3];  // (BBHOST_GXVK_LISTS_TIMES: the views by id not found, by why)
// The sampler cache's reader path (host/cache_rw.h, under its shared lock: a pool thread's list-mode draw): the
// sampler made for these words, without anything made; null when not made yet.
VkSampler sampler_find(const std::uint32_t* ssharp, bool compare);
// `base` with `bias` added to its LOD bias (the upscaler's mip bias for the
// 3D's materials), made once and kept; `base` itself for a bias of 0 or a
// sampler not made here. Null in a run part's draw that stopped for it to be
// made in order (BBHOST_RUN_COMMIT).
VkSampler sampler_with_lod_bias(VkSampler base, float bias);
// `base` sampling the nearest texel of the nearest mip with no anisotropy (a
// plugin's look, host/scene_look.h), made once and kept; `base` itself for a
// depth comparison, one already nearest or one not made here. Null in a run
// part's draw that stopped for it to be made in order.
VkSampler sampler_nearest(VkSampler base);
// `base` filtering its texels linearly, with its edges clamped (YEBIS's copy
// stretching a 3D drawn smaller with no upscaler, render.cpp
// stretch_samplers), made once and kept; `base` itself for a depth comparison,
// one already so or one not made here. Null in a run part's draw that stopped
// for it to be made in order.
VkSampler sampler_stretching(VkSampler base);
// `base` with anisotropic filtering of at least `level` (2-16, the device's
// limit at most), made once and kept; `base` itself for a depth comparison,
// a nearest or unmipmapped sampler, one already that sharp or one not made
// here. Null in a run part's draw that stopped for it to be made in order.
VkSampler sampler_anisotropic(VkSampler base, int level);
// Stage 4b.1b's pool (host/gxvk_lists.h splice): GX-native draw token `id`'s
// draw committed ahead of the command processor, in its list mode, into the
// record the command processor's splice reads (render.cpp host_gpu_splice).
void lists_commit(std::uint64_t id);
void lists_thread_end();  // a pool thread ending: its commits' statistics and times added to the totals
// What in this start's configuration, fixed once the device is made, has the
// pool's commits refuse every draw (render.cpp list_config_ok_locked, as the
// run commit's run_config_refused): its words, or null for nothing - and for
// what changes during the run (BBHOST_RUN_COMMIT_ARENA_AB's turns, which the
// pool has to be there for). `bindless`: the device's descriptors, decided
// after the pool (gpu.cpp init_locked). The pool is not started where it says
// something (gxvk_lists settle).
const char* list_config_refused_at_start(bool bindless);
// Stage 4b.2 (BBHOST_GXVK_LISTS=segments): a pool thread cuts list record
// `rec` (host/gxvk_lists_internal.h ListRec) into segments and builds each -
// its draws' params blocks and merged notes (render.cpp).
void lists_segment(std::uint32_t rec);
// BBHOST_SAMPLER_FIXES (on unless 0; textures.cpp): a sampler's state within
// what the device allows - MIRROR_CLAMP_TO_EDGE with its feature (else
// MIRRORED_REPEAT), maxLod at or above minLod, the LOD bias within
// maxSamplerLodBias.
bool sampler_fixes_on();
// spv::Dim of a T# type as the translator is told it: DimCube for a cube, which
// the translator then declares, and texture_view binds, as a 2D array of faces.
std::uint32_t tsharp_dim(std::uint32_t type, bool& arrayed);
// What a T#'s texels read as: 0 float, 1 unsigned integer, 2 signed integer -
// the class of the Vulkan format it is viewed in. The translator types the
// image to match (TranslateOptions::image_dims, bits 8-9 of the dim).
std::uint32_t tsharp_kind(const std::uint32_t* w);
std::size_t format_bytes_per_pixel(VkFormat format);
// The format a render target's guest memory holds: its own, or the game's for a Native+ chain
// target (RtImage::guest).
inline VkFormat rt_guest_format(const RtImage& r) { return r.guest != VK_FORMAT_UNDEFINED ? r.guest : r.format; }
void textures_report();
// What is resolving textures on this thread (a draw token's kind, "dispatch",
// "upload token", ...), for the census of surfaces no GX resource covers;
// set for a scope by ResolveKind (textures.cpp defines it).
extern thread_local constinit const char* t_resolve_kind;
// The host image of one GX resource (engine/gx_resources.h: its memory and
// generation), a render target's, a copy's snapshot's or a texture surface's:
// what a copy between resources can copy image to image. False when the host
// has none of that generation there (a surface of another generation, or none).
struct HostImageRef {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0, layers = 1, levels = 1;
    bool target = false;         // a render target or snapshot (RtImage), else a texture surface
    bool depth = false;          // a depth target
    bool gpu_written = false;    // its image holds what the guest memory does not
};
bool host_image_by_resource_locked(std::uint64_t memory, std::uint64_t gen, HostImageRef* out);
// A GX texture copied whole as memory whose source surface a shader or copy
// wrote: copied image to image into the destination resource's target or
// surface (textures.cpp). 1 copied, 0 not that case (counted by reason).
int textures_copy_resource_locked(std::uint64_t src, std::uint64_t src_gen, std::uint64_t dst, std::uint64_t dst_gen);
std::string textures_resource_copy_report();
// BBHOST_COPY_BY_RESOURCE (on unless 0, and with BBHOST_RES_IDENTITY): copies
// and texture binds take a target by its resource's generation (gpu.cpp).
bool copy_by_resource_on();
// Images belong to their GX resource's generation (BBHOST_RES_IDENTITY, on
// unless 0): retired with it, never handed to a later resource at the same
// memory (textures.cpp).
bool res_identity_on();
// The colour and depth targets and the snapshots in [base, base + bytes)
// that are generation `gen`'s images: marked dead, and retired by the reuse
// sweep once idle (render.cpp).
// A target something wrote in a submission made after `after_submitted` (the
// count when the resource died) has a newer owner: it stays, and takes the
// generation of the resource that now holds its memory.
// `rebuild`: the resource died in a resolution or render-size change's
// rebuild (host_gpu_targets_rebuild), which makes the new size's targets in
// the same call: an image that neither the resource made next at its own
// address nor the dead one made again whole takes is the old size's alone,
// and goes now rather than after the idle time.
void render_retire_generation_locked(std::uint64_t base, std::size_t bytes, std::uint64_t gen, std::uint64_t after_submitted,
                                     bool rebuild = false);
struct ResolveKind {
    const char* prev;
    explicit ResolveKind(const char* kind) : prev(t_resolve_kind) { t_resolve_kind = kind; }
    ~ResolveKind() { t_resolve_kind = prev; }
    ResolveKind(const ResolveKind&) = delete;
    ResolveKind& operator=(const ResolveKind&) = delete;
};
// The 5-second report's resource line(s): the write watch's faults, arms and
// releases by owner, the hashes, the surfaces by registration and the census
// of new ones; with BBHOST_RESOURCE_CENSUS=1 also the images whose memory no
// live GX resource holds (textures.cpp, render.cpp). Under g.mu.
std::string textures_census_window_locked();
struct OrphanImages {
    std::uint64_t n = 0, bytes = 0;            // no live GX resource over any of its memory
    std::uint64_t partial = 0, partial_bytes = 0;  // one over part of it, none over all
    std::uint64_t gone = 0, gone_bytes = 0;    // the image of a GX resource (generation) that is no longer live
    std::uint64_t yebis = 0, yebis_bytes = 0;  // of `n`, on memory YEBIS's own device made (BBHOST_RESOURCE_CENSUS)
    std::uint64_t scaleform = 0, scaleform_bytes = 0;  // of `n`, on a Scaleform texture's (the same)
};
// Colour and depth targets [0], snapshots [1] whose memory no live GX
// resource covers (render.cpp).
void render_orphans_locked(OrphanImages out[2]);
// Drops the descriptor-keyed view memo in textures.cpp: call it wherever an
// image view, a surface or a render target is created or destroyed, so a
// remembered descriptor cannot resolve to a view that is gone or stale.
void bump_view_epoch();
// A render target lookup could answer otherwise now (render.cpp target_image's memo answers again).
void render_targets_changed_locked();
std::string view_epoch_sites_report();  // BBHOST_EPOCH_SITES=1
std::uint64_t view_epoch();  // moves whenever a view or image is let go (textures.cpp)
std::uint64_t textures_upload_count();
std::uint64_t textures_copied_in_uploads();  // uploads of what a copy wrote into a GX texture's memory
void textures_time_us(std::uint64_t out[5]);  // image+memory, staging, untile, record, views
std::uint64_t textures_hash_count();
std::uint64_t textures_hash_us();
std::uint64_t textures_replacements();
// A T#'s base address in bytes (word0 plus word1[7:0], << 8). BASE_ADDRESS_HI
// is documented as address bits but this title writes 0x40 there on some
// descriptors whose real base is in word0; those fall back to word0 << 8.
// A mapped unshifted word0 is a V#, not a T# — do not use it as an image base.
std::uint64_t tsharp_base(const std::uint32_t* w);
// A prefetched image's T# base: its view entry's (stage 2), else decoded from its words.
inline std::uint64_t image_base(const StageImages::Image& im) { return im.base ? im.base : tsharp_base(im.w); }
// shadPS4 Image::GetBaseType: Color2DArray / Color2DMsaa / Color2DMsaaArray
// sample as Color2D. A single-layer type-13 T# at a colour-target address is
// the YEBIS ping-pong; treating it as a 2D array made the SPIR-V shape miss
// the aliased 2D view.
bool tsharp_sample_as_2d(std::uint32_t type, std::uint32_t base_array, std::uint32_t last_array,
                         bool shader_arrayed = false);
// GPU work overwrote this range: cached surfaces covering it must be re-read
// from guest memory at their next use (the periodic content hash is too slow
// for a texture the game rewrites every frame). Caller holds the GPU lock.
// Returns how many cached surfaces the range overlaps.
// `memory_written`: false for a copy made image to image: the surfaces under
// it are not marked, so nothing hashes their memory for a change that is not
// there.
// `source` names the writer for the census of what marks GX textures.
// `by_gpu`: false for a write the command processor made itself (no GPU write
// to land on the range: an upload reads it at once).
int mark_surfaces_dirty_locked(std::uint64_t va, std::size_t bytes, bool memory_written = true, const char* source = "other",
                               bool by_gpu = true);
// Before the command processor writes guest memory a texture's upload may still be reading on the prep pool (its
// detile reads the memory there; only the submission waits for it): the preps of the surfaces over [va, va+bytes)
// not done yet - a bind's or a refresh's (Surface::prep) and a made-ahead one's - are waited for. How many were.
int textures_wait_preps_over_locked(std::uint64_t va, std::uint64_t bytes);
// Whether a cached surface overlaps the range. Caller holds the GPU lock.
bool surfaces_may_cover_locked(std::uint64_t va, std::size_t bytes);
// The same, leaving out a surface known by its GX resource whose resource is no longer the live one at its memory - a
// texture destroyed, its memory reused, its surface not retired yet. How many such it left out, in `stale`.
bool live_surfaces_may_cover_locked(std::uint64_t va, std::size_t bytes, int* stale = nullptr);
// Whether a surface over the range holds what its memory does not - a shader or a copy wrote its image, or a clear was
// made on it: where none does, the memory is the content, as a copy of it reads it.
bool surfaces_hold_gpu_content_locked(std::uint64_t va, std::size_t bytes);
// GX's dynamic-buffer copy-backs as copy versions (gpu.cpp): the bytes
// go into a staging copy at the token, the draws after it bind that copy, and
// the copies into place wait for the next transfer batch, dispatch or
// submission - no pass end or barrier at the token. False when this copy must
// go to the GPU as it stands.
// `cap` (stage 4b.3a(i), BBHOST_GXVK_HOMES=1): the copy-back's bytes captured at the GX resolve - the version is that
// range of the captures' ring, no CPU copy.
struct CopyCapture {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    const void* map = nullptr;
};
// `home_settled` (=compare with settled homes): the copy-back's capture already set as its home's to settle - no copy into
// the home beside the version.
bool copy_version_make_locked(std::uint64_t dst, std::uint64_t src, std::uint64_t bytes, const CopyCapture* cap = nullptr,
                              bool home_settled = false);
// The pending versions' copies into place, recorded once no pass is open.
void copy_versions_flush_locked();
// Stage 4b.3a(i) (BBHOST_GXVK_HOMES=1): the twin homes' pending GPU copies from their captures, put in place as a batch of
// their own - at the next pass's start, before a dispatch, transfer or submission, or a put-in-place (no pass open).
// `at_pass_start`: a pass is beginning (render.cpp begin_pass) - the homes' pending copies go in place there unless their
// policy defers them (host/gxvk_homes.h Flush); the twin homes' always.
void home_copies_flush_locked(bool at_pass_start = false);
// Whether the homes' pending copies wait past a pass's start now (host/gxvk_homes.h Flush).
bool homes_flush_deferred_now();
// Stage 4b.3c (BBHOST_GXVK_HOMES=1, host/gxvk_homes.h): GX's constant buffers' homes, the command processor's side
// (gxvk_homes_vk.cpp), every one under g.mu.
// At the device's choice: homes on (1, compare, or by the default) where the device takes them (host/gxvk_homes.h
// homes_allowed: not an integrated GPU, tight memory or small video memory under kSmallHomesFreeMiB free, unless a
// setup's switch lets them in), the memory policy - their memory and budget - and the run commit's Windows default
// given way wherever they end bound.
void homes_decide(const gxvk_homes::DeviceInfo& d);
// The homes' memory policy's two halves (host/gxvk_homes.h MemoryPolicy), for every kind of home: a block of `bytes`
// in the policy's memory - device-local (one that fell into host memory refused) or host memory, mapped - false with
// no policy or no room; and the room in the kind's line of the budget, taken and given back (false past the line).
bool homes_block_make(gxvk_homes::Kind kind, DevBuffer& b, std::uint64_t bytes);
bool homes_budget_take(gxvk_homes::Kind kind, std::uint64_t bytes);
void homes_budget_give(gxvk_homes::Kind kind, std::uint64_t bytes);
// A recording begins: the homes GX made and ended since are in the index by address, ended ones taken back once no
// draw recorded before their end is still to come, their ranges freed once the work that read them has run.
void homes_begin_recording_locked();
// A binding of [base, +bytes) by the handle a GX draw's records carried: kHomeBound (`out` the home, filled first if
// it is new), kHomePending (`out` the source of a copy into it still to land in this pass), or kHomeFall + why
// (gxvk_homes::BindFall: today's path).
enum { kHomeBound = 0, kHomePending = 1, kHomeFall = 16 };
int homes_bind_locked(std::uint32_t handle, std::uint64_t base, std::uint64_t bytes, Located& out);
// The copies into homes waiting until read, those to go now recorded into the recording's uploads at its submission; their
// lines for the report.
void homes_hoist_submit_locked();
std::string homes_hoist_report();
// ...the ring piece of the copy-back the next homes_copy_in_locked takes (cb_capture::kNone after it): a copy waiting
// until read holds it.
void homes_hz_piece(std::uint32_t piece);
// ...a copy token whose source lies in a home, counted (copy_version_make_locked).
void homes_hz_copy_source();
// Stage 4b.1b's splice (under g.mu): whether home `handle` still binds as a
// list-mode draw bound it - live (or ended, within its grace), filled, and no
// copy into it pending in this pass.
bool homes_splice_ok(std::uint32_t handle);
// By address (no handle): [va, +bytes) inside a live home - `out` the home (filled first), `address` its device
// address. With =compare, false (today's path is bound). `reads`: the caller only reads what it binds (else the home
// counts as written: homes_read_locked).
bool homes_holding_locked(std::uint64_t va, std::uint64_t bytes, Located* out, VkDeviceAddress* address = nullptr, bool reads = false);
// [va, +bytes) meets a live home (its guest bytes stale: no CPU copy of them), or runs across one's edge.
bool homes_meet_locked(std::uint64_t va, std::uint64_t bytes);
bool homes_straddle_locked(std::uint64_t va, std::uint64_t bytes);
// The homes for a read of [va, +bytes) (a vertex record): kHomesNone (none meets it), kHomesInside (one holds it whole:
// `out` the home, as homes_holding_locked binds it for a read), kHomesAcrossSame (it runs across the edge of homes that
// hold their memory's bytes - nothing written into them since their fill: guest memory there reads as they would),
// kHomesAcrossDiffers (across one whose bytes may differ, or one it cannot tell). One lookup (the homes' range memo)
// for what locate() asked three times. [extent_lo, extent_hi): the vertex record's whole extent, where it holds the range
// - the homes are collected over it once, its other elements' ranges answered by the memo (BBHOST_GXVK_HOMES_RECORDS);
// `extent_clear_at`: the homes' stamp (homes_stamp_locked) at which no home met the extent, else kNoStamp
// (gxvk_homes::ClearRecords keeps that for the draw's other elements).
enum HomesRead : int { kHomesNone = 0, kHomesInside, kHomesAcrossSame, kHomesAcrossDiffers, kHomesUnknown };
constexpr std::uint64_t kNoStamp = ~0ull;
int homes_read_locked(std::uint64_t va, std::uint64_t bytes, Located* out, std::uint64_t extent_lo = 0, std::uint64_t extent_hi = 0,
                      std::uint64_t* extent_clear_at = nullptr);
// The homes' stamp: the index's version plus the homes' events made (both only grow) - an answer kept beside it stands
// while it does (no home put into the index or taken out, none waiting to be).
std::uint64_t homes_stamp_locked();
// BBHOST_GXVK_HOMES_RECORDS as read (gxvk_homes_vk.cpp: 1 a record's extent, 2 a draw's clear records, 4 compare).
int homes_records_switch();
// The live homes meeting [va, +bytes) copied back to their memory at this point of the stream (a page-table walk,
// `why` 0; a range across an edge, 1; a CPU read, 2): they stay the homes.
void homes_sync_locked(std::uint64_t va, std::uint64_t bytes, int why);
// ...and ended (gxvk_homes::kEndEdge): a GPU access of guest memory across a home's edge, or a walk's stores over it -
// the buffer takes today's path from now on.
void homes_end_meeting_locked(std::uint64_t va, std::uint64_t bytes);
// A copy of `bytes` into [dst, ...) from (src, src_off) - a capture, or staging (`src_map` its bytes, for =compare's
// mirrors) - queued into the home holding it, put in place with the twin homes' copies. kHomeCopyNotHome: no home
// there (the copy as today); kHomeCopyRefused: one across a home's edge (that home copied back and ended; the copy as
// today).
enum { kHomeCopyNotHome = 0, kHomeCopyTaken = 1, kHomeCopyRefused = 2 };
// `cpu`: the same bytes in memory the CPU reads well, for what is kept of the home here (host/home_bytes.h); null, none.
int homes_copy_in_locked(std::uint64_t dst, std::uint64_t bytes, VkBuffer src, VkDeviceSize src_off, const void* src_map,
                         bool into_open_batch = false, const void* cpu = nullptr);
// ...from the CPU bytes at `from` (a copy the captures missed), staged now.
int homes_copy_in_staged_locked(std::uint64_t dst, std::uint64_t bytes, const void* from);
// Settled homes (BBHOST_GXVK_HOMES_FLUSH=cpu, host/gxvk_homes_settle.h): a copy-back captured at `at` in ring piece `piece`
// taken as its home's capture to settle - kHomeCopyTaken; kHomeCopyNotHome where it is not settled (no home there, a
// part of one, a GPU copy pending into it, the policy off): the caller goes on as before.
int homes_settle_in_locked(std::uint64_t dst, std::uint64_t bytes, std::uint32_t at, std::uint32_t piece);
// ...at a submission's retire, `completed` submissions done - before that is published to the GX threads, which reuse a
// captures' piece once the newest submission that read it has completed: the ready homes' captures copied in by the CPU.
void homes_retired_locked(std::uint64_t completed);
// ...the captures' ring as gpu.cpp made it (a capture binds by its buffer and device address; `cached`: in host-cached
// memory), and whether it is to lie in host-cached memory (the homes settled: the CPU reads it).
void homes_ring_made(VkBuffer buffer, VkDeviceAddress address, bool cached);
bool homes_ring_cached();
// A binding by address against the copies into homes still to land (as copy_version_lookup_locked's answers).
int homes_pending_lookup_locked(std::uint64_t base, std::uint64_t bytes, Located* out);
bool homes_pending_locked();
// BBHOST_RUN_COMMIT's fork: no event waits to be drained (a run part's draws read the index, and never change it).
bool homes_settled_locked();
// The pending copies into homes in a transfer batch of their own...
void homes_flush_locked();
// ...or recorded into the one the caller has open (the copy versions', copy_versions_flush_locked, where the homes'
// policy defers them): false when none is pending.
bool homes_flush_in_batch_locked();
// A transfer about to read or write [off, +bytes) of `buffer`: pending copies into homes that meet it go first.
bool homes_before_transfer_locked(VkBuffer buffer, VkDeviceSize off, VkDeviceSize bytes);
// =compare: a binding today's path made of [base, +bytes) of the home `handle` names, its bytes `today` (null: not on
// the CPU) against the home's mirror.
void homes_compare_locked(std::uint32_t handle, std::uint64_t base, std::uint64_t bytes, const void* today);
std::string homes_report();
// A buffer copy at this point of the stream, in a transfer batch (no pass open after it).
bool copy_in_stream_locked(VkBuffer src, VkDeviceSize so, VkBuffer dst, VkDeviceSize dso, VkDeviceSize bytes);
// ...first if one writes [off, +bytes) of `dst`, which a transfer is about to write; whether it did.
bool home_copies_before_transfer_locked(VkBuffer dst, VkDeviceSize off, VkDeviceSize bytes);
// The copies into place now, the pass ended for them if one is open: a
// binding across a version's edge, a page-table read over one, a pipeline
// that walks the page table, a retired import, a twin let go.
enum { kCvStraddle, kCvPageTable, kCvWalks, kCvRetired, kCvPutTwin, kCvPutReasons };
void copy_versions_put_in_place_locked(int why);
// Whether a pending version's copy into place writes `buffer` (a window import
// about to retire: its copies go into place first).
bool copy_versions_name_buffer_locked(VkBuffer buffer);
// The same for [lo, hi) of `buffer` (a GX twin's slice about to be let go).
bool copy_versions_into_locked(VkBuffer buffer, VkDeviceSize lo, VkDeviceSize hi);
// Whether a pending version's destination overlaps guest [lo, hi).
bool copy_versions_overlap_locked(std::uint64_t lo, std::uint64_t hi);
// A binding of [base, base + bytes) against the pending versions:
// kCopyVersionInside (`out` is the copy to bind), kCopyVersionStraddles (it
// covers part of one: put them in place first), or kCopyVersionNone.
enum { kCopyVersionNone, kCopyVersionInside, kCopyVersionStraddles };
int copy_version_lookup_locked(std::uint64_t base, std::uint64_t bytes, Located* out);
// The CPU bytes of the newest pending version holding [base, +bytes) whole, else null (stage 4b.3c's compare).
const void* copy_version_bytes_locked(std::uint64_t base, std::uint64_t bytes);
// Draw captures take a binding's bytes from the guest memory it imports. A
// binding resolved to a copy of guest memory taken as the draw records (a
// YEBIS window's, the aligned scratch) is noted with the guest address its
// first byte stands for (gpu.cpp keeps the last few); 0 when none is noted.
void note_copy_binding_locked(const VkDescriptorBufferInfo& info, std::uint64_t guest);
std::uint64_t copy_binding_guest_locked(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize range);
// The bytes of [base, base + bytes) as this point in the stream has them, over
// `to` (which holds guest memory's): for a snapshot taken as a draw records.
void copy_versions_overlay_locked(std::uint64_t base, std::uint64_t bytes, std::uint8_t* to);
bool copy_versions_pending_locked();
std::string copy_versions_report();  // "" when none were made or refused
std::string home_copies_report();     // stage 4b.3a(i): "" with BBHOST_GXVK_HOMES off
bool render_pass_open_locked();
// Forget the cached sampled views of a render target before its image dies.
void invalidate_rt_views(std::uint64_t base);
// Depth layouts (render.cpp; RtImage::managed_layout): `r` taken to `want`
// for its next use - a barrier from the layout it is in, every aspect and
// layer, recorded with no pass open (one open is ended); nothing for an image
// not managed or already there. `discard`: its contents are not wanted (a
// clear of all of it follows).
void rt_set_layout_locked(RtImage& r, VkImageLayout want, bool discard = false);
// The same for a VkImage when it is a managed target's (diagnostic readbacks
// that know the image alone).
void rt_image_layout_general_locked(VkImage image);
// A sampled view of a managed depth target (render_target_view) and the
// layout descriptors of it name; GENERAL for every other view.
void note_managed_view(VkImageView view, std::uint64_t base);
void forget_managed_view(VkImageView view);
VkImageLayout sampled_view_layout(VkImageView view);
// The managed depth targets a draw's or dispatch's stages sample, taken to
// their read-only layout before its pass begins (a pass open is ended).
// `attachment`: the draw's own depth target, which a sampled image must not
// be (it leaves the managed layouts then).
void depth_layouts_for_images_locked(const StageImages* stages, int nstages, RtImage* attachment);
std::string depth_layouts_report();  // "" when off
// Marks where the GPU is: on a device loss the driver reports the last
// checkpoint each queue stage reached, which names the draw that faulted.
// kind 1 = draw, 2 = dispatch, kGpuMarkSubmission = a submission's edges:
// index = serial * 4 + 0 its buffer-shadow uploads (they run after the wait
// for their sparse binds), 1 its recording's start, 2 its recording's end -
// so a loss between one frame's last draw and the next one's first says
// whether the GPU was in a submission's tail, its wait or its uploads.
// AMD's markers go through the stream (an op, or a draw's packet:
// DrawCmds::marker), NVIDIA's checkpoints in place.
constexpr unsigned kGpuMarkSubmission = 3;
void gpu_checkpoint(unsigned kind, std::uint64_t index);
void gpu_checkpoint_cmd(VkCommandBuffer cmd, unsigned kind, std::uint64_t index);
// AMD's markers are written in what the command processor records now: their
// window is open (host/gpu_markers.h Window - a loading screen's by default).
// It changes only where a recording begins (gpu.cpp markers_window_locked,
// under g.mu), so a draw, a dispatch or a run is wholly in it or out of it,
// and a run's parts read it as the run's.
extern std::atomic<bool> g_markers_live;
inline bool markers_live() { return g_markers_live.load(std::memory_order_relaxed); }
// The draws are recorded in the recent-draw ring for the markers: NVIDIA's
// checkpoints, or AMD's markers in their window (their draw numbers are the
// ring's places).
inline bool markers_record_draws() { return (g.has_checkpoints && !g.cmd_buffer_marker) || markers_live(); }
// AMD's buffer markers: the 32-bit value for a kind and index, and the two
// writes (the top of the pipe, then the bottom) into g.marker_buf.
std::uint32_t gpu_marker_value(unsigned kind, std::uint64_t index);
void gpu_write_markers(VkCommandBuffer cmd, std::uint32_t value);
// The word between the draws (host/gpu_markers.h): the top-of-pipe marker
// before an op the recorder replays between draws - one where the front end
// stops or the pass changes, or any with BBHOST_GPU_MARKER_OPS=all - with its
// sequence number. The recorder's replay writes it while the markers are on
// (`word`: the presenter has one of its own).
void gpu_write_op_marker(VkCommandBuffer cmd, std::uint32_t seq, std::uint32_t word = gpu_markers::kOpReached);
// The recorder's note of op `seq` (host/gpu_markers.h), as one line: its
// kind, its words and the draw or dispatch replayed before it; "" when the
// ring has moved past it, or its lock stayed busy (it is only tried).
std::string recorder_op_note_text(std::uint32_t seq);
// The last op number given to an op of the stream with the front end's word, 0 before any.
std::uint32_t recorder_last_op_note();
// The ops around the front end's word as a device-loss report reads them,
// copied out of the recorder's notes (whose lock is only tried, never waited
// on): `started` the draw's or dispatch's marker the GPU had started (or a
// submission's or a window's), `reached` the op word.
//   reach, before: the ops after `started` up to the word, the word left out
//     (host/gpu_markers.h reach_after: `reach.holds` the last barrier past
//     which `started` had finished) - a draw's, a dispatch's or a window's
//     beginning only;
//   word: the word's own note (seq 0: the ring no longer holds it); `other`:
//     another thread's (the presenter's), nothing inferred from it;
//   past, after, stop: the ops after the word with no word of their own, at
//     most `max_after` (gpu_markers::past_word) - what the GPU was in or had
//     not started - and the op that ends them (seq 0: none noted).
struct OpWindow {
    bool read = false;  // the notes' lock was taken; nothing below otherwise
    bool other = false;
    gpu_markers::Reach reach;
    std::vector<gpu_markers::Note> before;
    gpu_markers::Note word;
    gpu_markers::Past past;
    std::vector<gpu_markers::Note> after;
    gpu_markers::Note stop;
};
OpWindow recorder_op_window(std::uint32_t started, std::uint32_t reached, std::size_t max_after);
// A note as one line, with the draw or dispatch before it ("; after draw N") or without.
std::string recorder_note_text(const gpu_markers::Note& n, bool with_after);
// What a barrier's op holds the front end until, as words ("everything before it has finished", "the copies and fills
// before it have finished"); "" for an op that is no barrier.
std::string recorder_note_waits_for(const gpu_markers::Note& n);
// The buffers an op's note names (a copy's source and destination, a fill's destination, ...): how many, at most 2.
struct NoteBuffer {
    std::uint64_t buffer = 0, offset = 0, bytes = 0;
    bool offset_known = false;  // the note has the offset into it (a fill's, an update's; not a copy's)
    bool writes = false;        // the op writes it
};
int recorder_note_buffers(const gpu_markers::Note& n, NoteBuffer (&out)[2]);
// A device-loss report of the words as they would read (host/gpu_markers.h): the started, finished and op words given,
// not the marker buffer's - the loss report's own reading of them (report_checkpoints), or a test's.
// `locked`: the caller holds the renderer's lock (every loss path does); otherwise it is only tried, for the
// buffers' memory. `presenter`: the presenter's word, 0 with none.
void report_marker_words(std::uint32_t started, std::uint32_t finished, std::uint32_t reached, bool locked, std::uint32_t presenter = 0);
void report_between_draws(std::uint32_t started, std::uint32_t reached, bool locked);
// BBHOST_TEST_LOSS_REPORT=<flip> (gpu.cpp): the loss report made once from the ops the recorder noted
// (BBHOST_GPU_CHECKPOINTS=markers-dry records them on lavapipe) and words made to fit them - no loss, no GPU hang.
void test_loss_report();
// For it (recorder.cpp): the newest transfer barrier out of the transfer stage noted after a draw with a transfer batch
// of copies and fills before it (`out`, and that draw's marker `out_after` - or the window's, where no draw has one),
// and the newest transfer barrier into the transfer stage (`in`); 0 when the notes hold none (or their lock stayed busy).
// `noted`: the ops noted so far.
struct TestWords {
    std::uint32_t out = 0, out_after = 0, out_copies = 0, out_fills = 0, in = 0, noted = 0;
};
TestWords recorder_test_words();
// What memory a buffer a noted op names is, read at report time from the registries that hold it - the guest memory
// imports, the homes, the twins, GX's copies, the rings, upload staging, the scratch (`locked`: the caller holds the
// renderer's lock; the homes' own lock is only tried). `tag`: a few words for the op's line; `detail`: the report's line
// for the buffer. An offset into it (`offset_known`) names the guest address there.
struct BufferMemory {
    std::string tag, detail;
    bool by_offset = false;  // many places in one buffer (an import, a home block, a twins' block): an offset's own tag says which
};
BufferMemory buffer_memory_for_report(VkBuffer b, bool offset_known, std::uint64_t offset, bool locked);
// The homes' part of it (gxvk_homes_vk.cpp): 1 when `b` is a home block (`out` its words), 0 when it is not, -1 when
// the homes' lock stayed busy (only tried) and it was not looked up.
int homes_buffer_memory(VkBuffer b, bool offset_known, std::uint64_t offset, BufferMemory& out);
// GX's buffer copies' part (gxvk_vk.cpp, under g.mu): whether `b` is one of their blocks.
bool gxvk_copies_buffer_memory(VkBuffer b, BufferMemory& out);
// A note of an op another thread recorded (the presenter's command buffer), its number for the markers.
std::uint32_t recorder_note_op(std::uint16_t kind, std::uint64_t a, std::uint64_t b = 0, std::uint64_t c = 0);
// Logs one recorded draw by index, if it is still in the ring.
void describe_draw_record(std::uint64_t index);
// Its pipeline's name, or null once the ring has moved past it.
const char* draw_record_name(std::uint64_t index);
void surface_queue_writeback(std::uint64_t base);  // after a storage-image dispatch; guest memory is not written
bool texture_dump_locked(std::uint64_t base, const char* path, std::uint32_t level = 0, std::uint32_t layer = 0);  // the surface at `base` (blitted to RGBA8) as a PNG or PPM, by the path
// One line on the sampled surface at `base` - its image, its source layout and
// how it has been kept up to date - for the F12 dump's texture table; empty
// when there is none.
std::string texture_describe_locked(std::uint64_t base);
// A ring of the events that decide what a texture holds - storage dispatches,
// copies and fills, render targets, surface replacements and uploads - each
// with the guest range it touched. The F12 dump lists, under every texture it
// describes, the events that touched that texture's memory (tex_events_for),
// then the most recent ones (tex_events_write). printf-style, but only the
// arguments are kept: the text is made when a dump asks for it (making it at
// every fill and copy was 0.4% of the command processor). The format is
// checked as printf's; the kept kinds follow from its conversions.
struct TexEventArgs {
    static constexpr unsigned kArgs = 16, kStrings = 96;
    std::uint64_t args[kArgs];
    char strings[kStrings];  // the %s arguments, each ending in a 0; args hold their offsets
    unsigned n = 0, used = 0;
    TexEventArgs() { strings[kStrings - 1] = 0; }
    template <class T> void put(T v) {
        if constexpr (std::is_same_v<T, const char*> || std::is_same_v<T, char*>) {
            put_string(v);
        } else if constexpr (std::is_floating_point_v<T>) {
            const double d = static_cast<double>(v);
            std::uint64_t bits;
            std::memcpy(&bits, &d, sizeof(bits));
            put_bits(bits);
        } else if constexpr (std::is_enum_v<T>) {
            put(static_cast<std::underlying_type_t<T>>(v));
        } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
            put_bits(static_cast<std::uint64_t>(static_cast<std::int64_t>(v)));
        } else if constexpr (std::is_integral_v<T>) {
            put_bits(static_cast<std::uint64_t>(v));
        } else {
            static_assert(std::is_pointer_v<T>, "tex_event: an argument printf would not take");
            put_bits(reinterpret_cast<std::uintptr_t>(v));
        }
    }
    void put_string(const char* s) {
        if (used >= kStrings) {
            put_bits(kStrings - 1);  // always 0
            return;
        }
        put_bits(used);
        while (s && *s && used < kStrings - 1) strings[used++] = *s++;
        strings[used++] = 0;
    }
    void put_bits(std::uint64_t b) {
        if (n < kArgs) args[n++] = b;
    }
};
void tex_event_keep(std::uint64_t lo, std::uint64_t bytes, const char* fmt, const TexEventArgs& args);
template <class... A> void tex_event_args(std::uint64_t lo, std::uint64_t bytes, const char* fmt, A... a) {
    TexEventArgs k;
    (k.put(a), ...);
    tex_event_keep(lo, bytes, fmt, k);
}
inline void tex_event_format(const char*, ...) __attribute__((format(printf, 1, 2)));
inline void tex_event_format(const char*, ...) {}
#define tex_event(lo, bytes, ...)                              \
    do {                                                       \
        if (false) ::gpu::tex_event_format(__VA_ARGS__);       \
        ::gpu::tex_event_args((lo), (bytes), __VA_ARGS__);     \
    } while (0)
void tex_events_for(std::FILE* f, std::uint64_t lo, std::uint64_t bytes);
void tex_events_write(std::FILE* f);
// The guest bytes a cached surface covers (0 when there is none).
std::size_t texture_src_bytes_locked(std::uint64_t base);
void textures_record_ahead_locked();                // the made-ahead uploads whose copy is done, recorded into this submission
void textures_before_submit(bool in_draw = false);  // the uploads this submission copies are untiled (their prep pool jobs done); in the middle of a draw (submit_in_draw_locked), that alone
void textures_prewait_for_submit();                 // without g.mu: the same wait for the jobs queued so far, so the one under it is short
// Creation-time upload and destruction (see gpu.h's entry points).
// `deferrable`: the creating thread's job (host_gpu_texture_create_ahead), whose upload may be recorded once its
// copy is done (BBHOST_GXVK_AHEAD_DEFER, textures.cpp).
bool textures_create_ahead_locked(const std::uint32_t* tsharp, std::uint64_t gen = 0, bool deferrable = false);
bool textures_upload_region_locked(std::uint64_t base, const std::uint32_t* tsharp, std::uint64_t gen, std::uint32_t mip, std::uint32_t layer, std::uint32_t x,
                                   std::uint32_t y, std::uint32_t w, std::uint32_t h, const void* data, std::size_t bytes, std::uint32_t row_bytes);
bool textures_copy_image_region_locked(const GpuImageCopy& c);
// A colour target created where a shader stored a texture of its size and
// texel size: that texture's level 0 is copied into the target's layer 0
// (rt_image). False when there is no such texture.
bool textures_carry_into_target_locked(std::uint64_t base, std::uint32_t width, std::uint32_t height, std::size_t bytes_per_pixel,
                                       VkImage target);
void textures_retire(std::uint64_t base, std::size_t bytes, std::uint64_t after_submitted, std::uint64_t gen = 0);
// A YEBIS texture's update kept for the texture made for it (host/tex_update.h); false when none is kept
// (BBHOST_YEBIS_UPDATE_AT_MAKE=0, no resource). Any thread: its own lock.
bool textures_yebis_update(struct TexUpdate&& u);
// While on, the resources that die are a size change's old ones
// (host_gpu_targets_rebuild): their retirements say so.
void textures_rebuild_window(bool on);
// Every texture image made from [lo, hi) dropped now (host_gpu_forget_region);
// how many.
std::uint64_t textures_forget_region_locked(std::uint64_t lo, std::uint64_t hi);
// The generation of the live GX texture that takes a dead resource's image
// (0: none, and the image goes): one made without data at the dead
// resource's memory, or one covering the image [image_base, +image_bytes)
// whole - the image the address rule kept. A texture made with data has
// texels of its own (made ahead, or at its first bind). `depth`: the image's
// kind, 1 a depth one, 0 a colour one; it goes only to a texture bound as
// such (gx_bound_as_depth), the other's texels mean nothing to it. -1: to any.
std::uint64_t gx_successor_gen(std::uint64_t dead_memory, std::uint64_t image_base, std::size_t image_bytes, int depth = -1);
void textures_gx_written(std::uint64_t base, std::size_t bytes);  // a texture GX mapped (host_gpu_texture_written)
void textures_submitted(int slot);                  // the recorded write-backs belong to this submission
void textures_retired(int slot);                    // that submission completed: copy them to guest memory

// render.cpp
void render_end_pass_locked();   // ends dynamic rendering if active (before dispatch/flush)
void render_report();
// `by_fsr`: set to whether FSR 1 upscaled it (else a blit stretched or copied it).
bool render_blit_display_locked(VkCommandBuffer cmd, std::uint64_t display_va, VkImage dst, VkRect2D area, VkExtent2D src,
                                std::uint32_t src_x = 0, std::uint32_t src_y = 0, VkImageView dst_view = VK_NULL_HANDLE,
                                bool* by_fsr = nullptr);
// host/fsr.cpp: FSR 1 from [src_x, src_y, sw x sh] of `src` into `area` of
// `dst`; false when it cannot (the caller blits). `dst_view`, when `dst`
// takes storage writes: the last pass writes it directly. `use`: 0 the
// display buffer, 1 frame generation's HUD-less picture - each its own sets
// and targets, so both can be recorded in one command buffer.
bool fsr_upscale_locked(VkCommandBuffer cmd, VkImage src, VkFormat src_format, std::uint32_t src_w, std::uint32_t src_h,
                        std::uint32_t src_x, std::uint32_t src_y, std::uint32_t sw, std::uint32_t sh, VkImage dst, VkRect2D area,
                        VkImageView dst_view = VK_NULL_HANDLE, unsigned use = 0);
// Command-processor pipeline builds so far: [0] translate us, [1] modules us, [2] vkCreateGraphicsPipelines us,
// [3] stage translations, [4] stages the cache served (with BBHOST_STAGE_CACHE=0: translations whose key was seen before).
void render_pipeline_time_us(std::uint64_t out[5]);
// host_gpu_pipeline_work's graphics part, [0..11].
void render_pipeline_work(std::uint64_t out[12]);
// Compute pipelines a dispatch built on the command processor so far: [0] microseconds, [1] count.
void compute_pipeline_work(std::uint64_t out[2]);
// A shader copies a render target's memory elsewhere: copy the image into a snapshot at dst
// (or into the target there of its shape); a copy one smaller destination long gets the
// source's top-left overlap (copy_overlap_locked). `via` names the copy in the log; a copy
// from a target it refuses is counted and logged once per pair (render_target_copy_report).
bool render_copy_target_locked(std::uint64_t src_base, std::uint64_t dst_base, std::size_t bytes, const char* via);
// The 5-second report's line: copies into images, and the ones refused by reason.
std::string render_target_copy_report();

// ---- recorder.cpp: the command stream (BBHOST_RECORDER, BBHOST_STREAM_SUBMIT) ----
// The command buffer being recorded, once the recorder has replayed every
// block handed to it: whatever records next lands after them. Under g.mu.
VkCommandBuffer g_cmd();
// BBHOST_GPU_PROFILE=2: a recording site (g_cmd()'s caller) noted for the gap
// the next profiled draw or dispatch closes.
void profile_note_site_locked(void* site);
void recorder_drain();
bool recorder_enabled();
std::string recorder_report();
// The stream carries the command buffers too: the recorder begins and ends
// them and hands their submissions to bb-submit, and rec() appends ops
// (BBHOST_STREAM_SUBMIT, on unless 0, and the recorder on).
bool stream_on();
// An open draw's packet that an op or an in-place command must follow is split
// (DrawCmds::split): the draw goes on in a fresh packet. BBHOST_STREAM_SPLIT=0:
// the rest of the draw is recorded in place, as before.
bool stream_split_on();
// Until submission `serial` has gone to the queue (or failed): a fence the
// command processor waits for must have been submitted. Under g.mu.
void stream_wait_submitted(std::uint64_t serial);
// Until the recorder has replayed every block published so far (queue_drain;
// any thread but the recorder).
void stream_drain_published();
std::string stream_last_op();  // for the device-loss and hang reports
// gpu.cpp: a submission handed to bb-submit, or submitted here under the
// queue's lock without it; `serial` (a game submission's Gpu::flushes, ~0
// otherwise) and `foreign_id` (kForeignSubmit's) are published once it went.
void stream_submit_job(const VkCommandBuffer* cmds, std::uint32_t ncmds, VkSemaphore wait, VkPipelineStageFlags wait_stage, VkSemaphore signal,
                       VkFence fence, std::uint32_t items, std::uint64_t serial, std::uint64_t foreign_id, VkCommandBuffer xfer = VK_NULL_HANDLE,
                       std::uint64_t ring_wait = 0, std::uint64_t wait_value = 0, PresenterHold hold = nullptr, std::uint64_t hold_arg = 0);
std::uint64_t stream_submitted_serial();  // the game submissions gone to the queue: the last one's serial + 1
std::uint64_t timeline_waits_ahead();     // the waits for the timeline that went to the driver before their submission had
// What a submission costs on its way (recorder.cpp reports it): the command
// buffers' begin and end, wherever they run; slot retirement and its fence
// wait.
struct StreamStats {
    std::atomic<std::uint64_t> endbegin_ns{0}, endbegin_n{0}, retire_ns{0}, retires{0}, fence_ns{0}, submits{0};
};
extern StreamStats g_stream_stats;
// The self-test (stream_selftest.cpp): the recorder's mode between rounds -
// 0 none (everything in place), 1 inline, 2 its thread - and whether the
// stream carries the submissions. False while anything is open or recording.
bool stream_test_set_mode(int mode, bool submit);
struct StreamTestCounts {
    std::uint64_t blocks = 0, draws = 0, ops = 0, submits = 0, drains = 0, drain_waits = 0;
};
StreamTestCounts stream_test_counts();
extern std::atomic<std::uint64_t> g_validation_messages;  // gpu.cpp: what BBHOST_VK_VALIDATE=1's layer reported
// BBHOST_VK_VALIDATE=1's census (gpu.cpp): an object named for the layer's
// messages - a draw's pipeline by its programs - and, for the messages that
// name none (a pipeline's creation), what the thread is building while a
// ValidationScope lives. Both cost a branch with the layer off.
bool validation_on();
void vk_debug_name(VkObjectType type, std::uint64_t handle, const char* name);
// The layer's messages name an image by its handle alone: with it on, what the image is, its guest address (0: none),
// size and format.
void vk_name_image(VkImage image, const char* what, std::uint64_t base, const VkImageCreateInfo& ici);
extern thread_local constinit const char* t_validation_scope;
struct ValidationScope {
    const char* prev;
    explicit ValidationScope(const char* what) : prev(t_validation_scope) { t_validation_scope = what; }
    ~ValidationScope() { t_validation_scope = prev; }
    ValidationScope(const ValidationScope&) = delete;
    ValidationScope& operator=(const ValidationScope&) = delete;
};

// Flushes this core's write-combining buffers. AMD's Windows driver records
// into write-combined memory, and a release store does not order those
// buffers against another core (recorder.cpp, "Write combining"): every
// hand-over of a command buffer, or of host-visible memory the GPU reads,
// fences first.
inline void write_combine_fence() {
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// The command processor's vkCmd* calls without the command buffer: with the
// stream on, each appends an op the recorder replays in order (its arrays
// copied, so the caller's may go at once); otherwise each records in place on
// g_cmd()'s command buffer. Under g.mu.
class Rec {
public:
    // Stream only (stream_on()): the slot's command buffer begun; ended and
    // its submission handed over (published at once); another thread's
    // command buffer submitted in stream order, an id host_gpu_wait_submitted
    // takes.
    void begin(VkCommandBuffer cmd);
    void end_submit(const stream::EndSubmit& s);
    // The recording goes on in cut.rest, which is g.cmd_ from here on, with nothing bound in it.
    void cut(const stream::Cut& cut);
    std::uint64_t foreign_submit(VkCommandBuffer cmd, VkSemaphore wait, VkPipelineStageFlags wait_stage, VkSemaphore signal, VkFence fence,
                                 PresenterHold hold, std::uint64_t hold_arg);
    void pipeline_barrier(VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep, std::uint32_t nmem,
                          const VkMemoryBarrier* mem, std::uint32_t nbuf, const VkBufferMemoryBarrier* buf, std::uint32_t nimg,
                          const VkImageMemoryBarrier* img);
    void transfer_barrier(bool begin);  // record_transfer_barrier
    void copy_order_barrier();          // record_copy_order_barrier
    void end_rendering(bool barrier);   // record_end_rendering
    void begin_rendering(const VkRenderingInfo& ri);
    void fill_buffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, std::uint32_t data);
    // vkCmdUpdateBuffer: `size` bytes of `data` (a multiple of 4, at most
    // 64 KiB), copied into the stream at once.
    void update_buffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, const void* data);
    void copy_buffer(VkBuffer src, VkBuffer dst, std::uint32_t n, const VkBufferCopy* regions);
    void copy_buffer_to_image(VkBuffer buffer, VkImage image, VkImageLayout layout, std::uint32_t n, const VkBufferImageCopy* regions);
    void copy_image_to_buffer(VkImage image, VkImageLayout layout, VkBuffer buffer, std::uint32_t n, const VkBufferImageCopy* regions);
    void clear_color_image(VkImage image, VkImageLayout layout, const VkClearColorValue& color, std::uint32_t n,
                           const VkImageSubresourceRange* ranges);
    void reset_query_pool(VkQueryPool pool, std::uint32_t first, std::uint32_t count);
    void begin_query(VkQueryPool pool, std::uint32_t query, VkQueryControlFlags flags);
    void end_query(VkQueryPool pool, std::uint32_t query);
    void copy_query_results(VkQueryPool pool, std::uint32_t first, std::uint32_t count, VkBuffer dst, VkDeviceSize offset, VkDeviceSize stride,
                            VkQueryResultFlags flags);
    void write_timestamp(VkPipelineStageFlagBits stage, VkQueryPool pool, std::uint32_t query);
    void bind_pipeline(VkPipelineBindPoint bind_point, VkPipeline pipeline);
    void bind_sets(VkPipelineBindPoint bind_point, VkPipelineLayout layout, std::uint32_t first, std::uint32_t n, const VkDescriptorSet* sets,
                   std::uint32_t ndynamic = 0, const std::uint32_t* dynamic = nullptr);
    void push_constants(VkPipelineLayout layout, VkShaderStageFlags stages, std::uint32_t offset, std::uint32_t size, const void* data);
    // vkCmdPushDescriptorSetKHR of n storage buffers into set `set` (a
    // dispatch's, ComputeLean).
    void push_buffers(VkPipelineBindPoint bind_point, VkPipelineLayout layout, std::uint32_t set, std::uint32_t n, const std::uint32_t* bindings,
                      const VkDescriptorBufferInfo* infos);
    // vkUpdateDescriptorSets at this point of the stream (a set the op
    // stream's earlier commands may still bind in this command buffer).
    void update_sets(std::uint32_t n, const VkWriteDescriptorSet* writes);
    void dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z);
    void dispatch_indirect(VkBuffer buffer, VkDeviceSize offset);
    // vkCmdDraw of the host's own, one instance, inside a begin_rendering of its own: the viewport and the scissor it
    // draws with go with it.
    void draw(const VkViewport& viewport, const VkRect2D& area, std::uint32_t vertices);
    void marker(std::uint32_t value);  // gpu_write_markers
    // The markers' window begins or ends here (host/gpu_markers.h Window;
    // `value` its window_value): recorder.cpp record_marker_window.
    void marker_window(std::uint32_t value);
    void clear_depth_stencil_image(VkImage image, VkImageLayout layout, const VkClearDepthStencilValue& value, std::uint32_t n,
                                   const VkImageSubresourceRange* ranges);
    void copy_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n, const VkImageCopy* regions);
    // The same regions blitted (nearest): a copy between two formats of other sizes - a Native+
    // chain target (RGBA16F) and the game's 8-bit image of it.
    void blit_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n, const VkImageCopy* regions);
};
Rec& rec();
// vkCmdBlitImage of copy regions, nearest (Rec::blit_image).
void record_blit_regions(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n,
                         const VkImageCopy* regions);

// State a pipeline linked from libraries takes per draw.
struct DrawLibraryState {
    VkCullModeFlags cull = 0;
    VkFrontFace front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    VkBool32 depth_test = 0, depth_write = 0, bounds_test = 0, stencil_test = 0;
    VkCompareOp depth_compare = VK_COMPARE_OP_NEVER;
    VkStencilOpState front_ops{}, back_ops{};
    // Depth bias: the pre-rasterization libraries enable it with dynamic
    // values, which are 0 for a state without one.
    float bias_constant = 0.0f, bias_clamp = 0.0f, bias_slope = 0.0f;
    VkBool32 depth_clamp = 0;  // under g.dynamic_depth_clamp
    std::uint32_t shading_rate = 0;  // under g.vrs: 0 one shade a pixel, 1 one a 2x2 block (Effects shading Half)
};
struct DrawCall {
    // kRegions: the glow's regions (record_glow_regions) over a target `count` x `instances` pixels.
    enum Kind { kDirect, kIndexed, kIndirect, kIndexedIndirect, kRegions } kind = kDirect;
    std::uint32_t count = 0, instances = 0;
    std::int32_t vertex_offset = 0;
    VkBuffer buffer = VK_NULL_HANDLE;  // indirect arguments
    VkDeviceSize offset = 0;
    // An occlusion query around the draw: its coverage (BBHOST_GLITCH=1) or
    // the PS4's sample counters (occlusion.cpp).
    VkQueryPool query_pool = VK_NULL_HANDLE;
    std::uint32_t query = 0;
    VkQueryControlFlags query_flags = 0;
    // Counted by fragments (occlusion.cpp): the draw with this pipeline - its
    // own with the counting stage - bound, then query_restore bound again.
    VkPipeline query_pipeline = VK_NULL_HANDLE, query_restore = VK_NULL_HANDLE;
    // An indexed draw cut down to what may be on the screen (host/draw_runs.h): these ranges of its index list, in order, and
    // nothing at all where there is none.
    bool cut = false;
    std::uint32_t nranges = 0;
    const mesh_runs::Range* ranges = nullptr;
    const std::string* who = nullptr;  // checked (BBHOST_MESH_RUNS=2): its pipeline's name
    float nearest = -1.0f;             // ... and the depth that passes its depth test whatever is there (-1: none does)
};
constexpr std::uint32_t kMaxVertexBindings = 16;
void record_library_state(VkCommandBuffer cmd, const DrawLibraryState& s, bool has_depth_bounds);
void record_stencil_words(VkCommandBuffer cmd, const std::uint32_t words[6]);
void record_draw_call(VkCommandBuffer cmd, const DrawCall& call, const VkViewport* viewport = nullptr);  // (null: not known here)
// BBHOST_MESH_RUNS=2 (draw_runs_check.cpp): what a cut call leaves out, drawn after it in a query that counts its samples; and
// the report's line on all of them, empty before the first.
void record_left_out(VkCommandBuffer cmd, const DrawCall& call, const VkViewport* viewport);
std::string left_out_report();
// Whether the graphics card is what the frame rate waits for (host/card_limit.cpp): the device has a saving that goes by it;
// and a submission of the renderer's is about to go to the queue, with everything up to the timeline's value `before` handed
// over ahead of it.
void card_limit_start();
// BBHOST_TEST_CARD_LIMIT, or -1: 0 and 1 are taken for the answer, the signs counted all the same, and with a higher number it
// changes every so many frames, wherever the thread that draws is, for the savings' checks too.
int card_limit_told();
void card_limit_submits(std::uint64_t before);
// Native+ HDR: the draw again with `second` bound, then `restore` (DrawCmds::second_draw).
void record_second_draw(VkCommandBuffer cmd, VkPipeline second, VkPipeline restore, const DrawCall& call);

// Draws whose call was kept back (DrawCmds::draw_held), since the start: put into the stream ahead of what came next, and
// left out for the draw over them; and what the last one put in went ahead of.
struct HeldDraws {
    std::uint64_t held = 0, released = 0, left_out = 0;
    const char* last_before = "";
};

// A draw of a pass whose walls go first (BBHOST_DEPTH_FIRST, host/depth_first.h): what it does to the pass, and its own walls
// with what their depth is drawn with, beside the sets, constants and vertices of the draw.
struct DrawFront {
    depth_first::Effect effect;
    const std::string* who = nullptr;  // its pipeline's name, which stays
    VkPipeline pipeline = VK_NULL_HANDLE;  // the walls'; null: none of the draw goes first
    VkViewport viewport{};
    VkRect2D scissor{};
    VkCullModeFlags cull = 0;
    VkFrontFace face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    VkBool32 depth_clamp = 0;  // under g.dynamic_depth_clamp
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize at = 0;
    VkIndexType type = VK_INDEX_TYPE_UINT16;
    std::uint32_t nranges = 0;
    const mesh_runs::Range* ranges = nullptr;
};
// How often it was so in the run so far; empty with the switch off or no such pass drawn (recorder.cpp).
std::string walls_first_report();

// One draw's descriptor writes and commands. Deferred (and the recorder on),
// they go into a packet the recorder thread replays, handed over when this
// is destroyed or publish() is called; otherwise each is recorded at once.
// Under g.mu, one at a time.
class DrawCmds {
public:
    DrawCmds() = default;  // no packet until start()
    explicit DrawCmds(bool deferred);
    ~DrawCmds();
    // The packet, when `deferred` and the recorder is on. One started earlier
    // is kept, or handed to the recorder when `deferred` is false.
    void start(bool deferred);
    // BBHOST_RUN_COMMIT: the packet numbered `number`, reserved at a run's fork
    // (recorder_reserve_packets). In a part (`part`) it stays out of the
    // stream when published - the command processor appends it in its order
    // at the join (recorder_append_packet) - and never becomes the open draw.
    void start_reserved(std::uint64_t number, bool part);
    // Stage 4b.1b: a pool thread's list packet (recorder_list_packet), kept
    // out of the stream when published - the command processor splices it.
    void start_list(void* packet);
    DrawCmds(const DrawCmds&) = delete;
    DrawCmds& operator=(const DrawCmds&) = delete;
    bool deferred() const { return packet_ != nullptr; }
    std::uint64_t number() const;  // its packet's number (0: none)
    void publish();
    // Published now, an op or an in-place command to follow what it holds, and
    // the draw goes on in a fresh packet (BBHOST_STREAM_SPLIT=0: in place).
    void split();
    void update_sets(const VkWriteDescriptorSet* writes, std::size_t n);
    // The draw's own writes, taken rather than copied: `writes` and `images`
    // are swapped with the packet's spent vectors (their buffers, which the
    // writes point into, move with them); `buffers` and the `n_extra` infos
    // at `extra` (the params blocks, on the stack) are copied. Afterwards the
    // caller's `writes` and `images` hold nothing it wrote.
    void take_sets(std::vector<VkWriteDescriptorSet>& writes, std::vector<VkDescriptorImageInfo>& images,
                   const std::vector<VkDescriptorBufferInfo>& buffers, const VkDescriptorBufferInfo* extra, std::size_t n_extra);
    // `discard`: the pipeline takes rasterizer discard as a dynamic state, set
    // on after it is bound (a draw PA_CL_CLIP_CNTL's DX_RASTERIZATION_KILL kills).
    void bind_pipeline(VkPipeline pipeline, bool discard = false);
    void library_state(const DrawLibraryState& s, bool has_depth_bounds);
    // `dynamic`: the params blocks' offsets (set_cache_on()), else null.
    // `bindless`: the pipeline's stages read the global set, bound as set 3.
    void bind_sets(VkPipelineLayout layout, const VkDescriptorSet sets[2], const std::uint32_t* dynamic = nullptr, bool bindless = false);
    // Constant buffers into set 2 (cb_push_on()): `n` bindings and their ranges; bit k of `uniform`, binding k a uniform
    // buffer (a lift's, gcn::cb_uniform_mask), else a storage buffer.
    void push_buffers(VkPipelineLayout layout, const std::uint32_t* bindings, const VkDescriptorBufferInfo* infos, std::uint32_t n,
                      std::uint32_t uniform = 0);
    // One more set at `index`, after bind_sets' (a pipeline's own, past the
    // shared layout's sets), with up to two dynamic offsets.
    void bind_stage_set(VkPipelineLayout layout, std::uint32_t index, VkDescriptorSet set, std::uint32_t dynamic_count = 0,
                        const std::uint32_t* dynamic = nullptr);
    void viewport(const VkViewport& vp);
    void scissor(const VkRect2D& sc);
    void depth_bounds(float lo, float hi);
    void stencil(const std::uint32_t words[6]);
    void blend_constants(const float c[4]);
    void index_buffer(VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
    // `strides`, or null: the bindings' strides for a pipeline whose strides are dynamic (vkCmdBindVertexBuffers2).
    void vertex_buffers(std::uint32_t n, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* strides = nullptr);
    void marker(std::uint32_t value);  // AMD's buffer markers before the draw (gpu_write_markers)
    void front(const DrawFront& f);    // (a draw recorded in place has none: no wall goes first behind it)
    void draw(const DrawCall& call);
    // The draw, its call kept back until the next thing goes into the stream or is recorded in place, which it then goes
    // ahead of: everything it binds is recorded where it stands. False, and drawn like any other, where it cannot be (no
    // packet, a run part's, an indirect draw, a query around it). `pair`: what it and the draw over it are the two draws of.
    bool draw_held(const DrawCall& call, const void* pair = nullptr);
    // A draw that writes every channel of every pixel the first of its pair did, into the same target: that one's call, if
    // it is still kept back when this packet goes into the stream, is left out. Any record between the two has put it in,
    // and this one draws over it: the same picture either way.
    void draw_over(const DrawCall& call, const void* pair = nullptr);
    static bool held(const void* pair);  // the call of `pair`'s first draw is kept back now (under g.mu)
    static const HeldDraws& held_counts();
    // Native+ HDR: after the draw, the same draw with `second` bound, then `restore` bound again
    // (a composite's HDR draw, host/nativeplus.h).
    void second_draw(VkPipeline second, VkPipeline restore, const DrawCall& call);
    // Ending the current pass (vkCmdEndRendering and, unless `barrier` is
    // false, the barrier after it) and beginning one. False when the packet
    // cannot take them in order (commands after them are already in it): the
    // caller records in place.
    bool end_rendering(bool barrier = true);
    bool begin_rendering(const VkRenderingInfo& ri);
    // A transfer batch's barriers and its buffer copies, replayed
    // after a pass end and before a pass begin in the same packet: a copy
    // token or a CP write recorded here does not wait for the recorder to
    // finish the draws before it, as recording in place does (g_cmd()).
    // False when the packet cannot take them in order, or is full.
    bool transfer_begin();
    bool copy_buffer(VkBuffer src, VkBuffer dst, const VkBufferCopy& region);
    // The next copy waits for the batch's copies before it (record_copy_order_barrier).
    bool copy_order();
    bool transfer_end();
    // A render target's top-left width x height into an image of its own
    // (record_region_copy), after the transfer batch and before the pass
    // begin. False when the packet cannot take it in order, or is full.
    bool copy_region(VkImage src, VkImage dst, std::uint32_t width, std::uint32_t height, bool dst_initialised);
    // The draw whose packet is open, if any. g_cmd() hands it to the
    // recorder first, so nothing recorded in place overtakes it.
    static DrawCmds* open();
    bool holds_commands() const;
    // Whether an op may come now with the draw going on in a packet behind it (split()).
    bool goes_on() const;

private:
    void* packet_ = nullptr;
    bool part_ = false;   // a run part's packet (start_reserved)
    bool fresh_ = false;  // its packet taken by start(), numbered in stream order: split() may take another
    bool held_ = false, over_ = false;  // draw_held, draw_over: what publish() does with the call, or with the one kept back
    const void* pair_ = nullptr;        // ... and of which pair
};
// BBHOST_RUN_COMMIT (recorder.cpp): whether draws are recorded on the
// recorder's thread (the forks need it); `n` packet numbers reserved for a
// run, waiting for the recorder while its ring has no room for them (under
// g.mu, nothing open), the first returned; a reserved packet's draw appended
// to the stream in its order at the join; and the appended ops handed over.
bool recorder_threaded();
// Whether the recorder's rest decides by the GPU's load (host/recorder_rest.h: its GPU-bound rest, and its cap rest's
// guard): the recorder's thread runs and BBHOST_RECORDER_REST is its rule (not 0 or always). The GPU busy meter starts
// for it (gpu_busy.cpp busy_init_locked).
bool recorder_rest_reads_gpu_load();
std::uint64_t recorder_reserve_packets(std::uint32_t n);
// The number the command processor's next packet takes (an in-order draw's,
// before its packet starts): with a run's reserved numbers, the stream's order.
std::uint64_t recorder_next_packet();
void recorder_append_packet(std::uint64_t number);
void recorder_publish_appended();
// Stage 4b.1b (gxvk_lists.h splice): the list packet of token slot `index`,
// filled by the pool thread that commits the token's draw; whether the
// recorder has replayed what was last spliced from it (a pool thread reuses it
// only then); and its splice into the stream at the command processor's
// place (under g.mu), its params blocks' offsets patched in first: the commit
// put block k's index k where the offset goes.
void* recorder_list_packet(std::uint64_t index);
bool recorder_list_packet_free(std::uint64_t index);
std::string recorder_list_report();  // chained list packets replayed, and the binds they left out
// (`whole`: a draw cut down to what may be on the screen is drawn whole after all.)
void recorder_splice_list_packet(std::uint64_t index, std::uint64_t id, const std::uint32_t* params_offsets, std::uint32_t nparams, bool whole);
// Stage 4b.2 (render.cpp lists_segment, host_gpu_splice_segment): whether a
// list packet is a plain draw a segment takes as it is; and its dynamic
// offsets' count and values (its params blocks' indices).
bool recorder_list_packet_plain(std::uint64_t index);
bool recorder_packet_replayed(std::uint64_t number);  // the recorder replayed draw packet `number`
std::uint32_t recorder_list_packet_dynamic(std::uint64_t index, std::uint32_t (&out)[2]);
void recorder_splice_list_run(const std::uint64_t* indices, const std::uint64_t* ids, const std::uint32_t (*dyn)[2], const bool* whole, std::uint32_t n);
// The draw draw_impl is resolving, its packet started now if it has none
// (render.cpp): a region copy made while its images are prefetched goes in it
// with the pass end before it. Null outside a draw, or when it records in place.
DrawCmds* draw_packet_early_locked();
// The barrier render_end_pass_locked records after vkCmdEndRendering.
void record_end_rendering(VkCommandBuffer cmd, bool barrier = true);
void record_pass_barrier(VkCommandBuffer cmd);  // what makes a pass's attachment writes visible to everything after
// BBHOST_BARRIER_MASKS (on unless 0; gpu.cpp): the barriers after a pass and
// a dispatch name every access that can follow - shader stores before a pass
// ends, vertex fetch and attachments after a dispatch.
bool barrier_masks_fixed();
// A transfer batch's barrier: into the transfer stage (`begin`), or out of it.
void record_transfer_barrier(VkCommandBuffer cmd, bool begin);
// Inside a batch: the transfers recorded before it finish before the ones after.
void record_copy_order_barrier(VkCommandBuffer cmd);
// A render target's top-left width x height copied into `dst` (textures.cpp
// rt_copied_view), with the barriers around it; `dst` starts undefined until
// its first copy.
void record_region_copy(VkCommandBuffer cmd, VkImage src, VkImage dst, std::uint32_t width, std::uint32_t height, bool dst_initialised);

// ---- descriptor sets cached by content (render.cpp, BBHOST_SET_CACHE) ----
// On (the default), a stage's params block is a dynamic uniform buffer - the
// whole ring at offset 0, one block long, its offset given when the set is
// bound - and constant buffers are bound whole, their offsets in the params.
// A set then holds only its layout's views, samplers and buffer handles, and
// ~99% of a frame's sets repeat one already made.
bool set_cache_on();
// Constant buffers go in a push-descriptor set of their own (set 2) rather
// than in the stage's set, which the cache then keys without them: with the
// cache, whenever the device has push descriptors.
bool cb_push_on();
// Pushed constant buffers bound at their V# bases, shaders translated with
// TranslateOptions::cb_bias_zero (render.cpp, BBHOST_CB_EXACT).
bool cb_exact_bindings();
// A dispatch's storage buffers (ComputeLean::meta's), resolved as a draw's
// are - bound where they are, or copied as recorded for memory the game
// writes on the CPU - into params (cb_valid, biases, strides) and `infos`,
// one a buffer. The dispatch's own stores must be noted as GPU writes first
// (gpu_writes_note_locked), so nothing it writes is read from a copy.
// render.cpp; under g.mu, with the dispatch's recording begun.
void resolve_dispatch_buffers(const gcn::TranslateResult& meta, const char* name, const std::uint32_t* user, gcn::StageParams& params,
                              std::vector<VkDescriptorBufferInfo>& infos);
// BBHOST_PIPELINE_STATS=<name>: whether a compute shader is named, and its
// pipeline's statistics and disassembly to build/pipeline-stats (render.cpp).
bool compute_pipeline_stats_wanted(const std::string& name);
void write_compute_pipeline_stats(VkPipeline p, const std::string& name);
// (test) BBHOST_PIPELINE_BLOB=<name>: whether a compute shader is named, and its
// optimized build again into an empty pipeline cache, the cache's data written
// to build/pipeline-blob (render.cpp).
bool compute_pipeline_blob_wanted(const std::string& name);
void compute_pipeline_blob(const VkComputePipelineCreateInfo& cpci, const std::string& file, const std::vector<std::uint32_t>& spirv);
VkDescriptorType params_descriptor_type();
// The params descriptor with the cache on (set up with the ring).
extern VkDescriptorBufferInfo g_params_desc;
// A view is being let go: the cached sets that hold it are dropped. Under g.mu.
void set_cache_forget_view_locked(VkImageView view);
// Every cached set is dropped (a buffer they may name is being let go: a
// retired window import, without push descriptors). Under g.mu.
void set_cache_drop_all_locked();
std::string set_cache_report();

}  // namespace gpu
