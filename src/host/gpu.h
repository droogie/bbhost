#pragma once

// Host GPU executor: runs translated GCN shaders on Vulkan. Works without a
// window (headless runs execute compute jobs and draws too). Guest direct
// memory is imported into Vulkan through host-pointer import, so shaders
// read and write the same pages the guest sees.

#include <cstddef>
#include <chrono>
#include <cstdint>
#include <string>

struct GxStageRecords;
struct GpuDispatch {
    std::uint64_t code_va = 0;      // guest VA of the shader program (COMPUTE_PGM_LO/HI)
    std::uint32_t rsrc1 = 0;        // COMPUTE_PGM_RSRC1
    std::uint32_t rsrc2 = 0;        // COMPUTE_PGM_RSRC2
    std::uint32_t threads[3] = {1, 1, 1};  // COMPUTE_NUM_THREAD_X/Y/Z
    std::uint32_t user_data[16] = {};      // COMPUTE_USER_DATA_0..15
    std::uint32_t dim[3] = {1, 1, 1};      // DISPATCH_DIRECT workgroup counts
    std::uint64_t indirect_va = 0;         // DISPATCH_INDIRECT: GPU reads {x,y,z} here
    // DB_DEPTH_CLEAR / DB_STENCIL_CLEAR as the register file holds them at the
    // dispatch: a fill of a depth target's HTILE is the engine's fast clear,
    // and the clear values belong to that fill, not to the draw that later
    // binds the target (a draw from a token reads no register).
    std::uint32_t depth_clear = 0, stencil_clear = 0;
    // The counters its ds_append / ds_consume in GDS count in (gcn::
    // TranslateOptions::gds_counters): for GDS dwords gds_base.., the guest
    // word each one is (0: none) and what it starts the dispatch from. GX
    // keeps an append/consume buffer's counter in the word past its records
    // and moves it into GDS before the dispatch and back after (DMA_DATA,
    // gx_commit_compute_stage / gx_dispatch_post) - the initial count of a
    // D3D11 UAV, kept or set. The dispatch counts in the word itself; a set
    // count is written into it first, a count from another word copied in.
    enum GdsStart : std::uint8_t { kGdsKeep, kGdsSet, kGdsCopy };
    struct GdsCounter {
        std::uint64_t word = 0;
        std::uint64_t from = 0;    // kGdsCopy
        std::uint32_t value = 0;   // kGdsSet
        GdsStart start = kGdsKeep;
        std::uint32_t buffer_id = 0;  // the GX id of the buffer the word belongs to, from a token (0: not known)
    };
    static constexpr std::uint32_t kGdsCounters = 8;  // gcn::kGdsCounters
    std::uint32_t gds_base = 0;
    GdsCounter gds[kGdsCounters] = {};
    // The counters came with the dispatch token, from the engine's objects
    // (gx_trace.cpp take_cs_counters: each UAV's word and initial count), not
    // from the DMA_DATA moves through GDS around the dispatch packet.
    bool gds_from_token = false;
    // A dispatch token from GX's compute commit: the compute stage's records,
    // taken at the call from the context's pending state (gx_trace.cpp
    // snapshot_cs_records). The user data the descriptors name is built from
    // them when the dispatch runs (the rest stays user_data's); null for a
    // dispatch from its packet or from another caller.
    const GxStageRecords* cs_records = nullptr;
};

// Everything a draw is decoded from, in register encodings, built
// (src/hle/gx_trace.cpp) from the GX objects the engine's draw call used.
struct GpuDrawInputs {
    std::uint32_t vs_pgm[4] = {};        // SPI_SHADER_PGM_LO/HI/RSRC1/RSRC2_VS
    std::uint32_t ps_pgm[4] = {};        // SPI_SHADER_PGM_LO/HI/RSRC1/RSRC2_PS
    std::uint32_t vs_user[16] = {};      // SPI_SHADER_USER_DATA_VS
    std::uint32_t ps_user[16] = {};      // SPI_SHADER_USER_DATA_PS
    // A tessellated draw, from its GX objects rather than the
    // register file. `tess` says the rest of these are set; vs_pgm/vs_user are
    // then the domain shader's, which is the hardware's vertex stage.
    bool tess = false;
    std::uint32_t ls_pgm[4] = {}, hs_pgm[4] = {};
    std::uint32_t ls_user[16] = {}, hs_user[16] = {};
    std::uint32_t stages = 0;        // VGT_SHADER_STAGES_EN
    std::uint32_t ls_hs_config = 0;  // VGT_LS_HS_CONFIG
    std::uint32_t tf_param = 0;      // VGT_TF_PARAM
    std::uint32_t hos_max = 0, hos_min = 0;
    // A draw that binds a geometry shader (gcn/lift.h GsLift),
    // from its GX objects: `gs` says the rest of these are set. vs_* and the
    // PS linkage above stay the ES's - what the draw is drawn with where the
    // GS's pipeline is not made (today's VS/PS) - and these are the GS's: its
    // stage registers, its copy shader's program and PA_CL_VS_OUT_CNTL, the
    // PS inputs linked to the copy shader's outputs (as GX links them to a
    // VS's), its output primitive, GSVS vertex size and most vertices, and
    // the ES's ring vertex size. Its records are stage[kGxRecordGs].
    bool gs = false;
    std::uint32_t gs_pgm[4] = {};       // SPI_SHADER_PGM_LO/HI/RSRC1/RSRC2_GS
    std::uint32_t gs_copy_pgm[2] = {};  // the copy shader's SPI_SHADER_PGM_LO/HI_VS
    std::uint32_t gs_vs_out_cntl = 0;
    std::uint32_t gs_ps_input_cntl[32] = {};
    std::uint32_t gs_out_prim = 0, gs_vertex_dwords = 0, gs_max_vertices = 0, gs_es_dwords = 0;
    std::uint32_t prim = 0;              // VGT_PRIMITIVE_TYPE
    std::uint32_t target_mask = 0;       // CB_TARGET_MASK
    std::uint32_t cb_shader_mask = 0;    // CB_SHADER_MASK
    std::uint32_t ps_col_format = 0;     // SPI_SHADER_COL_FORMAT
    std::uint32_t color[8][5] = {};      // CB_COLORn BASE, PITCH, SLICE, VIEW, INFO
    // Each target's real extent from its view's texture
    // (engine/gx_resources.h gx_view_extent: (width << 16) | height, 0 when
    // not known), which the registers give only padded; and the depth view's.
    std::uint32_t color_extent[8] = {};
    std::uint32_t depth_extent = 0;
    // The generation of the resource each target's view was made of
    // (gx_view_gen; 0: not known - the view not seen made, or no view: a
    // packet draw, YEBIS's, Scaleform's): the image a draw finds at the
    // target's base is that resource's from the draw on (render.cpp
    // target_image). A session makes far fewer than 2^32 resources.
    std::uint32_t color_gen[8] = {};
    std::uint32_t depth_gen = 0;
    std::uint32_t blend[8] = {};         // CB_BLENDn_CONTROL
    float blend_const[4] = {};           // CB_BLEND_RED..ALPHA
    std::uint32_t depth_control = 0, stencil_control = 0, stencil_ref = 0, stencil_ref_bf = 0;
    float depth_bounds[2] = {0.0f, 1.0f};  // DB_DEPTH_BOUNDS_MIN/MAX
    std::uint32_t render_control = 0, depth_clear = 0, stencil_clear = 0;  // DB_RENDER_CONTROL, DB_DEPTH_CLEAR, DB_STENCIL_CLEAR
    std::uint32_t z_info = 0, stencil_info = 0, z_read_base = 0, depth_size = 0, htile_base = 0;
    std::uint32_t depth_view = 0;  // DB_DEPTH_VIEW: SLICE_START [10:0], SLICE_MAX [23:13]
    std::uint32_t su_sc_mode = 0, clip_cntl = 0, vte_cntl = 0;
    std::uint32_t ps_input_ena = 0, ps_in_control = 0, vs_out_cntl = 0;
    std::uint32_t ps_input_cntl[32] = {};  // SPI_PS_INPUT_CNTL_0..31
    std::uint32_t ps_input_count = 32;     // entries of ps_input_cntl that are set (GX: the PS's inputs)
    float vport[6] = {};                 // PA_CL_VPORT_XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET
    std::uint32_t screen_scissor[2] = {};   // PA_SC_SCREEN_SCISSOR_TL/BR
    std::uint32_t generic_scissor[2] = {};  // PA_SC_GENERIC_SCISSOR_TL/BR
    std::uint32_t vport_scissor[2] = {};    // PA_SC_VPORT_SCISSOR_0_TL/BR
    std::uint32_t sc_mode_cntl_0 = 0;       // PA_SC_MODE_CNTL_0 (bit 1: VPORT_SCISSOR_ENABLE)
    std::int32_t base_vertex = 0;        // VGT_INDX_OFFSET
    // Every field above is set; the draw reads nothing from the
    // register file (a YEBIS token completed from the wrapper's state).
    bool complete = false;
    // The fields only the draw's programs decide - VTE control,
    // the VS output control, the PS input table and enables, the export mask -
    // hashed once on the recording thread (gx_trace.cpp); 0 when not. The
    // pipeline key takes it instead of hashing them again at every draw.
    std::uint64_t program_fp = 0;
};

// One draw as the command processor hands it over: its inputs, built from the
// objects the engine's draw call used (no register file), and its geometry.
struct GpuDraw {
    std::uint32_t index_count = 0;
    std::uint32_t instance_count = 1;
    std::uint64_t index_va = 0;     // 0: non-indexed (DRAW_INDEX_AUTO)
    std::uint32_t index_type = 0;   // 0: 16-bit, 1: 32-bit
    std::uint64_t indirect_va = 0;  // DRAW(_INDEX)_INDIRECT: GPU reads args here
    // The draw's inputs, built from GX's objects (or the middleware's) at the
    // call; a draw without them is not drawn.
    const GpuDrawInputs* gx = nullptr;
    // The GX objects the draw was made with, when it came through a GX method.
    const struct GxDrawObjects* gx_objects = nullptr;
    // Drawn from a host-draw token.
    bool gx_token = false;
    const char* gx_token_kind = nullptr;  // which: "native", "scaleform", "yebis" (diagnostics)
};

// The GX objects behind one GX draw: context, pending-state block, the call
// site of the GX method (Binary Ninja address) and the six stage shader
// objects in D3D11 order (VS HS DS GS PS CS).
struct GxDrawObjects {
    std::uint64_t ctx = 0, state = 0, caller = 0;
    std::uint64_t call_flip = 0;  // the flip counter when the GX method was called
    std::uint64_t shader[6] = {};
    const struct GxDrawRecords* records = nullptr;  // the draw's resource records (null: none taken)
    // The draw's blend, depth-stencil and rasterizer state as
    // engine/gx_state.h ids, taken at the call while the objects were alive;
    // 0 where the registry did not know the object.
    std::uint32_t blend_id = 0, depth_stencil_id = 0, raster_id = 0;
    std::uint32_t call_frame = 0;  // the number of the game's frame the GX method was called in (hle_gnm_call_frame)
    // A plugin's draw restyled into the G-buffer (kGxDrawGbuffer, API 19).
    bool gbuffer = false;
    // Stage 7 (host/mw_native.h): a middleware draw's objects - its library's
    // own, not GX's (mw_native::kYebis, kScaleform) - drawn from GX records
    // built from them.
    std::uint8_t middleware = 0;
    // Where the three ids' descriptions came from (engine/gx_state.h
    // GxStateFrom): GX's objects, or the register words of YEBIS's, Scaleform's
    // or the wrapper's draw, or of a GX object the registry refused.
    std::uint8_t state_from = 0;
    // A plugin's style for its own draws at the call (engine/gx_state.h kGxDraw*; 0: as the game draws it).
    std::uint8_t style = 0;
    // A plugin's shader variant for the draw (plugin API 31's BbDrawEdit::variant):
    // (its override owner << 16) | the variant; its programs' salts are the
    // overrides with that owner's "#<variant>" sources (render.cpp
    // program_variant_salt). 0: none.
    std::uint32_t variant = 0;
    // What a plugin's on_draw changed in it (host/draw_hooks.h kEdited*), for
    // the census of what the pool committed; 0: as the game drew it.
    std::uint8_t edited = 0;
    // The vertex-stage program's object (the domain shader's in a
    // tessellated draw), the pixel shader's and the input layout's, as
    // engine/gx_resources.h ids (0: not known); the renderer finds programs
    // and fetch shaders by these instead of by code address.
    std::uint32_t vs_prog_id = 0, ps_prog_id = 0, il_id = 0;
    // Geometry from the call, for the immediate draws: count,
    // instances and, for indexed draws, the address of the first index
    // (INDEX_BASE + start index * index size, as the input-assembly flush and
    // DRAW_INDEX_OFFSET_2 give it, renamed buffers included). fetch_va is the
    // input layout's fetch shader.
    bool geometry = false, indexed = false, index_known = false;
    std::uint32_t count = 0, instances = 1, index_type = 0;
    std::uint64_t index_va = 0, fetch_va = 0;
    // An indirect draw: the arguments' address (the args
    // buffer's memory plus the call's offset), count and instances then 0.
    std::uint64_t indirect_va = 0;
    // The fetch shader's vertex table as the commit builds it (0x2acfcf0):
    // the VS user-data slot of its address (0xff: none) and the 16-byte V#
    // record per table slot (vtx_valid marks the slots built).
    std::uint8_t vtx_ud = 0xff;
    std::uint16_t vtx_valid = 0;
    std::uint32_t vtx_rec[16][4] = {};
    std::uint64_t vtx_obj[16] = {};  // the buffer object behind each table slot (its home address at +0x20)
    // The index buffer's object (its holder, as the pending state names it;
    // 0: none), and the GX upload heap's hand-outs so far at the call
    // (host/gxvk.h handout_seq: the census's stamp, 0 without it).
    std::uint64_t ib_obj = 0;
    std::uint64_t call_seq = 0;
    // GX on Vulkan (host/gxvk.h): the handle of each vertex slot's buffer and
    // of the index buffer, as their holders carried it at the call (0: none).
    std::uint32_t vtx_handle[16] = {};
    std::uint32_t ib_handle = 0;
    // Vertex and index data as recorded (host/vertex_recorded.h): where each vertex slot's
    // record lay at the call - its buffer's renamed copy (vtx_renamed: in GX's upload heap) or a dynamic buffer's own
    // memory (vtx_dynamic: D3D11 usage 2, not renamed) - and the index buffer's the same (ib_kind).
    std::uint16_t vtx_renamed = 0, vtx_dynamic = 0;
    std::uint8_t ib_kind = 0;  // kIbRenamed, kIbDynamic (host/vertex_recorded.h); 0 anything else
    // BBHOST_GXVK_LISTS=census (host/gxvk_lists.h): the list of its context
    // the draw went into (1 the context's first), 0 without the census.
    std::uint32_t list_seq = 0;
};

// One stage's resource records as the GX commit wrote them for a draw, copied
// at its draw packet's emitter: the
// shader's user-data descriptors ({type, user-data slot, resource slot,
// extra} per dword) and the context's per-slot record arrays.
struct alignas(64) GxStageRecords {
    // What the constructor clears - the counts and the per-slot bits - shares
    // the first cache line. A record set is made for every GX draw on a
    // recording thread and read on the command processor's, so each line the
    // constructor touched had to come back from the CP's core first; spread
    // over the struct they cost ~0.6 us a draw (gx-cost "allocation").
    std::uint32_t ndesc = 0;
    // BBHOST_GX_COST: which constant buffers' contents were hashed at the call
    // (cb_hash).
    std::uint16_t cb_hashed = 0;
    // BBHOST_CB_RECORD_PROOF: which were copied at the call (cb_proof).
    std::uint16_t cb_proofed = 0;
    // The shader object's resource masks (+0x0, +0x8, +0x10), which give the
    // commit's tables their slot ranges: textures 0-63 and 64-127; sampler
    // caches in bits 0-15, constant buffers 16-35, samplers 36-51.
    std::uint64_t mask[3] = {};
    std::uint64_t obj_tex_set = 0;  // a bit per slot with an object
    std::uint32_t obj_smp_set = 0, obj_cb_set = 0;
    std::uint32_t obj_smp_default = 0;  // empty sampler slots: obj_smp holds the 16-byte cache default
    // The context's 0xc0-byte block (ctx+0xb2f0) a descriptor of
    // type 7 (a user-data pointer) or 0x14 (a pointer in the extended block)
    // hands the shader, copied at the call when the stage has one.
    bool has_ctx_block = false;
    // A compute stage's records (a dispatch token's, gx_trace.cpp
    // snapshot_cs_records): the 32-byte "sampler" records (types 2/3, the
    // tables of type 9) are its UAVs' (obj_smp, slots 0-7), the sampler
    // caches (type 4, tables of type 0xa) its samplers' 16-byte records in
    // smp_cache, the constant buffers its 16 slots - the shader's embedded
    // buffer at slot 15 - in cb (obj_cb_set's bits), and a type 6 descriptor
    // is the GDS counter range 0x00200020.
    bool compute = false;
    std::uint16_t cs_smp_set = 0;  // compute: the sampler-cache slots smp_cache holds
    // desc[0..ndesc) hashed at the copy, which keys the
    // renderer's binding plans (how each binding reads these records, worked
    // out once per shader rather than at every draw); 0 for no descriptors.
    std::uint64_t desc_fp = 0;
    // The arrays are not zero-initialized; the counts and bits above say what
    // is valid: desc up to ndesc, cb_hash by cb_hashed, the obj_ arrays by the
    // obj_ bits. The commit's arrays are filled in compare mode only.
    std::uint32_t desc[64];
    std::uint8_t tex[64 * 32];        // texture records, 32 bytes per resource slot
    std::uint8_t smp[16 * 32];        // sampler records, 32 bytes
    std::uint8_t smp_cache[16 * 16];  // 16-byte sampler cache
    std::uint8_t cb[20 * 16];         // constant-buffer records, 16 bytes
    std::uint8_t ext[64 * 4];         // the extended block (user-data slots 16+)
    std::uint8_t ctx_block[0xc0];     // see has_ctx_block
    std::uint64_t cb_hash[14];
    // The same records built from the pending-state slot objects, as a native
    // draw would without the commit: texture views' +0x10 records, sampler
    // objects' +0x0, constant-buffer records from the buffer object (address
    // through the dynamic-buffer lookup 0x2aae840, +0x2c size, 0x1470960's
    // layout adjusted as sub_14710c0(record, 0x6e, 0, 0) does).
    std::uint8_t obj_tex[64 * 32];
    std::uint8_t obj_smp[16 * 32];
    std::uint8_t obj_cb[14 * 16];
    // Stage 4b.3c (host/gxvk_homes.h): per obj_cb record, the handle of the
    // buffer's device-local home when the record names the home (no rename of
    // the buffer in the draw's context), else 0 - written with each record.
    std::uint32_t cb_home[14];
    // The id of the shader-resource view behind each obj_tex
    // record (engine/gx_resources.h; 0 when not registered). A view's T# never
    // changes after it is made, so the id stands for the record.
    std::uint32_t obj_tex_id[64];
    // BBHOST_CB_RECORD_PROOF: each obj_cb buffer's copy taken at the call
    // (host/cb_proof.h handles), valid by cb_proofed.
    std::uint64_t cb_proof[14];
};
static_assert(offsetof(GxStageRecords, desc) <= 64, "what the constructor clears is one line");
struct GxDrawRecords {
    // [0] the stage that binds set 0, [1] the pixel stage, [2] the LS of a
    // tessellated draw. GX's stages are VS/HS/DS/GS/PS, which map onto the
    // pipeline as vertex/control/evaluation/-/fragment: for a tessellated draw
    // the *domain* shader is what binds set 0, so it goes in [0] and GX's VS -
    // the LS - goes in [2], where only its user data is wanted. It binds no
    // images, samplers or buffers in any run, and the control stage is
    // generated, so two sets still cover the pipeline.
    // [3] the hull shader of a tessellated draw: the Forbidden Woods' meshes
    // run the game's own hull (3 control points, computed factors), which
    // needs its user data - its tessellation constants - built like the LS's.
    // In a draw that binds a geometry shader (GpuDrawInputs::gs), which has
    // no hull, [3] is the GS's (kGxRecordGs) and [0] stays GX's VS's - the ES.
    GxStageRecords stage[4];
};
constexpr int kGxRecords = 4;
constexpr int kGxRecordSet0 = 0, kGxRecordPixel = 1, kGxRecordLs = 2, kGxRecordHs = 3, kGxRecordGs = 3;

// Creates the Vulkan instance/device. `instance_exts` are extra instance
// extensions (the window's surface extensions); `want_present` adds the
// swapchain extension. Safe to call more than once; later calls return the
// existing state. BBHOST_GPU=0 disables the executor.
bool host_gpu_init(const char* const* instance_exts, std::uint32_t n_exts, bool want_present);
// True when a Vulkan device with the required features is available;
// initialises it (headless) on first use.
bool host_gpu_available();
// The device was lost (VK_ERROR_DEVICE_LOST: the GPU hung and the system reset
// it). Nothing will be drawn again this run; the window's loop tells the
// player and closes.
bool host_gpu_device_lost();
// Whether the GPU has little memory for all the host keeps in it (gpu.cpp,
// memory_tight; a Steam Deck does). Callable before host_gpu_init: the guest
// patches size the render targets' heap by it.
bool host_gpu_memory_tight();
// That, or whether the PC has little memory to share with the graphics card run
// on (gpu.cpp, short_shared; one with 12 GB or less). As early as
// host_gpu_memory_tight.
bool host_gpu_memory_short();
// Whether the GPU run on is a discrete one with little video memory free -
// under 7.5 GiB at the start (BBHOST_SMALL_VRAM=0/1 says otherwise) - so the
// small-video-memory settings apply. Before the device exists, as
// host_gpu_memory_tight.
bool host_gpu_small_vram();
// Whether the GPU run on is an integrated one (its video memory is the
// system's RAM). Before the device exists, as host_gpu_memory_tight.
bool host_gpu_integrated();
// And, integrated, whether it has 8 GiB of video memory or more (a Strix
// Halo's carve-out). Before the device exists, as host_gpu_memory_tight.
bool host_gpu_integrated_with_room();
// How bbhost holds the game's memory on the GPU it runs on (host/memory_policy.h:
// GX's buffers by handle or not, their copies' budget, the imports whole or by
// window, the upload staging kept or given back): decided once, at the first
// ask - the GX hooks' install, from the device's kind before the device exists
// (as host_gpu_memory_tight) - else at the device's choice, and logged once.
namespace memory_policy {
struct Policy;
}
const memory_policy::Policy& host_gpu_memory_policy();
// Queues one compute dispatch. Returns false when the shader could not be
// translated or queued (the caller logs and continues). Queued work runs at
// the next host_gpu_flush().
bool host_gpu_dispatch(const GpuDispatch& d);
// Queues one draw.
bool host_gpu_draw(const GpuDraw& d);
// BBHOST_RUN_COMMIT=on (host/list_resolve.h): a run's draws after its first,
// which the command processor has just drawn, committed in parts by the run
// workers and the command processor and spliced into the stream in their
// order (render.cpp run_commit). False when the run is not forked - its draws
// are then drawn as the walk reaches them; true when every one was committed,
// `failed` counting those host_gpu_draw would have called failed.
// `ids`: each draw's token, whose draw is prepared from its slot as the walk's
// take of it would prepare it (hle_gx_native_copy) where it is committed.
// 1: committed; 0: not, its draws drawn as the walk reaches them; -1: not,
// because the first draw took no answer a part could share (a tessellated or
// geometry-shader draw ahead of plain ones): the next draw may start a run.
int host_gpu_run_commit(const GpuDraw* draws, const std::uint64_t* ids, std::uint32_t n, std::uint32_t& failed);
// Why no run is ever forked here, or null when one may be: the run commit
// off, or every run refused for the device's configuration (GX's upload heap
// bound in place, a bindless set, the mirrors read in place). With the device
// made; the thread plan then gives the run workers' cores back
// (core/host_clock.h host_thread_drop_run_workers).
const char* host_gpu_run_commit_never();
// Stage 4b.1b (the pool's commits, host/gxvk_lists.h): at GX-native draw
// token `id`, its slot taken - true when the pool's commit of its draw was
// spliced into the stream (the draw is done), false when it is to be drawn in
// order. segments-compare: false, and after the draw in order
// host_gpu_splice_compare(id) compares the commit with it. The lines.
bool host_gpu_splice(std::uint64_t id);
// `n` more draw tokens the pool was never given (stored while it rested), drawn in order with none of its checks
// (counted with the splice's "the pool resting").
void host_gpu_splice_unfed(std::uint32_t n);
bool host_gpu_list_committed(std::uint64_t id);  // its commit is made: the pool reads its slot no more
void host_gpu_splice_compare(std::uint64_t id);
// Before that draw in order (gnm_exec.cpp): a token whose commit will be compared is drawn with the read masks its
// commit built its user data with, so a mask that arrived between the two changes nothing the digests compare.
void host_gpu_splice_compare_begin(std::uint64_t id);
// Whether the draws in order are to be compared with their commits beside
// segments-compare's: BBHOST_GXVK_LISTS_VERTEX=2 compares those with copies from GX's upload heap.
bool host_gpu_splice_compares();
std::string host_gpu_splice_report(bool window = false);
std::string host_gpu_splice_compare_report();  // its compares' line (empty with no compare on)
std::string host_gpu_call_frames_report();     // the draws' frame numbers against their places' (with tooling)
// BBHOST_GXVK_LISTS_TIMES (host/gxvk_lists.h times): the command processor
// arrives at GX-native draw token `id`, before anything takes it; the line,
// in three parts, with the pool's time parked (rdtsc ticks) and its parks.
void host_gpu_lists_arrival(std::uint64_t id);
std::string host_gpu_lists_times_report(int part, std::uint64_t parked_ticks, std::uint64_t parks);  // part 0, 1, 2
// Stage 4b.2 (BBHOST_GXVK_LISTS=segments): at GX-native draw token `id`,
// before its slot is taken - the members of a segment ready to splice whose
// first member it is (null: none), their count and the segment's word; the
// stream checked to hold the members' tokens one after another as recorded,
// host_gpu_splice_segment splices it (true: its members are drawn - their
// tokens after this one are given back without a take,
// hle_gx_native_skip) or gives them back to the per-draw splice (false);
// host_gpu_segment_refused when the stream did not hold them. Each member
// token given back is counted with its time (ns, 0 untimed).
const std::uint64_t* host_gpu_segment_ids(std::uint64_t id, std::uint32_t* count, std::uint64_t* word);
bool host_gpu_splice_segment(std::uint64_t id, std::uint64_t word);
void host_gpu_segment_refused(std::uint64_t id, std::uint64_t word);
void host_gpu_segment_skipped(std::uint64_t ns, bool lost);
std::string host_gpu_segment_report(bool spliced_part);  // the builder's line (false), the splices' (true)
// Runs queued work and waits for it; call before the command processor
// reads or writes memory the shaders may touch.
void host_gpu_flush();
// A region of guest memory given back whole, its objects' frees never seen
// (YEBIS's private heap at a live resolution change, engine/live_resolution.cpp):
// the targets, snapshots and texture images made in [lo, hi) are let go now.
void host_gpu_forget_region(std::uint64_t lo, std::uint64_t hi);
// Exit-time statistics.
void host_gpu_report();
// Submits the recorded work without waiting (the CP does this at the end of
// every submission and before it polls memory).
void host_gpu_submit();
std::string host_gpu_profile_report();  // BBHOST_GPU_PROFILE=1: top pipelines by GPU time since the last call
std::string host_gpu_fill_stats();      // fill-pending / fill-applied counters
// Copies out of render targets: into images, and refused (copied as memory,
// the destination's image left stale), by reason. Empty without a GPU.
std::string host_gpu_target_copy_report();
// Writes the Vulkan pipeline cache under the data root when pipelines were
// created since the last save (the 300-flip report calls it); the write runs on
// a background thread. BBHOST_PIPELINE_CACHE=0 turns loading and saving off.
void host_gpu_save_pipeline_cache();  // periodic, in the background (gpu.cpp)
void host_gpu_save_pipeline_cache_at_exit();  // synchronous: the window closing, the game exiting
// Shader compiles since the last call, for the 300-flip report: compute
// pipelines optimized in the background and swapped in, translations taken
// from the translation cache or made (gpu.cpp); empty when there were none.
std::string host_gpu_compile_report();
// Guest-memory writes ordered after the queued shader work, executed by the
// GPU: label writes and CP DMA. Return false when the memory is not
// imported; the caller then flushes and writes on the host.
bool host_gpu_mem_write(std::uint64_t va, const void* data, std::size_t bytes);  // bytes % 4 == 0, <= 64 KiB
// host_gpu_mem_write that also reports the submission serial the write is recorded
// into: it is in memory once host_gpu_completed_submits() is past that serial.
bool host_gpu_mem_write_serial(std::uint64_t va, const void* data, std::size_t bytes, std::uint64_t* serial);
// The command processor's thread, for the writes it makes from here on: the
// chunk round count (host_lists.h round_seq_now) when the game submitted what
// it walks, and where it keeps the opcode of the packet it is in - a write
// that lands on memory the game has written again since is told apart
// (label_landing.h Hooks::reused). 0 / null: untagged.
void host_gpu_set_write_tag(std::uint64_t epoch, const std::uint32_t* op);
// The command processor's worker threads' jobs so far: table read masks done
// and queued (bb-tmask0-3), no-fallback pipeline variants built and queued
// (bb-lean0-1) - for frame statistics' detail (BBHOST_FRAME_DETAIL=1).
void host_render_worker_jobs(std::uint64_t out[4]);
// A CP write that must land after GPU work already recorded (what the CP writes
// itself after a wait it passed on a label that work is still to write): on the
// GPU's timeline in stream order whatever its size, not held back to the end of
// the command buffer as a small host_gpu_mem_write is, and seen by the reads
// made while recording. False - the caller waits for the GPU and writes on the
// CPU - when the range is not imported, is over 64 KiB, or may hold a texture or
// a render target (their caches follow the CPU's writes).
bool host_gpu_mem_write_ordered(std::uint64_t va, const void* data, std::size_t bytes, std::uint64_t* serial);
// Guest memory as the work being recorded now will see it (the CP writes still
// queued applied on top), and whether a GPU write recorded into a submission
// that has not run yet covers any of it.
void host_gpu_read_guest(std::uint64_t va, std::size_t bytes, void* out);
bool host_gpu_writes_pending(std::uint64_t va, std::size_t bytes);
// The submissions that must have run (host_gpu_submissions_completed) for every GPU write recorded into
// [va, va+bytes) that is still to land to have landed - a shader's store, a copy, a fill, a CP write on the GPU's
// timeline; 0 when none is. By the write tables' pages: a write beside the range in the same page counts too.
std::uint64_t host_gpu_writes_need(std::uint64_t va, std::size_t bytes);
// Submissions whose fence has retired, in order (trails the GPU: a write may be
// in memory before this passes its serial).
std::uint64_t host_gpu_completed_submits();
// The same without the GPU lock, as last stored (it may trail by a retirement):
// for a recording thread that must not wait on the renderer.
std::uint64_t host_gpu_completed_submits_seen();
// BBHOST_ARENA_WATCH: logs where va resolves and which recent deferred writes carried value.
void host_gpu_explain_value(std::uint64_t va, std::uint64_t value);
bool host_gpu_mem_fill(std::uint64_t va, std::uint32_t value, std::size_t bytes);
bool host_gpu_mem_copy(std::uint64_t dst, std::uint64_t src, std::size_t bytes);
// GDS counters (gcn::TranslateOptions::gds_counters; BBHOST_GDS_COUNTERS=0
// turns them off, and GDS is dropped as before).
bool host_gpu_gds_counters();
bool host_gpu_gds_subgroup();  // BBHOST_GDS_SUBGROUP: the lift's GDS counters a subgroup at a time (TranslateOptions::gds_subgroup)
// A copy out of or a fill of a counter word, on the GPU's timeline: the word
// is the GPU's, as GX's GDS was, and its value is the one the dispatches
// before this point in the stream left (D3D11's CopyStructureCount).
bool host_gpu_counter_copy(std::uint64_t dst, std::uint64_t src, std::size_t bytes);
bool host_gpu_counter_fill(std::uint64_t dst, std::uint32_t value, std::size_t bytes);
// A GX buffer was made over [va, va + bytes) with this D3D11 usage and bind
// flags: with window imports (BBHOST_IMPORT_WINDOWS=1), when the GPU will read
// it in place, its windows are imported ahead of their first use on a thread
// of their own; nothing otherwise. Any thread, any lock.
void host_gpu_import_prefetch(std::uint64_t va, std::uint64_t bytes, std::uint8_t usage, std::uint8_t bind);
// The memory counter's numbers (host setting memory_counter, host/window.cpp):
// `vram` the video memory the driver counts against bbhost's process (its
// budget heap's usage: our allocations and the driver's own), `cache` the part
// of ours the last video memory census found to be cache - given back when
// memory runs short (`cache_known` false before a census) - and `shared` the
// host memory our allocations hold that the GPU reads (the game's memory
// imported, upload staging), which Windows counts as shared GPU memory. On an
// integrated GPU Windows counts the video memory as shared too. False before
// the device is made.
struct GpuMemoryGlance {
    std::uint64_t vram = 0, cache = 0, shared = 0;
    bool cache_known = false, integrated = false;
};
bool host_gpu_memory_glance(GpuMemoryGlance& out);
// The video memory census run now, not logged (for the counter's cache) -
// only if the renderer's lock is free this moment: the window's thread asks,
// and never waits for that lock (a renderer stopped behind a present that
// does not come back would stop the window too, "Not Responding"). False when
// the lock was taken: asked again later.
bool host_gpu_memory_census_refresh();
// The guest memory imports the command processor waited for so far - made at
// a binding, a device address or a walk, not by the import thread - and the
// driver's time they took (the frames and stall lines' "imports waited for").
void host_gpu_import_waits(std::uint64_t* n, std::uint64_t* us);
// The recorder's thread (bb-record) so far: nanoseconds replaying blocks into
// Vulkan, and spinning for the next block before it sleeps. False without the
// thread (recording in place or inline): the bottleneck meter's recorder load.
bool host_gpu_recorder_ns(std::uint64_t* replay_ns, std::uint64_t* spin_ns);
// The main loop's frame limiter, once a frame (engine/frame_rate.cpp): how long it waited, the rate it held the frame to
// and whether a loading screen is up - the recorder's rest at a frame cap (host/recorder_rest.h, BBHOST_RECORDER_REST).
void host_gpu_recorder_paced(std::uint64_t wait_ns, float cap_fps, bool loading);
// A test's (engine/frame_rate.cpp BBHOST_STEADY_AB with BBHOST_AB_WHAT=recorder_rest): the recorder rests always (1),
// never (0), or by its rule again (-1), from the next frame paced.
void host_gpu_recorder_test_rest(int rest);
// A GX buffer was made over [memory, memory + bytes) with this usage, these
// bind flags and the registry's generation: with BBHOST_GX_TWINS=1 one the
// GPU writes (usage default, unordered-access bind) gets a device-local twin
// at its first GPU use (gpu.cpp, gx twins). `allocated`: the bytes its
// allocation took - GX keeps an append buffer's counter word at its end.
// Any thread, any lock.
void host_gpu_gx_buffer_made(std::uint64_t memory, std::uint64_t bytes, std::uint8_t usage, std::uint8_t bind, std::uint64_t gen, std::uint64_t allocated);
// A Map of that buffer handed out its own memory: the CPU writes it in place
// (gx twins keep no device-local copy of it).
void host_gpu_gx_buffer_mapped_own(std::uint64_t memory, std::uint64_t bytes, std::uint64_t gen);
// The same Map, for vertex data as recorded (host/vertex_recorded.h): the copy-back watch's check of it, and the compare's
// model of the buffer's bytes let go (the CPU writes them in place from here on).
void host_gpu_recorded_mapped_own(std::uint64_t memory, std::uint64_t bytes);
// That buffer was destroyed (gx twins drop its device-local copy).
void host_gpu_gx_buffer_gone(std::uint64_t memory, std::uint64_t gen);
// Stage 4b.3c (BBHOST_GXVK_HOMES=1, host/gxvk_homes.h), on the thread that made or ended the buffer: GX made a buffer
// (its holder, memory, size, usage, CPU access and bind flags as the holder holds them) - a constant buffer of default
// or dynamic usage gets its device-local home and the home's handle at the holder's +0x14 (0 for any other); the
// buffer at `holder` ended (`why` gxvk_homes::End: released, replaced, mapped in place by the CPU); [va, +bytes)
// covered - unmapped, or given to a new resource (`why` kEndUnmapped, kEndReplaced): the homes over it end.
// `spare`: the holder's +0x14 before anything wrote it this time (a home's handle there is an older buffer's).
void host_gpu_home_made(std::uint64_t holder, std::uint64_t memory, std::uint32_t bytes, std::uint8_t usage, std::uint8_t cpu, std::uint8_t bind,
                        std::uint32_t spare);
void host_gpu_home_end(std::uint64_t holder, int why);
void host_gpu_home_covered(std::uint64_t va, std::uint64_t bytes, int why);
// A GX buffer copy reached as a copy token, handled as the compute copy
// path handles a recognised copy shader: marks the destination's surfaces
// dirty; when the source is a render target, copies its image into the
// destination's; otherwise records buffer copies in command order, split where
// either range crosses imports. False when a piece cannot be located or source
// and destination share bytes.
// src_gen / dst_gen: the generations of the GX textures the copy moves whole
// (a CopyResource), 0 when it is not one: the source is then copied as its
// resource's image when the host holds one (textures_copy_resource_locked,
// the render-target path for a target), and the memory copy stays the
// fallback.
// `cap_at`/`cap_piece` (stage 4b.3a(i), BBHOST_GXVK_HOMES=1): a copy-back's capture at the GX resolve, read in place of
// the source (host/cb_capture.h; 0xffffffff: none).
bool host_gpu_copy_guest(std::uint64_t dst, std::uint64_t src, std::size_t bytes, std::uint64_t src_gen = 0, std::uint64_t dst_gen = 0,
                         std::uint32_t cap_at = 0xffffffffu, std::uint32_t cap_piece = 0xffffffffu);
// A GX dynamic buffer's renamed bytes copied back to its own address (a copy
// token's batched copies): the draws after it read a copy of the bytes taken
// now (a copy version), and the copy into place waits for the next transfer
// batch, dispatch or submission (as host_gpu_copy_guest, which it falls back
// to, where it cannot).
// `dst_class` (vertex data as recorded, host/vertex_recorded.h): what the destination was at the resolve - 1 a dynamic
// buffer bound only as vertex and index data, 2 anything else, 0 not known (GX's registry is asked at the token).
bool host_gpu_copy_back(std::uint64_t dst, std::uint64_t src, std::size_t bytes, std::uint8_t dst_class = 0);
// Whether vertex data is copied as recorded (on every device; false until the device is made).
bool host_gpu_vertex_recorded_on();
// Copy-backs [0, n) (dst[i] <- src[i], bytes[i]), in order, under one hold of
// the renderer's lock, as long as each becomes a copy version (a zero-length
// one is passed over); how many it took. The caller copies the one it stops at
// on the GPU (host_gpu_copy_guest, as host_gpu_copy_back would). One lock for
// a token's copies: each release waited for the copy just made to leave the
// write-combining buffers of the staging memory.
std::size_t host_gpu_copy_backs(const std::uint64_t* dst, const std::uint64_t* src, const std::uint64_t* bytes, std::size_t n,
                                const std::uint8_t* dst_class = nullptr);
// The same, stage 4b.3a(i) (BBHOST_GXVK_HOMES, host/cb_capture.h): the copy-backs' bytes captured at the GX resolve, at[i]
// each one's place in the captures' ring (cb_capture::kNone: not captured, today's copy) in `piece`. A home kept as a
// device-local twin takes a GPU copy from its capture in stream order; any other a copy version of its capture.
std::size_t host_gpu_copy_backs_captured(const std::uint64_t* dst, const std::uint64_t* src, const std::uint64_t* bytes, const std::uint32_t* at,
                                         std::uint32_t piece, std::size_t n, const std::uint8_t* dst_class = nullptr);
// A constant window a YEBIS draw reads, given at its token on the command
// processor's thread (engine/yebis_bind.cpp): written into guest memory by
// the CPU, and the next draw binds a copy of it taken as it records, so no
// draw still in flight sees the new bytes - instead of a GPU-side write,
// which ended the render pass and drained the pipeline around each one.
// False when the window must take the GPU-side write instead
// (BBHOST_YEBIS_WINDOWS=gpu, or a window that is not in mapped memory).
bool host_gpu_draw_window(std::uint64_t dst, const void* data, std::uint32_t bytes);
std::uint64_t host_gpu_guest_copy_targets();  // copy tokens handled as render-target image copies
// A DMA fill that covers a render target's memory: clears the image (in
// command order) and returns true; false when no target lives there.
bool host_gpu_clear_target(std::uint64_t va, std::uint32_t value, std::size_t bytes);
// A texture GX just created with initial data, as the T# GX
// built for it (base filled in): the image is created and its detile queued
// now, on the creating thread, so the first bind finds it. False when the
// cache already has it or could not resolve it.
bool host_gpu_texture_create_ahead(const std::uint32_t tsharp[8], std::uint64_t gen = 0);
// A fill of [va, va+bytes) with a 16-byte value, from a fill
// token at its place in the stream - what a recognised fill dispatch did.
bool host_gpu_fill(std::uint64_t va, std::size_t bytes, const float rgba[4], std::uint32_t depth_clear, std::uint32_t stencil_clear);
// A texture's subresource region updated with tightly packed
// rows (`row_bytes` each, one per block row), from an upload token: copied
// into the surface's image, which then holds what guest memory does not.
// `tsharp` (the resource's, base filled in) creates the surface when the
// cache has none yet; null when the registry has no T# for it.
bool host_gpu_upload_region(std::uint64_t base, const std::uint32_t* tsharp, std::uint64_t gen, std::uint32_t mip, std::uint32_t layer, std::uint32_t x,
                            std::uint32_t y, std::uint32_t w, std::uint32_t h, const void* data, std::size_t bytes, std::uint32_t row_bytes);
// A texture-to-texture copy from a copy-image token. Each side is
// a T# (the resource's, base filled in) with a subresource and an offset; the
// source may be a render target, which its T# then aliases.
struct GpuImageCopy {
    std::uint32_t src_tsharp[8], dst_tsharp[8];
    std::uint32_t src_mip, src_layer, src_x, src_y;
    std::uint32_t dst_mip, dst_layer, dst_x, dst_y;
    std::uint32_t w, h;
    // The two resources' generations at the call (0: not known): a side whose
    // image at its memory is another resource's is not used (textures.cpp).
    std::uint64_t src_gen = 0, dst_gen = 0;
};
bool host_gpu_copy_image_region(const GpuImageCopy& c);
// The memory [base, base+bytes) of a resource GX destroyed or the kernel
// unmapped: its surfaces are retired once the command processor has retired
// everything submitted up to `after_submitted` (hle_gnm_submitted_total()).
void host_gpu_texture_retire(std::uint64_t base, std::size_t bytes, std::uint64_t after_submitted, std::uint64_t gen = 0);
// A resolution or render-size change's rebuild at the quiet point (engine/
// live_resolution.cpp resize): between on and off the game lets go of its
// targets and makes them at the new size. The targets and snapshots of the
// resources that died meanwhile go at off - the command processor has run
// everything before them - unless the resource made next at the same address
// takes them, rather than after the reuse idle time an area load's are kept
// for; their memory is back in the image heap before the next frame.
void host_gpu_targets_rebuild(bool on);
// GX mapped the texture whose memory is [base, base + bytes) for the CPU to
// write: its surfaces upload it again at their next use.
void host_gpu_texture_written(std::uint64_t base, std::size_t bytes);
// YEBIS's UpdateSubresource of the texture of generation `gen` at `memory`:
// mip `mip`, slice `slice`, the box (x, y, w, h) in texels, `h` rows of the
// texels `pitch` bytes apart at `rows` (copied), with `submitted` the
// submissions made then. The texture made for that
// resource takes them as it is made (host/tex_update.h). False when they are
// not kept - the caller then tells the cache as of a Map
// (host_gpu_texture_written). Any thread, no lock held.
bool host_gpu_yebis_texture_update(std::uint64_t memory, std::uint64_t gen, std::uint32_t mip, std::uint32_t slice, std::uint32_t x, std::uint32_t y,
                                   std::uint32_t w, std::uint32_t h, const void* rows, std::uint32_t pitch, std::uint64_t submitted);
// A CPU write GX makes over a buffer's memory - a creation's initial data -
// or memory that stops being a buffer's: the buffer shadow invalidates the
// mirror pages over it (they are not write-watched when GX buffers cover
// them). Any thread, no lock held.
void host_gpu_shadow_gx_write(std::uint64_t va, std::size_t bytes);
// A GX resource was made over [va, va + bytes): a write as above, and memory
// GX no longer hands out to be rewritten. Any thread, no lock held.
void host_gpu_shadow_gx_created(std::uint64_t va, std::size_t bytes);
// Memory GX handed the CPU to write without a call to say when it is done:
// the renamed copy a buffer Map hands out (kind 0, written until GX writes it
// back or frees it) or, under BBHOST_RESOURCE_CENSUS, an upload pool's block
// (1), a ring allocation (2) and the memory a YEBIS discard Map renames a
// resource into (3). Any thread, no lock held.
void host_gpu_shadow_gx_handed(std::uint64_t va, std::size_t bytes, int kind);
// Whether the buffer shadow acts on kind-0 hand-outs (BBHOST_SHADOW_GX and
// BBHOST_SHADOW_HANDED on): the registry then tells it of each allocation the
// ring allocator makes in place of the ring's whole renamed copy.
bool host_gpu_shadow_hands_out();
// GX writes a renamed copy in [va, va + bytes) back to its buffer (a map
// resolve's copy, gx_trace's 0x2ab2810 / 0x2ab2670 hooks) or frees it (a
// later discard Map of its buffer in the same context): the CPU's writes to
// it are over. Any thread, no lock held.
void host_gpu_shadow_gx_settled(std::uint64_t va, std::size_t bytes);
// Copies `bytes` into the host-owned table ring the GPU page
// table reaches and returns their guest address (0 when no ring could be
// mapped); a draw token's user data points at tables placed here.
// `align`: a power of two, at least 8 (a constant buffer's base wants 16).
std::uint64_t host_gpu_ring_place(const void* data, std::size_t bytes, std::size_t align = 8);
// The depth-stencil clear pass on a target without HTILE
// (its quad wrote the depth and stencil): the target whose depth surface
// begins at `base` clears at its next draw to the HTILE word's depth and the
// stencil, as an HTILE fill does for one with HTILE.
void host_gpu_depth_clear(std::uint64_t base, std::uint32_t word, std::uint32_t stencil);
// GX's ClearRenderTargetView or ClearDepthStencilView, in the view's own
// terms (a clear token, hle/gx_trace.cpp): the view's registry id and the
// target words a draw binding that view carries (GpuDrawInputs::color /
// z_info..htile_base), the view's extent, and the value. The command
// processor clears the image a draw binding the view would draw into, in
// stream order - D3D11's Clear*View, which Dark Souls III PC's GX calls.
struct GpuClearView {
    bool depth = false;           // a depth-stencil view
    std::uint32_t view_id = 0;    // gx_object_id of the view (0: not seen made)
    std::uint32_t extent = 0;     // gx_view_extent: (width << 16) | height, 0 when not known
    std::uint32_t gen = 0;        // gx_view_gen: the view's resource's generation, 0 when not known
    // Colour: CB_COLOR BASE, PITCH, SLICE, VIEW, INFO; the view's own mip,
    // first slice and slice count; whether CMASK fast clears it (CB_COLOR_INFO
    // FAST_CLEAR, where GX fills CMASK instead of the surface).
    std::uint32_t color[5] = {};
    std::uint32_t mip = 0, first_slice = 0, slices = 1;
    bool fast_clear = false;
    float rgba[4] = {};
    // Depth: DB_Z_INFO, DB_STENCIL_INFO, DB_Z_READ_BASE, DB_DEPTH_SIZE,
    // DB_DEPTH_VIEW, DB_HTILE_DATA_BASE; D3D11's flags (1 depth, 2 stencil);
    // the depth and stencil arguments; whether the view has HTILE
    // (DB_Z_INFO.TILE_SURFACE_ENABLE) and whether its HTILE words leave the
    // stencil state out (DB_STENCIL_INFO.TILE_STENCIL_DISABLE); the output
    // merger's depth and stencil clears (ctx+0xb650, +0xb654: what its commit
    // writes to DB_DEPTH_CLEAR / DB_STENCIL_CLEAR), from which GX's own pass
    // builds its HTILE word. render.cpp depth_clear_planes says what GX's
    // clear leaves from these.
    std::uint32_t z_info = 0, stencil_info = 0, z_read_base = 0, depth_size = 0, depth_view = 0, htile_base = 0;
    std::uint32_t flags = 0;
    float depth_value = 0.0f, om_depth = 0.0f;
    std::uint32_t stencil = 0, om_stencil = 0;
    bool htile = false, tile_stencil_off = false;
    // Depth: only this rectangle of the view - x, y, width, height; width 0
    // the whole view (hle_gx_depth_clear_rect_next).
    std::uint16_t rect[4] = {};
};
// What a clear (or, while BBHOST_GX_CLEAR_VIEWS=1 checks, the fill path's
// clear that follows it) did. `apply` false resolves and reports only.
struct GpuClearViewResult {
    const void* image = nullptr;  // the target image, null when none was made yet (apply false)
    std::uint32_t first_layer = 0, layers = 0;
    bool created = false;
};
bool host_gpu_clear_view(const GpuClearView& c, bool apply, GpuClearViewResult* out = nullptr);
// Whether the command processor can clear this view (its format has a host
// form, its words name memory); `why` says why not. Pure: callable at the call.
bool host_gpu_clear_view_resolvable(const GpuClearView& c, const char** why);
// BBHOST_GX_CLEAR_VIEWS=1: the fill tokens that follow a clear token (the
// method's own work) report what they cleared against what the token
// resolved, and the exit report counts agreements by kind.
void host_gpu_clear_view_check_begin(const GpuClearView& c, const GpuClearViewResult& expect);
void host_gpu_clear_view_check_end();
std::string host_gpu_clear_view_report();
// Why host_gpu_draw returned without drawing: the reasons' slots (gpu_internal.h DrawFail).
constexpr int kDrawFailSlots = 17;
// Cumulative counters for per-frame deltas in the flip log.
struct GpuStats {
    std::uint64_t draws, dispatches, flushes, gpu_us, pipelines, transfers, transfer_batches;
    // CP-thread wall time by phase, nanoseconds (see kPhaseNames).
    std::uint64_t phase_ns[9];
    // host_gpu_draw calls, failures, and calls that had nothing to draw.
    std::uint64_t draw_calls, draw_failures, draws_empty;
    // The draws by how their pixel shader ran (DrawPs), and the failures by
    // reason (host_gpu_draw_fail_name).
    std::uint64_t draws_ps[4];
    std::uint64_t draw_fail_why[kDrawFailSlots];
    // The same draws by how their vertex shader ran (DrawVs), and those the
    // lifter does not take (kDrawVsOther) by why (DrawVsWhy).
    std::uint64_t draws_vs[4];
    std::uint64_t draws_vs_why[16];
    // The draws on the host's tessellator (DrawTess): all of them, and those
    // whose evaluation, vertex and control stages ran lifted.
    std::uint64_t draws_tess[6];
    // Dispatches that ran a shader, and of them those that ran its typed lift.
    std::uint64_t shader_dispatches, lifted_dispatches;
    // Draws whose pixel shader discards by the vertex stage's clip distances at
    // entry (TranslateOptions::kVsOutCntlClipVarying).
    std::uint64_t draws_clip_discard;
    // BBHOST_OOB_COUNT=1 (gcn::set_oob_count): the counters' totals by kind
    // (gcn::kOobKinds, in its order) - typed loads by index past num_records,
    // past their binding, walks by index past num_records; image loads outside
    // the bound view's size, past its levels, past its layers; image stores
    // outside its size, past its layers, at a level other than 0; the view
    // smaller than the T#, larger; oob_on whether they count.
    std::uint64_t oob[11];
    bool oob_on;
};
// A draw on the host's tessellator: counted, and by which of its stages ran as
// typed lifts (BBHOST_LIFT_TESS) - the domain shader as the evaluation stage,
// the LS as the vertex stage, the hull shader as the control stage, all three;
// and the game's own hull draws drawn as native pipelines (no LS pass).
enum DrawTess { kDrawTess, kDrawTessDomainLifted, kDrawTessLsLifted, kDrawTessHullLifted, kDrawTessAllLifted, kDrawTessNative, kDrawTessCount };
// How a draw's pixel shader ran: its typed lift (BBHOST_DECOMP), a
// translation in the no-fallback pipeline (not lifted, or not asked to be),
// the page-table fallback pipeline's translation, or no pixel shader at all.
enum DrawPs { kDrawPsLifted, kDrawPsTranslated, kDrawPsFallback, kDrawPsNone, kDrawPsCount };
// How a draw's vertex shader ran: its typed lift (BBHOST_DECOMP), a
// translation on vertex input in the no-fallback pipeline (not lifted), a
// translation the lifter does not take (the fetch shader inlined, or a
// tessellation stage), or the page-table fallback pipeline's translation.
enum DrawVs { kDrawVsLifted, kDrawVsTranslated, kDrawVsOther, kDrawVsFallback, kDrawVsCount };
// Why a draw's vertex shader is one the lifter does not take (kDrawVsOther): a
// tessellation stage - the host tessellator's evaluation stage - or a vertex
// shader whose fetch shader stays inlined
// because the draw has no vertex input: it calls none, the draw carries no GX
// geometry (packets), vertex input is off, the game binds the vertex table
// itself (no slot in the draw's user data), the fetch shader has another shape
// than the GX input layouts', or an element has no record, no Vulkan vertex
// format, a stride shorter than itself, or data outside one imported buffer.
enum DrawVsWhy {
    kVsWhyTessHw, kVsWhyNoFetch, kVsWhyNoGx, kVsWhyInputOff, kVsWhyOwnTable,
    kVsWhyShape, kVsWhyRecord, kVsWhyFormat, kVsWhyStride, kVsWhyPlacement, kVsWhyCount
};
const char* host_gpu_vs_why_name(int why);
// A draw failure reason's name ("pixel shader"), or null past the last.
const char* host_gpu_draw_fail_name(int reason);
// kPhaseDriver: a command-processor thread inside a timed driver call
// (host/slow_calls.h) - or a wait for the queue's lock or for a submission the
// submission thread has still to hand over - in a command buffer's packets,
// which `exec` includes, or after the job, outside it (its submission and the
// slot it retires); a wait for the GPU's fence or timeline holds the GPU's
// own time too. Last, so the line's fields before it keep their places for
// the tools that read them.
enum GpuPhase { kPhaseDraw, kPhaseDispatch, kPhasePrefetch, kPhasePipeline, kPhaseBind, kPhaseExec, kPhaseWait, kPhaseLock, kPhaseDriver, kPhaseCount };
static const char* const kPhaseNames[kPhaseCount] = {"draw", "dispatch", "prefetch", "pipeline", "bind", "exec", "label-wait", "lock-wait", "driver"};
static_assert(sizeof(GpuStats::phase_ns) / sizeof(GpuStats::phase_ns[0]) == kPhaseCount, "a phase for each name");
void host_gpu_phase_add(int phase, std::uint64_t ns);
// Scoped wall-clock accumulator for a phase. `weight` books each reading that
// many times over, so a caller can time one call in n; 0 reads no clock.
struct GpuPhaseTimer {
    int phase;
    std::uint32_t weight;
    std::chrono::steady_clock::time_point t0;
    explicit GpuPhaseTimer(int p, std::uint32_t w = 1)
        : phase(p), weight(w), t0(w ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    // Books the time so far to the current phase and starts `p`.
    void next(int p) {
        if (weight) {
            const auto t = std::chrono::steady_clock::now();
            host_gpu_phase_add(phase, weight * static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t - t0).count()));
            t0 = t;
        }
        phase = p;
    }
    ~GpuPhaseTimer() { next(phase); }
};
// The draw path times one draw in this many (render.cpp): reading the clock at
// every draw cost ~250 ns of each - eight clock reads and five shared counters.
constexpr std::uint32_t kPhaseSample = 16;
GpuStats host_gpu_stats();

// Device handles for the presenter (valid after host_gpu_init succeeded).
struct GpuHandles {
    void* instance = nullptr;        // VkInstance
    void* physical = nullptr;        // VkPhysicalDevice
    void* device = nullptr;          // VkDevice
    void* queue = nullptr;           // VkQueue
    void* present_queue = nullptr;   // VkQueue for presents only (the same family), or null
    void* fg_queues[3] = {};         // VkQueues for frame generation: present, image acquire, async compute; null when the family has fewer than five
    std::uint32_t family = 0;
    std::uint32_t fg_async_family = 0;  // fg_queues[2]'s family: a compute-only one, or `family`
    bool fifo_latest_ready = false;  // the device may present in VK_PRESENT_MODE_FIFO_LATEST_READY_KHR
    bool display_timing = false;     // VK_GOOGLE_display_timing is on (the display lock, host/display_lock.h)
    // VK_EXT_full_screen_exclusive is on (Windows): a swapchain may chain
    // VkSurfaceFullScreenExclusiveInfoEXT, and its present modes are asked with
    // vkGetPhysicalDeviceSurfacePresentModes2EXT.
    bool full_screen_exclusive = false;
};
GpuHandles host_gpu_handles();
// The command processor wrote guest memory on the CPU (DMA, WRITE_DATA):
// device-local copies of vertex and index data over it are stale.
void host_gpu_shadow_cp_write(std::uint64_t va, std::size_t bytes);
std::string host_gpu_shadow_report();
// The draw recorder thread's counts (recorder.cpp), for the same report.
std::string host_gpu_recorder_report();
// Occlusion (occlusion.cpp). A ZPASS_DONE dump (EVENT_WRITE PIXEL_PIPE_STAT_DUMP,
// index 1) at va: true when the real sample counters take it - written there
// once the submission has run - false for the caller's fake (BBHOST_OCCLUSION=0,
// memory not mapped).
bool host_gpu_zpass_dump(std::uint64_t va);
// A query's begin: its block cleared and dumped at, both as the host lands
// them (BBHOST_OCCLUSION_LANDED). False: not landed by the host - the caller
// clears the block in stream order on the GPU's timeline, then dumps.
bool host_gpu_zpass_begin(std::uint64_t block);
// SET_PREDICATION: op 0 clears, 1 predicates the draws that follow on the
// ZPASS block at `block` (draw if visible, or if not), `cont` ORs it with the
// block before.
void host_gpu_set_predication(std::uint64_t block, unsigned op, bool draw_if_visible, bool cont);
std::string host_gpu_occlusion_report();  // the 300-flip line; empty when off
// BBHOST_POST_TILES: how the sun shadow's blur was drawn - since the last call, or in the whole run (`all`); empty when off
// (render.cpp).
std::string host_gpu_post_tiles_report(bool all);
std::string host_gpu_glow_regions_report(bool all);  // BBHOST_GLOW_REGIONS: the same for the glow
std::string host_gpu_merge_draws_report();           // BBHOST_MERGE_DRAWS: the same for the depth of field's picture, in the run so far
// The texture image heap's blocks and use (gpu.cpp).
std::string host_gpu_image_heap_report();
// The 5-second report's resource lines (host/textures.cpp
// textures_census_window_locked): the write watch's faults, arms and releases
// by owner, the texture surfaces by registration, the census of new ones.
void host_gpu_resources_report();
// Pixel shaders at wave32 (render.cpp): programs by subgroup size, when any
// were added since the last call; empty otherwise or with the feature off.
std::string host_gpu_ps_wave_report();
// A loading screen is up (engine/loading.cpp): the memory keeper makes the
// coming area's image-heap blocks and upload staging ready, and holds less
// once play resumes (gpu.cpp, start_memory_reserve).
void host_gpu_set_loading(bool loading);
// The first in-game frame (engine/loading.cpp): the shader compiles at the
// start go from half the hardware threads to a quarter (render.cpp, precompiler).
void host_gpu_world_reached();
// On a start that builds every shader again - the first one after an update
// that changed the shader translator, or the first ever - the compiles still
// queued or running on the precompile workers; 0 otherwise (the window's
// notice, host/window.cpp).
std::size_t host_gpu_shader_backlog();
// What a loading screen's wait for the shaders reads (engine/loading.cpp):
// the precompile's jobs left - queued, compiling, and the predicted variants
// behind them - and whether the load's shader work is cold: translations or
// lifts the cache did not have were made since the loading screen came up, or
// the start found the translation cache empty or the driver compiling its
// recorded pipelines. A warm load makes none.
struct HostLoadBacklog {
    std::size_t jobs = 0;
    bool cold = false;
    // The loading screen's own: the jobs it queued (and their predicted
    // variants) not done yet, and all it queued. With BBHOST_LOAD_HOLD_BOOT=1
    // the first load's include the pipelines recorded for the start (`boot` of
    // them) when the start was cold (`start_cold`: no translation cache, or the
    // driver's cache missing what it built); a warm start's are left out of
    // `own`.
    std::size_t own = 0, own_queued = 0, boot = 0;
    bool start_cold = false;
};
HostLoadBacklog host_gpu_load_backlog();
// The wait is on (engine/loading.cpp): the window's notice says the shaders
// are being prepared. Its end notes the builds still queued, and the next
// minute counts how many of them draws wanted (the log's line, from the
// loading tick: host_gpu_load_hold_report).
void host_gpu_set_load_hold(bool on);
bool host_gpu_load_hold_active();
// The world's first frame of a cold start whose loading screen did not wait
// (its recorded pipelines were done): fewer workers for its first seconds, as
// after a wait.
void host_gpu_cold_start_quiet();
void host_gpu_load_hold_report();
// The setup window's "Compile shaders now" (host/shader_compile.h): a run
// with no game that starts the device and compiles every shader the game's
// bundles hold and the manifests name - translations, lifts, DXC's modules
// and the driver's pipelines - into the caches, on the same workers the game
// uses. Set before host_gpu_init.
void host_gpu_set_compile_session(bool on);
struct HostShaderCompileProgress {
    std::uint64_t total = 0, done = 0, failed = 0;
    std::uint64_t recipes_total = 0, recipes_done = 0;  // pipelines replayed from the manifest and the shipped list
    bool listed = false, finished = false;
    std::string reasons;  // one "why xN" a line
};
HostShaderCompileProgress host_gpu_compile_progress();
void host_gpu_compile_cancel();
// The device in use: "vendor:device:driver:pipelineCacheUUID name".
std::string host_gpu_device_identity();
std::string host_gpu_memory_budget_report();
// Where this process's video memory goes, by owner and kind, held against
// cached (gpu.cpp video_memory_report_locked): every 1,800 flips
// (BBHOST_VRAM_REPORT_FLIPS, gnm.cpp), and at exit with each owner's highest.
// Empty with BBHOST_VRAM_REPORT=0 or no GPU.
std::string host_gpu_video_memory_report(bool at_exit);
void host_gpu_log_video_memory(bool at_exit);  // the same, logged a line a call (indented but the exit's first)
// BBHOST_TRANSFER_CENSUS=1 (host/transfer_census.cpp): every 120 flips, the transfers since the last line by whether
// they read or write host memory, and the counters so far (cumulative, for a place's window); nothing when off.
void host_gpu_transfer_census_flip(std::uint64_t flip);
// Serialises queue use between the presenter and the executor.
void host_gpu_lock();
void host_gpu_unlock();
// Where the renderer's lock was taken by whoever holds it now ("none" when
// free), for the watchdog's lines (host/sampler.h).
std::string host_gpu_lock_holder();
// The renderer's queue is shared with its submission thread: the presenter
// (and anything else outside gpu.cpp) takes this around a direct submit,
// present or wait on it. It waits for the thread's pending submissions first,
// so what is submitted goes behind the game's work.
void host_gpu_queue_lock();
void host_gpu_queue_unlock();
// The presenter's blit through the submission thread, in order behind the
// game's work (VkCommandBuffer, VkSemaphore to wait on at `wait_stage`,
// VkSemaphore to signal, VkFence): its ticket, or 0 when the thread is off
// and the caller submits itself. The renderer's lock can go once it is
// queued; host_gpu_wait_submitted(ticket) before presenting what it renders.
// `hold` (not null): called with `hold_arg` by that thread when it has come to
// the copy, everything before it handed in, and the copy goes in once it
// returns - with whatever the game has handed over since still behind it
// (host/window.cpp copy_image_wait: the display has the copy's image).
using PresenterHold = void (*)(std::uint64_t arg);
std::uint64_t host_gpu_submit_presenter(void* cmd, void* wait, std::uint32_t wait_stage, void* signal, void* fence,
                                        PresenterHold hold = nullptr, std::uint64_t hold_arg = 0);
bool host_gpu_submits_apart();  // whether that thread runs
void host_gpu_queue_lock_only();  // the queue's mutex without waiting for the thread (after host_gpu_wait_submitted)
void host_gpu_wait_submitted(std::uint64_t ticket);
bool host_gpu_submitted(std::uint64_t ticket);  // whether that has gone in (true for 0): no wait
// Whether every submission of the game's that is in the driver has run.
bool host_gpu_queue_dry();
// The presenter's own queue (host/window.cpp, BBHOST_PRESENT_OWN_QUEUE): its
// copy of a frame goes on the second queue and waits there for the game's
// submissions up to that frame on `host_gpu_timeline()` (the VkSemaphore the
// game's submissions signal, serial + 1 each; null without one) - not behind
// everything the game queued since. It signals `host_gpu_present_timeline()`
// (null without one) with the value it registered, under the renderer's lock,
// with host_gpu_present_reads_locked: the slot being recorded then does not
// retire - free the images and descriptor sets the copy may read - before
// that value is reached.
void* host_gpu_timeline();
void* host_gpu_present_timeline();
void host_gpu_present_reads_locked(std::uint64_t target);
// How busy the GPU is with our work (gpu_busy.cpp): the union of the time
// our command buffers - the game's and the presenter's - spent on the GPU,
// from a timestamp at each one's start and end. Windows' per-process GPU
// engine counters (Task Manager's GPU column) see none of it on AMD's driver
// with hardware scheduling, for any program; this is the number to read
// instead. Cumulative since the start; callers difference two readings over
// their own wall-clock window. `on` false: off (BBHOST_GPU_BUSY=0) or the
// device has no timestamps on its queue.
struct GpuBusy {
    bool on = false;
    std::uint64_t busy_ns = 0;     // the union over both
    std::uint64_t game_ns = 0;     // the game's command buffers alone (their own union)
    std::uint64_t present_ns = 0;  // the presenter's alone
    std::uint64_t upload_ns = 0;   // the buffer shadow's uploads ahead of the game's command buffers
    std::uint64_t cmdbufs = 0, presents = 0;
};
GpuBusy host_gpu_busy();
// The presenter's command buffer (a VkCommandBuffer), the slot being
// recorded's (host/present_slots.h): its first command and its last (before
// vkEndCommandBuffer), and a slot's once its fence has signalled, in the order
// they were recorded. Caller holds the lock for the first two. `frame_value`:
// the timeline value the copied frame is done at (its PresentFlip::submit_need;
// ~0 for a frame shown again).
void host_gpu_busy_present_begin(void* cmd);
void host_gpu_busy_present_end(void* cmd, std::uint64_t frame_value);
void host_gpu_busy_present_done(unsigned slot);
// The same command buffer's front-end word, at its start (`end` false) and at
// its end, while the device-loss markers are on (host/gpu_markers.h): the
// stream submits it in its order, so a loss can name it among the ops.
void host_gpu_present_markers(void* cmd, bool end);
// The 300-flip report's line: busy over the window since the last call.
std::string host_gpu_busy_report();
// The presenter's, before its blit: submits the renderer's recording only when
// the flip's own work is still in it - `need` is host_gpu_work_needs() taken
// when the flip arrived; ~0ull (not known) always submits. True when it did.
// Submitting whatever the command processor had recorded of the *next* frame
// broke its render pass and cost a submission on every presented frame.
bool host_gpu_submit_for_flip(std::uint64_t need);
// The command processor recorded a frame's commands in full (its flip's job is
// done, before the flip is queued): what ends a frame's view of host-side
// state - the plugins' shader data latched here is what the next frame reads.
// `next`: that frame's number, as the draws called in it carry it
// (GxDrawObjects::call_frame).
void host_gpu_frame_recorded(std::uint32_t next);
// Until the game's submissions a flip needs (host_gpu_work_needs() as it
// arrived) have been handed to the driver's queue - not run: the presenter's
// copy on its own queue then waits on the GPU for a value already on its way.
void host_gpu_wait_work_submitted(std::uint64_t need);
// The render target the game displays (its VA from sceVideoOutRegisterBuffers)
// as an image to sample: VkImage, VkFormat, its size; false when the VA is not
// a drawn render target. Caller holds the renderer's lock (host_gpu_lock) and
// records the read on the presenter's command buffer before letting it go.
bool host_gpu_display_image(std::uint64_t display_va, void** image, std::uint32_t* format, std::uint32_t* width,
                            std::uint32_t* height);
// Native+ HDR: the game's own format (VkFormat) of a display buffer drawn as a 16-bit chain image
// (RtImage::guest), 0 for any other. Caller holds the renderer's lock.
std::uint32_t host_gpu_display_guest_format(std::uint64_t display_va);
// Native+ HDR: the display copies the command processor has recorded so far - the last one's
// number, 0 before the first (or with Native+ off). Any thread. A flip takes it when its frame
// has just been recorded (PresentFlip::display_copy), and the presenter counts the presents whose
// display buffer the game has recorded a newer frame into since (host/nativeplus_present.h).
std::uint64_t host_gpu_display_copy_serial();
// Records a blit of the render target the game displays (its VA from
// sceVideoOutRegisterBuffers) - src_width x src_height of it from (src_x,
// src_y) - into the rectangle (dst_x, dst_y, dst_w x dst_h) of `dst_image`
// (a VkImage) on `cmd` (a VkCommandBuffer). Caller holds the lock. Returns
// false when the VA is not a known render target. `dst_storage_view` (a
// VkImageView of `dst_image` that takes storage writes, or null): an upscale
// writes it directly instead of blitting a copy. `by_fsr` (or null): set to
// whether FSR 1 upscaled it, a picture smaller than the rectangle - else a
// blit stretched or copied it.
bool host_gpu_blit_display(void* cmd, std::uint64_t display_va, void* dst_image, std::int32_t dst_x, std::int32_t dst_y,
                           std::uint32_t dst_w, std::uint32_t dst_h, std::uint32_t src_width, std::uint32_t src_height,
                           std::uint32_t src_x = 0, std::uint32_t src_y = 0, void* dst_storage_view = nullptr, bool* by_fsr = nullptr);
// FSR 1 as host_gpu_blit_display upscales the display buffer, for another
// picture in the same command buffer (frame generation's HUD-less one): the
// sw x sh of `src_image` (a VkImage of `src_format`, src_w x src_h, in
// GENERAL) from (src_x, src_y) into the rectangle (dst_x, dst_y, dst_w x
// dst_h) of `dst_image` (in TRANSFER_DST_OPTIMAL). Caller holds the lock;
// false when FSR 1 cannot run (BBHOST_UPSCALE=linear, no pipelines).
bool host_gpu_fsr_upscale(void* cmd, void* src_image, std::uint32_t src_format, std::uint32_t src_w, std::uint32_t src_h,
                          std::uint32_t src_x, std::uint32_t src_y, std::uint32_t sw, std::uint32_t sh, void* dst_image, std::int32_t dst_x,
                          std::int32_t dst_y, std::uint32_t dst_w, std::uint32_t dst_h);
// Writes the displayed render target as an image: PNG when the path ends in
// ".png", binary PPM otherwise (headless inspection). `all_targets`: also
// every colour RT (F12) as <stem>-rt-<base> in the same format and the draw
// list as <stem>-draws.txt. Same as BBHOST_DUMP_ALL=1 for a timed dump.
bool host_gpu_dump_display(std::uint64_t display_va, const char* path, bool all_targets = false);
// F12: dump on the next flip, into a new folder of its own beside the logs
// (logs/ or build/, BBHOST_CAPTURE_DIR), which the request makes and logs.
// Window thread (or BBHOST_F12_AT) sets, the flip takes it with its folder.
void host_gpu_request_dump();
bool host_gpu_take_dump_request(std::string* dir);
// The folder of the capture asked for last ("" before the first).
std::string host_gpu_capture_dir();
// BBHOST_CAPTURE_ARMED=1 (draw_capture.h): BBHOST_CAPTURE_DRAW may take up to
// `draws` more draws from now, into `dir` when it is not empty; 0 stops it.
void host_gpu_capture_arm(int draws, const char* dir);
// The capture's image format: ".ppm", or ".png" with BBHOST_F12_PNG=1.
const char* host_gpu_capture_ext();
// BBHOST_RT_REFILL_TEST=1: a re-created target starts with the fill its old image took (render.cpp).
void host_gpu_refill_selftest();
// --stream-selftest[=N] / BBHOST_STREAM_SELFTEST=N (host/stream_selftest.cpp):
// the command stream run N rounds four ways against a CPU model, headless,
// before anything of the game loads; 0 when every way matched the model.
int host_gpu_stream_selftest(int rounds);
void host_gpu_stall_test(unsigned ms);
void host_gpu_watch_display(std::uint64_t display_va);  // BBHOST_DUMP_ON_BRIGHT: dump when a frame washes out
void host_gpu_glitch_watch(std::uint64_t display_va, std::uint64_t mark);  // BBHOST_GLITCH=1: the glitch hunt (host/glitch.cpp)
// The draw count now, taken when a flip is queued: the frame's last draw (the
// glitch hunt's frame boundaries).
std::uint64_t host_gpu_draw_mark();
// For a flip to wait on its frame (BBHOST_FLIP_AFTER_GPU): how many
// submissions must have finished for everything recorded so far to have run,
// and how many have (~0 with no GPU to wait for).
std::uint64_t host_gpu_work_needs();
std::uint64_t host_gpu_submissions_completed();
// host_gpu_wait_completed (below) without landing the labels it reaches: a diagnostic's
// (BBHOST_FLIP_TIMELINE=2 times each frame's GPU completion without moving
// when the game sees its labels). False without a timeline semaphore.
bool host_gpu_wait_completed_quiet(std::uint64_t need, std::uint64_t timeout_ns);
// The GPU's PCI vendor (0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel); 0 before the device is made.
std::uint32_t host_gpu_vendor_id();
// Sleeps until `need` submissions have finished (the timeline semaphore) or
// `timeout_ns` passed: true when they have. False at once without a timeline
// (the caller polls host_gpu_submissions_completed as before).
bool host_gpu_wait_completed(std::uint64_t need, std::uint64_t timeout_ns);
// The same wait at a named site, counted by site - the waits, those whose value bb-submit had not handed to the driver
// yet when they began, those that ran out, their time (host_gpu_timeline_sites_report).
enum TimelineWaitSite : int { kTimelineStep, kTimelineCpWrite, kTimelineVblank, kTimelineSites };
bool host_gpu_wait_completed_at(int site, std::uint64_t need, std::uint64_t timeout_ns);
std::string host_gpu_timeline_sites_report();
// The GX layer's catch-up (host/gpu_catch_up.h), for the block reclaim and the
// discard rename: what host_gpu_flush gives them - the recording under way
// submitted, every submission through it run, its labels in memory, its slot
// retired - with the GPU's time waited for outside the renderer's lock. A wait
// that runs out (`timeout_ns`) waits for the same submissions under the lock,
// as the flush does. No timeline, or BBHOST_GX_CATCH_UP=0: host_gpu_flush.
void host_gpu_catch_up(std::uint64_t timeout_ns);
// The command processor met a host-completion token for `va`: kind 0 GX's
// block-pool release (decomp/gx/block_release.cpp, the node's 4), 1 a
// command-arena chunk's retirement (decomp/gx/arena_retire.cpp, the marker's
// 0) - queued with the submission the work before it is recorded into
// (host/host_completions.h), or in its compare mode checked against the label
// that follows it.
void host_gpu_completion_token(int kind, std::uint64_t va);
// Before the block pool's reclaim walk (decomp/gx/block_reclaim.cpp) and the
// command arena's acquire scan (hle/gnm_exec.cpp): every queued completion
// whose submission has run stored - the timeline's value read, never waited
// on, and those submissions' labels landed first.
void host_gpu_apply_completions();
// The labels' counts so far, for the 300-flip lines: GPU fills into guest
// memory by what they write - onto command-arena chunk markers, 4-byte 4s (GX's
// block-pool releases), others - and the batches they came in; writes the host
// landed; host completions stored, and the timeline values read for them.
struct GpuLabelCounts {
    std::uint64_t fills_marker = 0, fills_four = 0, fills_other = 0, fill_batches = 0, landed = 0, completions = 0, completion_reads = 0;
};
GpuLabelCounts host_gpu_label_counts();
const char* host_present_step(double& seconds);  // window.cpp: what the presenting thread is doing  // BBHOST_STALL_TEST: hold the renderer, as a frame dump does
// Last few recorded draws, read without the renderer lock: for the watchdog,
// which runs precisely when some thread is stuck holding it.
void host_gpu_hang_report();
// Total texture uploads so far: the delta per flip window says whether a
// streamed surface (a movie frame) is reaching the GPU at the rate it changes.
std::uint64_t host_gpu_texture_uploads();
// Of them, the uploads of what a copy (a copy token, a copy dispatch) wrote into a GX texture's memory - the movies'
// planes, two for each frame the player gives the game (tools/movie_check.py).
std::uint64_t host_gpu_texture_uploads_copied();
// Content-hash work (the streamed-texture re-check), cumulative.
std::uint64_t host_gpu_texture_hashes();
std::uint64_t host_gpu_texture_hash_us();
// Texture work on the command processor so far, microseconds: [0] new images and their memory, [1] upload
// staging buffers, [2] untiling, [3] recording the copies, [4] image views.
void host_gpu_texture_time_us(std::uint64_t out[5]);
// Graphics pipeline builds on the command processor so far: [0] translation us, [1] shader modules us,
// [2] vkCreateGraphicsPipelines us, [3] stage translations, [4] stages served by the stage cache.
void host_gpu_pipeline_time_us(std::uint64_t out[5]);
// What the command processor's pipeline builds spent in the driver so far, microseconds in [0..5], counts in
// [6..11]: shader libraries, interface libraries (vertex input, fragment output), links, whole pipelines,
// descriptor set and pipeline layouts, and waits for a library another thread was building; then compute
// pipelines a dispatch built itself, microseconds [12] and count [13].
void host_gpu_pipeline_work(std::uint64_t out[14]);
// Surfaces and render targets thrown away because their memory changed shape;
// each costs a full device idle.
std::uint64_t host_gpu_surface_replacements();

// Per-shader compiles, step 4: the game created a
// vertex (stage 0) or pixel (stage 1) shader from this Sony shader container
// (gx_trace.cpp hooks the GX shader creators).
void host_gpu_note_shader_created(int stage, const std::uint8_t* container, std::size_t size, std::uint64_t flip);
