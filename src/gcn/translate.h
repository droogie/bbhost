// GCN (Sea Islands) → SPIR-V translation.
//
// Execution model: one SPIR-V invocation per GCN lane. Scalar state (SGPRs,
// SCC, M0) is replicated per invocation; EXEC and VCC are real 64-bit masks
// rebuilt with subgroup ballots, so scalar branches stay uniform. Control
// flow is a dispatcher loop over a switch on the block offset, which keeps
// every GCN control-flow graph structured without a structurizer. Memory is
// reached through physical storage buffer addresses (the whole guest dmem is
// one host-visible buffer); images and samplers resolve through descriptor
// bindings the host fills from the same T#/S# the shader would have loaded.
#pragma once

#include "gcn/isa.h"
#include "gcn/wave.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gcn {

enum class Stage { Vertex, Pixel, Compute, TessControl, TessEval };

// How a shader reaches a resource: a user-data SGPR pair, optionally followed
// by loads (dword offsets) through memory. The host walks the same chain.
struct ResourceStep {
    std::uint32_t offset_dw = 0;  // dword offset added to the pointer
    bool vsharp = false;          // the pointer is the base address of a V# (s_buffer_load) rather than a raw pointer
    bool operator==(const ResourceStep& o) const { return offset_dw == o.offset_dw && vsharp == o.vsharp; }
};
struct ResourcePath {
    int user_sgpr = -1;               // first user SGPR of the pointer/resource
    std::vector<ResourceStep> loads;  // successive dereferences
    int final_offset_dw = 0;          // dword offset of the resource words in the last block
    bool final_vsharp = false;        // last dereference goes through a V# base
    bool immediate = false;           // resource words live directly in user SGPRs
    std::string str() const;
};

struct ImageBinding {
    ResourcePath path;
    int sgpr = 0;            // T# base SGPR at the use site
    std::uint32_t binding = 0;
    bool storage = false;
    bool r128 = false;       // MIMG r128: 4-dword V# in a T# slot
    bool da = false;         // MIMG DA: array instruction (shadPS4 ImageViewInfo is_array)
    std::uint32_t dim = 1;   // spv::Dim
    bool arrayed = false;
    bool depth = false;      // used with a comparison
    // A GCN cube T#: declared and bound as a 2D array of six faces per cube
    // (dim 2D, arrayed). Samples address it by (s, t, face) with s and t in
    // [1, 2] and 8 added to the face per cube; the translator converts.
    bool cube = false;
    // What its texels read as: 0 float, 1 unsigned, 2 signed integer (from
    // TranslateOptions::image_dims). The image is declared with that sampled
    // type; an integer load returns the texel's integer in the VGPR, as GCN's
    // does, and an integer store writes the VGPR's bits.
    std::uint32_t kind = 0;
};
struct SamplerBinding {
    ResourcePath path;
    int sgpr = 0;
    std::uint32_t binding = 0;
    bool compare = false;  // used with depth-compare sampling (image_sample_c*)
};

// A constant buffer read through a storage-buffer binding: `path` gives the
// V#'s first two dwords (user data, or loaded from a table the user data
// points at); the shader reads dwords [0, max_dw) of the V#'s memory.
struct BufferBinding {
    ResourcePath path;
    std::uint32_t binding = 0;
    std::uint32_t max_dw = 0;
    bool pointer = false;  // path holds a 64-bit address (s_load_*), not a V# (s_buffer_load_*)
    // A load indexes it (tbuffer_load_format_* with idxen): the host binds the
    // V#'s records (count x stride) and passes cb_stride / cb_w3.
    bool indexed = false;
    // A load reads it at a run-time offset (s_buffer_load_dword* with the
    // offset in an SGPR): the host binds the V#'s whole range - num_records
    // bytes, times the stride when that is not 0 - and passes its length in
    // dwords as cb_stride, which the shader checks each dword against, as GCN
    // does (a dword past the range reads 0). Never also `indexed`.
    bool ranged = false;
    // A buffer store writes it (buffer_store_dword* at the V#'s base plus an
    // SGPR or constant offset, Translator::store_bound): always also `ranged`,
    // and the host binds the guest memory itself - never a copy or snapshot,
    // which would take the stores in its place.
    bool written = false;
    // Every access at an index through it is a format load that takes its
    // element at a byte offset (Translator::bound_compute_access): the host
    // binds it with a stride that is not whole dwords too (a byte table).
    bool bytes = false;
    // The module the host draws with reaches nothing through it (its functions
    // never name the binding: spirv_named_buffers), so what it stands for is
    // not looked up and the stand-in is bound. Set by the host on a pipeline's
    // own copy, never by a translation: a geometry-shader draw's ES, whose
    // lift makes its ring's stores outputs, still lists the ring.
    bool unread = false;
};
// A V#'s range in dwords as GCN checks a buffer load against it, from its
// words 1 (stride in [29:16]) and 2 (num_records): num_records bytes, times the
// stride when that is not 0, a dword in range when it starts inside.
inline std::uint64_t vsharp_range_dwords(std::uint32_t w1, std::uint32_t w2) {
    const std::uint32_t stride = (w1 >> 16) & 0x3fff;
    const std::uint64_t bytes = stride ? std::uint64_t{w2} * stride : std::uint64_t{w2};
    return (bytes + 3) / 4;
}

// One vertex element a vertex shader takes from Vulkan vertex input instead of
// its fetch shader. The fetch shader would have loaded it with
// buffer_load_format_* from a V# record; here its raw components arrive at
// `location` and the shader converts them the same way.
struct VertexElement {
    std::uint32_t location = 0;
    std::uint32_t vdata = 0;  // first VGPR written
    std::uint32_t count = 0;  // VGPRs written, 1-4
    std::uint32_t w3 = 0;     // the record's word 3: data format [18:15], number format [14:12], DST_SEL [11:0]
    // 8 or 16: the format's 8- or 16-bit components arrive packed, as the
    // record holds them, in the dwords of an R16/R32/R32G32 attribute (the
    // host's choice where the element's address and stride allow it), and
    // the shader takes them apart; 0: one component a channel. AMD's compiler
    // fetches an R8G8B8A8 or R16G16B16A16 attribute one component a load,
    // since Vulkan promises it only the component's alignment: four typed
    // loads where one dword load does.
    std::uint32_t packed = 0;
};
// The width of `dfmt`'s components where an attribute can carry them packed
// (0: it cannot): 8_8 as R16_UINT, 8_8_8_8 and 16_16 as R32_UINT, 16_16_16_16
// as R32G32_UINT.
inline std::uint32_t vertex_packed_bits(std::uint32_t dfmt) {
    switch (dfmt) {
    case 3: case 10: return 8;   // 8_8 (R16_UINT), 8_8_8_8 (R32_UINT)
    case 5: case 12: return 16;  // 16_16 (R32_UINT), 16_16_16_16 (R32G32_UINT)
    default: return 0;
    }
}

// TranslateOptions::vertex_formats_from_params: the loader's descriptor of an
// element's word 3 (StageParams::vertex_formats), or 0 when the loader does not
// serve it and the element keeps constant formats. Bits 0-2: the kind, as
// load_vertex_input converts it (1 the raw bits of a float, or of a 32-bit
// unorm or snorm; 2 the raw bits of an integer: uint, or a 32-bit sint; 3 unorm8;
// 4 sint16). Bits 4-6: the data format's component count. Bits 8-11: the
// components past it that read one. Bits 12-13: VertexElement::packed (1: 8-bit
// components packed in the input's dwords, 2: 16-bit; 0: one a channel).
// DST_SEL must select each of the format's components in place and 0 or 1 past
// them, as every element of a cold world load did; the loader stays small
// enough not to slow the driver's compile.
inline std::uint32_t vertex_format_descriptor(std::uint32_t w3, std::uint32_t packed = 0) {
    const std::uint32_t dfmt = (w3 >> 15) & 0xf, nfmt = (w3 >> 12) & 7;
    std::uint32_t count = 0, bits = 0;
    switch (dfmt) {
    case 1: count = 1; bits = 8; break;
    case 2: count = 1; bits = 16; break;
    case 3: count = 2; bits = 8; break;
    case 4: count = 1; bits = 32; break;
    case 5: count = 2; bits = 16; break;
    case 10: count = 4; bits = 8; break;
    case 11: count = 2; bits = 32; break;
    case 12: count = 4; bits = 16; break;
    case 13: count = 3; bits = 32; break;
    case 14: count = 4; bits = 32; break;
    default: return 0;  // packed or unknown
    }
    std::uint32_t kind = 0;
    if (bits == 32 && (nfmt == 7 || nfmt == 0 || nfmt == 1)) kind = 1;
    else if (nfmt == 4 || (nfmt == 5 && bits == 32)) kind = 2;
    else if (nfmt == 0 && bits == 8) kind = 3;
    else if (nfmt == 5 && bits == 16) kind = 4;
    else return 0;
    std::uint32_t ones = 0;
    for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t s3 = (w3 >> (3 * k)) & 7;
        if (k < count) {
            if (s3 != 4 + k) return 0;
        } else if (s3 == 1) {
            ones |= 1u << k;
        } else if (s3 != 0) {
            return 0;
        }
    }
    const std::uint32_t packing = packed == 8 && bits == 8 ? 1u : packed == 16 && bits == 16 ? 2u : 0u;
    return kind | count << 4 | ones << 8 | packing << 12;
}
// Location n's descriptor is also specialization constant kVertexFormatSpecId
// + n: 0, the default, reads StageParams::vertex_formats; a pipeline's key holds
// every element's word 3, so its optimized relink can give its own descriptors
// and the driver folds the conversions away.
constexpr std::uint32_t kVertexFormatSpecId = 64;
// In a no-fallback stage, the V# word 3 of buffers[n] read by index
// (StageParams::cb_w3[n]) is also specialization constant kCbW3SpecId + n: 0,
// the default, reads the params; an optimized relink gives the words its first
// draw had (render.cpp binds the fast-linked pipeline for a draw whose differ)
// and the driver folds the DST_SEL selects away.
constexpr std::uint32_t kCbW3SpecId = 80;
// The same buffers' strides in bytes (StageParams::cb_stride[n]), as
// specialization constant kCbStrideSpecId + n, 0 reading the params: the
// element index's multiply by a run-time stride (v_mul_lo_u32, a quarter-rate
// instruction on AMD) becomes one by a constant.
constexpr std::uint32_t kCbStrideSpecId = 96;
// A pixel shader's colour targets that can hold a magnitude past half's
// largest value (bit n: mrt n), for the rounding of the halves it packs itself
// (gcn/half.h emit_rtz_half): every target by default, a pipeline's optimized
// relink gives its own formats' (render.cpp wide_targets).
constexpr std::uint32_t kWideTargetSpecId = 112;
// Whether TranslateOptions::vertex_formats_from_params can serve these elements.
inline bool vertex_formats_from_params_supported(const std::vector<VertexElement>& elements) {
    for (const VertexElement& el : elements) {
        if (el.location >= 16 || !vertex_format_descriptor(el.w3)) return false;
    }
    return true;
}

struct TranslateOptions {
    Stage stage = Stage::Pixel;
    // Constant-buffer and table loads (s_buffer_load_dword* at a constant
    // offset from a V#, s_load_dword* at a constant offset from a pointer pair,
    // either traced to user data directly or through a table, whose registers
    // the program never defines as anything else) read a storage buffer the
    // host binds over that memory. The page-table walk stays as the fallback for
    // when the host could not bind it (StageParams::cb_valid).
    bool cb_ssbo = false;
    // Images and samplers from the renderer's global descriptor
    // arrays in set `bindless_set` (kBindlessImages, kBindlessStorageImages,
    // kBindlessSamplers), each binding's slot read from the params block
    // (StageParams::image_index / sampler_index), instead of a binding of
    // their own in the stage's set. Every image type is an alias of the same
    // array; the renderer puts a view of that type at the slot.
    bool bindless = false;
    std::uint32_t bindless_set = 3;
    std::vector<std::string> cb_ssbo_exclude;  // ResourcePath::str() of V#s that stay on the page-table path
    // The host binds every one of this shader's constant buffers: emit the
    // storage-buffer reads alone, without the page-table fallback (the walks
    // and the V# loads that only fed them become dead code).
    bool cb_no_fallback = false;
    // Track where the running lane's EXEC bit is provably set (it is at entry;
    // mov, and/or, whole-quad mode and save/restore can keep it) and emit plain
    // register writes, unguarded memory writes and no final kill there.
    bool exec_known = true;
    std::uint32_t rsrc1 = 0;         // SPI_SHADER_PGM_RSRC1 / COMPUTE_PGM_RSRC1
    std::uint32_t rsrc2 = 0;          // SPI_SHADER_PGM_RSRC2 / COMPUTE_PGM_RSRC2
    std::uint32_t ps_input_ena = 0;   // SPI_PS_INPUT_ENA
    std::uint32_t ps_flat_mask = 0;   // bit n: parameter n is flat shaded
    std::uint32_t vs_out_cntl = 0;    // PA_CL_VS_OUT_CNTL: which pos exports carry misc/clip vectors
    // Clip distances without clipping. The driver clips a primitive against
    // them into new triangles whose depth differs from the uncut one's by an
    // ulp, and a later pass of the same surface without them then fails its
    // LEQUAL test in bands (the water's second pass). With this host bit in
    // vs_out_cntl the vertex stage writes clip distances 0-3 to output
    // location kClipVaryingLocation (a disabled one reads 1), and a pixel
    // stage with ps_clip_discard = n discards where any of the n it reads
    // there is negative: the same pixels go, the triangle stays whole.
    // The location is the first one past every param the pair uses (a fixed
    // 31 took the fragment stage past maxFragmentInputComponents with its
    // built-ins: the validation layer's Location-06272): bits 26-30 of
    // vs_out_cntl (reserved on GFX7), and ps_clip_discard = n | location << 8.
    static constexpr std::uint32_t kVsOutCntlClipVarying = 1u << 31;
    static constexpr int kVsOutCntlClipLocationShift = 26;
    static std::uint32_t vs_clip_location(std::uint32_t cntl) { return (cntl >> kVsOutCntlClipLocationShift) & 31; }
    std::uint32_t ps_clip_discard = 0;
    std::uint32_t ps_clip_count() const { return ps_clip_discard & 0xff; }
    std::uint32_t ps_clip_location() const { return (ps_clip_discard >> 8) & 31; }
    std::vector<std::uint8_t> ps_input_map;  // PS attr n -> VS param location (SPI_PS_INPUT_CNTL_n.OFFSET); empty = identity
    // An entry kPsInputDefault | v: the input is GCN's default constant
    // SPI_PS_INPUT_CNTL_n.DEFAULT_VAL v - (0,0,0,0), (0,0,0,1), (1,1,1,0) or
    // (1,1,1,1) - which the hardware gives an input whose OFFSET has bit 5 (no
    // vertex output carries its semantic), instead of an input variable: no
    // vertex output writes one, and Vulkan leaves such an input undefined.
    static constexpr std::uint8_t kPsInputDefault = 0x40;
    static bool ps_input_is_default(std::uint8_t entry) { return (entry & kPsInputDefault) != 0; }
    // Vertex stage with link_outputs: output location k carries param register
    // output_links[k] (kNoLink: nothing), so a pixel shader reads its input k at
    // location k whatever vertex shader it runs with, and the pairing
    // (SPI_PS_INPUT_CNTL) belongs to the vertex shader. Without it, param n is
    // written at location n.
    static constexpr std::uint8_t kNoLink = 0xff;
    bool link_outputs = false;
    std::vector<std::uint8_t> output_links;
    int debug_ps = 0;                        // 1: PS exports write magenta; 2: the last sampled texel; 3: input 1 .xy; 4/5: input 0 .xy/.zw; 6: input 1 alpha; 7: samples at the base level
    std::uint32_t cs_threads[3] = {64, 1, 1};
    // Workgroup memory the device allows. GCN gives each workgroup up to 64 KiB
    // of LDS, more than Vulkan devices have to offer, so the array we declare is
    // the size COMPUTE_PGM_RSRC2 asks for, capped here.
    std::uint32_t max_lds_bytes = 32 * 1024;
    const Program* fetch = nullptr;   // VS fetch shader, inlined at s_swappc_b64
    // Vertex stage without `fetch`: s_swappc_b64 loads these elements from
    // vertex input where it would have called the fetch shader.
    std::vector<VertexElement> vertex_input;
    // With vertex_input: each element's conversion comes from
    // StageParams::vertex_formats[location] (vertex_format_descriptor) at run
    // time instead of VertexElement::w3, so one translation serves every vertex
    // format with the same elements (per-shader compiles, step 6c). The elements
    // must be vertex_formats_from_params_supported.
    bool vertex_formats_from_params = false;
    // Diagnostics: emit the program-counter dispatcher even where straight-line
    // or forward-only code would do (the shape a shader with an inlined fetch
    // shader has).
    bool force_dispatcher = false;
    // Vertex stage: declare the position Invariant, so every pipeline computes
    // it identically from the same inputs (multipass depth tests rely on it).
    bool invariant_position = false;
    // Vertex stage, no tessellation or geometry role: the clip position also
    // goes to the device address in StageParams::lds_address, 16 bytes a
    // vertex at address + 16 x the vertex index, when that address is not 0 -
    // the upscaler's capture of a mesh's corners each frame, its motion drawn
    // from this frame's and the last's (host/upscale_pass.cpp, as
    // BBNextGenSuite's transform feedback). A draw that leaves it 0 stores
    // nothing.
    bool capture_position = false;
    std::uint32_t descriptor_set = 0;
    // Where constant-buffer bindings go (cb_ssbo): their descriptor set (-1:
    // descriptor_set) and the first binding. The host puts them in a
    // push-descriptor set of their own, the vertex stage's from binding 112
    // and the pixel stage's from 128.
    int cb_descriptor_set = -1;
    std::uint32_t cb_binding_base = 112;  // kBindingStorageBuffer0
    // The host binds every constant buffer at its V#'s base (StageParams::
    // cb_bias_dw always 0): the shader indexes each from dword 0 rather than
    // from a bias read from the params. Constant offsets stay constants, which
    // the driver loads several dwords at a time; added to a bias, AMD's
    // compiler loaded each dword with an address add of its own.
    bool cb_bias_zero = false;
    // A vertex or pixel stage's lift (not the translation): a constant buffer
    // read only at constant offsets, at most this many dwords, is a uniform
    // buffer (cb_uniform_plan, cb_binding_in_layout); 0, none. The host passes its
    // device's largest uniform binding, at most kCbUniformDwords.
    std::uint32_t cb_uniform_dwords = 0;
    // The lift of such a stage with every buffer a storage buffer (a storage
    // lean variant: a draw one of whose buffers could not be bound as a uniform
    // buffer), given the cb_uniform_dwords the other lift had: the buffers that
    // one reads as uniform buffers are read here with each dword checked
    // against the V#'s range (StageParams::cb_stride), 0 at or past it, as GCN
    // reads; 0, no check.
    std::uint32_t cb_ranged_dwords = 0;
    // Image dimensions per T# use site, filled by the host from the resolved
    // T#s (spv::Dim, arrayed). Missing entries default to 2D. Bits 8-9 of the
    // dim are the texel kind (ImageBinding::kind), 0 when not given.
    std::vector<std::pair<std::uint32_t, bool>> image_dims;
    // S# force_unnormalized, in SamplerBinding order; part of pipeline identity.
    std::vector<bool> sampler_force_unnormalized;
    // Pixel stage: declare EarlyFragmentTests (the pipeline writes neither
    // depth nor stencil). Ignored when the shader exports depth.
    bool early_fragment_tests = false;
    // Tessellation, emulated. The
    // game's particles are patches of one control point that the tessellator
    // turns into quads. The LS runs as a compute stage over the draw's
    // control points and the domain shader as the vertex stage of a triangle
    // draw; the LDS the two share is a buffer at StageParams::lds_address, one
    // flat region for the whole draw, with the relative vertex and patch
    // indices made absolute so every patch has a place of its own.
    //   LsCompute: v0 the control point's vertex id (the index buffer's, or
    //   base vertex + index), v1 its index in the draw (StageParams::tess);
    //   invocations past the count repeat the last control point into slack
    //   slots past it.
    //   Domain: vertex k of patch p's grid of domain_level x domain_level
    //   quads (6 vertices each): v0/v1 the domain coordinates u, v, v2 and v3
    //   the patch.
    //
    // The host's own tessellator takes the same patches instead, and
    // then only the topology changes hands: the LS still runs as the compute
    // stage into the same flat buffer, the hull shader becomes the
    // tessellation control stage (HullTcs) and the domain shader the
    // evaluation stage (DomainTes), which reads that buffer by gl_PrimitiveID
    // exactly as Domain read it by an index it had to divide out.
    //   HullTcs: one output control point, the six buffer stores that would
    //   have gone to the tessellation-factor ring written to gl_TessLevel*
    //   instead, in the order the hardware reads them (four outer, two inner).
    //   DomainTes: v0/v1 the domain coordinates from gl_TessCoord, v2 and v3
    //   the patch from gl_PrimitiveID.
    //   LsVertex: the same LS, run as a vertex stage with the rasterizer
    //   discarded, so it writes the same buffer from inside the render pass -
    //   a compute dispatch cannot, and ending the pass for one is what a
    //   tessellated draw was paying for. One vertex a control
    //   point, so gl_VertexIndex is what the workgroup arithmetic gave.
    enum class TessRole : std::uint8_t { None, LsCompute, Domain, HullTcs, DomainTes, LsVertex };
    TessRole tess_role = TessRole::None;
    // A draw that binds a geometry shader (lift.h GsLift): GX's VS is then an
    // export shader whose outputs go to the ESGS ring (EsVertex: the
    // pipeline's vertex stage, each ring dword an output) and its GS reads
    // them there and writes its vertices to the GSVS ring (Geometry: the
    // pipeline's geometry stage). Both keep stage Vertex for the reference
    // translation, which only names their bindings.
    enum class GsRole : std::uint8_t { None, EsVertex, Geometry };
    GsRole gs_role = GsRole::None;
    std::uint32_t domain_level = 1;
    // VGT_LS_HS_CONFIG and VGT_TF_PARAM, for the host stages.
    std::uint32_t tess_patch_control_points = 1;
    // The control points travel through the pipeline as stage
    // attributes instead of a buffer standing in for LDS, so the LS is the
    // pipeline's own vertex stage and there is no compute pass to end the
    // render pass for. One uvec4 a location, ceil(ls_stride / 16) of them; the
    // LS's stores and the domain shader's loads land on the same slot because
    // both address a patch at a flat `patch * stride + offset` and the patch
    // term is zero once each stage handles only its own.
    bool tess_lds_attributes = false;
    std::uint32_t tess_attr_vec4s = 8;
    // A hull shader that is the game's own (HullTcs; the Forbidden Woods'
    // meshes: three control points, factors it works out) addresses LDS
    // through a threadgroup's layout - inputs, then outputs, then patch
    // constants, each `num_patches` long - with a relative patch index of
    // eight bits. With tess_window set every patch gets a window of that many
    // bytes to itself instead: the LDS base moves to `patch * tess_window`,
    // the relative patch is 0, and the tessellation constants the host gives
    // these shaders describe one patch (num_patches 1). LsCompute then writes
    // control point i into window i / tess_patch_control_points at slot
    // i % that, HullTcs runs with v1 = the control point << 8 and reads its
    // user data from StageParams::vertex_formats (set 0 is the evaluation
    // stage's), and DomainTes reads the window of gl_PrimitiveID. No access
    // leaves its window: an offset past it takes the window's last dword.
    std::uint32_t tess_window = 0;
    // The LDS buffer is reached through a raw device address, which nothing
    // bounds: a ds_read whose address is garbage - a lane EXEC has switched
    // off (the translation runs reads for every lane), or an offset worked
    // out of a value that went wrong - reads wherever that lands. The GCN LDS
    // returns 0 for a read past the wave's allocation and drops such a
    // write; NVIDIA's driver mostly reads some other allocation there, AMD's
    // faults and loses the device (an RX 7600 XT in the Forbidden Woods'
    // hull draws). With this every access is checked against its window
    // (tess_window), or against StageParams::lds_bytes without one, and the
    // window's patch is held inside lds_bytes: past the end a read is 0 and
    // a write is dropped, as on the hardware. The host leaves it on for every
    // tessellation stage (render.cpp kTessLdsBound).
    bool tess_lds_bound = true;
    bool tess_quads = true;            // VGT_TF_PARAM type 2; triangles otherwise
    int tess_spacing = 0;              // 0 integer, 1 fractional-odd, 2 fractional-even
    bool tess_cw = true;               // topology 2 (cw) against 3 (ccw)
    // Drop a domain vertex that lands at or behind the near plane: a particle
    // the camera is inside reaches behind it, and the clipper stretches what
    // is left of the quad across the frame.
    float tess_near_cull = 0.0f;  // clip w below this: drop the vertex
    // Leave out a whole patch whose centre is at or behind the camera plane
    // (StageParams::patch_cull_w and the layout beside it): a camera-facing
    // quad there has no projection, and the clipper turns what is left of it
    // into a wedge over the frame. The game's own shaders fade those out
    // where they care - not all of them do.
    bool tess_patch_cull = false;
    bool tess_patch_cull_all = false;  // a check: leave every patch out
    // ds_append / ds_consume with GDS set count in the guest word the dispatch
    // binds for each GDS dword (StageParams::gds_counter): GX keeps an
    // append/consume buffer's counter in the word past its records and only
    // moves it through GDS around the dispatch, so that word is the counter -
    // a D3D11 UAV's hidden counter. Each subgroup adds or takes its active
    // lanes in one atomic and every lane gets the value from before, as GCN
    // gives a wave (the shader adds its own v_mbcnt rank). Off (the host's
    // BBHOST_GDS_COUNTERS=0), GDS is taken for LDS and each lane is handed its
    // rank on top, as before.
    bool gds_counters = true;
    // The lift's GDS counters (lift.cpp gds_counter): one atomic a subgroup -
    // an elected invocation adds the active invocations' count and each takes
    // the base plus (append) or minus (consume) its rank among them, as GCN
    // steps the counter once a wave - rather than one atomic an invocation.
    // The counter word lives where the game's buffer does (imported memory on
    // a discrete GPU): a word every invocation of a particle pass stepped
    // went across the bus once each, in turn (CS_VFX_StandardParticle, ~8 ms
    // a frame for Vicar Amelia's ~37,500 particles). The host's
    // BBHOST_GDS_SUBGROUP=0 keeps an atomic an invocation.
    bool gds_subgroup = true;
};

// The Vulkan shader stages (VkShaderStageFlagBits) that may run subgroup
// operations: VkPhysicalDeviceSubgroupProperties::supportedStages where the
// device has the basic, ballot and shuffle operations (none where it lacks
// one), set once by the host before its first translation, as
// set_native_half_rtz; every stage until then. A translation for a stage
// outside it runs each invocation as a wave of its own - lane 0, EXEC and the
// comparisons' masks its one bit, a ballot that bit, a shuffle, broadcast or
// election the invocation itself - which is what a 64-lane wave split across
// smaller subgroups already is, taken to one lane; a lift takes no subgroup
// operation there (its GDS counters step an invocation at a time, a lane rank
// is refused). Part of every translation's key where it applies
// (translation_cache.cpp), so a device with them everywhere keeps its keys.
void set_subgroup_stages(std::uint32_t vk_stages);
std::uint32_t subgroup_stages();
// A pixel shader's discard by the vertex stage's clip distances
// (TranslateOptions::ps_clip_discard) demotes the pixel to a helper invocation
// (OpDemoteToHelperInvocation) where the device has the feature - as the
// PS4's clipper leaves a pixel it cut out of a quad's triangle, a helper whose
// values the quad's derivatives still take - rather than ending it with
// OpKill, after which the derivatives of a quad the clip edge crosses are
// undefined (drivers that end such an invocation take them from whatever its
// registers held). Set once by the host before its first translation, as
// set_subgroup_stages; off until then. Part of a clip-discarding translation's
// key (translation_cache.cpp).
void set_clip_demote(bool on);
bool clip_demote();
// A typed load by index from a bound storage buffer (tbuffer_load_format_*
// with idxen, translate.cpp indexed_buffer_load and the lift's) checks the
// index against the V#'s num_records (word 2) and reads 0 at or past it, as
// GCN does - where the binding ends at the records (the host binds count x
// stride), an index past them reads past the binding: AMD's descriptors give
// 0 there too, other drivers whatever memory follows. Set once by the host
// before its first translation, as set_clip_demote; off until then. Keyed for
// the programs that hold such a load (indexed_typed_load), so turning it on
// moves no other program's key.
void set_index_bounds(bool on);
bool index_bounds();
inline bool indexed_typed_load(const Inst& in) { return in.enc == Enc::MTBUF && in.op < 4 && in.idxen; }
// Whether a lift reading a constant buffer as a uniform block
// (TranslateOptions::cb_uniform_dwords) checks each dword in the shader against
// the V#'s range the host passes as cb_stride and reads 0 at or past it, as GCN
// does. By default it writes no check: the host binds a uniform buffer only
// where the V# holds every dword the stage reads (render.cpp
// resolve_uniform_forms), where the check - a compare and a select a dword -
// always passes, and a draw with a shorter one takes the storage lean variant,
// whose reads check (cb_ranged_dwords). BBHOST_CB_RANGE_CHECK=1 writes it, and
// binds a shorter one as a uniform buffer too.
bool cb_uniform_range_check();
// An image store (image_store, image_store_mip) whose coordinates fall outside
// the image writes nothing on GCN; Vulkan leaves such a write undefined unless
// robust image access is on. With set_image_store_bounds a store's lanes
// outside the size and layers of the view the host binds for its T# skip it
// (mimg, the lift's guest_image_store), as on the PS4 - the game's compute
// passes write past the bottom of their targets where the height is not a
// multiple of their tiles. On by default (the host's
// BBHOST_IMAGE_STORE_BOUNDS=0 turns it off); set before the first
// translation. Keyed for the programs that hold an image store
// (image_store_inst), so it moves no other program's key.
void set_image_store_bounds(bool on);
bool image_store_bounds();
inline bool image_store_inst(const Inst& in) { return in.enc == Enc::MIMG && (in.op == 8 || in.op == 9); }
// A diagnostic (the host's BBHOST_OOB_COUNT=1): a vertex, pixel or compute
// stage with no tessellation or GS role, translated or lifted, counts the
// accesses that leave what GCN would read or what the bound view holds,
// without changing what it reads - into the dwords StageParams::lds_address
// points at (a stage with no LDS of its own), kOobKinds per program
// (TranslateResult::oob_slot): [kOobPastRecords] a typed load by index from a
// bound buffer at or past the V#'s num_records (what set_index_bounds makes
// 0), [kOobPastBinding] the same load reaching past the buffer's binding (what
// robust buffer access would clamp), [kOobWalkPastRecords] a buffer access
// walked through the page table by index at or past num_records (GCN reads 0
// and drops a store there); and of the image accesses at integer coordinates,
// against the view the host binds (what robust image access acts on):
// [kOobImageLoadSize] an image_load(_mip) with a coordinate at or past the
// view's size at the level read (negative ones too), [kOobImageLoadLevel] an
// image_load_mip at or past the view's level count, [kOobImageLoadLayer] an
// arrayed load (a 2D array's, a cube's face) at or past its layer count,
// [kOobImageStoreSize] and [kOobImageStoreLayer] the same of an
// image_store(_mip) (lanes set_image_store_bounds skips), [kOobImageStoreLevel]
// an image_store_mip at a level other than 0 (mimg writes level 0 of the view);
// and of those loads and stores against the T#'s own size at the level
// (width, height, a 3D image's depth: the game's image), where the view and
// the T# disagree - [kOobViewSmaller] inside the T#'s size but outside the
// view's (the host bound a smaller view than the game's image: what GCN
// reads or writes, the host does not), [kOobViewLarger] outside the T#'s but
// inside the view's (GCN reads 0 or drops it, the host reads or writes). Only
// lanes EXEC holds count. Set
// once before the first translation; part of every key while on.
void set_oob_count(bool on);
bool oob_count();
// The counters' control (BBHOST_OOB_COUNT=2): every limit halved - a typed
// load by index counts as past the records from half of them on, an image
// access past half the view's size, levels or layers - and of those accesses
// one in 256 counted (by a hash of the index or the first coordinate), so a
// run shows each kind reaches the host where the game reads nothing past
// them, at a small part of the draws' time. Keyed with the rest.
void set_oob_control(bool on);
bool oob_control();
constexpr std::uint32_t kOobSlots = 4096, kOobKinds = 11;
constexpr std::uint32_t kOobPastRecords = 0, kOobPastBinding = 1, kOobWalkPastRecords = 2;
constexpr std::uint32_t kOobImageLoadSize = 3, kOobImageLoadLevel = 4, kOobImageLoadLayer = 5;
constexpr std::uint32_t kOobImageStoreSize = 6, kOobImageStoreLayer = 7, kOobImageStoreLevel = 8;
constexpr std::uint32_t kOobViewSmaller = 9, kOobViewLarger = 10;
// The Vulkan stage a translation or lift with these options runs in.
std::uint32_t vk_stage_of(const TranslateOptions& o);
inline bool subgroup_ops_in(const TranslateOptions& o) { return (subgroup_stages() & vk_stage_of(o)) != 0; }

// The ps_input_map entry of an input whose SPI_PS_INPUT_CNTL_n is `cntl`: the
// param register OFFSET names (bits 0-4) or, with `defaults`, GCN's default
// constant where OFFSET has bit 5 (TranslateOptions::kPsInputDefault |
// DEFAULT_VAL, bits 8-9).
inline std::uint8_t ps_input_map_entry(std::uint32_t cntl, bool defaults) {
    if (defaults && (cntl & 0x20)) return static_cast<std::uint8_t>(TranslateOptions::kPsInputDefault | ((cntl >> 8) & 3));
    return static_cast<std::uint8_t>(cntl & 0x1f);
}

struct TranslateResult {
    std::vector<std::uint32_t> spirv;
    bool bindless = false;  // TranslateOptions::bindless: images and samplers take no binding in the stage's set
    std::vector<ImageBinding> images;
    std::vector<SamplerBinding> samplers;
    std::vector<BufferBinding> buffers;  // TranslateOptions::cb_ssbo
    // Instruction offset -> index into images / samplers / buffers: the binding
    // each image instruction and each storage-buffer load resolved to. The
    // lifter (gcn/lift.h) binds the same descriptors from these.
    std::map<std::uint32_t, std::uint32_t> image_at, sampler_at, buffer_at;
    std::vector<std::string> errors;     // unsupported instructions etc.
    std::uint32_t lds_bytes = 0;
    // Buffers the program writes (buffer and tbuffer stores, atomics): each
    // V#'s path, so the host can tell its caches of that memory that the
    // shader changed it. untraced_stores counts store sites whose V# does not
    // trace to user data.
    std::vector<ResourcePath> store_buffers;
    std::uint32_t untraced_stores = 0;
    // The bases the program reads through the page table (the walked loads:
    // vector memory loads through a V#, typed loads no binding serves, scalar
    // loads through a V# or a 64-bit pointer): each path once, so the host can
    // make what they reach GPU-visible before the program runs (window imports,
    // gpu.cpp host_gpu_dispatch). A pointer's max_dw is the highest dword a
    // load at a known offset reads past it (0: not known). untraced_reads
    // counts walked load sites whose base does not trace to user data.
    struct BufferRead {
        ResourcePath path;
        bool pointer = false;
        std::uint32_t max_dw = 0;
    };
    std::vector<BufferRead> read_buffers;
    std::uint32_t untraced_reads = 0;
    std::uint32_t unnormalized_samples = 0;  // MIMG unorm=1: texel coordinates
    // Page-table walks the shader keeps, by reason (a load's instruction and
    // why it is not a storage-buffer read): sites in the program.
    std::map<std::string, std::uint32_t> walks;
    // Vertex-shader interface, for the rect-list geometry shader.
    std::vector<std::uint32_t> vs_params;  // output locations the params are written at
    std::vector<std::uint32_t> ps_inputs;  // pixel stage: the inputs the shader reads (input k at location k without ps_input_map)
    int vs_clip_count = 0;
    bool vs_point_size = false;
    // gcn::set_oob_count: the program's counters in the host's buffer (its
    // four dwords from oob_slot x kOobKinds); kOobSlots when it counts nothing.
    std::uint32_t oob_slot = kOobSlots;
    // Why the program needs the 64-lane subgroup GCN wrote it for (gcn/wave.h
    // kWave64*): 0 = a pixel shader that computes the same in a 32-lane one,
    // kWave64NotPixel for every other stage (not analysed) - and for a result
    // translate() did not fill in, so nothing reaches wave32 unexamined. The
    // renderer runs the fragment stage at wave32 when it is 0 (gcn/wave.h). A
    // typed lift (gcn/lift.h) has no cross-lane
    // operation at all: the renderer clears it for one.
    std::uint32_t wave64_needs = kWave64NotPixel;
    // TranslateOptions::gds_counters: the program's ds_append / ds_consume
    // sites with GDS set - a dispatch of it binds their words.
    std::uint32_t gds_counters = 0;
    // A pixel stage whose module ends invocations (OpKill or
    // OpTerminateInvocation) and does not replace depth: where early fragment
    // tests change what is drawn (the renderer's ps_early_tests_matter). Kept
    // with the bindings, so a translation kept without its SPIR-V still says it.
    bool early_tests_matter = false;
    bool ok() const { return errors.empty(); }
};

// Geometry shader that turns each input triangle into the axis-aligned
// rectangle GCN's RECTLIST primitive describes: the fourth vertex is
// v1 + v2 - v0 for position and every varying.
std::vector<std::uint32_t> make_rect_geometry_shader(const std::vector<std::uint32_t>& param_locations, int clip_count,
                                                     bool point_size);

// A T#'s dimensions predicted from the program alone (image_dims.cpp), in the
// form TranslateOptions::image_dims takes: dim as spv::Dim with 3 for a cube,
// arrayed. `conflict`: the T# is sampled both as a cube and not.
struct PredictedImage {
    std::uint32_t dim = 1;
    bool arrayed = false;
    bool conflict = false;
};
// One entry per paths.images, from the image instructions paths.image_at maps.
std::vector<PredictedImage> predict_image_dims(const Program& program, const TranslateResult& paths);

// Layout of the per-stage uniform block at binding 0 (std140). Guest virtual
// addresses translate through a two-level page table in device memory:
// l1[va >> 32] -> l2 table device address; l2[(va >> 16) & 0xffff] -> device
// address of that 64 KiB page (unmapped pages point at a sink page).
struct StageParams {
    std::uint64_t l1_table;       // device address of the 256-entry L1 table
    std::uint64_t lds_address;    // TranslateOptions::tess_role: the device address of the buffer standing in for LDS
    std::uint32_t user_sgpr[16];  // SPI_SHADER_USER_DATA_*
    std::uint32_t cb_valid;       // bit n: buffers[n] is bound; otherwise the shader walks the page table
    // TranslateOptions::tess_lds_bound: the bytes from lds_address the stage
    // may touch (0: none - every read is 0).
    std::uint32_t lds_bytes;
    // TranslateOptions::gds_counters: the GDS dword gds_counter[0] stands for.
    std::uint32_t gds_base;
    std::uint32_t pad;
    std::uint32_t cb_bias_dw[16];  // buffers[n]: dword index of the V# base inside its bound range
    // buffers[n] read by index (BufferBinding::indexed): the V#'s stride in
    // bytes; read at a run-time offset (BufferBinding::ranged): the V#'s range
    // in dwords, rounded up (0 for a null or empty V#).
    std::uint32_t cb_stride[16];
    std::uint32_t cb_w3[16];       // the same: the V#'s word 3 (data and number format, DST_SEL)
    union {
        // TranslateOptions::vertex_formats_from_params: vertex_format_descriptor
        // per vertex-input location. TessRole::LsCompute (no vertex input) reads
        // [0..4] as the draw's control points instead (kTess*).
        std::uint32_t vertex_formats[16];
        // TranslateOptions::gds_counters, a compute dispatch (no vertex input):
        // the device address of the word each of GDS dwords gds_base.. counts
        // in (the host's: the guest word's place in its import or in a
        // device-local copy of its buffer), 0 for none - its ds_append /
        // ds_consume then do nothing and return 0.
        std::uint64_t gds_counter[8];
    };
    // TessRole::Domain: the row of the domain shader's projection that gives
    // clip w, the patch stride and base its constants hold, and the near plane
    // - what the prologue needs to leave out a patch whose centre is at or
    // behind the camera plane, which no camera-facing quad can be drawn from.
    float patch_cull_w[4];
    std::uint32_t patch_stride, patch_base;
    float patch_cull_near;
    std::uint32_t patch_pad;
    // TranslateOptions::bindless: each image and sampler binding's slot in the
    // renderer's global descriptor arrays (images[n], samplers[n]).
    std::uint32_t image_index[16];
    std::uint32_t sampler_index[16];
};
static_assert(offsetof(StageParams, image_index) == 384 && sizeof(StageParams) == 512, "the params block's layout is the shaders'");
static_assert(offsetof(StageParams, gds_base) == 88 && offsetof(StageParams, gds_counter) == 288, "the params block's layout is the shaders'");
constexpr std::uint32_t kGdsCounters = 8;  // StageParams::gds_counter
// TessRole::LsCompute: StageParams::vertex_formats as the draw's control points.
constexpr int kTessIndexLo = 0, kTessIndexHi = 1;  // index buffer guest address (0: none)
constexpr int kTessCount = 2;                      // control points
constexpr int kTessIndexType = 3;                  // 0: 16-bit, 1: 32-bit indices
constexpr int kTessBaseVertex = 4;                 // VGT_INDX_OFFSET, added to every vertex id
constexpr int kTessInstances = 5;                  // instances of the draw (0 reads as 1): kTessCount points each
constexpr int kTessFirstInstance = 6;              // the first of them (a draw split to fit the ring)
constexpr int kTessFirstPoint = 7;                 // the first point of each instance (a draw split by patches)
constexpr std::uint32_t kPageShift = 16;
// Direct memory is imported into the device in 1 GiB chunks.
constexpr std::uint32_t kDmemChunkShift = 30;
constexpr std::uint32_t kDmemChunks = 8;
constexpr std::uint32_t kL1Entries = 256;
constexpr std::uint32_t kL2Entries = 1u << 16;
constexpr std::uint32_t kBindingParams = 0;
// TranslateOptions::bindless: the bindings of the global set.
constexpr std::uint32_t kBindlessImages = 0, kBindlessStorageImages = 1, kBindlessSamplers = 2;
constexpr std::uint32_t kBindingImage0 = 16;
constexpr std::uint32_t kBindingSampler0 = 48;
constexpr std::uint32_t kBindingStorageImage0 = 80;
constexpr std::uint32_t kBindingStorageBuffer0 = 112;  // TranslateOptions::cb_binding_base's default
constexpr std::uint32_t kMaxBuffers = 16;  // indexed constant arrays take their own bindings

// Constant buffers as uniform buffers (TranslateOptions::cb_uniform_dwords).
// A vertex or pixel stage's lift declares each binding whose every read takes
// a constant offset - no SGPR offset, no index, no store, no pointer or byte
// table, at most cb_uniform_dwords - as a uniform block of uvec4s, read at
// constant indices with no bias, bound only where the V#'s range holds every
// dword the stage reads (cb_uniform_range_check: GCN reads 0 past it, which
// the storage lean variant's lift does). Such a lift's buffers take the uniform layout's
// bindings (cb_binding_in_layout) - the pushed set of 32 of a pipeline whose
// stages are such lifts: a vertex stage's storage buffers at 112 + s and its
// uniform buffers at 122 + u, a pixel stage's storage buffers at 128 + s and
// its uniform buffers at 138 + u, each kind numbered in the order of the
// stage's buffers. Past a stage's uniform slots a candidate stays a storage
// buffer; a stage whose storage buffers outnumber its storage slots keeps
// every buffer a storage buffer at its own binding (base + k), the storage
// layout's, as a translation does (cb_uniform_plan: fits false).
constexpr std::uint32_t kCbStorageSlotsVs = 10, kCbUniformSlotsVs = 3, kCbStorageSlotsPs = 10, kCbUniformSlotsPs = 9;
constexpr std::uint32_t kCbUniformFirstVs = kBindingStorageBuffer0 + kCbStorageSlotsVs;  // 122-124
constexpr std::uint32_t kCbStorageFirstPs = kBindingStorageBuffer0 + kMaxBuffers;      // 128-137
constexpr std::uint32_t kCbUniformFirstPs = kCbStorageFirstPs + kCbStorageSlotsPs;      // 138-146
static_assert(kCbStorageSlotsVs + kCbUniformSlotsVs + kCbStorageSlotsPs + kCbUniformSlotsPs == 2 * kMaxBuffers,
              "the uniform layout pushes as many descriptors as the storage layout");
constexpr std::uint32_t kCbUniformDwords = 16384;  // the block a lift declares: 64 KiB
inline bool cb_uniform_candidate(const BufferBinding& b, std::uint32_t max_dwords) {
    return max_dwords && !b.pointer && !b.indexed && !b.ranged && !b.written && !b.bytes && b.max_dw && b.max_dw <= max_dwords &&
           b.max_dw <= kCbUniformDwords;
}
// A plain vertex or pixel stage's place in the uniform layout: whether its buffers fit there, and which of them are
// uniform buffers.
struct CbUniformPlan {
    bool fits = false;
    std::uint32_t mask = 0;
};
inline CbUniformPlan cb_uniform_plan(const std::vector<BufferBinding>& buffers, std::uint32_t max_dwords, Stage stage) {
    CbUniformPlan p;
    if (!max_dwords || (stage != Stage::Vertex && stage != Stage::Pixel) || buffers.size() > 32) return p;
    const bool vs = stage == Stage::Vertex;
    const std::uint32_t uniform_slots = vs ? kCbUniformSlotsVs : kCbUniformSlotsPs, storage_slots = vs ? kCbStorageSlotsVs : kCbStorageSlotsPs;
    std::uint32_t mask = 0, n = 0;
    for (std::size_t k = 0; k < buffers.size() && n < uniform_slots; ++k) {
        if (!cb_uniform_candidate(buffers[k], max_dwords)) continue;
        mask |= 1u << k;
        ++n;
    }
    if (buffers.size() - n > storage_slots) return p;
    p.fits = true;
    p.mask = mask;
    return p;
}
inline std::uint32_t cb_uniform_mask(const std::vector<BufferBinding>& buffers, std::uint32_t max_dwords, Stage stage) {
    return cb_uniform_plan(buffers, max_dwords, stage).mask;
}
// The binding buffers[k] takes in the uniform layout, in a stage that fits it with uniform buffers `mask`. (With no
// uniform buffers it is the buffer's own.)
inline std::uint32_t cb_binding_in_layout(const std::vector<BufferBinding>& buffers, std::uint32_t mask, std::size_t k, Stage stage) {
    const bool vs = stage == Stage::Vertex;
    const std::uint32_t before = static_cast<std::uint32_t>(__builtin_popcount(mask & ((1u << k) - 1u)));
    if ((mask >> k) & 1) return (vs ? kCbUniformFirstVs : kCbUniformFirstPs) + before;
    (void)buffers;
    return (vs ? kBindingStorageBuffer0 : kCbStorageFirstPs) + static_cast<std::uint32_t>(k) - before;
}
// The uniform layout's slot types: binding 112 + n of its 32 a uniform buffer.
inline bool cb_uniform_layout_slot(std::uint32_t binding) {
    return (binding >= kCbUniformFirstVs && binding < kCbUniformFirstVs + kCbUniformSlotsVs) ||
           (binding >= kCbUniformFirstPs && binding < kCbUniformFirstPs + kCbUniformSlotsPs);
}
// The uniform layout's bindings in order: 112-124 and 128-146.
inline std::uint32_t cb_uniform_layout_binding(std::uint32_t n) {
    return n < kCbStorageSlotsVs + kCbUniformSlotsVs ? kBindingStorageBuffer0 + n : kCbStorageFirstPs + (n - kCbStorageSlotsVs - kCbUniformSlotsVs);
}

// The constant-buffer bindings a module declares as uniform blocks: bit n for
// binding kBindingStorageBuffer0 + n, n < 64, of a variable in the Uniform
// storage class (a lift's, or DXC's module of its HLSL).
std::uint64_t spirv_uniform_cb_bindings(const std::vector<std::uint32_t>& spirv);
// The Binding numbers of descriptor set `set`'s storage buffers that an
// instruction of the module's functions names, ascending. One that is declared
// and only listed in the entry point's interface is not among them. (A literal
// that happens to equal a variable's id counts as naming it: the answer may
// hold a binding nothing reads, never miss one something does.)
std::vector<std::uint32_t> spirv_named_buffers(const std::vector<std::uint32_t>& spirv, std::uint32_t set);

TranslateResult translate(const Program& program, const TranslateOptions& options);
// A pixel module that ends invocations (OpKill, OpTerminateInvocation) without
// replacing depth: TranslateResult::early_tests_matter, for any module.
bool spirv_early_tests_matter(const std::vector<std::uint32_t>& spirv);

// Whether the device takes a sample's texel offset from a register - a
// run-time Offset image operand, which Vulkan allows on sample instructions
// only with maintenance8's feature (set by the host, off until it is). Off,
// the translator and the lifter shift the coordinates by the offset instead:
// the game's offset samples are all image_sample_lz_o, at level 0, where that
// is the same texel (a gather keeps its Offset: shaderImageGatherExtended).
void set_runtime_sample_offsets(bool on);
bool runtime_sample_offsets();

// Typed buffer loads (tbuffer_load_format_*) take the identity select - X000,
// XY00, XYZ0 or XYZW by the format's components - whatever the V#'s DST_SEL
// holds, as the ISA's buffer instruction table says. BBHOST_TBUFFER_DST_SEL=1
// applies the V#'s select instead, as the translator did before (an A/B
// switch, part of translation_switches()).
bool tbuffer_dst_sel();

// Every process-wide switch a translation reads besides its TranslateOptions -
// the device features the host sets above (half.h's too) and the BBHOST_*
// variables the translator looks at - as one string. The host's translation
// cache (host/translation_cache.cpp) keys each entry on it, so a run with
// another setting never takes a translation made under this one: a switch
// added to the translator belongs here.
std::string translation_switches();

// The two stages of a tessellated draw that carry no GCN code.
//
// The game's patches are one control point each, and the hull shader behind
// them only writes its factors - the domain shader never reads the patch
// constants back, which is why the emulated path could leave the hull stage
// out entirely and still draw them right. So the vertex stage has nothing to
// carry (the control points are already in the buffer the LS compute pass
// wrote, which the evaluation stage reads by patch), and the control stage has
// only the factors to write.
std::vector<std::uint32_t> make_tess_passthrough_vs();
// `attr_vec4s` non-zero: the control point arrives as stage attributes and
// the control stage passes it through.
std::vector<std::uint32_t> make_tess_constant_tcs(const float outer[4], const float inner[2], std::uint32_t control_points,
                                                 std::uint32_t attr_vec4s = 0);

}  // namespace gcn
