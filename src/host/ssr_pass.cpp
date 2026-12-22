// Screen space reflections of bbhost's own (Screen space reflections: On).
//
// The game shipped with its reflection pass switched off; the patch that
// switches it back on (engine/patch_manifest.cpp ssr_manifest, the setting
// again) runs it as the game wrote it: a pixel shader that marches
// every non-sky pixel in equal steps against plain depth, reads the hit's
// colour from the LAST frame's picture, and is blurred by a chain of one draw
// a level which the ambient pass then reads without regard for edges. At the
// game's half size that cost 3.9-4.2 ms a frame at 1080p on a Radeon 8060S,
// so it ran at a quarter.
//
// This pass replaces it, after the way lapothecary's port does its own (the
// technique alone, read from a description of it; none of that port's code or
// shaders is here): the game's pass stays off, and after the light composite
// has written the scene -
//   1. a pyramid of the nearest view distance, from the G-buffer's depth
//      (ssr_depth.comp);
//   2. a pyramid of the scene's light (ssr_reproject.comp, ssr_radiance.comp):
//      the LAST frame's finished scene - taken as YEBIS's copy takes it, the
//      effects, particles and transparency drawn (ssr_pass_capture_late_locked)
//      - carried into this frame's view by the two frames' cameras, this
//      frame's lit scene where that falls off the last frame's screen;
//   3. one ray a texel at half the scene's size, marched over the depth
//      pyramid in strides that grow where nothing is near, only for surfaces
//      glossy, near and turned enough to mirror something on screen
//      (ssr_trace.comp);
//   3b. that smoothed over each texel's own surface, wider the rougher it is
//      (ssr_resolve.comp);
//   4. the result added to the scene at its full size, each pixel from the
//      trace texels on its own surface, as the difference the game's ambient
//      pass would have made with this reflection in place of the cube map's
//      (ssr_composite.frag).
// So a reflection is of this frame, stops at edges, and costs nothing where
// there is nothing to reflect.
//
// What it reads is learned from the game's own draws (render.cpp): the
// deferred ambient pass (pixel shader 3fe9e964) samples the gloss, the depth,
// the normals, the specular colour, its occlusion and its cube-map specular,
// in that order; the light composite (8747a367+32e47788) writes the scene. It
// runs at the first draw after that composite - before the frame's particles
// and transparency. Its first version took its colour from that scene, so no
// effect (fire, lamps' glow, particles, blood) was ever reflected, unlike the
// game's own pass, which reads the last frame's picture; the colour is the
// last frame's finished scene now, a frame late for what moves. The camera is
// the G-buffer's view block, as the upscaler takes it (host/upscale_pass.cpp).
//
// Off by default since 2026-12-18 (Kyo: it did not reflect properly): the game's
// own pass is the setting again, and BBHOST_SSR_OWN=1 runs this one in its
// place. BBHOST_SSR_VIEW=1: the
// reflection alone added; 2-5: its inputs (ssr_composite.frag) - tests.
// BBHOST_SSR_STRENGTH=<percent>.
#include "host/gpu_internal.h"
#include "host/settings.h"
#include "host/shaders/ssr_composite_frag.spv.h"
#include "host/shaders/ssr_composite_vert.spv.h"
#include "host/shaders/ssr_depth.spv.h"
#include "host/shaders/ssr_radiance.spv.h"
#include "host/shaders/ssr_reproject.spv.h"
#include "host/shaders/ssr_resolve.spv.h"
#include "host/shaders/ssr_trace.spv.h"
#include "hle/modules.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

void run_forget_recorded_locked();  // render.cpp: the command buffer's cached graphics state forgotten

namespace gpu {
namespace {

constexpr std::uint32_t kMostLevels = 5;

struct Pyramid {
    VkImage image = VK_NULL_HANDLE;
    ImageMemory memory;
    VkImageView all = VK_NULL_HANDLE;
    VkImageView level[kMostLevels] = {};
    std::uint32_t levels = 0, w = 0, h = 0;
    bool initialised = false;
};
Pyramid g_hiz, g_radiance, g_trace, g_resolved;  // (the trace and its resolve: one level)
// The reflections' colour: g_radiance's first level is the last frame's finished scene (g_late, made at YEBIS's copy)
// carried into this frame's view (ssr_reproject.comp); g_here is this frame's lit scene, which the composite weighs
// the cube map's reflection against.
Pyramid g_late, g_here;
struct LateCamera {
    float cam[16] = {};
    std::uint64_t flip = 0;  // the frame it was this frame's camera in (+1, as the notes count)
};
LateCamera g_cam_this;  // this frame's, from the reflections' run
LateCamera g_cam_late;  // g_late's: the frame it was captured in
std::uint32_t g_w = 0, g_h = 0;      // the scene's size these were made for
VkSampler g_nearest = VK_NULL_HANDLE, g_linear = VK_NULL_HANDLE;

struct Compute {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};
Compute g_depth_pass, g_radiance_pass, g_reproject_pass, g_trace_pass, g_resolve_pass;
VkDescriptorSetLayout g_comp_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_comp_layout = VK_NULL_HANDLE;
struct CompositeFor {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkPipeline pipeline = VK_NULL_HANDLE;
};
CompositeFor g_composite[3];
bool g_tried = false, g_ready = false;

// The G-buffer's depth through a view of its depth aspect.
VkImage g_depth_ended = VK_NULL_HANDLE;  // the image whose view last ended with it (counting a handle given again)
VkImage g_depth_for = VK_NULL_HANDLE;
VkImageView g_depth_view = VK_NULL_HANDLE;

// What the frame's draws said (render.cpp; a run part's draw may say it from a worker).
std::mutex g_note_mu;
struct Noted {
    std::uint64_t gloss = 0, depth = 0, normal = 0, spec = 0;  // the G-buffer's own targets, by role (a G-buffer draw's)
    std::uint64_t ao = 0, env = 0;                             // the ambient pass's occlusion and cube-map specular
    std::uint64_t seen[6] = {};                                // what the ambient pass sampled, as last said
    std::uint32_t w = 0, h = 0;      // the ambient pass's target
    std::uint64_t ambient_flip = 0;  // the flip it was noted in (+1)
    std::uint64_t scene = 0;
    bool due = false;                // the scene is written and not yet reflected
};
Noted g_noted;
std::atomic<bool> g_due{false};

const std::string g_prof = "ssr";
std::atomic<std::uint64_t> g_runs{0}, g_no_camera{0}, g_no_inputs{0}, g_late_used{0}, g_late_taken{0};

bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1';
}
float strength() {
    static const float s = [] {
        const char* e = std::getenv("BBHOST_SSR_STRENGTH");
        return e && *e ? std::clamp(static_cast<float>(std::atof(e)) / 100.0f, 0.0f, 4.0f) : 1.0f;
    }();
    return s;
}

void barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to, VkAccessFlags src, VkAccessFlags dst,
             std::uint32_t first_level = 0, std::uint32_t levels = VK_REMAINING_MIP_LEVELS) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, first_level, levels, 0, 1};
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void drop(Pyramid& p) {
    for (VkImageView& v : p.level) {
        if (v) defer_destroy_private_view(v);
    }
    if (p.all) defer_destroy_private_view(p.all);
    if (p.image) defer_destroy_image(p.image, p.memory);
    p = Pyramid{};
}

bool make(Pyramid& p, VkFormat format, std::uint32_t w, std::uint32_t h, std::uint32_t levels) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {w, h, 1};
    ici.mipLevels = levels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &p.image) != VK_SUCCESS) return false;
    vk_name_image(p.image, "SSR image %ux%u format %d", ici.extent.width, ici.extent.height, static_cast<int>(ici.format));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, p.image, &req);
    if (!image_memory_alloc(req, p.memory, true)) {
        vkDestroyImage(g.device, p.image, nullptr);
        p.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(g.device, p.image, p.memory.memory, p.memory.offset);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = p.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
    bool ok = vkCreateImageView(g.device, &vci, nullptr, &p.all) == VK_SUCCESS;
    for (std::uint32_t l = 0; l < levels && ok; ++l) {
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, l, 1, 0, 1};
        ok = vkCreateImageView(g.device, &vci, nullptr, &p.level[l]) == VK_SUCCESS;
    }
    p.levels = levels;
    p.w = w;
    p.h = h;
    return ok;
}

bool make_compute(Compute& c, const VkDescriptorSetLayoutBinding* binds, std::uint32_t n, std::uint32_t push_bytes, const std::uint32_t* code,
                  std::size_t bytes) {
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = n;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &c.set_layout) != VK_SUCCESS) return false;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &c.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &c.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = bytes;
    smi.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = c.layout;
    const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &c.pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    return ok;
}

constexpr VkDescriptorType kImg = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSmp = VK_DESCRIPTOR_TYPE_SAMPLER, kOut = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

bool ready_locked() {
    if (g_tried) return g_ready;
    g_tried = true;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool ok = vkCreateSampler(g.device, &sci, nullptr, &g_nearest) == VK_SUCCESS;
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    ok = ok && vkCreateSampler(g.device, &sci, nullptr, &g_linear) == VK_SUCCESS;
    const VkShaderStageFlags cs = VK_SHADER_STAGE_COMPUTE_BIT, fs = VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding level_binds[3] = {{0, kImg, 1, cs, nullptr}, {1, kSmp, 1, cs, nullptr}, {2, kOut, 1, cs, nullptr}};
    ok = ok && make_compute(g_depth_pass, level_binds, 3, 32, k_ssr_depth_spv, sizeof(k_ssr_depth_spv));
    ok = ok && make_compute(g_radiance_pass, level_binds, 3, 16, k_ssr_radiance_spv, sizeof(k_ssr_radiance_spv));
    const VkDescriptorSetLayoutBinding reproject_binds[6] = {{0, kImg, 1, cs, nullptr}, {1, kImg, 1, cs, nullptr}, {2, kImg, 1, cs, nullptr},
                                                             {3, kSmp, 1, cs, nullptr}, {4, kSmp, 1, cs, nullptr}, {5, kOut, 1, cs, nullptr}};
    ok = ok && make_compute(g_reproject_pass, reproject_binds, 6, 96, k_ssr_reproject_spv, sizeof(k_ssr_reproject_spv));
    const VkDescriptorSetLayoutBinding trace_binds[8] = {{0, kImg, 1, cs, nullptr}, {1, kImg, 1, cs, nullptr}, {2, kImg, 1, cs, nullptr},
                                                         {3, kImg, 1, cs, nullptr}, {4, kImg, 1, cs, nullptr}, {5, kSmp, 1, cs, nullptr},
                                                         {6, kSmp, 1, cs, nullptr}, {7, kOut, 1, cs, nullptr}};
    ok = ok && make_compute(g_trace_pass, trace_binds, 8, 96, k_ssr_trace_spv, sizeof(k_ssr_trace_spv));
    const VkDescriptorSetLayoutBinding resolve_binds[5] = {{0, kImg, 1, cs, nullptr}, {1, kImg, 1, cs, nullptr}, {2, kImg, 1, cs, nullptr},
                                                           {3, kSmp, 1, cs, nullptr}, {4, kOut, 1, cs, nullptr}};
    ok = ok && make_compute(g_resolve_pass, resolve_binds, 5, 16, k_ssr_resolve_spv, sizeof(k_ssr_resolve_spv));
    if (ok) {
        VkDescriptorSetLayoutBinding binds[10];
        for (std::uint32_t k = 0; k < 10; ++k) binds[k] = {k, k < 8 ? kImg : kSmp, 1, fs, nullptr};
        VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sli.bindingCount = 10;
        sli.pBindings = binds;
        ok = vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_comp_set_layout) == VK_SUCCESS;
        const VkPushConstantRange range{fs, 0, 96};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &g_comp_set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        ok = ok && vkCreatePipelineLayout(g.device, &pli, nullptr, &g_comp_layout) == VK_SUCCESS;
    }
    g_ready = ok;
    host_log("ssr: bbhost's own screen space reflections %s (a half-size trace over a depth pyramid, the last frame's finished scene "
             "carried into this frame's view; "
             "BBHOST_SSR_OWN=1, in place of the game's own pass)",
             ok ? "ready" : "could not be set up; no reflections");
    return ok;
}

// The composite's pipeline for a scene of `format`: additive, colour only.
VkPipeline composite_for_locked(VkFormat format) {
    for (CompositeFor& c : g_composite) {
        if (c.format == format) return c.pipeline;
    }
    CompositeFor* slot = nullptr;
    for (CompositeFor& c : g_composite) {
        if (c.format == VK_FORMAT_UNDEFINED && !slot) slot = &c;
    }
    if (!slot) return VK_NULL_HANDLE;
    slot->format = format;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_ssr_composite_vert_spv);
    smi.pCode = k_ssr_composite_vert_spv;
    bool ok = vkCreateShaderModule(g.device, &smi, nullptr, &vs) == VK_SUCCESS;
    smi.codeSize = sizeof(k_ssr_composite_frag_spv);
    smi.pCode = k_ssr_composite_frag_spv;
    ok = ok && vkCreateShaderModule(g.device, &smi, nullptr, &fs) == VK_SUCCESS;
    if (ok) {
        VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = fs;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1;
        vps.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState att{};
        att.blendEnable = VK_TRUE;
        att.srcColorBlendFactor = att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        att.colorBlendOp = VK_BLEND_OP_ADD;
        att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        att.alphaBlendOp = VK_BLEND_OP_ADD;
        att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cbs.attachmentCount = 1;
        cbs.pAttachments = &att;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dys{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dys.dynamicStateCount = 2;
        dys.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo pr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        pr.colorAttachmentCount = 1;
        pr.pColorAttachmentFormats = &format;
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gp.pNext = &pr;
        gp.stageCount = 2;
        gp.pStages = st;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pDepthStencilState = &ds;
        gp.pColorBlendState = &cbs;
        gp.pDynamicState = &dys;
        gp.layout = g_comp_layout;
        ok = vkCreateGraphicsPipelines(g.device, g.cache, 1, &gp, nullptr, &slot->pipeline) == VK_SUCCESS;
    }
    if (vs) vkDestroyShaderModule(g.device, vs, nullptr);
    if (fs) vkDestroyShaderModule(g.device, fs, nullptr);
    if (!ok) slot->pipeline = VK_NULL_HANDLE;
    host_log("ssr: the composite for a scene of format %d %s", static_cast<int>(format), ok ? "ready" : "could not be built; no reflections");
    return slot->pipeline;
}

bool depth_view_locked(const RtImage& depth) {
    if (depth.image == g_depth_for && g_depth_view) return true;  // (ssr_pass_image_gone_locked ends it with its image)
    // A new depth image under the handle of the one whose view just ended:
    // before that ended, this was a view of the freed image (counted).
    if (depth.image && depth.image == g_depth_ended) g_depth_handle_reused.fetch_add(1, std::memory_order_relaxed);
    g_depth_ended = VK_NULL_HANDLE;
    if (g_depth_view) defer_destroy_private_view(g_depth_view);
    g_depth_view = VK_NULL_HANDLE;
    g_depth_for = depth.image;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = depth.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = depth.format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &g_depth_view) != VK_SUCCESS) {
        g_depth_view = VK_NULL_HANDLE;
        g_depth_for = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

// The images for a scene of w x h.
bool sized_locked(std::uint32_t w, std::uint32_t h) {
    if (w == g_w && h == g_h && g_hiz.image) return true;
    drop(g_hiz);
    drop(g_radiance);
    drop(g_trace);
    drop(g_resolved);
    drop(g_late);
    drop(g_here);
    g_cam_late = LateCamera{};
    g_w = g_h = 0;
    const std::uint32_t hw = std::max(w / 2, 16u), hh = std::max(h / 2, 16u);
    std::uint32_t levels = 1;
    while (levels < kMostLevels && (hw >> levels) >= 8 && (hh >> levels) >= 8) ++levels;
    if (!make(g_hiz, VK_FORMAT_R32_SFLOAT, hw, hh, levels) || !make(g_radiance, VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh, levels) ||
        !make(g_trace, VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh, 1) || !make(g_resolved, VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh, 1) ||
        !make(g_late, VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh, 1) || !make(g_here, VK_FORMAT_R16G16B16A16_SFLOAT, hw, hh, 1)) {
        drop(g_hiz);
        drop(g_radiance);
        drop(g_trace);
        drop(g_resolved);
        drop(g_late);
        drop(g_here);
        host_log("ssr: no images for a scene of %ux%u; no reflections", w, h);
        return false;
    }
    g_w = w;
    g_h = h;
    host_log("ssr: a scene of %ux%u: traced at %ux%u, pyramids of %u levels", w, h, hw, hh, levels);
    return true;
}

struct Write {
    VkDescriptorImageInfo info[10];
    VkWriteDescriptorSet wr[10];
    std::uint32_t n = 0;
    VkDescriptorSet set;
    explicit Write(VkDescriptorSet s) : set(s) {}
    void add(VkDescriptorType type, VkImageView view, VkImageLayout layout, VkSampler sampler = VK_NULL_HANDLE) {
        info[n] = {sampler, view, layout};
        wr[n] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[n].dstSet = set;
        wr[n].dstBinding = n;
        wr[n].descriptorCount = 1;
        wr[n].descriptorType = type;
        wr[n].pImageInfo = &info[n];
        ++n;
    }
    void image(VkImageView v, VkImageLayout l = VK_IMAGE_LAYOUT_GENERAL) { add(kImg, v, l); }
    void sampler(VkSampler s) { add(kSmp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED, s); }
    void out(VkImageView v) { add(kOut, v, VK_IMAGE_LAYOUT_GENERAL); }
    void commit() { vkUpdateDescriptorSets(g.device, n, wr, 0, nullptr); }
};

constexpr VkAccessFlags kRead = VK_ACCESS_SHADER_READ_BIT, kWrite = VK_ACCESS_SHADER_WRITE_BIT;

// A level of a pyramid written from `src` by `pass`.
void record_level(VkCommandBuffer cb, const Compute& pass, VkImageView src, VkImageLayout src_layout, VkSampler sampler, Pyramid& p, std::uint32_t l,
                  const void* push, std::uint32_t push_bytes) {
    const VkDescriptorSet set = alloc_set_locked(pass.set_layout);
    if (!set) return;
    Write w(set);
    w.image(src, src_layout);
    w.sampler(sampler);
    w.out(p.level[l]);
    w.commit();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cb, pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    const std::uint32_t lw = std::max(p.w >> l, 1u), lh = std::max(p.h >> l, 1u);
    vkCmdDispatch(cb, (lw + 7) / 8, (lh + 7) / 8, 1);
    barrier(cb, p.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kWrite, kRead, l, 1);
}

}  // namespace

bool ssr_pass_on() {
    return host_settings_ref().ssr_native;  // (BBHOST_SSR_OWN=1: host/options.cpp)
}

void ssr_pass_note_ambient(const std::uint64_t* bases, int count, std::uint32_t w, std::uint32_t h) {
    if (count < 6) return;
    std::lock_guard<std::mutex> lk(g_note_mu);
    Noted& n = g_noted;
    if (std::memcmp(n.seen, bases, sizeof(n.seen)) != 0) {
        std::memcpy(n.seen, bases, sizeof(n.seen));
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 6) {
            char line[400];
            int at = 0;
            for (int k = 0; k < count && k < 8; ++k) {
                const RtImage* r = bases[k] ? find_render_target(bases[k]) : nullptr;
                at += std::snprintf(line + at, sizeof(line) - static_cast<std::size_t>(at), " %d:0x%llx", k, static_cast<unsigned long long>(bases[k]));
                if (r) at += std::snprintf(line + at, sizeof(line) - static_cast<std::size_t>(at), "(%ux%u f%d%s)", r->width, r->height,
                                           static_cast<int>(r->format), r->depth ? " depth" : "");
            }
            host_log("ssr: the ambient pass (%ux%u) samples%s; the G-buffer's normals 0x%llx, gloss 0x%llx, specular 0x%llx, depth 0x%llx", w, h, line,
                     static_cast<unsigned long long>(n.normal), static_cast<unsigned long long>(n.gloss), static_cast<unsigned long long>(n.spec),
                     static_cast<unsigned long long>(n.depth));
        }
    }
    // The largest ambient pass of a frame is the scene's (a water plane's own pass is smaller).
    const std::uint64_t flip = hle_video_flip_count() + 1;
    if (n.ambient_flip == flip && static_cast<std::uint64_t>(w) * h < static_cast<std::uint64_t>(n.w) * n.h) return;
    n.ao = bases[4];
    n.env = bases[5];
    n.w = w;
    n.h = h;
    n.ambient_flip = flip;
}

void ssr_pass_note_gbuffer(std::uint64_t normal, std::uint64_t gloss, std::uint64_t spec, std::uint64_t depth) {
    if (!normal || !gloss || !spec || !depth) return;
    Noted& n = g_noted;
    if (n.normal == normal && n.gloss == gloss && n.spec == spec && n.depth == depth) return;  // (unlocked: as every draw after the first finds it)
    std::lock_guard<std::mutex> lk(g_note_mu);
    n.normal = normal;
    n.gloss = gloss;
    n.spec = spec;
    n.depth = depth;
}

void ssr_pass_note_scene(std::uint64_t base, std::uint32_t w, std::uint32_t h) {
    std::lock_guard<std::mutex> lk(g_note_mu);
    Noted& n = g_noted;
    // The scene's composite: of the size the frame's ambient pass was (another size is a water plane's or a cube face's).
    if (!n.ambient_flip || n.ambient_flip + 1 < hle_video_flip_count() + 1 || w != n.w || h != n.h) return;
    n.scene = base;
    n.due = true;
    g_due.store(true, std::memory_order_release);
}

bool ssr_pass_due() { return g_due.load(std::memory_order_acquire); }

bool ssr_pass_run_locked() {
    Noted n;
    {
        std::lock_guard<std::mutex> lk(g_note_mu);
        n = g_noted;
        g_noted.due = false;
        g_due.store(false, std::memory_order_release);
    }
    if (!n.due) return false;
    RtImage* scene = find_render_target(n.scene);
    RtImage* depth = find_render_target(n.depth);
    RtImage* normal = find_render_target(n.normal);
    RtImage* gloss = find_render_target(n.gloss);
    RtImage* spec = find_render_target(n.spec);
    RtImage* ao = n.ao ? find_render_target(n.ao) : nullptr;
    RtImage* env = n.env ? find_render_target(n.env) : nullptr;
    const auto sized = [&](const RtImage* r) { return r && r->view && r->width == scene->width && r->height == scene->height; };
    const bool float_scene = scene && (scene->format == VK_FORMAT_R16G16B16A16_SFLOAT || scene->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                                       scene->format == VK_FORMAT_R32G32B32A32_SFLOAT);
    if (!float_scene || !scene->view || !depth || !depth->depth || depth->width != scene->width || depth->height != scene->height ||
        !sized(normal) || !sized(gloss) || !sized(spec) || normal->depth || gloss->depth || spec->depth) {
        if (g_no_inputs.fetch_add(1) < 4)
            host_log("ssr: this frame's inputs are not the scene's (scene %s %ux%u, depth %s, normals %s, gloss %s, specular %s); no reflections in it",
                     float_scene ? "ok" : "no", scene ? scene->width : 0, scene ? scene->height : 0, depth && depth->depth ? "ok" : "no",
                     normal ? "ok" : "no", gloss ? "ok" : "no", spec ? "ok" : "no");
        return false;
    }
    const bool terms = ao && env && ao->view && env->view && !ao->depth && !env->depth;
    float cam[16];
    if (!upscale_camera_for_ssr_locked(cam)) {
        g_no_camera.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!ready_locked() || !sized_locked(scene->width, scene->height) || !depth_view_locked(*depth)) return false;
    const VkPipeline composite = composite_for_locked(scene->format);
    if (!composite) return false;

    begin_recording_locked();
    for (RtImage* r : {scene, depth, normal, gloss, spec, ao, env}) {
        if (r && r->view_clear) view_clear_apply_locked(*r);
    }
    render_end_pass_locked();
    if (depth->managed_layout) rt_set_layout_locked(*depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    const VkImageLayout depth_layout = depth->managed_layout ? depth->layout : VK_IMAGE_LAYOUT_GENERAL;
    VkCommandBuffer cb = g_cmd();
    profile_begin_locked(&g_prof);
    const VkAccessFlags drawn = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    for (RtImage* r : {scene, normal, gloss, spec, ao, env}) {
        if (r) barrier(cb, r->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, drawn, kRead, 0, 1);
    }
    for (Pyramid* p : {&g_hiz, &g_radiance, &g_trace, &g_resolved, &g_here}) {
        if (p->initialised) {
            barrier(cb, p->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kRead, kWrite);
        } else {
            barrier(cb, p->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, kWrite);
            p->initialised = true;
        }
    }

    // 1. The depth pyramid.
    struct DepthPush {
        std::int32_t src[2], dst[2];
        float a, r2w;
        std::int32_t first, pad;
    };
    for (std::uint32_t l = 0; l < g_hiz.levels; ++l) {
        const std::int32_t lw = static_cast<std::int32_t>(std::max(g_hiz.w >> l, 1u)), lh = static_cast<std::int32_t>(std::max(g_hiz.h >> l, 1u));
        DepthPush dp{};
        if (l == 0) {
            dp.src[0] = static_cast<std::int32_t>(scene->width);
            dp.src[1] = static_cast<std::int32_t>(scene->height);
        } else {
            dp.src[0] = static_cast<std::int32_t>(std::max(g_hiz.w >> (l - 1), 1u));
            dp.src[1] = static_cast<std::int32_t>(std::max(g_hiz.h >> (l - 1), 1u));
        }
        dp.dst[0] = lw;
        dp.dst[1] = lh;
        dp.a = cam[2];
        dp.r2w = cam[3];
        dp.first = l == 0;
        record_level(cb, g_depth_pass, l == 0 ? g_depth_view : g_hiz.level[l - 1], l == 0 ? depth_layout : VK_IMAGE_LAYOUT_GENERAL, g_nearest, g_hiz, l,
                     &dp, sizeof(dp));
    }
    // 2. The radiance pyramid: its first level the last frame's finished scene in this frame's view where there is
    // one (ssr_reproject.comp), this frame's lit scene where not; and this frame's alone for the composite (g_here).
    struct RadiancePush {
        std::int32_t dst[2], first;
        float knee;
    };
    constexpr float kKnee = 3.5f;
    const std::uint64_t flip = hle_video_flip_count() + 1;
    static const bool late_on = [] {  // BBHOST_SSR_LATE=0: this frame's lit scene alone, as before (a test)
        const char* e = std::getenv("BBHOST_SSR_LATE");
        return !(e && e[0] == '0');
    }();
    const bool late = late_on && g_late.initialised && g_cam_late.flip && g_cam_late.flip + 1 == flip;
    {
        struct ReprojectPush {
            float proj[4], m[12], last[4];
            std::int32_t size[4];
        } rp{};
        std::memcpy(rp.proj, cam, sizeof(rp.proj));
        if (late) {
            // This frame's view to world (R, t), then into the last frame's view: Rl^T (R v + t - tl).
            const float* now = cam + 4;
            const float* was = g_cam_late.cam + 4;
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    float sum = 0.0f;
                    for (int k = 0; k < 3; ++k) sum += was[k * 4 + i] * now[k * 4 + j];
                    rp.m[i * 4 + j] = sum;
                }
                float t = 0.0f;
                for (int k = 0; k < 3; ++k) t += was[k * 4 + i] * (now[k * 4 + 3] - was[k * 4 + 3]);
                rp.m[i * 4 + 3] = t;
            }
            rp.last[0] = g_cam_late.cam[0];
            rp.last[1] = g_cam_late.cam[1];
            rp.last[2] = 1.0f;
        }
        rp.last[3] = kKnee;
        rp.size[0] = static_cast<std::int32_t>(g_radiance.w);
        rp.size[1] = static_cast<std::int32_t>(g_radiance.h);
        rp.size[2] = static_cast<std::int32_t>(scene->width);
        rp.size[3] = static_cast<std::int32_t>(scene->height);
        if (const VkDescriptorSet set = alloc_set_locked(g_reproject_pass.set_layout)) {
            Write w(set);
            w.image(g_late.initialised ? g_late.all : scene->view);
            w.image(scene->view);
            w.image(g_depth_view, depth_layout);
            w.sampler(g_nearest);
            w.sampler(g_linear);
            w.out(g_radiance.level[0]);
            w.commit();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_reproject_pass.pipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_reproject_pass.layout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(cb, g_reproject_pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
            vkCmdDispatch(cb, (g_radiance.w + 7) / 8, (g_radiance.h + 7) / 8, 1);
            barrier(cb, g_radiance.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kWrite, kRead, 0, 1);
        }
    }
    for (std::uint32_t l = 1; l < g_radiance.levels; ++l) {
        RadiancePush rp{};
        rp.dst[0] = static_cast<std::int32_t>(std::max(g_radiance.w >> l, 1u));
        rp.dst[1] = static_cast<std::int32_t>(std::max(g_radiance.h >> l, 1u));
        rp.first = 0;
        rp.knee = kKnee;
        record_level(cb, g_radiance_pass, g_radiance.level[l - 1], VK_IMAGE_LAYOUT_GENERAL, g_linear, g_radiance, l, &rp, sizeof(rp));
    }
    {
        RadiancePush rp{};
        rp.dst[0] = static_cast<std::int32_t>(g_here.w);
        rp.dst[1] = static_cast<std::int32_t>(g_here.h);
        rp.first = 1;
        rp.knee = kKnee;
        record_level(cb, g_radiance_pass, scene->view, VK_IMAGE_LAYOUT_GENERAL, g_linear, g_here, 0, &rp, sizeof(rp));
    }
    std::memcpy(g_cam_this.cam, cam, sizeof(g_cam_this.cam));
    g_cam_this.flip = flip;
    if (late) g_late_used.fetch_add(1, std::memory_order_relaxed);
    // 3. The trace.
    struct Push {
        float proj[4], rows[12], size[4], opt[4];
    } push{};
    std::memcpy(push.proj, cam, sizeof(push.proj));
    std::memcpy(push.rows, cam + 4, sizeof(push.rows));
    push.size[0] = static_cast<float>(scene->width);
    push.size[1] = static_cast<float>(scene->height);
    push.size[2] = static_cast<float>(g_trace.w);
    push.size[3] = static_cast<float>(g_trace.h);
    push.opt[0] = static_cast<float>(g_hiz.levels);
    push.opt[1] = 32.0f;  // steps
    push.opt[2] = 3.0f;   // the first stride, scene pixels
    push.opt[3] = 3.0f;   // settling steps
    if (const VkDescriptorSet set = alloc_set_locked(g_trace_pass.set_layout)) {
        Write w(set);
        w.image(g_depth_view, depth_layout);
        w.image(g_hiz.all);
        w.image(g_radiance.all);
        w.image(normal->view);
        w.image(gloss->view);
        w.sampler(g_nearest);
        w.sampler(g_linear);
        w.out(g_trace.level[0]);
        w.commit();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_trace_pass.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_trace_pass.layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, g_trace_pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cb, (g_trace.w + 7) / 8, (g_trace.h + 7) / 8, 1);
        barrier(cb, g_trace.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kWrite, kRead);
    }
    // (its resolve: smoothed over each texel's own surface, wider the rougher)
    static const bool resolve = [] {
        const char* e = std::getenv("BBHOST_SSR_RESOLVE");
        return !(e && e[0] == '0');
    }();
    if (const VkDescriptorSet set = resolve ? alloc_set_locked(g_resolve_pass.set_layout) : VK_NULL_HANDLE) {
        const std::int32_t rp[4] = {static_cast<std::int32_t>(g_trace.w), static_cast<std::int32_t>(g_trace.h), static_cast<std::int32_t>(scene->width),
                                    static_cast<std::int32_t>(scene->height)};
        Write w(set);
        w.image(g_trace.all);
        w.image(g_hiz.all);
        w.image(gloss->view);
        w.sampler(g_nearest);
        w.out(g_resolved.level[0]);
        w.commit();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_resolve_pass.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_resolve_pass.layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, g_resolve_pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), rp);
        vkCmdDispatch(cb, (g_trace.w + 7) / 8, (g_trace.h + 7) / 8, 1);
        barrier(cb, g_resolved.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kWrite, kRead);
    }
    // 4. The composite, added to the scene.
    if (const VkDescriptorSet set = alloc_set_locked(g_comp_set_layout)) {
        static const float view = [] {
            const char* e = std::getenv("BBHOST_SSR_VIEW");
            return e && *e ? static_cast<float>(std::atoi(e)) : 0.0f;
        }();
        push.opt[0] = strength();
        push.opt[1] = terms ? 1.0f : 0.0f;
        push.opt[2] = view;
        static const bool split = env_on("BBHOST_SSR_SPLIT");
        push.opt[3] = split ? 1.0f : 0.0f;
        Write w(set);
        w.image(resolve ? g_resolved.all : g_trace.all);
        w.image(g_depth_view, depth_layout);
        w.image(normal->view);
        w.image(gloss->view);
        w.image(spec->view);
        w.image(terms ? ao->view : gloss->view);
        w.image(terms ? env->view : gloss->view);
        w.image(g_here.all);
        w.sampler(g_nearest);
        w.sampler(g_linear);
        w.commit();
        barrier(cb, scene->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kRead,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, 0, 1);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = scene->view;
        ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {scene->width, scene->height}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, composite);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_comp_layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, g_comp_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        const VkViewport vp{0.0f, 0.0f, static_cast<float>(scene->width), static_cast<float>(scene->height), 0.0f, 1.0f};
        const VkRect2D sc{{0, 0}, {scene->width, scene->height}};
        vkCmdSetViewport(cb, 0, 1, &vp);
        vkCmdSetScissor(cb, 0, 1, &sc);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRendering(cb);
        barrier(cb, scene->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                kRead | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0, 1);
    }
    profile_end_locked();
    ::run_forget_recorded_locked();
    const std::uint64_t runs = g_runs.fetch_add(1, std::memory_order_relaxed) + 1;
    if (runs == 1 || runs % 3600 == 0)
        host_log("ssr: %llu frames reflected (%s the ambient pass's occlusion and cube map), %llu of them from the last frame's finished "
                 "scene (%llu taken); %llu without a camera, %llu without the scene's inputs",
                 static_cast<unsigned long long>(runs), terms ? "with" : "without",
                 static_cast<unsigned long long>(g_late_used.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_late_taken.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_no_camera.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_no_inputs.load(std::memory_order_relaxed)));
    return true;
}

bool ssr_pass_late_due(std::uint64_t base) {
    if (!base || !g_ready) return false;
    std::lock_guard<std::mutex> lk(g_note_mu);
    return base == g_noted.scene && g_cam_this.flip == hle_video_flip_count() + 1 && g_cam_late.flip != g_cam_this.flip;
}

void ssr_pass_capture_late_locked(RtImage& scene) {
    const std::uint64_t flip = hle_video_flip_count() + 1;
    if (!g_ready || scene.depth || !scene.view || scene.width != g_w || scene.height != g_h || g_cam_this.flip != flip) return;
    begin_recording_locked();
    if (scene.view_clear) view_clear_apply_locked(scene);
    render_end_pass_locked();
    if (scene.managed_layout) rt_set_layout_locked(scene, VK_IMAGE_LAYOUT_GENERAL);
    VkCommandBuffer cb = g_cmd();
    barrier(cb, scene.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, kRead, 0, 1);
    if (g_late.initialised) {
        barrier(cb, g_late.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kRead, kWrite);
    } else {
        barrier(cb, g_late.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, kWrite);
        g_late.initialised = true;
    }
    struct {
        std::int32_t dst[2], first;
        float knee;
    } rp{{static_cast<std::int32_t>(g_late.w), static_cast<std::int32_t>(g_late.h)}, 1, 3.5f};
    record_level(cb, g_radiance_pass, scene.view, VK_IMAGE_LAYOUT_GENERAL, g_linear, g_late, 0, &rp, sizeof(rp));
    barrier(cb, scene.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kRead,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | kRead, 0, 1);
    ::run_forget_recorded_locked();
    g_cam_late = g_cam_this;
    g_late_taken.fetch_add(1, std::memory_order_relaxed);
}

void ssr_pass_image_gone_locked(VkImage image) {
    if (!image || image != g_depth_for) return;
    if (g_depth_view) defer_destroy_private_view(g_depth_view);
    g_depth_view = VK_NULL_HANDLE;
    g_depth_for = VK_NULL_HANDLE;
    g_depth_ended = image;
    g_depth_views_ended.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace gpu
