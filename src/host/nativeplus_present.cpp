// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ HDR's presenting pass (host/nativeplus_present.h).

#include "host/nativeplus_present.h"

#include "host/framegen.h"
#include "host/gpu_internal.h"
#include "host/present_slots.h"
#include "host/shaders/nativeplus/nativeplus_spv.h"
#include "log.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#include <dxgi1_6.h>
#endif

namespace nativeplus {

namespace {

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Present {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkExtent2D extent{};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    // A set and a view for each picture whose copy can be under way (host/present_slots.h).
    VkDescriptorSet sets[present_slots::kMost] = {};
    VkDescriptorSet hudless_set = VK_NULL_HANDLE;  // present_hudless's: the frame's is bound in the same command buffer
    Image layer;          // the overlay's and menus' layer, the swapchain's size
    Image dummy;          // 1x1 of zeros, bound where a frame has no picture or no HUD share
    bool dummy_ready = false;
    VkImageView source_views[present_slots::kMost] = {};  // the display image's, made each frame
    VkImageView hudless_view = VK_NULL_HANDLE;  // frame generation's HUD-less copy's, made each frame it is drawn (one copy at a time there)
    bool logged = false;
} g_p;

// What np_output.frag's push block holds.
struct Push {
    float rect[4];
    float uv[4];
    float paper_white, peak, ui_white, black_floor;
    std::uint32_t flags;
};
constexpr std::uint32_t kFlagScRgb = 1, kFlagOverlay = 2, kFlagDebug = 8, kFlagPicture = 64, kFlagEncoded = 128, kFlagShare = 256,
                        kFlagGameLook = 512;

VkShaderModule module_of(const std::uint32_t* words, std::size_t bytes) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = words;
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(g_p.device, &ci, nullptr, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

bool make_image(Image& im, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {extent.width, extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g_p.device, &ici, nullptr, &im.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g_p.device, im.image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = gpu::find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_p.device, &mai, nullptr, &im.memory) != VK_SUCCESS) return false;
    if (vkBindImageMemory(g_p.device, im.image, im.memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = im.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(g_p.device, &vci, nullptr, &im.view) == VK_SUCCESS;
}

void destroy_image(Image& im) {
    if (im.view) vkDestroyImageView(g_p.device, im.view, nullptr);
    if (im.image) vkDestroyImage(g_p.device, im.image, nullptr);
    if (im.memory) vkFreeMemory(g_p.device, im.memory, nullptr);
    im = Image{};
}

bool build() {
    const VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 3;
    dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g_p.device, &dslci, nullptr, &g_p.dsl) != VK_SUCCESS) return false;
    const VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &g_p.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(g_p.device, &plci, nullptr, &g_p.layout) != VK_SUCCESS) return false;
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(g_p.device, &sci, nullptr, &g_p.sampler) != VK_SUCCESS) return false;
    // The frames' sets, a slot each, and the HUD-less picture's for frame generation (present_hudless).
    constexpr std::uint32_t kSets = present_slots::kMost + 1;
    const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kSets}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSets}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = kSets;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(g_p.device, &dpci, nullptr, &g_p.pool) != VK_SUCCESS) return false;
    VkDescriptorSetLayout layouts[kSets];
    for (VkDescriptorSetLayout& l : layouts) l = g_p.dsl;
    VkDescriptorSet sets[kSets] = {};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = g_p.pool;
    dsai.descriptorSetCount = kSets;
    dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(g_p.device, &dsai, sets) != VK_SUCCESS) return false;
    for (unsigned i = 0; i < present_slots::kMost; ++i) g_p.sets[i] = sets[i];
    g_p.hudless_set = sets[present_slots::kMost];

    VkShaderModule vs = module_of(nativeplus_spv::k_np_output_vert, sizeof(nativeplus_spv::k_np_output_vert));
    VkShaderModule fs = module_of(nativeplus_spv::k_np_output_frag, sizeof(nativeplus_spv::k_np_output_frag));
    if (!vs || !fs) {
        if (vs) vkDestroyShaderModule(g_p.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(g_p.device, fs, nullptr);
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo prci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &g_p.format;
    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.pNext = &prci;
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &ds;
    gp.layout = g_p.layout;
    const VkResult r = vkCreateGraphicsPipelines(g_p.device, VK_NULL_HANDLE, 1, &gp, nullptr, &g_p.pipeline);
    vkDestroyShaderModule(g_p.device, vs, nullptr);
    vkDestroyShaderModule(g_p.device, fs, nullptr);
    if (r != VK_SUCCESS) return false;
    return make_image(g_p.layer, kLayerFormat, g_p.extent,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) &&
           make_image(g_p.dummy, kChainFormat, VkExtent2D{1, 1}, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}

void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access, VkAccessFlags dst_access,
             VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

bool debug_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_HDR_DEBUG");
        return e && e[0] == '1';
    }();
    return on;
}

}  // namespace

bool pick_surface_format(const VkSurfaceFormatKHR* formats, std::uint32_t n, VkSurfaceFormatKHR& out) {
    const bool scrgb = settings().hdr_output.load() == OutputScRgb;
    const VkSurfaceFormatKHR hdr10{VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT};
    const VkSurfaceFormatKHR hdr10_bgr{VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT};
    const VkSurfaceFormatKHR linear{VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT};
    const auto has = [&](const VkSurfaceFormatKHR& want) {
        for (std::uint32_t i = 0; i < n; ++i) {
            if (formats[i].format == want.format && formats[i].colorSpace == want.colorSpace) return true;
        }
        return false;
    };
    for (const VkSurfaceFormatKHR& want : scrgb ? std::initializer_list<VkSurfaceFormatKHR>{linear, hdr10, hdr10_bgr}
                                               : std::initializer_list<VkSurfaceFormatKHR>{hdr10, hdr10_bgr, linear}) {
        if (has(want)) {
            out = want;
            return true;
        }
    }
    return false;
}

bool present_init(VkDevice device, VkPhysicalDevice phys, VkFormat swap_format, VkColorSpaceKHR space, VkExtent2D extent) {
    if (g_p.pipeline && g_p.device == device && g_p.format == swap_format && g_p.space == space && g_p.extent.width == extent.width &&
        g_p.extent.height == extent.height) {
        return true;
    }
    present_shutdown(g_p.device ? g_p.device : device);
    g_p.device = device;
    g_p.phys = phys;
    g_p.format = swap_format;
    g_p.space = space;
    g_p.extent = extent;
    if (!build()) {
        host_log("Native+: the HDR presenting pass could not be made");
        present_shutdown(device);
        return false;
    }
    if (!g_p.logged) {
        g_p.logged = true;
        host_log("Native+: HDR output %s, %ux%u", space == VK_COLOR_SPACE_HDR10_ST2084_EXT ? "HDR10 (BT.2020, PQ)" : "scRGB (FP16)", extent.width,
                 extent.height);
    }
    return true;
}

void present_shutdown(VkDevice device) {
    if (!device) return;
    g_p.device = device;
    for (VkImageView v : g_p.source_views) {
        if (v) vkDestroyImageView(device, v, nullptr);
    }
    if (g_p.hudless_view) vkDestroyImageView(device, g_p.hudless_view, nullptr);
    destroy_image(g_p.layer);
    destroy_image(g_p.dummy);
    if (g_p.pipeline) vkDestroyPipeline(device, g_p.pipeline, nullptr);
    if (g_p.layout) vkDestroyPipelineLayout(device, g_p.layout, nullptr);
    if (g_p.pool) vkDestroyDescriptorPool(device, g_p.pool, nullptr);
    if (g_p.dsl) vkDestroyDescriptorSetLayout(device, g_p.dsl, nullptr);
    if (g_p.sampler) vkDestroySampler(device, g_p.sampler, nullptr);
    const bool logged = g_p.logged;
    g_p = Present{};
    g_p.logged = logged;
}

bool present_ready() { return g_p.pipeline != VK_NULL_HANDLE; }

void present_layer_begin(VkCommandBuffer cmd) {
    barrier(cmd, g_p.layer.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = g_p.layer.view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, g_p.extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;
    vkCmdBeginRendering(cmd, &ri);
}

void present_layer_end(VkCommandBuffer cmd) {
    vkCmdEndRendering(cmd);
    barrier(cmd, g_p.layer.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}

namespace {

// A view of `src`'s image in `view` (the one there, the slot's last, destroyed first: its commands
// are done - the slot's fence, host/present_slots.h), null when it has no picture.
void source_view(VkImageView& view, const PresentSource* src) {
    if (view) {
        vkDestroyImageView(g_p.device, view, nullptr);
        view = VK_NULL_HANDLE;
    }
    if (src && src->image && src->width && src->height && src->w && src->h) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = src->image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = src->format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(g_p.device, &vci, nullptr, &view) != VK_SUCCESS) view = VK_NULL_HANDLE;
    }
}

// np_output's one triangle over `dst_view` (in COLOR_ATTACHMENT_OPTIMAL), in a rendering begun
// here and left open: the picture `view` shows (`src`'s image; null: none) in `shown`, its HUD's
// share of the light in `share` (null: no HUD told apart), the layer over it when `layer`. `set`
// is written here: one a drawing of a command buffer.
void draw(VkCommandBuffer cmd, VkDescriptorSet set, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource* src,
          VkImageView view, VkImageView share, bool layer) {
    const Values& s = settings();
    const bool picture = view != VK_NULL_HANDLE;
    const bool snap = picture && share;
    const VkDescriptorImageInfo infos[3] = {
        {g_p.sampler, picture ? view : g_p.dummy.view, VK_IMAGE_LAYOUT_GENERAL},
        {g_p.sampler, snap ? share : g_p.dummy.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, g_p.layer.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkWriteDescriptorSet w[3]{};
    for (int i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = static_cast<std::uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(g_p.device, 3, w, 0, nullptr);

    VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    att.imageView = dst_view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;  // the pass draws every pixel
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.layout, 0, 1, &set, 0, nullptr);
    const VkViewport vp{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    const VkRect2D whole{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &whole);
    Push pc{};
    pc.rect[0] = static_cast<float>(shown.offset.x);
    pc.rect[1] = static_cast<float>(shown.offset.y);
    pc.rect[2] = 1.0f / static_cast<float>(std::max(shown.extent.width, 1u));
    pc.rect[3] = 1.0f / static_cast<float>(std::max(shown.extent.height, 1u));
    if (picture) {
        const float iw = 1.0f / static_cast<float>(src->width), ih = 1.0f / static_cast<float>(src->height);
        pc.uv[0] = static_cast<float>(src->x) * iw;
        pc.uv[1] = static_cast<float>(src->y) * ih;
        pc.uv[2] = static_cast<float>(src->x + src->w) * iw;
        pc.uv[3] = static_cast<float>(src->y + src->h) * ih;
    }
    pc.paper_white = std::clamp(s.hdr_paper_white.load(), kPaperWhiteMin, kPaperWhiteMax);
    pc.peak = peak_nits();
    pc.ui_white = std::clamp(s.hdr_ui_nits.load(), kUiNitsMin, kUiNitsMax) / pc.paper_white;
    // The preset Off is the game's own look: no black floor either.
    pc.black_floor = s.hdr_preset.load() == 0 ? 0.0f : std::clamp(s.hdr_black_floor.load(), 0.0f, 2.0f) / std::max(pc.paper_white, 1.0f);
    // The chain's frame holds the game's signal unless its display buffer is an sRGB one (which
    // the game draws linear values into).
    const bool srgb = src && (src->guest == VK_FORMAT_R8G8B8A8_SRGB || src->guest == VK_FORMAT_B8G8R8A8_SRGB);
    pc.flags = (g_p.space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ? kFlagScRgb : 0u) | (layer ? kFlagOverlay : 0u) |
               (snap && debug_on() ? kFlagDebug : 0u) | (picture ? kFlagPicture : 0u) | (srgb ? 0u : kFlagEncoded) | (snap ? kFlagShare : 0u) |
               (game_look() ? kFlagGameLook : 0u);
    vkCmdPushConstants(cmd, g_p.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

}  // namespace

void present_frame(VkCommandBuffer cmd, VkImage dst, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource* src,
                   const HudShare* share, bool layer) {
    gpu_settings_update();
    VkImageView& view = g_p.source_views[present_slots::current];
    source_view(view, src);
    if (!g_p.dummy_ready) {
        barrier(cmd, g_p.dummy.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, g_p.dummy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        barrier(cmd, g_p.dummy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        g_p.dummy_ready = true;
    }
    const bool picture = view != VK_NULL_HANDLE;
    // The share is the display image's own, pixel for pixel (sampled with the picture's coordinates).
    const bool snap = picture && share && share->view && share->width == src->width && share->height == src->height;

    // The renderer's writes to the display image and its HUD share are in earlier submissions on
    // this queue (or waited for on its timeline); the swapchain image's old contents are not
    // wanted.
    VkMemoryBarrier written{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    written.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkImageMemoryBarrier to_colour{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_colour.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_colour.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    to_colour.srcQueueFamilyIndex = to_colour.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_colour.image = dst;
    to_colour.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    to_colour.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0, 1, &written, 0, nullptr, 1, &to_colour);
    draw(cmd, g_p.sets[present_slots::current], dst_view, extent, shown, src, view, snap ? share->view : VK_NULL_HANDLE, layer);
    settings().live.store(picture && src->format == kChainFormat, std::memory_order_relaxed);
}

bool present_hudless(VkCommandBuffer cmd, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource& src) {
    if (!g_p.pipeline || !g_p.hudless_set || !g_p.dummy_ready || !dst_view) return false;
    source_view(g_p.hudless_view, &src);
    if (!g_p.hudless_view) return false;
    // The copy was written by the renderer, in earlier submissions on this queue.
    VkMemoryBarrier written{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    written.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &written, 0, nullptr, 0,
                         nullptr);
    draw(cmd, g_p.hudless_set, dst_view, extent, shown, &src, g_p.hudless_view, VK_NULL_HANDLE, false);
    vkCmdEndRendering(cmd);
    return true;
}

namespace {
// What the swapchain was last told, and the two values as the last present saw them.
struct Metadata {
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    float sent[2] = {};  // the peak and Game Brightness
    float seen[2] = {};
    std::chrono::steady_clock::time_point since{};  // when they last moved
    std::uint64_t sends = 0;
} g_md;

// The presents of the last ten seconds (present_note).
struct Pairing {
    std::chrono::steady_clock::time_point since{};
    std::uint32_t presents = 0, own = 0, hud = 0, newer = 0, none = 0, blank = 0;
} g_pairing;
}  // namespace

void present_metadata(VkDevice device, VkSwapchainKHR swapchain) {
    static PFN_vkSetHdrMetadataEXT set = nullptr;
    static VkDevice for_device = VK_NULL_HANDLE;
    if (for_device != device) {
        for_device = device;
        set = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(vkGetDeviceProcAddr(device, "vkSetHdrMetadataEXT"));
    }
    // AMD's frame generation swapchain (host/framegen.h) is told through its own replacement of
    // the call, whether or not the device has the extension: the handle is AMD's object, which the
    // driver's vkSetHdrMetadataEXT would read as a swapchain of its own.
    const bool amd = framegen_active();
    const Values& s = settings();
    const float peak = peak_nits(), paper = std::clamp(s.hdr_paper_white.load(), kPaperWhiteMin, kPaperWhiteMax);
    // Told or not (no extension, no swapchain), these are the values this swapchain goes on with.
    g_md.swapchain = swapchain;
    g_md.sent[0] = g_md.seen[0] = peak;
    g_md.sent[1] = g_md.seen[1] = paper;
    if ((!set && !amd) || !swapchain) return;
    VkHdrMetadataEXT md{VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
    md.displayPrimaryRed = {0.708f, 0.292f};  // BT.2020
    md.displayPrimaryGreen = {0.170f, 0.797f};
    md.displayPrimaryBlue = {0.131f, 0.046f};
    md.whitePoint = {0.3127f, 0.3290f};
    md.maxLuminance = peak;
    md.minLuminance = 0.0f;
    md.maxContentLightLevel = peak;                         // Native+'s highlights reach the peak
    md.maxFrameAverageLightLevel = std::min(paper, peak);  // the game's white
    if (amd) {
        framegen_set_hdr_metadata(device, swapchain, &md);
    } else {
        set(device, 1, &swapchain, &md);
    }
    host_log("Native+: HDR metadata %llu: peak and MaxCLL %.0f nits, MaxFALL %.0f nits%s", static_cast<unsigned long long>(++g_md.sends), peak,
             md.maxFrameAverageLightLevel, amd ? " (to AMD's frame generation swapchain)" : "");
}

void present_metadata_follow(VkDevice device, VkSwapchainKHR swapchain) {
    const float now_v[2] = {peak_nits(), std::clamp(settings().hdr_paper_white.load(), kPaperWhiteMin, kPaperWhiteMax)};
    const auto now = std::chrono::steady_clock::now();
    if (now_v[0] != g_md.seen[0] || now_v[1] != g_md.seen[1]) {
        g_md.seen[0] = now_v[0];
        g_md.seen[1] = now_v[1];
        g_md.since = now;
    }
    if (g_md.swapchain == swapchain && g_md.sent[0] == now_v[0] && g_md.sent[1] == now_v[1]) return;
    // A slider still moving: the picture follows it at once, the display is told once it rests.
    // Each new metadata makes a television run its own tone mapping again - on every frame of a
    // drag, a jump of brightness a frame (BBsuite's flicker).
    if (now - g_md.since < std::chrono::milliseconds(500)) return;
    present_metadata(device, swapchain);
}

void present_note(bool picture, const HudShare* share, std::uint64_t flip_display_copy) {
    Pairing& p = g_pairing;
    const auto now = std::chrono::steady_clock::now();
    if (p.since == std::chrono::steady_clock::time_point{}) p.since = now;
    ++p.presents;
    if (!picture) {
        ++p.blank;
    } else if (!share) {
        ++p.none;
    } else if (flip_display_copy && share->serial != flip_display_copy) {
        ++p.newer;
    } else {
        ++p.own;
        p.hud += share->hud;
    }
    if (now - p.since < std::chrono::seconds(10)) return;
    // BBsuite's check (its handoff of 2026-12-20): whose HUD data each present drew with. The
    // share is the display buffer's own, written where the picture is, so "another frame's" cannot
    // be drawn; what is counted in its place is how often the game had already recorded a newer
    // frame into the display buffer shown - where the copy kept a frame and looked up by display
    // buffer was that newer frame's while the picture was still the flip's.
    host_log("Native+: %u presents in %.0f s: the HUD's share from the frame's own display copy %u (%u of them with a HUD), from a newer "
             "frame's in the same display buffer %u (the game had recorded it since the flip: picture and share are that buffer's as "
             "the GPU has them, one frame's), none %u (the share not ready yet, or another size), no picture %u",
             p.presents, std::chrono::duration<double>(now - p.since).count(), p.own, p.hud, p.newer, p.none, p.blank);
    p = Pairing{};
    p.since = now;
}

void update_display_peak(SDL_Window* window) {
    float peak = 0.0f;
#if defined(_WIN32)
    const HWND hwnd = window ? static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr))
                             : nullptr;
    const HMONITOR monitor = hwnd ? MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) : nullptr;
    static const HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = dxgi ? reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1"))) : nullptr;
    IDXGIFactory1* factory = nullptr;
    if (monitor && create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT a = 0; peak == 0.0f && factory->EnumAdapters1(a, &adapter) != DXGI_ERROR_NOT_FOUND; ++a) {
            IDXGIOutput* output = nullptr;
            for (UINT o = 0; peak == 0.0f && adapter->EnumOutputs(o, &output) != DXGI_ERROR_NOT_FOUND; ++o) {
                IDXGIOutput6* output6 = nullptr;
                DXGI_OUTPUT_DESC1 desc{};
                if (SUCCEEDED(output->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&output6)))) {
                    if (SUCCEEDED(output6->GetDesc1(&desc)) && desc.Monitor == monitor) peak = desc.MaxLuminance;
                    output6->Release();
                }
                output->Release();
            }
            adapter->Release();
        }
        factory->Release();
    }
#else
    (void)window;
#endif
    Values& s = settings();
    if (peak != s.hdr_display_peak.exchange(peak, std::memory_order_relaxed) && peak > 0.0f) {
        host_log("Native+: the display reports a peak of %.0f nits%s", peak, s.hdr_peak_auto.load() ? " (used: peak from the display)" : "");
    }
}

}  // namespace nativeplus
