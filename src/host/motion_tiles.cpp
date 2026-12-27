// BBHOST_MOTION_TILES: the motion blur drawn only where something moves (the
// rules and why they hold: host/motion_tiles.h). The two passes, and what they
// must be for it, are render.cpp's (motion_pass_locked); here is the rest: the
// compute pass that marks the tiles (shaders/motion_tiles.comp), with its
// buffer; the depth image the marks are drawn into, which keeps the passes off
// the others (shaders/motion_tiles_mask.vert); the draw that puts in what the
// first pass left out, for when it is wanted after all
// (shaders/motion_tiles_rest.*); and the share of the picture the tiles come to.
#include "host/gpu_internal.h"
#include "host/motion_tiles.h"
#include "host/shaders/motion_tiles.spv.h"
#include "host/shaders/motion_tiles_mask_vert.spv.h"
#include "host/shaders/motion_tiles_rest_frag.spv.h"
#include "host/shaders/motion_tiles_rest_vert.spv.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>

namespace gpu {
namespace {

constexpr VkFormat kPictures = VK_FORMAT_R16G16B16A16_SFLOAT;  // the passes' targets (render.cpp, kMergeFormat)
constexpr VkFormat kDepths = VK_FORMAT_D16_UNORM;
constexpr VkShaderStageFlags kPushed = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;
constexpr std::uint32_t kCountSlots = 64;

// Made once, by the worker that builds the first pipeline for the tiles
// (motion_tiles_prepare); read-only from then on, but for `filled`.
struct MotionPasses {
    std::once_flag once;
    bool ready = false;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline sort = VK_NULL_HANDLE, mask = VK_NULL_HANDLE, rest = VK_NULL_HANDLE;
    DevBuffer marks;      // motion_tiles.h Counts, and a word a tile
    DevBuffer counts;     // host-visible: the counters as each sort left them, a slot a sort
    bool filled = false;  // the marks were made 0 (under g.mu, by the first sort)
} g_passes;

// The sorts whose counters have not come back yet, and what the others came to:
// the counters only grow, so a sort's shares are what they gained by it.
struct Pending {
    std::uint32_t slot, number, tiles;
    std::uint64_t serial;  // g.flushes of the recording the sort is in
};
std::deque<Pending> g_pending;    // under g.mu, oldest first, as all of these
std::uint32_t g_number = 0;       // the last sort's; 0: none yet
motion_tiles::Counts g_counts{};  // as the last sort that came back left them
struct Share {
    std::uint64_t sorts = 0;
    double sum[2] = {};
    float least[2] = {1.0f, 1.0f}, most[2] = {};
    void add(const motion_tiles::Shares& s) {
        ++sorts;
        const float part[2] = {s.first, s.second};
        for (int p = 0; p < 2; ++p) {
            sum[p] += part[p];
            least[p] = std::min(least[p], part[p]);
            most[p] = std::max(most[p], part[p]);
        }
    }
};
Share g_share_run, g_share_now;     // in the run, and since the last report
motion_tiles::Shares g_share_last;  // the last sort's that came back
bool g_share_told = true;           // motion_tiles_told_locked has given it

void harvest_locked() {
    while (!g_pending.empty() && g_pending.front().serial < g.completed_submits) {
        const Pending p = g_pending.front();
        g_pending.pop_front();
        motion_tiles::Counts now;
        std::memcpy(&now, static_cast<const motion_tiles::Counts*>(g_passes.counts.map) + p.slot, sizeof(now));
        g_share_last = motion_tiles::shares_of(g_counts, now, p.number, p.tiles);
        g_counts = now;
        g_share_run.add(g_share_last);
        g_share_now.add(g_share_last);
        g_share_told = false;
    }
}

template <std::size_t N>
VkShaderModule make_module(const std::uint32_t (&words)[N]) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof(words);
    ci.pCode = words;
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(g.device, &ci, nullptr, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

VkPipelineShaderStageCreateInfo stage_of(VkShaderStageFlagBits stage, VkShaderModule module) {
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.stage = stage;
    st.module = module;
    st.pName = "main";
    return st;
}

// One of the two draws of our own: the tiles into the mask, or, with a pixel
// stage, what the first pass left out into its target, where the mask holds
// nothing.
VkPipeline make_draw(VkShaderModule vertex, VkShaderModule pixel) {
    const VkPipelineShaderStageCreateInfo stages[2] = {stage_of(VK_SHADER_STAGE_VERTEX_BIT, vertex), stage_of(VK_SHADER_STAGE_FRAGMENT_BIT, pixel)};
    const VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = pixel ? VK_FALSE : VK_TRUE;
    ds.depthCompareOp = pixel ? VK_COMPARE_OP_GREATER : VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = pixel ? 1 : 0;
    cb.pAttachments = &blend;
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = static_cast<std::uint32_t>(std::size(dyn));
    dsi.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = pixel ? 1 : 0;
    ri.pColorAttachmentFormats = &kPictures;
    ri.depthAttachmentFormat = kDepths;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = pixel ? 2 : 1;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    ci.layout = g_passes.layout;
    VkPipeline made = VK_NULL_HANDLE;
    return vkCreateGraphicsPipelines(g.device, PipelineCacheUse().cache, 1, &ci, nullptr, &made) == VK_SUCCESS ? made : VK_NULL_HANDLE;
}

// nullptr, or what the device refused.
const char* make_passes() {
    MotionPasses& t = g_passes;
    const VkDescriptorSetLayoutBinding binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = static_cast<std::uint32_t>(std::size(binds));
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &t.set_layout) != VK_SUCCESS) return "their set layout";
    const VkPushConstantRange range{kPushed, 0, sizeof(motion_tiles::Sort)};  // (the mask's are fewer)
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &t.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &t.layout) != VK_SUCCESS) return "their pipeline layout";
    const VkShaderModule sort = make_module(k_motion_tiles_spv), mask = make_module(k_motion_tiles_mask_vert_spv),
                         rest_vert = make_module(k_motion_tiles_rest_vert_spv), rest_frag = make_module(k_motion_tiles_rest_frag_spv);
    if (sort && mask && rest_vert && rest_frag) {
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = stage_of(VK_SHADER_STAGE_COMPUTE_BIT, sort);
        ci.layout = t.layout;
        if (vkCreateComputePipelines(g.device, PipelineCacheUse().cache, 1, &ci, nullptr, &t.sort) != VK_SUCCESS) t.sort = VK_NULL_HANDLE;
        t.mask = make_draw(mask, VK_NULL_HANDLE);
        t.rest = make_draw(rest_vert, rest_frag);
    }
    for (const VkShaderModule m : {sort, mask, rest_vert, rest_frag}) {
        if (m) vkDestroyShaderModule(g.device, m, nullptr);
    }
    if (!t.sort || !t.mask || !t.rest) return "a shader or a pipeline of theirs";
    MemOwner own_mem("motion blur tiles");
    if (!create_dev_buffer(t.marks, motion_tiles::kBufferBytes, false)) return "their buffer";
    if (!create_dev_buffer(t.counts, kCountSlots * sizeof(motion_tiles::Counts), true) || !t.counts.map) return "their counters' buffer";
    return nullptr;
}

// The depth image the tiles are drawn into, of the picture's size: one, made
// again when that changes. Its address is a name of our own, in memory the game
// never has (as those of the images a compare draws into: post_tiles.cpp).
RtImage g_mask;  // under g.mu; without a view: refused at its size
constexpr std::uint64_t kMaskBase = 0x8000;

// Outside a pass: a new one is given its layout here.
RtImage* mask_locked(std::uint32_t w, std::uint32_t h) {
    RtImage& r = g_mask;
    if (r.width == w && r.height == h) return r.view ? &r : nullptr;
    if (r.view) defer_destroy_private_view(r.view);
    if (r.image) defer_destroy_image(r.image, r.memory);
    r = RtImage{};
    r.base = kMaskBase;
    r.format = kDepths;
    r.width = w;
    r.height = h;
    r.depth = true;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = r.format;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    const auto made = [&] {
        if (vkCreateImage(g.device, &ici, nullptr, &r.image) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, r.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        MemOwner own_mem("motion blur mask");
        if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &r.memory.memory) != VK_SUCCESS) return false;
        r.memory.size = req.size;
        if (vkBindImageMemory(g.device, r.image, r.memory.memory, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = r.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = r.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(g.device, &vci, nullptr, &r.view) == VK_SUCCESS) return true;
        r.view = VK_NULL_HANDLE;
        return false;
    }();
    if (!made) {
        host_log("render: the motion blur by tiles: no depth image of %ux%u; drawn whole at that size", w, h);
        return nullptr;
    }
    vk_debug_name(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<std::uint64_t>(r.image), "motion blur mask");
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = r.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0,
                           0, nullptr, 0, nullptr, 1, &b);
    r.initialised = r.managed_layout = true;  // and it stays in that one: only passes use it
    r.layout = b.newLayout;
    return &r;
}

VkRenderingAttachmentInfo depth_of(const RtImage& mask, VkAttachmentLoadOp load) {
    VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    a.imageView = mask.view;
    a.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    a.loadOp = load;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    a.clearValue.depthStencil = {0.0f, 0};
    return a;
}

// A draw of our own over `mask` and, behind it, `colour`, in a pass of its own,
// at one depth.
void draw_locked(VkPipeline pipeline, VkDescriptorSet set, const RtImage& mask, VkAttachmentLoadOp load, const RtImage* colour, float depth,
                 std::uint32_t vertices, const motion_tiles::Mask* push) {
    const VkRect2D area{{0, 0}, {mask.width, mask.height}};
    const VkRenderingAttachmentInfo da = depth_of(mask, load);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = area;
    ri.layerCount = 1;
    ri.pDepthAttachment = &da;
    if (colour) {
        ca.imageView = colour->view;
        ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
    }
    rec().begin_rendering(ri);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_GRAPHICS, g_passes.layout, 0, 1, &set);
    if (push) rec().push_constants(g_passes.layout, kPushed, 0, sizeof(*push), push);
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(mask.width), static_cast<float>(mask.height), depth, colour ? depth : 1.0f};
    rec().draw(viewport, area, vertices);
    rec().end_rendering(true);
}

VkDescriptorSet make_set_locked(VkImageView image) {
    const VkDescriptorSet set = alloc_set_locked(g_passes.set_layout);
    if (!set) return set;
    const VkDescriptorImageInfo picture{VK_NULL_HANDLE, image, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo marks{g_passes.marks.buffer, 0, motion_tiles::kBufferBytes};
    VkWriteDescriptorSet w[2] = {};
    for (std::uint32_t k = 0; k < 2; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = k;
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &picture;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &marks;
    vkUpdateDescriptorSets(g.device, 2, w, 0, nullptr);
    return set;
}

}  // namespace

int motion_tiles_mode() {
    static const int mode = motion_tiles::mode_of(std::getenv("BBHOST_MOTION_TILES"));
    return mode;
}

int motion_tiles_mutant() {
    static const int mutant = [] {
        const char* e = std::getenv("BBHOST_MOTION_TILES_MUTANT");
        return e ? std::atoi(e) : 0;
    }();
    return mutant;
}

bool motion_tiles_prepare() {
    std::call_once(g_passes.once, [] {
        const char* const refused = make_passes();
        g_passes.ready = !refused;
        host_log("render: the motion blur by tiles (BBHOST_MOTION_TILES): %s%s%s", refused ? "not on this device (" : "its sort is ready", refused ? refused : "",
                 refused ? " was refused): drawn whole" : "");
    });
    return g_passes.ready;
}

RtImage* motion_tiles_sort_locked(VkImageView velocity, const motion_tiles::Blur& first, std::uint32_t steps, const motion_tiles::Grid& grid,
                                  std::uint32_t map_w, std::uint32_t map_h) {
    MotionPasses& t = g_passes;
    harvest_locked();
    if (g_pending.size() >= kCountSlots || g_number >= motion_tiles::kLastNumber) return nullptr;
    begin_recording_locked();
    render_end_pass_locked();  // (its barrier: what has been drawn, the velocity map in it, before every later read)
    RtImage* const mask = mask_locked(grid.width, grid.height);
    const VkDescriptorSet set = mask ? make_set_locked(velocity) : VK_NULL_HANDLE;
    if (!set) return nullptr;
    const std::uint32_t number = g_number ? g_number + 2 : motion_tiles::kFirstNumber;
    g_number = number;
    if (!std::exchange(t.filled, true)) rec().fill_buffer(t.marks.buffer, 0, motion_tiles::kBufferBytes, 0);
    // The marks once the last sort's mask has been drawn from them and its counters copied.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    static const std::string profile_name = "motion-blur-tiles";  // BBHOST_GPU_PROFILE: beside the two passes
    profile_begin_locked(&profile_name);
    const motion_tiles::Sort sort = motion_tiles::sort_of(first, steps, grid, map_w, map_h, number);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, t.sort);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, t.layout, 0, 1, &set);
    rec().push_constants(t.layout, kPushed, 0, sizeof(sort), &sort);
    rec().dispatch(grid.tiles_x, grid.tiles_y, 1);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    const std::uint32_t slot = (number / 2) % kCountSlots;  // (free: no more than kCountSlots are out, and they end in order)
    const VkBufferCopy copy{0, slot * sizeof(motion_tiles::Counts), sizeof(motion_tiles::Counts)};
    rec().copy_buffer(t.marks.buffer, t.counts.buffer, 1, &copy);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    g_pending.push_back({slot, number, grid.tiles(), g.flushes});
    // BBHOST_MOTION_TILES_MUTANT=1 (checks): the tiles the second pass only reads are left out of the first - what compare
    // must catch.
    const motion_tiles::Mask push = motion_tiles::mask_of(grid, motion_tiles_mutant() == 1 ? number + 1 : number);
    draw_locked(t.mask, set, *mask, VK_ATTACHMENT_LOAD_OP_CLEAR, nullptr, 0.0f, motion_tiles::kTileVertices * grid.tiles(), &push);
    profile_end_locked();
    return mask;
}

bool motion_tiles_rest_locked(const RtImage& picture, const RtImage& between, const RtImage& mask) {
    begin_recording_locked();
    render_end_pass_locked();
    const VkDescriptorSet set = make_set_locked(picture.view);
    if (!set) return false;
    draw_locked(g_passes.rest, set, mask, VK_ATTACHMENT_LOAD_OP_LOAD, &between, motion_tiles::kFirstDepth, 3, nullptr);
    return true;
}

bool motion_tiles_told_locked(motion_tiles::Shares& s) {
    harvest_locked();
    if (std::exchange(g_share_told, true)) return false;
    s = g_share_last;
    return true;
}

std::string motion_tiles_share_locked(bool all) {
    harvest_locked();
    const Share s = all ? g_share_run : g_share_now;
    if (!all) g_share_now = Share{};
    if (!s.sorts) return std::string();
    const auto mean = [&s](int p) { return 100.0 * s.sum[p] / static_cast<double>(s.sorts); };
    char b[240];
    std::snprintf(b, sizeof(b), "%llu frames sorted, %.2f%% of their pictures drawn by the first pass (%.2f to %.2f a frame) and %.2f%% by the second (%.2f to %.2f)",
                  static_cast<unsigned long long>(s.sorts), mean(0), 100.0 * s.least[0], 100.0 * s.most[0], mean(1), 100.0 * s.least[1], 100.0 * s.most[1]);
    return b;
}

std::string motion_tiles_last_locked() {
    harvest_locked();
    if (!g_share_run.sorts) return std::string();
    char b[160];
    std::snprintf(b, sizeof(b), "the motion blur by tiles: %.2f%% of the picture in its first pass, %.2f%% in its second (the last frame that has run)",
                  100.0 * g_share_last.first, 100.0 * g_share_last.second);
    return b;
}

}  // namespace gpu
