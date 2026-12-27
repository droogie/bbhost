// The motion blur by tiles on the GPU (host/motion_tiles.h): the sort
// (shaders/motion_tiles.comp), the depths its tiles are drawn as
// (motion_tiles_mask.vert) and what completes a first pass
// (motion_tiles_rest.vert, .frag), with a blur of the game's kind. For each
// picture the marks are the ones the plain C++ sort makes and every pixel's depth
// its tile's; the first pass against them writes the tiles it is to, as the whole
// pass does, and nothing else; the second against them, over the picture's own
// image, leaves there what both passes drawn whole do; and a completed first pass
// is the whole one. The marks go through one buffer, as a game's frames do. Exit
// 77 without a device.
//   MOTION_TILES_TEST_EVERY_SIZE=1: the large pictures on a software device too
#include "host/shaders/motion_tiles.spv.h"
#include "host/shaders/motion_tiles_mask_vert.spv.h"
#include "host/shaders/motion_tiles_rest_frag.spv.h"
#include "host/shaders/motion_tiles_rest_vert.spv.h"
#include "motion_tiles_reference.h"
#include "shaders/merge_draws_quad_vert.spv.h"
#include "shaders/motion_tiles_blur_frag.spv.h"

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

using namespace motion_tiles;
using namespace motion_tiles_test;

namespace {
void check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    std::fprintf(stderr, "FAIL: %s: VkResult %d\n", what, static_cast<int>(r));
    std::exit(1);
}
#define VK(x) check((x), #x)

constexpr VkFormat kPictures = VK_FORMAT_R16G16B16A16_SFLOAT, kDepths = VK_FORMAT_D16_UNORM;
constexpr VkImageLayout kDepthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
// What a texel no pass may read holds: in front of every other, so that a pixel along whose motion it lies takes it.
const Texel kNobodys = {half_of(60000.0f), half_of(60000.0f), half_of(60000.0f), half_of(60000.0f)};

VkInstance g_instance;
VkPhysicalDevice g_physical;
VkDevice g_device;
VkQueue g_queue;
std::uint32_t g_family;
bool g_steps = false;     // its linear filter goes in steps of 1/256 of a texel, as the rules ask of a device
bool g_software = false;

std::uint32_t memory_type(std::uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g_physical, &mp);
    for (std::uint32_t k = 0; k < mp.memoryTypeCount; ++k) {
        if ((bits >> k & 1) && (mp.memoryTypes[k].propertyFlags & want) == want) return k;
    }
    return UINT32_MAX;
}

struct Buffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    std::uint8_t* map = nullptr;
};
Buffer make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, bool mapped) {
    Buffer b;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = bytes;
    ci.usage = usage;
    VK(vkCreateBuffer(g_device, &ci, nullptr, &b.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_device, b.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, mapped ? host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VkMemoryPropertyFlags{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = memory_type(req.memoryTypeBits, mapped ? host : 0);
    VK(vkAllocateMemory(g_device, &ai, nullptr, &b.memory));
    VK(vkBindBufferMemory(g_device, b.buffer, b.memory, 0));
    if (mapped) VK(vkMapMemory(g_device, b.memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map)));
    return b;
}
void free_buffer(Buffer& b) {
    vkDestroyBuffer(g_device, b.buffer, nullptr);
    vkFreeMemory(g_device, b.memory, nullptr);
}

struct Target {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
    std::uint32_t w = 0, h = 0;
};
Target make_target(std::uint32_t w, std::uint32_t h, bool depth = false) {
    Target t;
    t.w = w;
    t.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = depth ? kDepths : kPictures;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VK(vkCreateImage(g_device, &ci, nullptr, &t.image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g_device, t.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK(vkAllocateMemory(g_device, &ai, nullptr, &t.memory));
    VK(vkBindImageMemory(g_device, t.image, t.memory, 0));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {static_cast<VkImageAspectFlags>(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    VK(vkCreateImageView(g_device, &vi, nullptr, &t.view));
    return t;
}
void free_target(Target& t) {
    vkDestroyImageView(g_device, t.view, nullptr);
    vkDestroyImage(g_device, t.image, nullptr);
    vkFreeMemory(g_device, t.memory, nullptr);
}

template <std::size_t N>
VkPipelineShaderStageCreateInfo stage_of(VkShaderStageFlagBits stage, const std::uint32_t (&words)[N]) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof(words);
    ci.pCode = words;
    VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    si.stage = stage;
    si.pName = "main";
    VK(vkCreateShaderModule(g_device, &ci, nullptr, &si.module));
    return si;
}

bool init() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &g_instance) != VK_SUCCESS) return false;
    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices(g_instance, &n, nullptr);
    std::vector<VkPhysicalDevice> physical(n);
    vkEnumeratePhysicalDevices(g_instance, &n, physical.data());
    for (VkPhysicalDevice p : physical) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(p, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        std::uint32_t q = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q, nullptr);
        std::vector<VkQueueFamilyProperties> qs(q);
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q, qs.data());
        for (std::uint32_t k = 0; k < q && !g_physical; ++k) {
            const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            if ((qs[k].queueFlags & want) != want) continue;
            g_physical = p;
            g_family = k;
            g_software = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
            g_steps = !g_software && props.limits.subTexelPrecisionBits == 8;
            std::printf("device: %s\n", props.deviceName);
        }
    }
    if (!g_physical) return false;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = g_family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qi;
    if (vkCreateDevice(g_physical, &dci, nullptr, &g_device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(g_device, g_family, 0, &g_queue);
    return true;
}

// The blur's push constants (tests/shaders/motion_tiles_blur.frag).
struct Blurred {
    std::array<std::uint32_t, kAll> words;
    std::uint32_t steps;
};

struct Device {
    // Ours, in the layout host/motion_tiles.cpp makes for them; and the game's part.
    VkDescriptorSetLayout ours_set{}, blur_set{};
    VkPipelineLayout ours{}, blur{};
    VkPipeline sort{}, mask{}, rest{}, whole{}, tiles{};
    VkSampler picture{}, velocity{};
    Buffer marks;
    VkCommandPool commands{};
    VkCommandBuffer cmd{};

    VkPipeline draw(VkPipelineLayout layout, const std::vector<VkPipelineShaderStageCreateInfo>& stages, bool colour, bool depth, VkCompareOp compare, bool write) const {
        const VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = depth;
        ds.depthWriteEnable = write;
        ds.depthCompareOp = compare;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = colour;
        cb.pAttachments = &blend;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = colour;
        ri.pColorAttachmentFormats = &kPictures;
        if (depth) ri.depthAttachmentFormat = kDepths;
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.pNext = &ri;
        ci.stageCount = static_cast<std::uint32_t>(stages.size());
        ci.pStages = stages.data();
        ci.pVertexInputState = &vi;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &vp;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &cb;
        ci.pDynamicState = &dsi;
        ci.layout = layout;
        VkPipeline p{};
        VK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        return p;
    }

    void make() {
        const auto set_layout = [](std::vector<VkDescriptorSetLayoutBinding> b) {
            VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            ci.bindingCount = static_cast<std::uint32_t>(b.size());
            ci.pBindings = b.data();
            VkDescriptorSetLayout l{};
            VK(vkCreateDescriptorSetLayout(g_device, &ci, nullptr, &l));
            return l;
        };
        const auto layout_of = [](VkDescriptorSetLayout set, VkShaderStageFlags stages, std::uint32_t bytes) {
            const VkPushConstantRange range{stages, 0, bytes};
            VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            ci.setLayoutCount = 1;
            ci.pSetLayouts = &set;
            ci.pushConstantRangeCount = 1;
            ci.pPushConstantRanges = &range;
            VkPipelineLayout l{};
            VK(vkCreatePipelineLayout(g_device, &ci, nullptr, &l));
            return l;
        };
        ours_set = set_layout({{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                               {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr}});
        blur_set = set_layout({{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                               {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}});
        ours = layout_of(ours_set, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, sizeof(Sort));
        blur = layout_of(blur_set, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(Blurred));
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = stage_of(VK_SHADER_STAGE_COMPUTE_BIT, k_motion_tiles_spv);
        cpi.layout = ours;
        VK(vkCreateComputePipelines(g_device, VK_NULL_HANDLE, 1, &cpi, nullptr, &sort));
        mask = draw(ours, {stage_of(VK_SHADER_STAGE_VERTEX_BIT, k_motion_tiles_mask_vert_spv)}, false, true, VK_COMPARE_OP_ALWAYS, true);
        rest = draw(ours, {stage_of(VK_SHADER_STAGE_VERTEX_BIT, k_motion_tiles_rest_vert_spv), stage_of(VK_SHADER_STAGE_FRAGMENT_BIT, k_motion_tiles_rest_frag_spv)}, true, true,
                    VK_COMPARE_OP_GREATER, false);
        // The middleware's one triangle.
        const VkSpecializationMapEntry entry{0, 0, sizeof(VkBool32)};
        const VkBool32 one_triangle = VK_TRUE;
        const VkSpecializationInfo spec{1, &entry, sizeof(one_triangle), &one_triangle};
        VkPipelineShaderStageCreateInfo triangle = stage_of(VK_SHADER_STAGE_VERTEX_BIT, k_merge_draws_quad_vert_spv);
        triangle.pSpecializationInfo = &spec;
        const VkPipelineShaderStageCreateInfo pixels = stage_of(VK_SHADER_STAGE_FRAGMENT_BIT, k_motion_tiles_blur_frag_spv);
        whole = draw(blur, {triangle, pixels}, true, false, VK_COMPARE_OP_NEVER, false);
        tiles = draw(blur, {triangle, pixels}, true, true, VK_COMPARE_OP_LESS, false);
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK(vkCreateSampler(g_device, &sci, nullptr, &picture));
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        VK(vkCreateSampler(g_device, &sci, nullptr, &velocity));
        marks = make_buffer(kBufferBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = g_family;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK(vkCreateCommandPool(g_device, &cpci, nullptr, &commands));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = commands;
        cai.commandBufferCount = 1;
        VK(vkAllocateCommandBuffers(g_device, &cai, &cmd));
    }

    void barrier(VkPipelineStageFlags from, VkAccessFlags writes, VkPipelineStageFlags to, VkAccessFlags reads) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = writes;
        mb.dstAccessMask = reads;
        vkCmdPipelineBarrier(cmd, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void layout(const Target& t, bool depth, VkImageLayout from, VkImageLayout to) const {
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = from == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        ib.oldLayout = from;
        ib.newLayout = to;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = t.image;
        ib.subresourceRange = {static_cast<VkImageAspectFlags>(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
    }
    // A pass of one draw over `colour`, against `mask` where there is one, with the renderer's barrier behind it.
    template <class Bind>
    void pass(const Target* colour, const Target* against, VkAttachmentLoadOp load, VkPipeline pipeline, const VkViewport& vp, std::uint32_t vertices, Bind&& bind) const {
        const Target& size = colour ? *colour : *against;
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = {size.w, size.h};
        ri.layerCount = 1;
        if (colour) {
            ca.imageView = colour->view;
            ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
        }
        if (against) {
            da.imageView = against->view;
            da.imageLayout = kDepthLayout;
            da.loadOp = load;
            da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            ri.pDepthAttachment = &da;
        }
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        bind();
        const VkRect2D sc{{0, 0}, {size.w, size.h}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdDraw(cmd, vertices, 1, 0, 0);
        vkCmdEndRendering(cmd);
        barrier(VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
};

struct Total {
    std::uint64_t pairs = 0, tiles = 0, first = 0, second = 0, exact = 0;
    int failed = 0;
};

// One picture and its map, by tiles and whole.
void run(Device& dev, const std::string& name, const Image& picture, const Image& map, std::uint32_t steps, float strength, float stride, std::uint32_t number, Marks& marks,
         Total& total) {
    const auto w = static_cast<std::uint32_t>(picture.w), h = static_cast<std::uint32_t>(picture.h);
    const Grid g = grid_of(w, h);
    const Blur first = blur_of(constants(1, steps, strength, stride).data());
    std::string wrong;
    if (const char* why = refusal(first, steps, g, static_cast<std::uint32_t>(map.w), static_cast<std::uint32_t>(map.h))) wrong += std::string(" refused: ") + why;
    const Sort s = sort_of(first, steps, g, static_cast<std::uint32_t>(map.w), static_cast<std::uint32_t>(map.h), number);
    const Mask m = mask_of(g, number);
    const Blurred blurs[2] = {{constants(1, steps, strength, stride), steps}, {constants(2, steps, strength, stride), steps}};

    // The picture; the first pass by tiles, and once more to be completed; both whole; the map; the mask.
    enum { kPicture, kBetween, kCompleted, kWholeFirst, kWhole, kMap, kTargets };
    Target t[kTargets];
    for (int k = 0; k < kMap; ++k) t[k] = make_target(w, h);
    t[kMap] = make_target(static_cast<std::uint32_t>(map.w), static_cast<std::uint32_t>(map.h));
    Target depths = make_target(w, h, true);
    const VkDeviceSize bytes = sizeof(Texel) * picture.t.size(), map_bytes = sizeof(Texel) * map.t.size(), depth_bytes = (2ull * w * h + 3) / 4 * 4;
    Buffer in = make_buffer(2 * bytes + map_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::memcpy(in.map, picture.t.data(), bytes);
    for (VkDeviceSize k = 0; k < bytes; k += sizeof(Texel)) std::memcpy(in.map + bytes + k, kNobodys.data(), sizeof(Texel));
    std::memcpy(in.map + 2 * bytes, map.t.data(), map_bytes);
    // Read back: the first five, the depths, the marks.
    const VkDeviceSize depths_at = kMap * bytes, marks_at = depths_at + depth_bytes;
    Buffer out = make_buffer(marks_at + kBufferBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

    const VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 5;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    VK(vkCreateDescriptorPool(g_device, &dpi, nullptr, &pool));
    const auto set_of = [&](VkDescriptorSetLayout l, const Target& image) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &l;
        VkDescriptorSet set{};
        VK(vkAllocateDescriptorSets(g_device, &ai, &set));
        const bool blurs_it = l == dev.blur_set;
        const VkDescriptorImageInfo ii[2] = {{blurs_it ? dev.picture : VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_GENERAL}, {dev.velocity, t[kMap].view, VK_IMAGE_LAYOUT_GENERAL}};
        const VkDescriptorBufferInfo bi{dev.marks.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr[2] = {};
        for (std::uint32_t k = 0; k < 2; ++k) {
            wr[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[k].dstSet = set;
            wr[k].dstBinding = k;
            wr[k].descriptorCount = 1;
            wr[k].descriptorType = blurs_it ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : k ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            wr[k].pImageInfo = &ii[k];
            wr[k].pBufferInfo = &bi;
        }
        vkUpdateDescriptorSets(g_device, 2, wr, 0, nullptr);
        return set;
    };
    const VkDescriptorSet sorted = set_of(dev.ours_set, t[kMap]), copied = set_of(dev.ours_set, t[kPicture]);
    const VkDescriptorSet of_picture = set_of(dev.blur_set, t[kPicture]), of_between = set_of(dev.blur_set, t[kBetween]), of_whole = set_of(dev.blur_set, t[kWholeFirst]);

    const VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(dev.cmd, &cbi));
    for (const Target& target : t) dev.layout(target, false, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    dev.layout(depths, true, VK_IMAGE_LAYOUT_UNDEFINED, kDepthLayout);
    for (int k = 0; k < kTargets; ++k) {
        VkBufferImageCopy copy{};
        copy.bufferOffset = k == kPicture ? 0 : k == kMap ? 2 * bytes : bytes;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {t[k].w, t[k].h, 1};
        vkCmdCopyBufferToImage(dev.cmd, in.buffer, t[k].image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    }
    if (number == kFirstNumber) vkCmdFillBuffer(dev.cmd, dev.marks.buffer, 0, VK_WHOLE_SIZE, 0);
    dev.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    const auto blur = [&](const Target& to, const Target* against, float depth, VkDescriptorSet from, const Blurred& with) {
        const VkViewport vp{0, static_cast<float>(h), static_cast<float>(w), -static_cast<float>(h), against ? depth : 0.0f, against ? depth : 1.0f};
        dev.pass(&to, against, VK_ATTACHMENT_LOAD_OP_LOAD, against ? dev.tiles : dev.whole, vp, 3, [&] {
            vkCmdBindDescriptorSets(dev.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev.blur, 0, 1, &from, 0, nullptr);
            vkCmdPushConstants(dev.cmd, dev.blur, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(with), &with);
        });
    };
    // Whole.
    blur(t[kWholeFirst], nullptr, 0, of_picture, blurs[0]);
    blur(t[kWhole], nullptr, 0, of_whole, blurs[1]);
    // By tiles: the sort, the mask, the passes (host/motion_tiles.cpp's barriers).
    dev.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(dev.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev.sort);
    vkCmdBindDescriptorSets(dev.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dev.ours, 0, 1, &sorted, 0, nullptr);
    vkCmdPushConstants(dev.cmd, dev.ours, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(s), &s);
    vkCmdDispatch(dev.cmd, g.tiles_x, g.tiles_y, 1);
    dev.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    const auto ours = [&](const VkDescriptorSet& set, const Mask* push) {
        vkCmdBindDescriptorSets(dev.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, dev.ours, 0, 1, &set, 0, nullptr);
        if (push) vkCmdPushConstants(dev.cmd, dev.ours, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(*push), push);
    };
    const VkViewport upright{0, 0, static_cast<float>(w), static_cast<float>(h), 0, 1};
    dev.pass(nullptr, &depths, VK_ATTACHMENT_LOAD_OP_CLEAR, dev.mask, upright, kTileVertices * g.tiles(), [&] { ours(sorted, &m); });
    blur(t[kBetween], &depths, kFirstDepth, of_picture, blurs[0]);
    blur(t[kCompleted], &depths, kFirstDepth, of_picture, blurs[0]);
    const VkViewport at_first{0, 0, static_cast<float>(w), static_cast<float>(h), kFirstDepth, kFirstDepth};
    dev.pass(&t[kCompleted], &depths, VK_ATTACHMENT_LOAD_OP_LOAD, dev.rest, at_first, 3, [&] { ours(copied, nullptr); });
    blur(t[kPicture], &depths, kSecondDepth, of_between, blurs[1]);
    // Back.
    for (int k = 0; k < kMap; ++k) {
        VkBufferImageCopy copy{};
        copy.bufferOffset = static_cast<VkDeviceSize>(k) * bytes;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(dev.cmd, t[k].image, VK_IMAGE_LAYOUT_GENERAL, out.buffer, 1, &copy);
    }
    dev.layout(depths, true, kDepthLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.bufferOffset = depths_at;
    copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(dev.cmd, depths.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.buffer, 1, &copy);
    const VkBufferCopy all{0, marks_at, kBufferBytes};
    vkCmdCopyBuffer(dev.cmd, dev.marks.buffer, out.buffer, 1, &all);
    dev.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    VK(vkEndCommandBuffer(dev.cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &dev.cmd;
    VK(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(g_queue));

    // The marks: the C++ sort's, behind all the ones before.
    sort(map, s, marks);
    Counts counts{};
    std::memcpy(&counts, out.map + marks_at, sizeof(counts));
    if (std::memcmp(&counts, &marks.counts, sizeof(counts))) {
        char b[160];
        std::snprintf(b, sizeof(b), " counts %u %u %u, wanted %u %u %u", counts.marked, counts.moving, counts.all, marks.counts.marked, marks.counts.moving, marks.counts.all);
        wrong += b;
    }
    if (std::memcmp(out.map + marks_at + sizeof(counts), marks.tile.data(), 4 * marks.tile.size())) wrong += " the tiles' marks";
    // Every pixel's depth, and whether each pass wrote what it was to.
    const auto texel = [&](int target, std::size_t k) { return out.map + static_cast<std::size_t>(target) * bytes + sizeof(Texel) * k; };
    const bool exact = g_steps || (!(w & (w - 1)) && !(h & (h - 1)));
    std::uint64_t depth_off = 0, between_off = 0, spilled = 0, completed_off = 0, pair_off = 0;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t k = std::size_t{y} * w + x;
            const int level = marks.level(std::size_t{y >> g.shift} * g.tiles_x + (x >> g.shift), number);
            std::uint16_t d = 0;
            std::memcpy(&d, out.map + depths_at + 2 * k, 2);
            depth_off += level == 0 ? d != 0 : level == 1 ? d != 32767 && d != 32768 : d != 65535;
            if (level) between_off += std::memcmp(texel(kBetween, k), texel(kWholeFirst, k), sizeof(Texel)) != 0;
            else spilled += std::memcmp(texel(kBetween, k), kNobodys.data(), sizeof(Texel)) != 0;
            if (!exact) continue;
            completed_off += std::memcmp(texel(kCompleted, k), texel(kWholeFirst, k), sizeof(Texel)) != 0;
            pair_off += std::memcmp(texel(kPicture, k), texel(kWhole, k), sizeof(Texel)) != 0;
        }
    }
    const auto off = [&wrong](std::uint64_t n, const char* what) {
        if (n) wrong += " " + std::to_string(n) + " " + what;
    };
    off(depth_off, "depths");
    off(between_off, "texels of the first pass");
    off(spilled, "texels the first pass was to leave");
    off(completed_off, "texels of the completed first pass");
    off(pair_off, "texels of the pair");
    if (!wrong.empty()) {
        std::printf("FAIL: %s:%s\n", name.c_str(), wrong.c_str());
        ++total.failed;
    }
    ++total.pairs;
    total.exact += exact;
    total.tiles += g.tiles();
    for (std::uint32_t k = 0; k < g.tiles(); ++k) {
        total.first += marks.level(k, number) > 0;
        total.second += marks.level(k, number) > 1;
    }
    // The next picture is judged by itself: from what the device has, right or wrong.
    marks.counts = counts;
    std::memcpy(marks.tile.data(), out.map + marks_at + sizeof(counts), 4 * marks.tile.size());
    vkDestroyDescriptorPool(g_device, pool, nullptr);
    for (Target& target : t) free_target(target);
    free_target(depths);
    free_buffer(in);
    free_buffer(out);
}
}  // namespace

int main() {
    if (!init()) {
        std::puts("SKIP: no Vulkan 1.3 device with a graphics queue");
        return 77;
    }
    Device dev;
    dev.make();
    const char* const every = std::getenv("MOTION_TILES_TEST_EVERY_SIZE");
    const bool large = !g_software || (every && *every == '1');
    Marks marks;
    Total total;
    std::uint32_t number = kFirstNumber, seed = 1;
    for (const auto& size : {std::array<int, 2>{1, 1},    {16, 16},    {37, 29},     {128, 256},   {300, 257},   {512, 256},  {640, 360},  {853, 533},
                             {960, 600},  {1024, 512}, {1280, 800}, {1366, 768}, {1920, 1080}, {2560, 1440}, {2560, 1600}, {3840, 2160}, {5120, 2160}}) {
        const int w = size[0], h = size[1];
        if (!large && w > 1280) continue;
        for (const std::uint32_t steps : {1u, 2u}) {
            // (Three and six times the motions for the same limit: as in a picture of 2160 lines, and next to the rule's end.)
            for (const auto& [strength, stride] : {std::pair{1.0f, 1.0f}, std::pair{0.5f, 4.0f}, std::pair{3.0f, 1.0f}, std::pair{6.0f, 1.0f}}) {
                if ((w > 1280 && stride > 1) || (w > 640 && strength > 1)) continue;
                for (const int shapes : {0, 2, 5}) {
                    if (w > 1920 && shapes == 5) continue;
                    const Image picture = noise(w, h, seed), map = velocities((w + 1) / 2, (h + 1) / 2, shapes, 0.7f / strength, seed * 7);
                    ++seed;
                    const std::string name = std::to_string(w) + "x" + std::to_string(h) + ", " + std::to_string(steps) + " steps of " + std::to_string(stride) + ", " + std::to_string(shapes) + " shapes";
                    run(dev, name, picture, map, steps, strength, stride, number, marks, total);
                    number += 2;
                }
            }
        }
    }
    // A texel whose pixels read past the marks' room: every tile is the first pass's; and one that is no number.
    for (const std::uint16_t far : {half_of(19.0f), std::uint16_t{0x7e00}}) {
        Image map = velocities(256, 128, 1, 0.5f, 6);
        map.at(100, 70)[0] = far;
        run(dev, far == 0x7e00 ? "no number" : "far", noise(512, 256, 5), map, 1, 1, 1, number, marks, total);
        if (marks.counts.all != number) {
            std::printf("FAIL: every tile was to be the first pass's\n");
            ++total.failed;
        }
        number += 2;
    }
    // One slow motion everywhere, as long along one axis as along the other: still by the rule up to three quarters of the
    // least, the two together.
    for (const auto& [part, moves] : {std::pair{0.37f, false}, std::pair{0.39f, true}}) {
        const std::uint16_t along = half_of(0.5f + part * kLeast / 0.152f), back = half_of(0.5f - part * kLeast / 0.152f);
        const std::uint32_t before = marks.counts.moving;
        run(dev, moves ? "slow, moving" : "slow, still", noise(256, 128, 7), Image(128, 64, {along, back, 0, 0}), 1, 1, 1, number, marks, total);
        if ((marks.counts.moving - before) != (moves ? 128u : 0u)) {
            std::printf("FAIL: %u tiles moved\n", marks.counts.moving - before);
            ++total.failed;
        }
        number += 2;
    }
    std::printf("motion tiles on the GPU: %llu pictures (%llu of them the whole way), %.1f%% of their tiles drawn by the first pass, %.1f%% by the second; %d failed\n",
                static_cast<unsigned long long>(total.pairs), static_cast<unsigned long long>(total.exact), 100.0 * static_cast<double>(total.first) / static_cast<double>(total.tiles),
                100.0 * static_cast<double>(total.second) / static_cast<double>(total.tiles), total.failed);
    return total.failed ? 1 : 0;
}
