// Two draws over the whole screen made one, on the GPU (host/merge_draws.h):
// a copy of the scene and then a draw that writes the alpha alone, shaders like
// the game's (tests/shaders/merge_draws_*), beside the second shader rewritten
// to write both and drawn once. For scenes of the game's formats, of noise and of
// every kind of bit pattern (not a number, infinite, denormal, negative), the two
// pictures come out the same to the bit; so do they where the scene is a size
// that the texture coordinates do not divide evenly. One texel aside (the
// control) they do not.
// The same for a scene of another size, which the copy brings to the picture's
// by a linear filter: at the sizes the renderer takes (full_write::filter_steady).
// With MERGE_DRAWS_TEST_EVERY_SIZE=1 at the ones it does not take as well, and what
// differs there is said and not counted. (On a software device, whose filter
// weighs by the coordinate itself and which the renderer does not do it on, the two
// come out near each other.)
// Then the pair the other way about: a mix in all four channels, and a draw of
// the alpha alone over it, beside the mix's shader rewritten to work that alpha
// out itself, with the second draw's descriptor set beside its own. The same for
// a depth of the target's size and of the smaller ones the renderer takes
// (full_write::texel_known).
// Both with the halves made by arithmetic and, where the device does it
// (shaderRoundingModeRTZFloat16), by its own conversion - where a driver may
// round a value and the multiply-add it comes from in one step in the one way of
// drawing and not in the other (merge_draws.cpp, halved).
// Exit 77 without a device.
#include "host/full_write.h"
#include "host/merge_draws.h"
#include "shaders/merge_draws_copy_frag.spv.h"
#include "shaders/merge_draws_focus_frag.spv.h"
#include "shaders/merge_draws_focus_half_frag.spv.h"
#include "shaders/merge_draws_mix_frag.spv.h"
#include "shaders/merge_draws_mix_half_frag.spv.h"
#include "shaders/merge_draws_quad_vert.spv.h"
#include "shaders/merge_draws_second_frag.spv.h"
#include "shaders/merge_draws_second_half_frag.spv.h"
#include "shaders/merge_draws_stretch_frag.spv.h"
#include "shaders/merge_draws_stretch_half_frag.spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {
void check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    std::fprintf(stderr, "FAIL: %s: VkResult %d\n", what, static_cast<int>(r));
    std::exit(1);
}
#define VK(x) check((x), #x)

VkPhysicalDevice g_physical;
VkDevice g_device;
VkQueue g_queue;
std::uint32_t g_family;
bool g_halves = false;  // the device makes 16-bit floats toward zero itself, small ones kept
bool g_filter_steps = false;  // its linear filter takes a coordinate to 1/256 of a texel (render.cpp, filter_in_steps)

// The first kind of memory with what is wanted, one that has the rest as well before the others.
std::uint32_t memory_type(std::uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags rather = 0) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g_physical, &mp);
    for (const VkMemoryPropertyFlags flags : {want | rather, want}) {
        for (std::uint32_t k = 0; k < mp.memoryTypeCount; ++k) {
            if ((bits >> k & 1) && (mp.memoryTypes[k].propertyFlags & flags) == flags) return k;
        }
    }
    std::fprintf(stderr, "FAIL: no memory type\n");
    std::exit(1);
}

struct Buffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    std::uint8_t* map = nullptr;
};
Buffer make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage) {
    Buffer b;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = bytes;
    ci.usage = usage;
    VK(vkCreateBuffer(g_device, &ci, nullptr, &b.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_device, b.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    // (What the CPU reads back in cached memory: from a Steam Deck's write-combined kind the pictures took over a minute.)
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                     usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VK(vkAllocateMemory(g_device, &ai, nullptr, &b.memory));
    VK(vkBindBufferMemory(g_device, b.buffer, b.memory, 0));
    VK(vkMapMemory(g_device, b.memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map)));
    return b;
}
void free_buffer(Buffer& b) {
    vkDestroyBuffer(g_device, b.buffer, nullptr);
    vkFreeMemory(g_device, b.memory, nullptr);
}

struct Image {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
    std::uint32_t w = 0, h = 0;
};
Image make_image(VkFormat format, std::uint32_t w, std::uint32_t h, VkImageUsageFlags usage) {
    Image t;
    t.w = w, t.h = h;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = usage;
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
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK(vkCreateImageView(g_device, &vi, nullptr, &t.view));
    return t;
}
void free_image(Image& t) {
    vkDestroyImageView(g_device, t.view, nullptr);
    vkDestroyImage(g_device, t.image, nullptr);
    vkFreeMemory(g_device, t.memory, nullptr);
}

bool init() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance{};
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;
    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> physical(n);
    vkEnumeratePhysicalDevices(instance, &n, physical.data());
    for (VkPhysicalDevice p : physical) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(p, &props);
        if (g_physical || props.apiVersion < VK_API_VERSION_1_3) continue;
        std::uint32_t q = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q, nullptr);
        std::vector<VkQueueFamilyProperties> qs(q);
        vkGetPhysicalDeviceQueueFamilyProperties(p, &q, qs.data());
        for (std::uint32_t k = 0; k < q && !g_physical; ++k) {
            if (!(qs[k].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            g_physical = p;
            g_family = k;
            g_filter_steps = props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && props.limits.subTexelPrecisionBits == 8;
            std::printf("device: %s\n", props.deviceName);
        }
    }
    if (!g_physical) return false;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = g_family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12};
    vkGetPhysicalDeviceFeatures2(g_physical, &f2);
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p12};
    vkGetPhysicalDeviceProperties2(g_physical, &p2);
    g_halves = v12.shaderFloat16 && p12.shaderRoundingModeRTZFloat16 && p12.shaderDenormPreserveFloat16 &&
               p12.roundingModeIndependence != VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
    const VkBool32 float16 = v12.shaderFloat16;
    v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.shaderFloat16 = float16;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v12};
    v13.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qi;
    if (vkCreateDevice(g_physical, &dci, nullptr, &g_device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(g_device, g_family, 0, &g_queue);
    return true;
}

using Words = std::vector<std::uint32_t>;
VkShaderModule module_of(const Words& words) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = words.size() * 4;
    ci.pCode = words.data();
    VkShaderModule m{};
    VK(vkCreateShaderModule(g_device, &ci, nullptr, &m));
    return m;
}

constexpr VkFormat kPicture = VK_FORMAT_R16G16B16A16_SFLOAT;  // the depth of field's

// A draw over the whole picture: as two triangles or as one twice its size, `mask` its channels.
VkPipeline make_pipeline(VkPipelineLayout layout, const Words& pixel, bool one, VkColorComponentFlags mask) {
    static const VkShaderModule quad = module_of(Words(std::begin(k_merge_draws_quad_vert_spv), std::end(k_merge_draws_quad_vert_spv)));
    const VkBool32 one_triangle = one;
    const VkSpecializationMapEntry entry{0, 0, sizeof(one_triangle)};
    const VkSpecializationInfo spec{1, &entry, sizeof(one_triangle), &one_triangle};
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = quad;
    stages[0].pName = "main";
    stages[0].pSpecializationInfo = &spec;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = module_of(pixel);
    stages[1].pName = "main";
    const VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = mask;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &kPicture;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    ci.layout = layout;
    VkPipeline p{};
    VK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
    return p;
}
VkDescriptorSetLayout make_set_layout(const std::vector<VkDescriptorSetLayoutBinding>& binds) {
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = static_cast<std::uint32_t>(binds.size());
    ci.pBindings = binds.data();
    VkDescriptorSetLayout l{};
    VK(vkCreateDescriptorSetLayout(g_device, &ci, nullptr, &l));
    return l;
}
VkPipelineLayout make_layout(const std::vector<VkDescriptorSetLayout>& sets) {
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = static_cast<std::uint32_t>(sets.size());
    ci.pSetLayouts = sets.data();
    VkPipelineLayout l{};
    VK(vkCreatePipelineLayout(g_device, &ci, nullptr, &l));
    return l;
}
VkDescriptorPool make_pool(std::uint32_t sets) {
    const VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3 * sets}, {VK_DESCRIPTOR_TYPE_SAMPLER, 3 * sets}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 * sets}};
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ci.maxSets = sets;
    ci.poolSizeCount = 3;
    ci.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    VK(vkCreateDescriptorPool(g_device, &ci, nullptr, &pool));
    return pool;
}
// Linear and clamped, nearest to a border, nearest and repeated: the game's.
VkSampler make_sampler(int k) {
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = ci.minFilter = k ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    ci.addressModeU = ci.addressModeV = ci.addressModeW =
        k == 0 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : (k == 1 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_REPEAT);
    VkSampler s{};
    VK(vkCreateSampler(g_device, &ci, nullptr, &s));
    return s;
}
// What a set has at one binding: an image, a sampler or a buffer's first bytes.
struct Bound {
    std::uint32_t binding;
    VkImageView view{};
    VkSampler sampler{};
    VkBuffer buffer{};
    VkDeviceSize bytes = 0;
};
VkDescriptorSet make_set(VkDescriptorPool pool, VkDescriptorSetLayout layout, const std::vector<Bound>& with) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set{};
    VK(vkAllocateDescriptorSets(g_device, &ai, &set));
    for (const Bound& b : with) {
        const VkDescriptorImageInfo image{b.sampler, b.view, b.view ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED};
        const VkDescriptorBufferInfo buffer{b.buffer, 0, b.bytes};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = b.binding;
        w.descriptorCount = 1;
        w.descriptorType = b.buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : b.view ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &image;
        w.pBufferInfo = &buffer;
        vkUpdateDescriptorSets(g_device, 1, &w, 0, nullptr);
    }
    return set;
}

// One command buffer: images filled, pictures stained and drawn into, and read back.
struct Frame {
    VkCommandPool pool{};
    VkCommandBuffer cmd{};

    Frame() {
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = g_family;
        VK(vkCreateCommandPool(g_device, &cpi, nullptr, &pool));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.commandBufferCount = 1;
        VK(vkAllocateCommandBuffers(g_device, &cai, &cmd));
        const VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &cbi));
    }
    void barrier(VkPipelineStageFlags from, VkAccessFlags writes, VkPipelineStageFlags to, VkAccessFlags reads) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = writes;
        mb.dstAccessMask = reads;
        vkCmdPipelineBarrier(cmd, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void start(const Image& i) const {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = i.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    void fill(const Image& i, const Buffer& from, VkDeviceSize at) const {
        start(i);
        VkBufferImageCopy copy{};
        copy.bufferOffset = at;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {i.w, i.h, 1};
        vkCmdCopyBufferToImage(cmd, from.buffer, i.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    }
    void stain(const Image& i) const {
        start(i);
        const VkClearColorValue value{{0.75f, 0.25f, 0.5f, 0.125f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, i.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
    }
    void ready() const {
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }
    void into(const Image& i) const {
        VkRenderingAttachmentInfo ai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ai.imageView = i.view;
        ai.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = {i.w, i.h};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ai;
        vkCmdBeginRendering(cmd, &ri);
        const VkViewport vp{0, static_cast<float>(i.h), static_cast<float>(i.w), -static_cast<float>(i.h), 0, 1};
        const VkRect2D sc{{0, 0}, {i.w, i.h}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
    }
    void bind(VkPipelineLayout layout, std::uint32_t at, VkDescriptorSet set) const {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, at, 1, &set, 0, nullptr);
    }
    void draw(VkPipeline pipeline, std::uint32_t vertices) const {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdDraw(cmd, vertices, 1, 0, 0);
    }
    // The pictures, one behind the other, in `out` once this returns; the commands gone.
    void finish(const Image* pictures, int n, const Buffer& out) {
        barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkDeviceSize at = 0;
        for (int k = 0; k < n; ++k) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = at;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {pictures[k].w, pictures[k].h, 1};
            vkCmdCopyImageToBuffer(cmd, pictures[k].image, VK_IMAGE_LAYOUT_GENERAL, out.buffer, 1, &copy);
            at += static_cast<VkDeviceSize>(pictures[k].w) * pictures[k].h * 8;
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(g_queue));
        vkDestroyCommandPool(g_device, pool, nullptr);
    }
};

// A scene's texels: noise, or any bits at all (a half's sign, exponent and mantissa; an 11_11_10F's have no sign).
void scene_texels(std::uint8_t* to, std::size_t n, bool half4, bool bits, std::mt19937_64& r) {
    if (half4) {
        auto* t = reinterpret_cast<std::uint16_t*>(to);
        for (std::size_t k = 0; k < n * 4; ++k) t[k] = static_cast<std::uint16_t>(bits ? r() : r() % 0x5000);
        return;
    }
    auto* t = reinterpret_cast<std::uint32_t*>(to);
    for (std::size_t k = 0; k < n; ++k) {
        const auto v = static_cast<std::uint32_t>(r());
        t[k] = bits ? v : ((v % 0x500) | ((v >> 11) % 0x500) << 11 | ((v >> 21) % 0x280) << 22);
    }
}
float half_value(std::uint16_t h) {
    const int e = h >> 10 & 31;
    const float m = static_cast<float>(h & 0x3ff);
    const float v = e == 31 ? (h & 0x3ff ? NAN : INFINITY) : e ? std::ldexp(m + 1024.0f, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}
// Whether two texels are the same: to the bit, or `near`, as a filter without steps leaves them (g_filter_steps): what a
// coordinate some units off in its last place moves the weight of a value up to 32 by, and a step or two of a half.
bool same_texel(const std::uint16_t* a, const std::uint16_t* b, bool near) {
    if (!near) return !std::memcmp(a, b, 8);
    for (int c = 0; c < 4; ++c) {
        const float x = half_value(a[c]), y = half_value(b[c]);
        if (!(std::fabs(x - y) <= 0.06f + std::max(std::fabs(x), std::fabs(y)) / 512)) return false;
    }
    return true;
}
constexpr VkImageUsageFlags kRead = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkImageUsageFlags kDrawn = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
VkDescriptorSetLayoutBinding pixel_binding(std::uint32_t at, VkDescriptorType type) { return {at, type, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}; }
constexpr std::uint32_t kTableWidth = 2048;
enum : int { kPair, kOne, kAside, kWays };
enum : int { kCopy, kSecond, kBoth, kBothAside, kPipelines };

struct Case {
    std::uint32_t w, h, sw, sh;  // the picture's size and the scene's
    bool taken;
    bool half4;  // the scene in RGBA16F (an upscaler's picture), else in 11_11_10F
    bool bits;   // any bit pattern, else a picture's values
    bool flag;   // the second shader works out its own colour too
};

const char* made_by(bool halves) { return halves ? "the device" : "arithmetic"; }

// A draw of one triangle over all of a target of w x h: its corners, and the coordinates tests/shaders/merge_draws_quad.vert
// gives them.
full_write::Input one_triangle(std::uint32_t w, std::uint32_t h, float (&uv)[3][2]) {
    full_write::Input in;
    in.width = w, in.height = h;
    in.vp_y = static_cast<float>(h), in.vp_w = static_cast<float>(w), in.vp_h = -static_cast<float>(h);
    in.vertices = 3;
    for (std::uint32_t v = 0; v < 3; ++v) {
        in.pos[v][0] = static_cast<float>(v >> 1) * 4.0f - 1.0f;
        in.pos[v][1] = static_cast<float>(v & 1) * 4.0f - 1.0f;
        in.pos[v][3] = 1.0f;
        uv[v][0] = in.pos[v][0] * 0.5f + 0.5f;
        uv[v][1] = 0.5f - in.pos[v][1] * 0.5f;
    }
    return in;
}

// The scene's copy, and the alpha over it, its halves made by the device or by arithmetic; `filtered`: of a scene of another
// size, through a filter. The cases that failed.
int copy_pairs(bool halves, bool filtered) {
    static const bool every_size = std::getenv("MERGE_DRAWS_TEST_EVERY_SIZE") != nullptr;
    // The second shader rewritten, and the control.
    const Words second = halves ? Words(std::begin(k_merge_draws_second_half_frag_spv), std::end(k_merge_draws_second_half_frag_spv))
                                : Words(std::begin(k_merge_draws_second_frag_spv), std::end(k_merge_draws_second_frag_spv));
    Words both = second, aside = second;
    std::uint32_t set = 0, scene_binding = 0, other = 0;
    std::string why;
    merge_draws::Filtered with{112, 9, 9};
    if (!merge_draws::with_copy(both, set, scene_binding, &why, false, filtered ? &with : nullptr) ||
        !merge_draws::with_copy(aside, set, other, &why, true, filtered ? &with : nullptr)) {
        std::fprintf(stderr, "FAIL: the second shader is not taken: %s\n", why.c_str());
        return 1;
    }
    if (set != 0 || scene_binding != 16 || other != 16 || (filtered && (with.set != 0 || with.binding != 48))) {
        std::fprintf(stderr, "FAIL: the scene goes to set %u, binding %u, its sampler to set %u, binding %u\n", set, scene_binding, with.set, with.binding);
        return 1;
    }
    std::vector<VkDescriptorSetLayoutBinding> binds = {pixel_binding(138, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)};
    for (std::uint32_t k = 0; k < 3; ++k) {
        binds.push_back(pixel_binding(16 + k, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE));
        binds.push_back(pixel_binding(48 + k, VK_DESCRIPTOR_TYPE_SAMPLER));
    }
    const VkDescriptorSetLayout set_layout = make_set_layout(binds);
    const VkPipelineLayout layout = make_layout({set_layout});
    const Words copy = !filtered ? Words(std::begin(k_merge_draws_copy_frag_spv), std::end(k_merge_draws_copy_frag_spv))
                       : halves  ? Words(std::begin(k_merge_draws_stretch_half_frag_spv), std::end(k_merge_draws_stretch_half_frag_spv))
                                 : Words(std::begin(k_merge_draws_stretch_frag_spv), std::end(k_merge_draws_stretch_frag_spv));
    const VkPipeline pipelines[kPipelines] = {
        make_pipeline(layout, copy, false, 0xf),
        make_pipeline(layout, second, true, VK_COLOR_COMPONENT_A_BIT), make_pipeline(layout, both, true, 0xf), make_pipeline(layout, aside, true, 0xf)};
    const VkSampler samplers[3] = {make_sampler(0), make_sampler(1), make_sampler(2)};
    const VkDescriptorPool pool = make_pool(3);

    std::vector<Case> cases;
    int refused = 0;
    for (const auto& s : {std::array<std::uint32_t, 2>{8, 8}, {131, 77}, {300, 257}, {853, 480}, {960, 600}, {1280, 800}, {1706, 961}, {3440, 1440}}) {
        if (filtered) break;
        for (const bool half4 : {false, true}) {
            for (const bool bits : {false, true}) cases.push_back({s[0], s[1], s[0], s[1], true, half4, bits, cases.size() % 3 == 0});
        }
    }
    // Another size: three quarters (the Steam Deck's at 60 fps), half, two thirds, five sixths, a third more, and the
    // sizes FSR's settings make of a Deck's screen.
    for (const auto& s : {std::array<std::uint32_t, 4>{1280, 800, 960, 600}, {1280, 800, 640, 400}, {1280, 720, 960, 540}, {1920, 1080, 1440, 810}, {1920, 1080, 1280, 720},
                          {1920, 1080, 1600, 900}, {2560, 1440, 1920, 1080}, {2560, 1440, 1280, 720}, {3840, 2160, 2880, 1620}, {3840, 2160, 2560, 1440}, {960, 600, 1280, 800},
                          {1280, 800, 853, 533}, {1280, 800, 852, 532}, {1280, 800, 752, 470}}) {
        if (!filtered) break;
        float uv[3][2];
        const full_write::Input in = one_triangle(s[0], s[1], uv);
        const bool taken = full_write::filter_steady(in, uv, s[2], s[3]);
        refused += !taken;
        if ((!taken && !every_size) || (!g_filter_steps && s[0] > 2560)) continue;  // (a software device takes seconds over the largest)
        cases.push_back({s[0], s[1], s[2], s[3], taken, cases.size() % 2 == 1, g_filter_steps && cases.size() % 4 >= 2, cases.size() % 3 == 0});
    }
    std::mt19937_64 r(45);
    int failed = 0;
    std::uint64_t texels = 0;
    for (const Case& c : cases) {
        const std::size_t n = static_cast<std::size_t>(c.w) * c.h, of_scene = static_cast<std::size_t>(c.sw) * c.sh, scene_bytes = of_scene * (c.half4 ? 8 : 4);
        Image scene = make_image(c.half4 ? kPicture : VK_FORMAT_B10G11R11_UFLOAT_PACK32, c.sw, c.sh, kRead);
        Image unrelated = make_image(kPicture, 420, 394, kRead);  // what the second shader has there
        Image depth = make_image(VK_FORMAT_R32_SFLOAT, c.w, c.h, kRead);
        Image table = make_image(VK_FORMAT_R32_SFLOAT, kTableWidth, 2, kRead);
        Image picture[kWays];
        for (Image& p : picture) p = make_image(kPicture, c.w, c.h, kDrawn);
        Buffer in = make_buffer(scene_bytes + n * 4 + kTableWidth * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        Buffer out = make_buffer(kWays * n * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        Buffer constants = make_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        scene_texels(in.map, of_scene, c.half4, c.bits, r);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        auto* d = reinterpret_cast<float*>(in.map + scene_bytes);
        for (std::size_t k = 0; k < n + kTableWidth * 2; ++k) d[k] = k < n ? 1000.0f * unit(r) * unit(r) : unit(r);
        const float values[12] = {0.001f, 0.25f / kTableWidth, 0.25f, c.flag ? 1.0f : 0.0f, 1.75f, -0.5f, 0.0f, 0.0f, 0.5f, 0.25f, 0.125f, 0.0f};
        std::memcpy(constants.map, values, sizeof(values));

        VK(vkResetDescriptorPool(g_device, pool, 0));
        VkDescriptorSet sets[3]{};  // the copy's, the second draw's as the game binds it, and the second's with the scene
        for (int k = 0; k < 3; ++k) {
            // (The sampler the copy's goes in the place of is another one of the second draw's own.)
            sets[k] = make_set(pool, set_layout, {{16, k == 1 ? unrelated.view : scene.view}, {17, depth.view}, {18, table.view}, {48, {}, samplers[k == 1 ? 1 : 0]}, {49, {}, samplers[1]},
                                                  {50, {}, samplers[2]}, {138, {}, {}, constants.buffer, sizeof(values)}});
        }
        Frame frame;
        frame.fill(scene, in, 0);
        frame.fill(depth, in, scene_bytes);
        frame.fill(table, in, scene_bytes + n * 4);
        for (const Image& p : picture) frame.stain(p);
        frame.stain(unrelated);
        frame.ready();
        for (int way = 0; way < kWays; ++way) {
            frame.into(picture[way]);
            if (way == kPair) {
                frame.bind(layout, 0, sets[0]);
                frame.draw(pipelines[kCopy], 4);
                frame.bind(layout, 0, sets[1]);
                frame.draw(pipelines[kSecond], 3);
            } else {
                frame.bind(layout, 0, sets[2]);
                frame.draw(pipelines[way == kOne ? kBoth : kBothAside], 3);
            }
            vkCmdEndRendering(frame.cmd);
        }
        frame.finish(picture, kWays, out);

        const auto* t = reinterpret_cast<const std::uint16_t*>(out.map);
        std::uint64_t differ[kWays]{}, stained = 0, alphas = 0, colour = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::uint16_t* p = t + k * 4;
            for (const int way : {kOne, kAside}) differ[way] += !same_texel(p, p + static_cast<std::size_t>(way) * n * 4, filtered && !g_filter_steps);
            stained += p[0] == 0x3a00 && p[1] == 0x3400 && p[2] == 0x3800;
            alphas += p[3] != t[3];
            if (!c.half4 || filtered) continue;
            // What the pair itself leaves: the scene's own half where it is above 0, 0 for a negative one and for no number.
            const auto* s = reinterpret_cast<const std::uint16_t*>(in.map) + k * 4;
            for (int e = 0; e < 3; ++e) {
                const std::uint16_t v = s[e];
                const bool nan = (v & 0x7fff) > 0x7c00;
                colour += v & 0x8000 || nan ? (p[e] & 0x7fff) != 0 : p[e] != v;
            }
        }
        texels += n;
        const bool ok = !differ[kOne] && differ[kAside] > n / 2 && !stained && alphas > n / 2 && !colour;
        if (!c.taken) {
            std::printf("  (not taken) %ux%u into %ux%u, %s: %llu of %llu texels differ\n", c.sw, c.sh, c.w, c.h, c.bits ? "any bits" : "noise",
                        static_cast<unsigned long long>(differ[kOne]), static_cast<unsigned long long>(n));
        } else if (!ok) {
            ++failed;
            std::fprintf(stderr, "FAIL: %ux%u, a scene of %ux%u, %s in %s%s: %llu texels differ (one aside %llu of %llu), %llu left as they were, %llu of the pair's own not the scene's\n", c.w,
                         c.h, c.sw, c.sh, c.bits ? "any bits" : "noise", c.half4 ? "RGBA16F" : "11_11_10F", c.flag ? ", its own colour worked out" : "", static_cast<unsigned long long>(differ[kOne]),
                         static_cast<unsigned long long>(differ[kAside]), static_cast<unsigned long long>(n), static_cast<unsigned long long>(stained), static_cast<unsigned long long>(colour));
        }
        for (Image* i : {&scene, &unrelated, &depth, &table, &picture[0], &picture[1], &picture[2]}) free_image(*i);
        for (Buffer* b : {&in, &out, &constants}) free_buffer(*b);
    }
    std::printf("merge_draws_gpu_test: the copy%s and the alpha over it, halves made by %s: %zu cases (%d sizes of the scene not taken), %d failed; %llu texels, drawn in two draws and in one\n",
                filtered ? " through a filter" : "", made_by(halves), cases.size(), refused, failed, static_cast<unsigned long long>(texels));
    return failed;
}

// Whether the renderer takes a depth of dw x dh for a target of w x h, both draws one triangle over all of it.
bool depth_taken(std::uint32_t w, std::uint32_t h, std::uint32_t dw, std::uint32_t dh) {
    float uv[3][2];
    const full_write::Input in = one_triangle(w, h, uv);
    return full_write::texel_known(in, uv, dw, dh);
}

// The mix, and the alpha over it, their halves made by the device or by arithmetic. The cases that failed.
int mix_pairs(bool halves) {
    static const bool every_nan = std::getenv("MERGE_DRAWS_TEST_EVERY_NAN") != nullptr;  // (what the note below says, seen)
    const Words mix = halves ? Words(std::begin(k_merge_draws_mix_half_frag_spv), std::end(k_merge_draws_mix_half_frag_spv))
                             : Words(std::begin(k_merge_draws_mix_frag_spv), std::end(k_merge_draws_mix_frag_spv));
    const Words focus = halves ? Words(std::begin(k_merge_draws_focus_half_frag_spv), std::end(k_merge_draws_focus_half_frag_spv))
                               : Words(std::begin(k_merge_draws_focus_frag_spv), std::end(k_merge_draws_focus_frag_spv));
    constexpr std::uint32_t kNumbers = 288;
    const merge_draws::AlphaFrom from{3, 16, 0, kNumbers, halves};
    Words both = mix, aside = mix;
    std::string why;
    if (!merge_draws::with_alpha(both, from, 112, &why) || !merge_draws::with_alpha(aside, from, 112, &why, true)) {
        std::fprintf(stderr, "FAIL: the mix's shader is not taken: %s\n", why.c_str());
        return 1;
    }
    const std::vector<VkDescriptorSetLayoutBinding> images = {pixel_binding(16, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), pixel_binding(17, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
                                                              pixel_binding(48, VK_DESCRIPTOR_TYPE_SAMPLER), pixel_binding(49, VK_DESCRIPTOR_TYPE_SAMPLER)};
    std::vector<VkDescriptorSetLayoutBinding> focused = images;  // the second draw's: its constants, and its block of numbers
    focused.push_back(pixel_binding(138, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
    focused.push_back(pixel_binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
    const VkDescriptorSetLayout mix_set = make_set_layout(images), focus_set = make_set_layout(focused), none = make_set_layout({});
    const VkPipelineLayout mix_layout = make_layout({mix_set}), focus_layout = make_layout({focus_set}), both_layout = make_layout({mix_set, none, none, focus_set});
    const VkPipeline first = make_pipeline(mix_layout, mix, true, 0xf), second = make_pipeline(focus_layout, focus, true, VK_COLOR_COMPONENT_A_BIT);
    const VkPipeline one[kWays] = {{}, make_pipeline(both_layout, both, true, 0xf), make_pipeline(both_layout, aside, true, 0xf)};
    const VkSampler linear = make_sampler(0), nearest = make_sampler(1);
    const VkDescriptorPool pool = make_pool(2);

    std::mt19937_64 r(46);
    int failed = 0, cases = 0, refused = 0;
    std::uint64_t texels = 0;
    for (const auto& s : {std::array<std::uint32_t, 2>{8, 8}, {131, 77}, {300, 256}, {960, 600}, {1280, 800}, {1920, 1080}, {3440, 1440}}) {
        // The depth's size: the target's, three quarters of it (the Steam Deck's), half (an upscaler's), and two that some
        // pixels' centres fall on a texel's edge of, which are not taken.
        for (const std::uint32_t twelfths : {12u, 9u, 6u, 8u, 24u}) {
            const std::uint32_t w = s[0], h = s[1], dw = w * twelfths / 12, dh = h * twelfths / 12;
            if (!depth_taken(w, h, dw, dh)) {
                ++refused;
                continue;
            }
            const bool bits = cases % 2, half4 = cases % 3 == 0;
            ++cases;
            const std::size_t n = static_cast<std::size_t>(w) * h, scene_bytes = n * (half4 ? 8 : 4), deep = static_cast<std::size_t>(dw) * dh, soft = 420 * 394;
            Image scene = make_image(half4 ? kPicture : VK_FORMAT_B10G11R11_UFLOAT_PACK32, w, h, kRead);
            Image depth = make_image(VK_FORMAT_R32_SFLOAT, dw, dh, kRead), blurred = make_image(kPicture, 420, 394, kRead);
            Image picture[kWays];
            for (Image& p : picture) p = make_image(kPicture, w, h, kDrawn);
            Buffer in = make_buffer(scene_bytes + deep * 4 + soft * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            Buffer out = make_buffer(kWays * n * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            Buffer constants = make_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT), numbers = make_buffer(512, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            const std::size_t scene_at = soft * 8, depth_at = scene_at + scene_bytes;
            scene_texels(in.map, soft, true, bits, r);
            scene_texels(in.map + scene_at, n, half4, bits, r);
            std::uniform_real_distribution<float> unit(0.0f, 1.0f);
            auto* d = reinterpret_cast<float*>(in.map + depth_at);
            for (std::size_t k = 0; k < deep; ++k) {
                auto any = static_cast<std::uint32_t>(r());
                // (No NaN with nothing in the digits a half keeps: the cut makes an infinity of it. A depth buffer holds none.)
                if ((any & 0x7fffe000u) == 0x7f800000u && (any & 0x1fffu) && !every_nan) any |= 1u << 22;
                if (bits) std::memcpy(&d[k], &any, 4);
                else d[k] = 1000.0f * unit(r) * unit(r);
            }
            const float focus_at[2] = {0.0173f, -1.25f};
            std::memcpy(constants.map, focus_at, sizeof(focus_at));
            const float given[4] = {focus_at[0], focus_at[1], static_cast<float>(dw) / static_cast<float>(w), static_cast<float>(dh) / static_cast<float>(h)};
            std::memcpy(numbers.map + kNumbers, given, sizeof(given));

            VK(vkResetDescriptorPool(g_device, pool, 0));
            const VkDescriptorSet mixes = make_set(pool, mix_set, {{16, scene.view}, {17, blurred.view}, {48, {}, nearest}, {49, {}, linear}});
            const VkDescriptorSet focuses = make_set(pool, focus_set, {{16, depth.view}, {17, blurred.view}, {48, {}, nearest}, {49, {}, linear},
                                                                       {138, {}, {}, constants.buffer, 16}, {0, {}, {}, numbers.buffer, 512}});
            Frame frame;
            frame.fill(blurred, in, 0);
            frame.fill(scene, in, scene_at);
            frame.fill(depth, in, depth_at);
            for (const Image& p : picture) frame.stain(p);
            frame.ready();
            for (int way = 0; way < kWays; ++way) {
                frame.into(picture[way]);
                frame.bind(way == kPair ? mix_layout : both_layout, 0, mixes);
                if (way == kPair) {
                    frame.draw(first, 3);
                    frame.bind(focus_layout, 0, focuses);
                    frame.draw(second, 3);
                } else {
                    frame.bind(both_layout, 3, focuses);
                    frame.draw(one[way], 3);
                }
                vkCmdEndRendering(frame.cmd);
            }
            frame.finish(picture, kWays, out);

            const auto* t = reinterpret_cast<const std::uint16_t*>(out.map);
            std::uint64_t differ[kWays]{}, stained = 0, alpha = 0;
            for (std::size_t k = 0; k < n; ++k) {
                const std::uint16_t* p = t + k * 4;
                for (const int way : {kOne, kAside}) differ[way] += std::memcmp(p, p + static_cast<std::size_t>(way) * n * 4, 8) != 0;
                stained += p[0] == 0x3a00 && p[1] == 0x3400 && p[2] == 0x3800;
                const std::size_t x = (k % w * 2 + 1) * dw / (w * 2), y = (k / w * 2 + 1) * dh / (h * 2);
                if (const std::uint16_t* q = p + kOne * n * 4; std::memcmp(p, q, 8) != 0 && differ[kOne] <= 3) {
                    std::uint32_t deep_bits;
                    std::memcpy(&deep_bits, &d[y * dw + x], 4);
                    std::fprintf(stderr, "  %zu, %zu: %04x %04x %04x %04x in two draws, %04x %04x %04x %04x in one, its depth %08x\n", k % w, k / w, p[0], p[1], p[2], p[3], q[0],
                                 q[1], q[2], q[3], deep_bits);
                }
                if (bits) continue;
                // What the pair itself leaves in the alpha: the pixel's own depth's, to a half's last bit or two.
                const float want = std::fma(focus_at[0], d[y * dw + x], focus_at[1]);
                alpha += !(std::fabs(half_value(p[3]) - want) <= std::fabs(want) / 512 + 1e-6f);
            }
            texels += n;
            if (differ[kOne] || differ[kAside] < n / 2 || stained || alpha) {
                ++failed;
                std::fprintf(stderr, "FAIL: %ux%u, a depth of %ux%u, %s in %s: %llu texels differ (one aside %llu of %llu), %llu left as they were, %llu alphas not of their depth\n", w, h, dw, dh,
                             bits ? "any bits" : "noise", half4 ? "RGBA16F" : "11_11_10F", static_cast<unsigned long long>(differ[kOne]), static_cast<unsigned long long>(differ[kAside]),
                             static_cast<unsigned long long>(n), static_cast<unsigned long long>(stained), static_cast<unsigned long long>(alpha));
            }
            for (Image* i : {&scene, &depth, &blurred, &picture[0], &picture[1], &picture[2]}) free_image(*i);
            for (Buffer* b : {&in, &out, &constants, &numbers}) free_buffer(*b);
        }
    }
    std::printf("merge_draws_gpu_test: the mix and the alpha over it, halves made by %s: %d cases (%d sizes of the depth not taken), %d failed; %llu texels\n",
                made_by(halves), cases, refused, failed, static_cast<unsigned long long>(texels));
    return failed;
}
}  // namespace

int main() {
    if (!init()) {
        std::puts("SKIP: no Vulkan 1.3 device with a graphics queue");
        return 77;
    }
    int failed = copy_pairs(false, false) + copy_pairs(false, true) + mix_pairs(false);
    if (g_halves) failed += copy_pairs(true, false) + copy_pairs(true, true) + mix_pairs(true);
    else std::puts("merge_draws_gpu_test: this device does not make halves toward zero itself");
    return failed ? 1 : 0;
}
