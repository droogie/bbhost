// Two draws over the whole screen made one, on the GPU (host/merge_draws.h):
// a copy of the scene and then a draw that writes the alpha alone, shaders like
// the game's (tests/shaders/merge_draws_*), beside the second shader rewritten
// to write both and drawn once. For scenes of the game's formats, of noise and of
// every kind of bit pattern (not a number, infinite, denormal, negative), the two
// pictures come out the same to the bit; so do they where the scene is a size
// that the texture coordinates do not divide evenly. One texel aside (the
// control) they do not. Exit 77 without a device.
#include "host/merge_draws.h"
#include "shaders/merge_draws_copy_frag.spv.h"
#include "shaders/merge_draws_quad_vert.spv.h"
#include "shaders/merge_draws_second_frag.spv.h"

#include <vulkan/vulkan.h>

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

std::uint32_t memory_type(std::uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g_physical, &mp);
    for (std::uint32_t k = 0; k < mp.memoryTypeCount; ++k) {
        if ((bits >> k & 1) && (mp.memoryTypes[k].propertyFlags & want) == want) return k;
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
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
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

VkShaderModule module_of(const std::uint32_t* words, std::size_t count) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = count * 4;
    ci.pCode = words;
    VkShaderModule m{};
    VK(vkCreateShaderModule(g_device, &ci, nullptr, &m));
    return m;
}

constexpr VkFormat kPicture = VK_FORMAT_R16G16B16A16_SFLOAT;  // the depth of field's
constexpr std::uint32_t kTableWidth = 2048;
enum : int { kPair, kOne, kAside, kWays };
enum : int { kCopy, kSecond, kBoth, kBothAside, kPipelines };

struct Case {
    std::uint32_t w, h;
    bool half4;  // the scene in RGBA16F (an upscaler's picture), else in 11_11_10F
    bool bits;   // any bit pattern, else a picture's values
    bool flag;   // the second shader works out its own colour too
};
}  // namespace

int main() {
    if (!init()) {
        std::puts("SKIP: no Vulkan 1.3 device with a graphics queue");
        return 77;
    }
    // The second shader rewritten, and the control.
    std::vector<std::uint32_t> both(std::begin(k_merge_draws_second_frag_spv), std::end(k_merge_draws_second_frag_spv)), aside = both;
    std::uint32_t set = 0, scene_binding = 0, other = 0;
    std::string why;
    if (!merge_draws::with_copy(both, set, scene_binding, &why) || !merge_draws::with_copy(aside, set, other, &why, true)) {
        std::fprintf(stderr, "FAIL: the second shader is not taken: %s\n", why.c_str());
        return 1;
    }
    if (set != 0 || scene_binding != 16 || other != 16) {
        std::fprintf(stderr, "FAIL: the scene goes to set %u, binding %u\n", set, scene_binding);
        return 1;
    }

    const VkDescriptorSetLayoutBinding binds[7] = {{16, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {17, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {18, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {48, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {49, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {50, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                   {138, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 7;
    sli.pBindings = binds;
    VkDescriptorSetLayout set_layout{};
    VK(vkCreateDescriptorSetLayout(g_device, &sli, nullptr, &set_layout));
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout{};
    VK(vkCreatePipelineLayout(g_device, &pli, nullptr, &layout));

    const VkShaderModule quad = module_of(k_merge_draws_quad_vert_spv, std::size(k_merge_draws_quad_vert_spv));
    const VkShaderModule pixel[kPipelines] = {module_of(k_merge_draws_copy_frag_spv, std::size(k_merge_draws_copy_frag_spv)),
                                              module_of(k_merge_draws_second_frag_spv, std::size(k_merge_draws_second_frag_spv)), module_of(both.data(), both.size()),
                                              module_of(aside.data(), aside.size())};
    VkPipeline pipelines[kPipelines]{};
    for (int k = 0; k < kPipelines; ++k) {
        const VkBool32 one_triangle = k != kCopy;
        const VkSpecializationMapEntry entry{0, 0, sizeof(one_triangle)};
        const VkSpecializationInfo spec{1, &entry, sizeof(one_triangle), &one_triangle};
        VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = quad;
        stages[0].pName = "main";
        stages[0].pSpecializationInfo = &spec;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = pixel[k];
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
        blend.colorWriteMask = k == kSecond ? VK_COLOR_COMPONENT_A_BIT : 0xf;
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
        VK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipelines[k]));
    }
    VkSampler samplers[3]{};  // the game's: linear and clamped, nearest to a border, nearest and repeated
    for (int k = 0; k < 3; ++k) {
        VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        ci.magFilter = ci.minFilter = k ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        ci.addressModeU = ci.addressModeV = ci.addressModeW =
            k == 0 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : (k == 1 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_REPEAT);
        VK(vkCreateSampler(g_device, &ci, nullptr, &samplers[k]));
    }
    const VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 9}, {VK_DESCRIPTOR_TYPE_SAMPLER, 9}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 3;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    VK(vkCreateDescriptorPool(g_device, &dpi, nullptr, &pool));
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = g_family;
    VkCommandPool commands{};
    VK(vkCreateCommandPool(g_device, &cpi, nullptr, &commands));

    std::vector<Case> cases;
    for (const auto& s : {std::array<std::uint32_t, 2>{8, 8}, {131, 77}, {300, 257}, {853, 480}, {960, 600}, {1280, 800}, {1706, 961}, {3440, 1440}}) {
        for (const bool half4 : {false, true}) {
            for (const bool bits : {false, true}) cases.push_back({s[0], s[1], half4, bits, cases.size() % 3 == 0});
        }
    }
    std::mt19937_64 r(45);
    int failed = 0;
    std::uint64_t texels = 0;
    for (const Case& c : cases) {
        const std::size_t n = static_cast<std::size_t>(c.w) * c.h, scene_bytes = n * (c.half4 ? 8 : 4);
        Image scene = make_image(c.half4 ? kPicture : VK_FORMAT_B10G11R11_UFLOAT_PACK32, c.w, c.h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image unrelated = make_image(kPicture, 420, 394, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);  // what the second shader has there
        Image depth = make_image(VK_FORMAT_R32_SFLOAT, c.w, c.h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image table = make_image(VK_FORMAT_R32_SFLOAT, kTableWidth, 2, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Image picture[kWays];
        for (Image& p : picture) p = make_image(kPicture, c.w, c.h, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        Buffer in = make_buffer(scene_bytes + n * 4 + kTableWidth * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        Buffer out = make_buffer(kWays * n * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        Buffer constants = make_buffer(256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        // The scene: noise, or any bits at all (a half's sign, exponent and mantissa; an 11_11_10F's have no sign).
        if (c.half4) {
            auto* t = reinterpret_cast<std::uint16_t*>(in.map);
            for (std::size_t k = 0; k < n * 4; ++k) t[k] = static_cast<std::uint16_t>(c.bits ? r() : r() % 0x5000);
        } else {
            auto* t = reinterpret_cast<std::uint32_t*>(in.map);
            for (std::size_t k = 0; k < n; ++k) {
                const auto v = static_cast<std::uint32_t>(r());
                t[k] = c.bits ? v : ((v % 0x500) | ((v >> 11) % 0x500) << 11 | ((v >> 21) % 0x280) << 22);
            }
        }
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        auto* d = reinterpret_cast<float*>(in.map + scene_bytes);
        for (std::size_t k = 0; k < n + kTableWidth * 2; ++k) d[k] = k < n ? 1000.0f * unit(r) * unit(r) : unit(r);
        const float values[12] = {0.001f, 0.25f / kTableWidth, 0.25f, c.flag ? 1.0f : 0.0f, 1.75f, -0.5f, 0.0f, 0.0f, 0.5f, 0.25f, 0.125f, 0.0f};
        std::memcpy(constants.map, values, sizeof(values));

        VK(vkResetDescriptorPool(g_device, pool, 0));
        VkDescriptorSet sets[3]{};  // the copy's, the second draw's as the game binds it, and the second's with the scene
        for (int k = 0; k < 3; ++k) {
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &set_layout;
            VK(vkAllocateDescriptorSets(g_device, &ai, &sets[k]));
            const VkDescriptorImageInfo images[6] = {{VK_NULL_HANDLE, k == 1 ? unrelated.view : scene.view, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, depth.view, VK_IMAGE_LAYOUT_GENERAL},
                                                     {VK_NULL_HANDLE, table.view, VK_IMAGE_LAYOUT_GENERAL}, {samplers[0], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
                                                     {samplers[1], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}, {samplers[2], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}};
            const VkDescriptorBufferInfo buffer{constants.buffer, 0, 48};
            VkWriteDescriptorSet w[7];
            for (int b = 0; b < 7; ++b) {
                w[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w[b].dstSet = sets[k];
                w[b].dstBinding = binds[b].binding;
                w[b].descriptorCount = 1;
                w[b].descriptorType = binds[b].descriptorType;
                w[b].pImageInfo = b < 6 ? &images[b] : nullptr;
                w[b].pBufferInfo = b == 6 ? &buffer : nullptr;
            }
            vkUpdateDescriptorSets(g_device, 7, w, 0, nullptr);
        }

        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = commands;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        VK(vkAllocateCommandBuffers(g_device, &cai, &cmd));
        const VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &cbi));
        const auto barrier = [&](VkPipelineStageFlags from, VkAccessFlags writes, VkPipelineStageFlags to, VkAccessFlags reads) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = writes;
            mb.dstAccessMask = reads;
            vkCmdPipelineBarrier(cmd, from, to, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        const Image* all[4 + kWays] = {&scene, &unrelated, &depth, &table, &picture[0], &picture[1], &picture[2]};
        for (const Image* i : all) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = i->image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        }
        const auto upload = [&](const Image& i, VkDeviceSize from) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = from;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {i.w, i.h, 1};
            vkCmdCopyBufferToImage(cmd, in.buffer, i.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        };
        upload(scene, 0);
        upload(depth, scene_bytes);
        upload(table, scene_bytes + n * 4);
        const VkClearColorValue stain{{0.75f, 0.25f, 0.5f, 0.125f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (const Image& p : picture) vkCmdClearColorImage(cmd, p.image, VK_IMAGE_LAYOUT_GENERAL, &stain, 1, &range);
        vkCmdClearColorImage(cmd, unrelated.image, VK_IMAGE_LAYOUT_GENERAL, &stain, 1, &range);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        for (int way = 0; way < kWays; ++way) {
            VkRenderingAttachmentInfo ai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ai.imageView = picture[way].view;
            ai.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            ai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea.extent = {c.w, c.h};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ai;
            vkCmdBeginRendering(cmd, &ri);
            const VkViewport vp{0, static_cast<float>(c.h), static_cast<float>(c.w), -static_cast<float>(c.h), 0, 1};
            const VkRect2D sc{{0, 0}, {c.w, c.h}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            const auto draw = [&](int pipeline, int with, std::uint32_t vertices) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[pipeline]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &sets[with], 0, nullptr);
                vkCmdDraw(cmd, vertices, 1, 0, 0);
            };
            if (way == kPair) {
                draw(kCopy, 0, 4);
                draw(kSecond, 1, 3);
            } else {
                draw(way == kOne ? kBoth : kBothAside, 2, 3);
            }
            vkCmdEndRendering(cmd);
        }
        barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (int way = 0; way < kWays; ++way) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = static_cast<VkDeviceSize>(way) * n * 8;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {c.w, c.h, 1};
            vkCmdCopyImageToBuffer(cmd, picture[way].image, VK_IMAGE_LAYOUT_GENERAL, out.buffer, 1, &copy);
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(g_queue));

        const auto* t = reinterpret_cast<const std::uint16_t*>(out.map);
        std::uint64_t differ[kWays]{}, stained = 0, alphas = 0, colour = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::uint16_t* p = t + k * 4;
            for (const int way : {kOne, kAside}) differ[way] += std::memcmp(p, p + static_cast<std::size_t>(way) * n * 4, 8) != 0;
            stained += p[0] == 0x3a00 && p[1] == 0x3400 && p[2] == 0x3800;
            alphas += p[3] != t[3];
            if (!c.half4) continue;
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
        if (!ok) {
            ++failed;
            std::fprintf(stderr, "FAIL: %ux%u, a scene of %s in %s%s: %llu texels differ (one aside %llu of %llu), %llu left as they were, %llu of the pair's own not the scene's\n", c.w, c.h,
                         c.bits ? "any bits" : "noise", c.half4 ? "RGBA16F" : "11_11_10F", c.flag ? ", its own colour worked out" : "", static_cast<unsigned long long>(differ[kOne]),
                         static_cast<unsigned long long>(differ[kAside]), static_cast<unsigned long long>(n), static_cast<unsigned long long>(stained), static_cast<unsigned long long>(colour));
        }
        VK(vkResetCommandPool(g_device, commands, 0));
        for (Image* i : {&scene, &unrelated, &depth, &table, &picture[0], &picture[1], &picture[2]}) free_image(*i);
        for (Buffer* b : {&in, &out, &constants}) free_buffer(*b);
    }
    std::printf("merge_draws_gpu_test: %zu cases, %d failed; %llu texels, drawn in two draws and in one\n", cases.size(), failed, static_cast<unsigned long long>(texels));
    return failed ? 1 : 0;
}
