// The sun shadow's blur by tiles on the GPU (host/post_tiles.h): the sort
// (shaders/post_tiles.comp) and the vertex shader that places its tiles
// (shaders/post_tiles.vert), with a blur of the game's kind. For each image the
// sort's lists and draw commands are the ones the plain C++ sort makes, and both
// passes drawn by them, over a second image full of other texels, leave the
// first exactly as the two drawn whole do. Then the same for a blur of one pass,
// over a copy of the image it reads. Every image goes through the one buffer in
// one submission, as a game's frames do. Exit 77 without a device.
#include "host/shaders/post_tiles.spv.h"
#include "host/shaders/post_tiles_vert.spv.h"
#include "post_tiles_reference.h"
#include "shaders/post_tiles_blur_frag.spv.h"
#include "shaders/post_tiles_quad_vert.spv.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace post_tiles;
using namespace post_tiles_test;

namespace {
void check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    std::fprintf(stderr, "FAIL: %s: VkResult %d\n", what, static_cast<int>(r));
    std::exit(1);
}
#define VK(x) check((x), #x)

VkInstance g_instance;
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
    VkDeviceAddress address = 0;
};
Buffer make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, bool mapped) {
    Buffer b;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = bytes;
    ci.usage = usage;
    VK(vkCreateBuffer(g_device, &ci, nullptr, &b.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_device, b.buffer, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, mapped ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK(vkAllocateMemory(g_device, &ai, nullptr, &b.memory));
    VK(vkBindBufferMemory(g_device, b.buffer, b.memory, 0));
    if (mapped) VK(vkMapMemory(g_device, b.memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map)));
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bi.buffer = b.buffer;
        b.address = vkGetBufferDeviceAddress(g_device, &bi);
    }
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
};
Target make_target(std::uint32_t w, std::uint32_t h) {
    Target t;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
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
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK(vkCreateImageView(g_device, &vi, nullptr, &t.view));
    return t;
}
void free_target(Target& t) {
    vkDestroyImageView(g_device, t.view, nullptr);
    vkDestroyImage(g_device, t.image, nullptr);
    vkFreeMemory(g_device, t.memory, nullptr);
}

VkShaderModule module_of(const std::uint32_t* words, std::size_t bytes) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = words;
    VkShaderModule m{};
    VK(vkCreateShaderModule(g_device, &ci, nullptr, &m));
    return m;
}

// One image: the targets it is blurred in (by tiles, whole, and the one pass by
// tiles), what is put in them, and what is read back: the first by tiles and
// whole, then the one pass by tiles and whole.
constexpr int kTiled = 0, kTiledSecond = 1, kWholeOne = 2, kWholeSecond = 3, kOnce = 4, kTargets = 5;
constexpr int kReadBack[4] = {kTiled, kWholeOne, kOnce, kWholeSecond};
struct Case {
    std::string name;
    Image a;
    int radius = 2;
    Grid g;
    Target t[kTargets];
    Buffer in, constants, out, lists[2];  // the lists of the two passes' sort and of the one's
    VkDescriptorSet reads[kTargets]{};  // each target as a pass's source
    VkDescriptorSet sorted{};
};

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
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.pNext = &v13;
    v12.bufferDeviceAddress = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qi;
    if (vkCreateDevice(g_physical, &dci, nullptr, &g_device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(g_device, g_family, 0, &g_queue);
    return true;
}
}  // namespace

int main() {
    if (!init()) {
        std::puts("SKIP: no Vulkan 1.3 device with a graphics queue");
        return 77;
    }
    // The images: one alpha, shapes, a checkerboard, single texels at the
    // corners, at sizes 8 and 128 divide and do not.
    std::vector<std::unique_ptr<Case>> cases;
    const auto add = [&cases](std::string name, Image a, int radius) {
        auto c = std::make_unique<Case>();
        c->name = std::move(name);
        c->a = std::move(a);
        c->radius = radius;
        c->g = grid_of(static_cast<std::uint32_t>(c->a.w), static_cast<std::uint32_t>(c->a.h));
        cases.push_back(std::move(c));
    };
    std::uint32_t seed = 11;
    for (const auto& s : {std::array<int, 2>{1, 1}, {8, 8}, {37, 29}, {128, 128}, {129, 137}, {300, 257}, {640, 360}}) {
        for (int radius = 1; radius <= 4; ++radius) {
            for (const int shapes : {0, 1, 7}) {
                const std::string name = std::to_string(s[0]) + "x" + std::to_string(s[1]) + " radius " + std::to_string(radius) + ", " + std::to_string(shapes) + " shapes";
                add(name, shadows(s[0], s[1], shapes, seed++), radius);
            }
        }
    }
    add("1366x768", shadows(1366, 768, 9, 5), 2);
    add("3440x1440", shadows(3440, 1440, 9, 6), 3);
    Image check_board(133, 71);
    for (int y = 0; y < check_board.h; ++y) {
        for (int x = 0; x < check_board.w; ++x) check_board.at(x, y) = {0, 0, 252, static_cast<std::uint8_t>((x + y) & 1 ? 255 : 0)};
    }
    add("a checkerboard", check_board, 2);
    for (int corner = 0; corner < 4; ++corner) {
        Image a(261, 131, {200, 3, 251, 40});
        a.at(corner & 1 ? a.w - 1 : 0, corner & 2 ? a.h - 1 : 0)[3] = 41;
        add("a corner's texel " + std::to_string(corner), a, 4);
    }

    // The sort: the image, the sampler, the buffer.
    const VkDescriptorSetLayoutBinding sort_binds[3] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding vertex_binds[1] = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding pixel_binds[3] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                         {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                         {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const auto set_layout = [](const VkDescriptorSetLayoutBinding* b, std::uint32_t n) {
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = n;
        ci.pBindings = b;
        VkDescriptorSetLayout l{};
        VK(vkCreateDescriptorSetLayout(g_device, &ci, nullptr, &l));
        return l;
    };
    const VkDescriptorSetLayout sort_set = set_layout(sort_binds, 3), vertex_set = set_layout(vertex_binds, 1), pixel_set = set_layout(pixel_binds, 3);
    const VkDescriptorSetLayout draw_sets[2] = {vertex_set, pixel_set};
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Sort)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &sort_set;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    VkPipelineLayout sort_layout{}, draw_layout{};
    VK(vkCreatePipelineLayout(g_device, &pli, nullptr, &sort_layout));
    pli.setLayoutCount = 2;
    pli.pSetLayouts = draw_sets;
    pli.pushConstantRangeCount = 0;
    VK(vkCreatePipelineLayout(g_device, &pli, nullptr, &draw_layout));

    const VkShaderModule sort_module = module_of(k_post_tiles_spv, sizeof(k_post_tiles_spv));
    const VkShaderModule tile_module = module_of(k_post_tiles_vert_spv, sizeof(k_post_tiles_vert_spv));
    const VkShaderModule quad_module = module_of(k_post_tiles_quad_vert_spv, sizeof(k_post_tiles_quad_vert_spv));
    const VkShaderModule blur_module = module_of(k_post_tiles_blur_frag_spv, sizeof(k_post_tiles_blur_frag_spv));
    const auto stage_of = [](VkShaderStageFlagBits stage, VkShaderModule m) {
        VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        si.stage = stage;
        si.module = m;
        si.pName = "main";
        return si;
    };
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = stage_of(VK_SHADER_STAGE_COMPUTE_BIT, sort_module);
    cpi.layout = sort_layout;
    VkPipeline sort_pipeline{};
    VK(vkCreateComputePipelines(g_device, VK_NULL_HANDLE, 1, &cpi, nullptr, &sort_pipeline));
    const auto draw_pipeline = [&](VkShaderModule vs, VkPrimitiveTopology topology) {
        const VkPipelineShaderStageCreateInfo stages[2] = {stage_of(VK_SHADER_STAGE_VERTEX_BIT, vs), stage_of(VK_SHADER_STAGE_FRAGMENT_BIT, blur_module)};
        const VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = topology;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &format;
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
        ci.layout = draw_layout;
        VkPipeline p{};
        VK(vkCreateGraphicsPipelines(g_device, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        return p;
    };
    const VkPipeline whole_pipeline = draw_pipeline(quad_module, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    const VkPipeline tile_pipeline = draw_pipeline(tile_module, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler{};
    VK(vkCreateSampler(g_device, &sci, nullptr, &sampler));

    // The one buffer of commands and lists, and a draw's parameters for each
    // pass (gcn::StageParams: the list's address in the second eight bytes).
    Buffer tiles = make_buffer(kBufferBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    Buffer params = make_buffer(2 * 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    std::memset(params.map, 0, 2 * 256);
    for (std::uint32_t p = 0; p < kPasses; ++p) {
        const std::uint64_t at = tiles.address + list_at(p);
        std::memcpy(params.map + 256 * p + 8, &at, 8);
    }

    const auto n = static_cast<std::uint32_t>(cases.size());
    const VkDescriptorPoolSize sizes[5] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (kTargets + 1) * n}, {VK_DESCRIPTOR_TYPE_SAMPLER, (kTargets + 1) * n},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kTargets * n},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = (kTargets + 1) * n + 1;
    dpi.poolSizeCount = 5;
    dpi.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    VK(vkCreateDescriptorPool(g_device, &dpi, nullptr, &pool));
    const auto set_of = [&](VkDescriptorSetLayout l) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &l;
        VkDescriptorSet s{};
        VK(vkAllocateDescriptorSets(g_device, &ai, &s));
        return s;
    };
    const auto write = [](VkDescriptorSet s, std::uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo* image, const VkDescriptorBufferInfo* buffer) {
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = s;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pImageInfo = image;
        w.pBufferInfo = buffer;
        vkUpdateDescriptorSets(g_device, 1, &w, 0, nullptr);
    };
    const VkDescriptorSet vertex = set_of(vertex_set);
    const VkDescriptorBufferInfo params_info{params.buffer, 0, 256};
    write(vertex, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &params_info);

    std::mt19937 r(3);
    for (auto& cp : cases) {
        Case& c = *cp;
        const VkDeviceSize bytes = 4ull * c.g.width * c.g.height;
        for (Target& t : c.t) t = make_target(c.g.width, c.g.height);
        c.in = make_buffer(2 * bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        std::memcpy(c.in.map, c.a.t.data(), bytes);
        for (VkDeviceSize k = 0; k < bytes; k += 4) {  // what the second image holds: other texels
            const auto v = static_cast<std::uint32_t>(r());
            std::memcpy(c.in.map + bytes + k, &v, 4);
        }
        c.constants = make_buffer(kBlurWords * 4, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
        const auto words = constants(static_cast<float>(c.radius), 2, c.a.w, c.a.h);
        std::memcpy(c.constants.map, words.data(), kBlurWords * 4);
        c.out = make_buffer(std::size(kReadBack) * bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        for (Buffer& b : c.lists) b = make_buffer(kBufferBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        const VkDescriptorImageInfo si{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        const VkDescriptorBufferInfo ci{c.constants.buffer, 0, VK_WHOLE_SIZE};
        for (int k = 0; k < kTargets; ++k) {
            const VkDescriptorImageInfo ii{VK_NULL_HANDLE, c.t[k].view, VK_IMAGE_LAYOUT_GENERAL};
            c.reads[k] = set_of(pixel_set);
            write(c.reads[k], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr);
            write(c.reads[k], 1, VK_DESCRIPTOR_TYPE_SAMPLER, &si, nullptr);
            write(c.reads[k], 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ci);
        }
        const VkDescriptorImageInfo ii{VK_NULL_HANDLE, c.t[kTiled].view, VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorBufferInfo bi{tiles.buffer, 0, VK_WHOLE_SIZE};
        c.sorted = set_of(sort_set);
        write(c.sorted, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr);
        write(c.sorted, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &si, nullptr);
        write(c.sorted, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi);
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = g_family;
    VkCommandPool commands{};
    VK(vkCreateCommandPool(g_device, &cpci, nullptr, &commands));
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
    // (Between the passes, as the renderer has it between two of its passes.)
    const auto after_pass = [&] {
        barrier(VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    };
    const auto draw = [&](Case& c, int from, int to, int pass) {
        VkRenderingAttachmentInfo at{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        at.imageView = c.t[to].view;
        at.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        at.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = {c.g.width, c.g.height};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &at;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass < 0 ? whole_pipeline : tile_pipeline);
        const VkDescriptorSet sets[2] = {vertex, c.reads[from]};
        const std::uint32_t offset = pass < 0 ? 0 : 256u * list_of(pass);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout, 0, 2, sets, 1, &offset);
        const VkViewport vp{0, static_cast<float>(c.g.height), static_cast<float>(c.g.width), -static_cast<float>(c.g.height), 0, 1};
        const VkRect2D sc{{0, 0}, {c.g.width, c.g.height}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        if (pass < 0) vkCmdDraw(cmd, 4, 1, 0, 0);
        else vkCmdDrawIndirect(cmd, tiles.buffer, command_at(list_of(pass)), 1, kCommandBytes);
        vkCmdEndRendering(cmd);
        after_pass();
    };
    for (auto& cp : cases) {
        Case& c = *cp;
        const VkDeviceSize bytes = 4ull * c.g.width * c.g.height;
        VkImageMemoryBarrier ib[kTargets];
        for (int k = 0; k < kTargets; ++k) {
            ib[k] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ib[k].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ib[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            ib[k].srcQueueFamilyIndex = ib[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib[k].image = c.t[k].image;
            ib[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, kTargets, ib);
        for (int k = 0; k < kTargets; ++k) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = k == kTiled || k == kWholeOne ? 0 : bytes;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {c.g.width, c.g.height, 1};
            vkCmdCopyBufferToImage(cmd, c.in.buffer, c.t[k].image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        // Whole.
        draw(c, kWholeOne, kWholeSecond, -1);
        draw(c, kWholeSecond, kWholeOne, -1);
        // By tiles: the commands put back to no tiles once the draws before
        // have read them, the sort, the draws (host/post_tiles.cpp's barriers).
        const auto sort_tiles = [&](std::uint32_t passes, const Buffer& lists) {
            barrier(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);
            vkCmdUpdateBuffer(cmd, tiles.buffer, 0, sizeof(kNoTiles), kNoTiles);
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            const Sort push = sort_of(c.g, 2 * c.radius, passes);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_layout, 0, 1, &c.sorted, 0, nullptr);
            vkCmdPushConstants(cmd, sort_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, c.g.groups_x, c.g.groups_y, 1);
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
            const VkBufferCopy all{0, 0, kBufferBytes};
            vkCmdCopyBuffer(cmd, tiles.buffer, lists.buffer, 1, &all);
        };
        // The one pass: over a copy of the image, which stays as it is.
        sort_tiles(1, c.lists[1]);
        VkImageCopy copied{};
        copied.srcSubresource = copied.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copied.extent = {c.g.width, c.g.height, 1};
        vkCmdCopyImage(cmd, c.t[kTiled].image, VK_IMAGE_LAYOUT_GENERAL, c.t[kOnce].image, VK_IMAGE_LAYOUT_GENERAL, 1, &copied);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        draw(c, kTiled, kOnce, kOnly);
        // The two.
        sort_tiles(2, c.lists[0]);
        draw(c, kTiled, kTiledSecond, kFirst);
        draw(c, kTiledSecond, kTiled, kSecond);
        for (std::size_t k = 0; k < std::size(kReadBack); ++k) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = k * bytes;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {c.g.width, c.g.height, 1};
            vkCmdCopyImageToBuffer(cmd, c.t[kReadBack[k]].image, VK_IMAGE_LAYOUT_GENERAL, c.out.buffer, 1, &copy);
        }
    }
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    VK(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(g_queue));

    int failed = 0;
    std::uint64_t left_out[2] = {};  // by the second pass, by the only one
    for (auto& cp : cases) {
        Case& c = *cp;
        const std::size_t texels = c.a.t.size();
        std::string wrong;
        for (int once = 0; once < 2; ++once) {
            const std::uint8_t* const lists = c.lists[once].map;
            const Tiles want = sort(c.a, blocks_around(2 * c.radius, once ? 1 : 2));
            const std::string whose = once ? " of one, pass " : " pass ";
            for (std::uint32_t p = 0; p < kPasses; ++p) {
                std::uint32_t command[4], header[2];
                std::memcpy(command, lists + command_at(p), sizeof(command));
                std::memcpy(header, lists + list_at(p), sizeof(header));
                const std::uint32_t count = want.count(static_cast<int>(p));
                if (command[0] != kTileVertices * count || command[1] != 1 || command[2] || command[3]) {
                    wrong += whose + std::to_string(p) + "'s command (" + std::to_string(command[0]) + " vertices, wanted " + std::to_string(kTileVertices * count) + ")";
                    continue;
                }
                if (header[0] != c.g.width || header[1] != c.g.height) wrong += whose + std::to_string(p) + "'s size";
                std::vector<std::uint32_t> list(count), expected;
                if (count) std::memcpy(list.data(), lists + list_at(p) + kListHeaderBytes, 4ull * count);
                for (std::uint32_t y = 0; y < c.g.tiles_y; ++y) {
                    for (std::uint32_t x = 0; x < c.g.tiles_x; ++x) {
                        if (want.drawn[p][static_cast<std::size_t>(y) * c.g.tiles_x + x]) expected.push_back(x | y << 16);
                    }
                }
                std::sort(list.begin(), list.end());
                std::sort(expected.begin(), expected.end());
                if (list != expected) wrong += whose + std::to_string(p) + "'s list";
            }
            std::size_t differ = 0;
            const std::uint8_t* const by_tiles = c.out.map + 4 * texels * (once ? 2 : 0);
            const std::uint8_t* const whole = by_tiles + 4 * texels;
            for (std::size_t k = 0; k < texels; ++k) differ += std::memcmp(by_tiles + 4 * k, whole + 4 * k, 4) != 0;
            if (differ) wrong += " " + std::to_string(differ) + " texels differ" + (once ? " of one pass" : "");
            left_out[once] += want.drawn[1].size() - want.count(1);
        }
        if (!wrong.empty()) {
            ++failed;
            std::printf("FAIL %s:%s\n", c.name.c_str(), wrong.c_str());
        }
    }
    std::printf("post tiles: %zu images, %d failed; the second pass left %llu tiles out, the only one %llu\n", cases.size(), failed,
                static_cast<unsigned long long>(left_out[0]), static_cast<unsigned long long>(left_out[1]));
    if (left_out[0] < 1000 || left_out[1] < 1000) {
        std::puts("FAIL: hardly a tile was left out: nothing was checked");
        ++failed;
    }

    for (auto& cp : cases) {
        for (Target& t : cp->t) free_target(t);
        for (Buffer* b : {&cp->in, &cp->constants, &cp->out, &cp->lists[0], &cp->lists[1]}) free_buffer(*b);
    }
    free_buffer(tiles);
    free_buffer(params);
    vkDestroyCommandPool(g_device, commands, nullptr);
    vkDestroyDescriptorPool(g_device, pool, nullptr);
    vkDestroySampler(g_device, sampler, nullptr);
    for (VkPipeline p : {sort_pipeline, whole_pipeline, tile_pipeline}) vkDestroyPipeline(g_device, p, nullptr);
    for (VkShaderModule m : {sort_module, tile_module, quad_module, blur_module}) vkDestroyShaderModule(g_device, m, nullptr);
    for (VkPipelineLayout l : {sort_layout, draw_layout}) vkDestroyPipelineLayout(g_device, l, nullptr);
    for (VkDescriptorSetLayout l : {sort_set, vertex_set, pixel_set}) vkDestroyDescriptorSetLayout(g_device, l, nullptr);
    vkDestroyDevice(g_device, nullptr);
    vkDestroyInstance(g_instance, nullptr);
    return failed ? 1 : 0;
}
