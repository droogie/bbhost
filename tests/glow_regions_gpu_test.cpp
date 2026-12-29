// The glow drawn only where something glows, on the GPU (host/glow_regions.h):
// the sort (shaders/glow_regions.comp) and the vertex shader that draws the
// regions it finds (shaders/glow_regions.vert), with passes of the game's kinds.
// For each case two frames of the glow's nine passes, by regions wherever the
// chain lets them (all five such passes in the second frame), beside the same
// passes drawn whole: every image comes out the same to the bit, and the regions
// are the ones the plain C++ sort finds. In every second case the picture has an
// alpha of its own, as an anti-aliasing other than the game's leaves it, and the
// regions the addition leaves out are given theirs
// (shaders/glow_regions_alpha.frag). All cases go through the one buffer in
// one submission, as a game's frames do. Exit 77 without a device.
//
// A software driver draws a plain quad as one rectangle and one that names its
// viewport as two triangles: the texture coordinates come out a rounding apart,
// which the linear filter shows in a texel now and then. There the whole passes
// are drawn by the regions' vertex shader too, with every region lit.
#include "glow_regions_reference.h"
#include "host/shaders/glow_regions.spv.h"
#include "host/shaders/glow_regions_alpha_frag.spv.h"
#include "host/shaders/glow_regions_vert.spv.h"
#include "shaders/glow_regions_pass_frag.spv.h"
#include "shaders/glow_regions_quad_vert.spv.h"

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace glow_regions;
using namespace glow_regions_test;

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
bool g_software;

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

constexpr VkFormat kFormat = VK_FORMAT_B8G8R8A8_UNORM;  // the game's
struct Target {
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};
};
Target make_target(int w, int h) {
    Target t;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = kFormat;
    ci.extent = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 1};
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

// The images of a case, twice: drawn by regions and whole.
enum : int { kLight, kHalf, kOther, kPicture, kImages };  // the first image, the two it is spread in, the picture
constexpr int kFrames = 2, kWays = 2;
struct Step {
    Pass::Kind kind;
    int from, to;
    int constants;  // which of the five, or none
};
constexpr Step kSteps[] = {{Pass::kCopy, kLight, kHalf, -1}, {Pass::kBlur, kLight, kHalf, 0},  {Pass::kCopy, kHalf, kOther, -1},
                           {Pass::kBlur, kHalf, kOther, 1},  {Pass::kCopy, kOther, kHalf, -1}, {Pass::kBlur, kOther, kHalf, 2},
                           {Pass::kCopy, kHalf, kOther, -1}, {Pass::kBlur, kHalf, kOther, 3},  {Pass::kAdd, kOther, kPicture, 4}};
constexpr int kConstants = 5;
constexpr VkDeviceSize kStride = 256;
struct Glow {  // tests/shaders/glow_regions_pass.frag's
    std::uint32_t taps[kTapWords];
    std::uint32_t filter[8];
    float scale[4];
};
static_assert(sizeof(Glow) == kStride);
struct Case {
    std::string name;
    int size[kImages][2]{};
    std::vector<Image> lights;    // the first image, a frame each
    std::vector<Image> pictures;  // the picture before the glow
    float spread = 3.0f, scale[2] = {5.0f, 3.0f};
    bool opaque = true;  // the picture's alpha is 1 all over
    int ground = 0;      // the first image's where nothing shines
    Target t[kWays][kImages];
    Buffer in, constants, out, regions;
    VkDeviceSize in_bytes = 0, out_bytes = 0;
    VkDescriptorSet reads[kWays][kImages]{}, sorted{};
    std::uint64_t want[kFrames]{};
    int by_regions[kFrames]{}, alphas = 0;
};
VkDeviceSize bytes_of(const Case& c, int image) { return 4ull * static_cast<VkDeviceSize>(c.size[image][0] * c.size[image][1]); }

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
        if (g_physical || props.apiVersion < VK_API_VERSION_1_3) continue;
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(p, &f);
        if (!f.features.multiViewport || !v12.shaderOutputViewportIndex || props.limits.maxViewports < kViewports) continue;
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
    v12.shaderOutputViewportIndex = VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.multiViewport = VK_TRUE;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &v12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qi;
    dci.pEnabledFeatures = &features;
    if (vkCreateDevice(g_physical, &dci, nullptr, &g_device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(g_device, g_family, 0, &g_queue);
    return true;
}
}  // namespace

int main() {
    if (!init()) {
        std::puts("SKIP: no Vulkan 1.3 device with a graphics queue and sixteen viewports");
        return 77;
    }
    std::vector<std::unique_ptr<Case>> cases;
    std::mt19937 r(7);
    const auto next_seed = [&r] { return static_cast<std::uint32_t>(r()); };
    const auto add = [&](std::string name, int w, int h, int part, float spread, int lights) {
        auto c = std::make_unique<Case>();
        c->name = std::move(name);
        c->spread = spread;
        for (int k = 0; k < kImages; ++k) {
            const bool half = k == kHalf || k == kOther;
            c->size[k][0] = half ? std::max(1, w / part) : w;
            c->size[k][1] = half ? std::max(1, h / part) : h;
        }
        c->opaque = cases.size() % 2 == 0;
        c->ground = static_cast<int>(cases.size() / 2 % 2);
        c->name += ", a ground of alpha " + std::to_string(c->ground);
        for (int f = 0; f < kFrames; ++f) {
            c->lights.push_back(shining(w, h, lights, next_seed(), c->ground));
            c->pictures.push_back(shining(w, h, 200, next_seed(), 1));
            if (c->opaque) continue;
            for (Texel& t : c->pictures.back().t) t[3] = static_cast<std::uint8_t>(r());
        }
        cases.push_back(std::move(c));
    };
    for (const auto& s : {std::array<int, 2>{40, 24}, {51, 67}, {64, 64}, {131, 77}, {257, 300}, {640, 360}, {853, 480}}) {
        for (const int part : {1, 2, 3}) {
            for (const int lights : {0, 1, 5}) {
                const std::string name = std::to_string(s[0]) + "x" + std::to_string(s[1]) + ", a " + std::to_string(part) + "th, " + std::to_string(lights) + " lights";
                add(name, s[0], s[1], part, 1.0f + static_cast<float>(r() % 50) / 10.0f, lights);
            }
        }
    }
    add("1280x800", 1280, 800, 2, 7.5f, 6);
    add("3440x1440", 3440, 1440, 2, 13.5f, 4);
    for (int corner = 0; corner < 4; ++corner) {  // one texel, one step from black, at a corner
        add("a corner's texel " + std::to_string(corner), 517, 283, 2, 4.0f, 0);
        for (Image& a : cases.back()->lights) a.at(corner & 1 ? a.w - 1 : 0, corner & 2 ? a.h - 1 : 0)[static_cast<std::size_t>(corner % 3)] = 1;
    }
    // Texels black in colour with another alpha than the ground's are not black.
    for (int n = 0; n < 4; ++n) {
        add("an alpha", 300, 200, 2, 3.0f, 0);
        for (Image& a : cases.back()->lights) a.at(200, 100)[3] = cases.back()->ground ? 254 : 1;
    }

    const VkDescriptorSetLayoutBinding sort_binds[2] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding vertex_binds[1] = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding pixel_binds[3] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                         {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                                         {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const auto set_layout = [](const VkDescriptorSetLayoutBinding* b, std::uint32_t n) {
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = n;
        ci.pBindings = b;
        VkDescriptorSetLayout l{};
        VK(vkCreateDescriptorSetLayout(g_device, &ci, nullptr, &l));
        return l;
    };
    const VkDescriptorSetLayout sort_set = set_layout(sort_binds, 2), vertex_set = set_layout(vertex_binds, 1), pixel_set = set_layout(pixel_binds, 3);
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

    const VkShaderModule sort_module = module_of(k_glow_regions_spv, sizeof(k_glow_regions_spv));
    const VkShaderModule regions_module = module_of(k_glow_regions_vert_spv, sizeof(k_glow_regions_vert_spv));
    const VkShaderModule quad_module = module_of(k_glow_regions_quad_vert_spv, sizeof(k_glow_regions_quad_vert_spv));
    const VkShaderModule pass_module = module_of(k_glow_regions_pass_frag_spv, sizeof(k_glow_regions_pass_frag_spv));
    const VkShaderModule alpha_module = module_of(k_glow_regions_alpha_frag_spv, sizeof(k_glow_regions_alpha_frag_spv));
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
    // The game's blending: a blur lays its colour over by its alpha, the addition adds its own; both leave their alpha.
    // `alpha`: the addition's second draw, the picture's alpha alone in the regions it leaves out.
    const auto draw_pipeline = [&](bool by_regions, Pass::Kind kind, bool alpha) {
        VkPipelineShaderStageCreateInfo stages[2] = {stage_of(VK_SHADER_STAGE_VERTEX_BIT, by_regions ? regions_module : quad_module),
                                                     stage_of(VK_SHADER_STAGE_FRAGMENT_BIT, alpha ? alpha_module : pass_module)};
        const VkBool32 rest = VK_TRUE;
        const VkSpecializationMapEntry rest_entry{0, 0, sizeof(rest)};
        const VkSpecializationInfo rest_spec{1, &rest_entry, sizeof(rest), &rest};
        if (alpha) stages[0].pSpecializationInfo = &rest_spec;
        const int value = kind - Pass::kCopy;
        const VkSpecializationMapEntry entry{0, 0, sizeof(value)};
        const VkSpecializationInfo spec{1, &entry, sizeof(value), &value};
        if (!alpha) stages[1].pSpecializationInfo = &spec;
        const VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = by_regions ? kViewports : 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable = kind != Pass::kCopy;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blend.dstColorBlendFactor = kind == Pass::kAdd ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.colorWriteMask = 0xf;
        if (alpha) {
            blend = {};
            blend.colorWriteMask = VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &kFormat;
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
    VkPipeline pipelines[2][3];
    for (int k = 0; k < 3; ++k) {
        for (const bool by_regions : {false, true}) pipelines[by_regions][k] = draw_pipeline(by_regions, static_cast<Pass::Kind>(Pass::kCopy + k), false);
    }
    const VkPipeline alpha_pipeline = draw_pipeline(true, Pass::kAdd, true);

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler{};
    VK(vkCreateSampler(g_device, &sci, nullptr, &sampler));

    // The one buffer of regions, and a draw's parameters (gcn::StageParams: its address in the second eight bytes).
    Buffer regions_buffer = make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    Buffer every_region = make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, true);
    std::memset(every_region.map, 0xff, 16);
    Buffer params = make_buffer(2 * kStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    std::memset(params.map, 0, 2 * kStride);
    std::memcpy(params.map + 8, &regions_buffer.address, 8);
    std::memcpy(params.map + kStride + 8, &every_region.address, 8);

    const auto n = static_cast<std::uint32_t>(cases.size());
    constexpr std::uint32_t kReads = kWays * kImages;
    const VkDescriptorPoolSize sizes[5] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, (kReads + 1) * n}, {VK_DESCRIPTOR_TYPE_SAMPLER, kReads * n}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kReads * n}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = (kReads + 1) * n + 2;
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
    const VkDescriptorSet vertex[2] = {set_of(vertex_set), set_of(vertex_set)};  // the regions found, every region
    for (int k = 0; k < 2; ++k) {
        const VkDescriptorBufferInfo params_info{params.buffer, kStride * static_cast<VkDeviceSize>(k), kStride};
        write(vertex[k], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &params_info);
    }

    for (auto& cp : cases) {
        Case& c = *cp;
        for (auto& way : c.t) {
            for (int k = 0; k < kImages; ++k) way[k] = make_target(c.size[k][0], c.size[k][1]);
        }
        // In: a frame's first image and its picture, then what the two half images hold at first. Out: every image of both ways, a frame each.
        c.in_bytes = kFrames * (bytes_of(c, kLight) + bytes_of(c, kPicture)) + bytes_of(c, kHalf) + bytes_of(c, kOther);
        c.in = make_buffer(c.in_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        std::uint8_t* to = c.in.map;
        for (int f = 0; f < kFrames; ++f) {
            for (const Image* i : {&c.lights[static_cast<std::size_t>(f)], &c.pictures[static_cast<std::size_t>(f)]}) {
                std::memcpy(to, i->t.data(), i->t.size() * 4);
                to += i->t.size() * 4;
            }
        }
        for (; to < c.in.map + c.in_bytes; ++to) *to = static_cast<std::uint8_t>(r());
        for (int k = 0; k < kImages; ++k) c.out_bytes += bytes_of(c, k);
        c.out = make_buffer(kFrames * kWays * c.out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        c.regions = make_buffer(kFrames * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        std::memset(c.regions.map, 0xff, kFrames * 8);
        c.constants = make_buffer(kConstants * kStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
        for (const Step& s : kSteps) {
            if (s.constants < 0) continue;
            const Constants k = constants(s.constants, c.spread, c.size[s.from][0], c.size[s.from][1]);
            Glow g{};
            std::memcpy(g.taps, k.taps.data(), sizeof(g.taps));
            std::memcpy(g.filter, k.filter.data(), sizeof(g.filter));
            std::memcpy(g.scale, c.scale, sizeof(c.scale));
            std::memcpy(c.constants.map + kStride * static_cast<VkDeviceSize>(s.constants), &g, sizeof(g));
        }
        const VkDescriptorImageInfo si{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        const VkDescriptorBufferInfo ci{c.constants.buffer, 0, kStride};
        for (int way = 0; way < kWays; ++way) {
            for (int k = 0; k < kImages; ++k) {
                const VkDescriptorImageInfo ii{VK_NULL_HANDLE, c.t[way][k].view, VK_IMAGE_LAYOUT_GENERAL};
                c.reads[way][k] = set_of(pixel_set);
                write(c.reads[way][k], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr);
                write(c.reads[way][k], 1, VK_DESCRIPTOR_TYPE_SAMPLER, &si, nullptr);
                write(c.reads[way][k], 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &ci);
            }
        }
        const VkDescriptorImageInfo ii{VK_NULL_HANDLE, c.t[0][kLight].view, VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorBufferInfo bi{regions_buffer.buffer, 0, VK_WHOLE_SIZE};
        c.sorted = set_of(sort_set);
        write(c.sorted, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii, nullptr);
        write(c.sorted, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi);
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
    const auto draw = [&](Case& c, int way, const Step& s, bool by_regions, bool alpha) {
        const auto w = static_cast<std::uint32_t>(c.size[s.to][0]), h = static_cast<std::uint32_t>(c.size[s.to][1]);
        const bool every = !by_regions && g_software && s.kind != Pass::kCopy;
        VkRenderingAttachmentInfo ai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ai.imageView = c.t[way][s.to].view;
        ai.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = {w, h};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ai;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[by_regions || every][s.kind - Pass::kCopy]);
        const VkDescriptorSet sets[2] = {vertex[every], c.reads[way][s.from]};
        const std::uint32_t offset = s.constants < 0 ? 0 : static_cast<std::uint32_t>(kStride) * static_cast<std::uint32_t>(s.constants);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_layout, 0, 2, sets, 1, &offset);
        VkViewport vp[kViewports];
        for (VkViewport& v : vp) v = {0, static_cast<float>(h), static_cast<float>(w), -static_cast<float>(h), 0, 1};
        if (by_regions || every) {
            vkCmdSetViewport(cmd, 0, kViewports, vp);
            for (std::uint32_t d = 0; d < (alpha ? 2 : 1) * kDraws; ++d) {
                if (d == kDraws) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, alpha_pipeline);
                VkRect2D sc[kViewports];
                for (std::uint32_t k = 0; k < kViewports; ++k) {
                    const std::uint32_t region = d % kDraws * kViewports + k, x = region % kSide, y = region / kSide;
                    sc[k].offset = {static_cast<std::int32_t>(edge(x, w)), static_cast<std::int32_t>(edge(y, h))};
                    sc[k].extent = {edge(x + 1, w) - edge(x, w), edge(y + 1, h) - edge(y, h)};
                }
                vkCmdSetScissor(cmd, 0, kViewports, sc);
                vkCmdDraw(cmd, 4, kViewports, 4 * (d % kDraws), 0);
            }
        } else {
            const VkRect2D sc{{0, 0}, {w, h}};
            vkCmdSetViewport(cmd, 0, 1, vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdDraw(cmd, 4, 1, 0, 0);
        }
        vkCmdEndRendering(cmd);
        barrier(VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    };
    const auto upload = [&](Case& c, int image, VkDeviceSize from) {
        for (auto& way : c.t) {
            VkBufferImageCopy copy{};
            copy.bufferOffset = from;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {static_cast<std::uint32_t>(c.size[image][0]), static_cast<std::uint32_t>(c.size[image][1]), 1};
            vkCmdCopyBufferToImage(cmd, c.in.buffer, way[image].image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        }
    };
    Chain chain;
    std::uint64_t first_name = 1;
    for (auto& cp : cases) {
        Case& c = *cp;
        std::vector<VkImageMemoryBarrier> ib;
        for (auto& way : c.t) {
            for (Target& t : way) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = t.image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ib.push_back(b);
            }
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, static_cast<std::uint32_t>(ib.size()), ib.data());
        const VkDeviceSize frame_bytes = bytes_of(c, kLight) + bytes_of(c, kPicture);
        upload(c, kHalf, kFrames * frame_bytes);
        upload(c, kOther, kFrames * frame_bytes + bytes_of(c, kHalf));
        for (int f = 0; f < kFrames; ++f) {
            upload(c, kLight, static_cast<VkDeviceSize>(f) * frame_bytes);
            upload(c, kPicture, static_cast<VkDeviceSize>(f) * frame_bytes + bytes_of(c, kLight));
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
            Pass opaque;  // the pass that drew the picture: with alpha 1, or not known to be
            opaque.kind = Pass::kOpaque;
            opaque.plain = c.opaque;
            opaque.to = first_name + kPicture;
            chain.next(opaque, false);
            Pass light;  // the scene's glow, taken into the first image
            light.plain = true;
            light.eight = false;
            light.with_alpha = !c.ground;
            light.to = first_name + kLight;
            light.from_w = light.to_w = static_cast<std::uint32_t>(c.size[kLight][0]);
            light.from_h = light.to_h = static_cast<std::uint32_t>(c.size[kLight][1]);
            chain.next(light, true);
            for (const Step& s : kSteps) {
                Pass p;
                p.kind = s.kind;
                p.from = first_name + static_cast<std::uint64_t>(s.from);
                p.to = first_name + static_cast<std::uint64_t>(s.to);
                p.from_w = static_cast<std::uint32_t>(c.size[s.from][0]);
                p.from_h = static_cast<std::uint32_t>(c.size[s.from][1]);
                p.to_w = static_cast<std::uint32_t>(c.size[s.to][0]);
                p.to_h = static_cast<std::uint32_t>(c.size[s.to][1]);
                p.plain = true;
                if (s.constants >= 0) {
                    const Constants k = constants(s.constants, c.spread, c.size[s.from][0], c.size[s.from][1]);
                    const Taps t = taps_of(k.taps.data(), k.filter.data());
                    p.x = t.x;
                    p.y = t.y;
                    for (const int g : {0, 1}) p.keeps[g] = s.kind == Pass::kAdd ? adds_nothing(c.scale[0]) : alpha_stays(t, c.scale[1], g);
                    p.plain = t.known && (p.keeps[0] || p.keeps[1]);
                }
                const Chain::Answer a = chain.next(p, true);
                if (a.sort) {
                    // (host/glow_regions.cpp's barriers: the regions once the draws before have read them, none, the sort, the draws after.)
                    barrier(VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                    const std::uint32_t none[2] = {};
                    vkCmdUpdateBuffer(cmd, regions_buffer.buffer, 0, sizeof(none), none);
                    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                    const Sort push = sort_of(p.from_w, p.from_h, a.reach, a.ground);
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sort_layout, 0, 1, &c.sorted, 0, nullptr);
                    vkCmdPushConstants(cmd, sort_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
                    vkCmdDispatch(cmd, groups(p.from_w), groups(p.from_h), 1);
                    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
                    const VkBufferCopy words{0, static_cast<VkDeviceSize>(f) * 8, 8};
                    vkCmdCopyBuffer(cmd, regions_buffer.buffer, c.regions.buffer, 1, &words);
                    c.want[f] = regions(c.lights[static_cast<std::size_t>(f)], a.reach, c.ground);
                }
                const bool by_regions = s.constants >= 0 && a.why == kByRegions;
                c.by_regions[f] += by_regions;
                c.alphas += by_regions && a.alpha;
                draw(c, 0, s, by_regions, a.alpha);
                draw(c, 1, s, false, false);
            }
            VkDeviceSize to = static_cast<VkDeviceSize>(f) * kWays * c.out_bytes;
            for (auto& way : c.t) {
                for (int k = 0; k < kImages; ++k) {
                    VkBufferImageCopy copy{};
                    copy.bufferOffset = to;
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {static_cast<std::uint32_t>(c.size[k][0]), static_cast<std::uint32_t>(c.size[k][1]), 1};
                    vkCmdCopyImageToBuffer(cmd, way[k].image, VK_IMAGE_LAYOUT_GENERAL, c.out.buffer, 1, &copy);
                    to += bytes_of(c, k);
                }
            }
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        first_name += kImages;
    }
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    VK(vkQueueSubmit(g_queue, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(g_queue));

    int failed = 0;
    std::uint64_t left_out = 0, all = 0;
    static const char* const kNames[kImages] = {"the first image", "a half", "the other half", "the picture"};
    for (auto& cp : cases) {
        Case& c = *cp;
        std::string wrong;
        if (c.by_regions[0]) wrong += " a pass of the first frame by regions";
        if (c.by_regions[1] != kConstants) wrong += " only " + std::to_string(c.by_regions[1]) + " passes of the second frame by regions";
        if (c.alphas != !c.opaque) wrong += " the picture's alpha written " + std::to_string(c.alphas) + " times";
        std::uint64_t found = 0;
        std::memcpy(&found, c.regions.map + 8, 8);
        if (found != c.want[1]) {
            char b[96];
            std::snprintf(b, sizeof(b), " regions %016llx, wanted %016llx", static_cast<unsigned long long>(found), static_cast<unsigned long long>(c.want[1]));
            wrong += b;
        }
        left_out += static_cast<std::uint64_t>(64 - __builtin_popcountll(found));
        all += 64;
        for (int f = 0; f < kFrames; ++f) {
            const std::uint8_t* a = c.out.map + static_cast<VkDeviceSize>(f) * kWays * c.out_bytes;
            for (int k = 0; k < kImages; ++k) {
                const auto texels = static_cast<std::size_t>(bytes_of(c, k) / 4);
                std::size_t differ = 0;
                std::string first;
                for (std::size_t t = 0; t < texels; ++t) {
                    const std::uint8_t *one = a + 4 * t, *whole = one + c.out_bytes;
                    if (std::memcmp(one, whole, 4) == 0) continue;
                    if (differ++ >= 4) continue;
                    const int x = static_cast<int>(t) % c.size[k][0], y = static_cast<int>(t) / c.size[k][0];
                    char b[128];
                    std::snprintf(b, sizeof(b), " (%d, %d) in region %u: %d %d %d %d, whole %d %d %d %d;", x, y, region_of(x, y, c.size[k][0], c.size[k][1]), one[0], one[1],
                                  one[2], one[3], whole[0], whole[1], whole[2], whole[3]);
                    first += b;
                }
                if (differ) wrong += " " + std::to_string(differ) + " texels of " + kNames[k] + " in frame " + std::to_string(f) + first;
                a += bytes_of(c, k);
            }
        }
        if (!wrong.empty()) {
            ++failed;
            std::printf("FAIL %s:%s\n", c.name.c_str(), wrong.c_str());
        }
    }
    std::printf("glow regions: %zu cases, %d failed; %llu of %llu regions left out\n", cases.size(), failed, static_cast<unsigned long long>(left_out),
                static_cast<unsigned long long>(all));
    if (left_out * 4 < all) {
        std::puts("FAIL: hardly a region was left out: nothing was checked");
        ++failed;
    }

    for (auto& cp : cases) {
        for (auto& way : cp->t) {
            for (Target& t : way) free_target(t);
        }
        for (Buffer* b : {&cp->in, &cp->constants, &cp->out, &cp->regions}) free_buffer(*b);
    }
    for (Buffer* b : {&regions_buffer, &every_region, &params}) free_buffer(*b);
    vkDestroyCommandPool(g_device, commands, nullptr);
    vkDestroyDescriptorPool(g_device, pool, nullptr);
    vkDestroySampler(g_device, sampler, nullptr);
    vkDestroyPipeline(g_device, sort_pipeline, nullptr);
    for (auto& way : pipelines) {
        for (VkPipeline p : way) vkDestroyPipeline(g_device, p, nullptr);
    }
    vkDestroyPipeline(g_device, alpha_pipeline, nullptr);
    for (VkShaderModule m : {sort_module, regions_module, quad_module, pass_module, alpha_module}) vkDestroyShaderModule(g_device, m, nullptr);
    for (VkPipelineLayout l : {sort_layout, draw_layout}) vkDestroyPipelineLayout(g_device, l, nullptr);
    for (VkDescriptorSetLayout l : {sort_set, vertex_set, pixel_set}) vkDestroyDescriptorSetLayout(g_device, l, nullptr);
    vkDestroyDevice(g_device, nullptr);
    vkDestroyInstance(g_instance, nullptr);
    return failed ? 1 : 0;
}
