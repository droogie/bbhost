#include "host/front_compare.h"

#include "host/gpu_internal.h"
#include "host/shaders/frontcompare.spv.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace gpu::front_compare {

namespace {
constexpr std::uint32_t kDepth = 8, kStencil = 9, kParts = 10;  // the shader's targets; before them the colours

struct Texel {
    std::uint32_t at, real[4], again[4];
};
struct Result {  // the shader's
    std::uint32_t differ[kParts], first[kParts], done, listed;
    Texel list[48];
};
constexpr VkDeviceSize kResultBytes = 2048;  // a slot's, at an offset any device takes
static_assert(sizeof(Result) <= kResultBytes);

struct Image {
    VkImage image = VK_NULL_HANDLE;
    ImageMemory memory;
    VkImageView view = VK_NULL_HANDLE;  // its attachment's
    VkFormat format = VK_FORMAT_UNDEFINED;
};
}  // namespace

struct Job {
    bool waiting = false;  // its result is still to be read, once the submission `serial` has run
    std::uint64_t serial = 0;
    VkExtent2D extent{};
    VkImage real[9] = {}, again[9] = {};
    VkImageView into[9] = {};
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_GENERAL;  // of both, while they are drawn into
    VkDescriptorSet set = VK_NULL_HANDLE;
};

namespace {
// All under g.mu but what a Job says, which the replay reads: a slot's is written once its submission before has run.
Job g_jobs[kSlots];
VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;
DevBuffer g_results;  // a Result a slot, host-visible
int g_ready = -1;

// The second pass's images, made again when the first's change.
Image g_images[9];
VkExtent2D g_extent{};
VkImageView g_depth_only = VK_NULL_HANDLE, g_stencil_only = VK_NULL_HANDLE;  // the depth image's, to be read

std::uint64_t g_compared = 0, g_differing = 0, g_not = 0, g_lost = 0, g_logged = 0, g_valued = 0;
std::uint64_t g_texels[kParts] = {};

bool make_pipeline() {
    const VkDescriptorSetLayoutBinding binds[5] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 9, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 9, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 5;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_set_layout) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_set_layout;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_frontcompare_spv);
    smi.pCode = k_frontcompare_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = g_layout;
    const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &g_pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    if (!ok) return false;
    MemOwner own_mem("depth first compare");
    return create_dev_buffer(g_results, kSlots * kResultBytes, true) && g_results.map;
}

Result& result_of(int slot) { return *reinterpret_cast<Result*>(static_cast<std::uint8_t*>(g_results.map) + slot * kResultBytes); }

VkImageView view_of(VkImage image, VkFormat format, VkImageAspectFlags aspects) {
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {aspects, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    return vkCreateImageView(g.device, &vci, nullptr, &v) == VK_SUCCESS ? v : VK_NULL_HANDLE;
}

void drop(Image& i) {
    if (i.view) defer_destroy_private_view(i.view);
    if (i.image) defer_destroy_image(i.image, i.memory);
    i = Image{};
}

bool make_image(Image& i, VkFormat format, bool depth) {
    i.format = format;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {g_extent.width, g_extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &i.image) != VK_SUCCESS) {
        i.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, i.image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    MemOwner own_mem("depth first compare");
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &i.memory.memory) != VK_SUCCESS) return false;
    i.memory.size = req.size;
    if (vkBindImageMemory(g.device, i.image, i.memory.memory, 0) != VK_SUCCESS) return false;
    i.view = view_of(i.image, format, depth ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
    return i.view != VK_NULL_HANDLE;
}

// The second pass's images as this one's are.
bool images_for(RtImage* const colour[8], const RtImage& depth, VkExtent2D extent) {
    const auto format_of = [&](int k) { return k == static_cast<int>(kDepth) ? depth.format : colour[k] ? colour[k]->format : VK_FORMAT_UNDEFINED; };
    bool same = extent.width == g_extent.width && extent.height == g_extent.height;
    for (int k = 0; k < 9; ++k) same = same && g_images[k].format == format_of(k) && (g_images[k].view || !g_images[k].format);
    if (same) return g_depth_only && g_stencil_only;
    for (Image& i : g_images) drop(i);
    if (g_depth_only) defer_destroy_private_view(g_depth_only);
    if (g_stencil_only) defer_destroy_private_view(g_stencil_only);
    g_depth_only = g_stencil_only = VK_NULL_HANDLE;
    g_extent = extent;
    for (int k = 0; k < 9; ++k) {
        if (format_of(k) && !make_image(g_images[k], format_of(k), k == static_cast<int>(kDepth))) return false;
    }
    g_depth_only = view_of(g_images[kDepth].image, depth.format, VK_IMAGE_ASPECT_DEPTH_BIT);
    g_stencil_only = view_of(g_images[kDepth].image, depth.format, VK_IMAGE_ASPECT_STENCIL_BIT);
    return g_depth_only && g_stencil_only;
}

void part_name(char (&to)[32], std::uint32_t part) {
    std::snprintf(to, sizeof(to), part == kDepth ? "the depth" : part == kStencil ? "the stencil" : "target %u", part);
}

// Some of the values that differ: as they stand after the pass with its walls first, and as it comes.
void log_values(const Result& r) {
    std::string line;
    const std::uint32_t n = std::min<std::uint32_t>(r.listed, static_cast<std::uint32_t>(std::size(r.list)));
    for (std::uint32_t i = 0; i < n; ++i) {
        const Texel& t = r.list[i];
        const std::uint32_t part = t.at >> 28;
        char name[32], b[256];
        part_name(name, part);
        float is[4], was[4];
        std::memcpy(is, t.real, sizeof(is));
        std::memcpy(was, t.again, sizeof(was));
        if (part == kStencil) {
            std::snprintf(b, sizeof(b), "%s at %u,%u: %u, not %u", name, t.at & 0x3fff, t.at >> 14 & 0x3fff, t.real[0], t.again[0]);
        } else {
            std::snprintf(b, sizeof(b), "%s at %u,%u: %.9g %.9g %.9g %.9g, not %.9g %.9g %.9g %.9g", name, t.at & 0x3fff, t.at >> 14 & 0x3fff,
                          static_cast<double>(is[0]), static_cast<double>(is[1]), static_cast<double>(is[2]), static_cast<double>(is[3]),
                          static_cast<double>(was[0]), static_cast<double>(was[1]), static_cast<double>(was[2]), static_cast<double>(was[3]));
        }
        line += (line.empty() ? "" : "; ") + std::string(b);
        if (line.size() > 700 || i + 1 == n) {
            host_log("render:   %s", line.c_str());
            line.clear();
        }
    }
}

void harvest_locked() {
    if (g_ready != 1) return;
    for (int slot = 0; slot < kSlots; ++slot) {
        Job& j = g_jobs[slot];
        if (!j.waiting || j.serial >= g.completed_submits) continue;
        j.waiting = false;
        const Result& r = result_of(slot);
        if (!r.done) {
            ++g_lost;
            continue;
        }
        ++g_compared;
        bool differs = false;
        for (std::uint32_t k = 0; k < kParts; ++k) {
            if (!r.differ[k]) continue;
            differs = true;
            g_texels[k] += r.differ[k];
            if (g_logged++ < 24) {
                char name[32];
                part_name(name, k);
                host_log("render: the main geometry pass with its walls first differs from the same as it comes, in %s: %u of %ux%u pixels, the first at "
                         "%u,%u (compare %llu, flip %llu)",
                         name, r.differ[k], j.extent.width, j.extent.height, r.first[k] & 0xffff, r.first[k] >> 16,
                         static_cast<unsigned long long>(g_compared), static_cast<unsigned long long>(hle_video_flip_count()));
            }
        }
        if (differs && g_valued++ < 8) log_values(r);
        g_differing += differs;
    }
}

VkImageMemoryBarrier moved(VkImage image, VkImageAspectFlags aspects, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspects, 0, 1, 0, 1};
    return b;
}
// Everything before it, for everything behind it: there are three a frame, in a check.
void barrier(VkCommandBuffer cmd, const VkImageMemoryBarrier* images, std::uint32_t n) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, n, images);
}
constexpr VkImageAspectFlags kBoth = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
}  // namespace

Job* job_locked(RtImage* const colour[8], const RtImage& depth, const VkRenderingInfo& ri) {
    if (g_ready < 0) {
        g_ready = make_pipeline() ? 1 : 0;
        if (!g_ready) host_log("render: BBHOST_DEPTH_FIRST=compare: no pipeline or buffer for it; nothing is compared");
    }
    harvest_locked();
    Job& j = g_jobs[g.slot];
    bool fits = g_ready == 1 && !j.waiting && depth.layers == 1 && ri.pDepthAttachment && ri.pStencilAttachment && ri.layerCount == 1;
    for (int k = 0; k < 8; ++k) fits = fits && (!colour[k] || (colour[k]->layers == 1 && copy_compare_comparable(colour[k]->format)));
    fits = fits && images_for(colour, depth, ri.renderArea.extent);
    const VkDescriptorSet set = fits ? alloc_set_locked(g_set_layout) : VK_NULL_HANDLE;
    const VkImageView depth_only = set ? view_of(depth.image, depth.format, VK_IMAGE_ASPECT_DEPTH_BIT) : VK_NULL_HANDLE;
    const VkImageView stencil_only = set ? view_of(depth.image, depth.format, VK_IMAGE_ASPECT_STENCIL_BIT) : VK_NULL_HANDLE;
    // (Gone once this recording has run.)
    if (depth_only) defer_destroy_private_view(depth_only);
    if (stencil_only) defer_destroy_private_view(stencil_only);
    if (!depth_only || !stencil_only) {
        ++g_not;
        return nullptr;
    }
    j.extent = ri.renderArea.extent;
    j.depth_layout = ri.pDepthAttachment->imageLayout;
    const VkImageLayout read = j.depth_layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkDescriptorImageInfo real[9], again[9];
    for (int k = 0; k < 9; ++k) {
        const bool here = k < 8 && colour[k];
        j.real[k] = here ? colour[k]->image : k == static_cast<int>(kDepth) ? depth.image : VK_NULL_HANDLE;
        j.again[k] = g_images[k].image;
        j.into[k] = g_images[k].view;
        real[k] = here ? VkDescriptorImageInfo{VK_NULL_HANDLE, ri.pColorAttachments[k].imageView, VK_IMAGE_LAYOUT_GENERAL}
                       : VkDescriptorImageInfo{VK_NULL_HANDLE, depth_only, read};
        again[k] = here ? VkDescriptorImageInfo{VK_NULL_HANDLE, g_images[k].view, VK_IMAGE_LAYOUT_GENERAL}
                        : VkDescriptorImageInfo{VK_NULL_HANDLE, k == static_cast<int>(kDepth) ? g_depth_only : depth_only, read};
    }
    const VkDescriptorImageInfo real_stencil{VK_NULL_HANDLE, stencil_only, read}, again_stencil{VK_NULL_HANDLE, g_stencil_only, read};
    const VkDescriptorBufferInfo result{g_results.buffer, g.slot * kResultBytes, sizeof(Result)};
    VkWriteDescriptorSet w[5] = {};
    for (std::uint32_t k = 0; k < 5; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = k;
        w[k].descriptorCount = k < 2 ? 9 : 1;
        w[k].descriptorType = k < 4 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    w[0].pImageInfo = real;
    w[1].pImageInfo = again;
    w[2].pImageInfo = &real_stencil;
    w[3].pImageInfo = &again_stencil;
    w[4].pBufferInfo = &result;
    vkUpdateDescriptorSets(g.device, 5, w, 0, nullptr);
    j.set = set;
    Result& r = result_of(g.slot);
    std::memset(&r, 0, sizeof(r));
    std::fill(std::begin(r.first), std::end(r.first), ~0u);
    j.serial = g.flushes;
    j.waiting = true;
    return &j;
}

void begin(VkCommandBuffer cmd, const Job& job, const VkRenderingInfo& ri) {
    const bool depth_loaded =
        ri.pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || ri.pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
    const auto loaded = [&](std::uint32_t k) {
        return k == kDepth ? depth_loaded : k < ri.colorAttachmentCount && job.real[k] && ri.pColorAttachments[k].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
    };
    const bool general = job.depth_layout == VK_IMAGE_LAYOUT_GENERAL;
    const VkImageLayout from = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout to = general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    // What the pass loads is copied; the rest it clears.
    VkImageMemoryBarrier b[10];
    std::uint32_t n = 0;
    for (std::uint32_t k = 0; k < kDepth; ++k) {
        if (job.again[k]) b[n++] = moved(job.again[k], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    }
    b[n++] = moved(job.again[kDepth], kBoth, VK_IMAGE_LAYOUT_UNDEFINED, depth_loaded ? to : job.depth_layout);
    if (depth_loaded && !general) b[n++] = moved(job.real[kDepth], kBoth, job.depth_layout, from);
    barrier(cmd, b, n);
    for (std::uint32_t k = 0; k <= kDepth; ++k) {
        if (!loaded(k)) continue;
        VkImageCopy c{};
        c.srcSubresource = c.dstSubresource = {k == kDepth ? kBoth : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT}, 0, 0, 1};
        c.extent = {job.extent.width, job.extent.height, 1};
        vkCmdCopyImage(cmd, job.real[k], k == kDepth ? from : VK_IMAGE_LAYOUT_GENERAL, job.again[k], k == kDepth ? to : VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    }
    n = 0;
    if (depth_loaded && !general) {
        b[n++] = moved(job.again[kDepth], kBoth, to, job.depth_layout);
        b[n++] = moved(job.real[kDepth], kBoth, from, job.depth_layout);
    }
    barrier(cmd, b, n);
    VkRenderingAttachmentInfo colours[8], depth = *ri.pDepthAttachment, stencil = *ri.pStencilAttachment;
    for (std::uint32_t k = 0; k < ri.colorAttachmentCount && k < 8; ++k) {
        colours[k] = ri.pColorAttachments[k];
        if (colours[k].imageView) colours[k].imageView = job.into[k];
    }
    depth.imageView = stencil.imageView = job.into[kDepth];
    VkRenderingInfo own = ri;
    own.pColorAttachments = colours;
    own.pDepthAttachment = &depth;
    own.pStencilAttachment = &stencil;
    vkCmdBeginRendering(cmd, &own);
}

void compare(VkCommandBuffer cmd, const Job& job) {
    const bool general = job.depth_layout == VK_IMAGE_LAYOUT_GENERAL;
    VkImageMemoryBarrier b[2] = {moved(job.real[kDepth], kBoth, job.depth_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                                 moved(job.again[kDepth], kBoth, job.depth_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)};
    barrier(cmd, b, general ? 0 : 2);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_layout, 0, 1, &job.set, 0, nullptr);
    vkCmdDispatch(cmd, (job.extent.width + 7) / 8, (job.extent.height + 7) / 8, 1);
    b[0] = moved(job.real[kDepth], kBoth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, job.depth_layout);
    barrier(cmd, b, general ? 0 : 1);
}

std::string report_locked() {
    harvest_locked();
    char b[256];
    std::snprintf(b, sizeof(b), "%llu compared with the pass as it comes, %llu differing; %llu begun and not compared, %llu not begun",
                  static_cast<unsigned long long>(g_compared), static_cast<unsigned long long>(g_differing), static_cast<unsigned long long>(g_lost),
                  static_cast<unsigned long long>(g_not));
    std::string out = b;
    for (std::uint32_t k = 0; k < kParts; ++k) {
        if (!g_texels[k]) continue;
        char name[32];
        part_name(name, k);
        std::snprintf(b, sizeof(b), "; %s in %llu pixels", name, static_cast<unsigned long long>(g_texels[k]));
        out += b;
    }
    return out;
}

}  // namespace gpu::front_compare
