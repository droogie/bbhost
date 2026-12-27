// BBHOST_GLOW_REGIONS: the glow drawn only where something glows (the rule and
// its proof: host/glow_regions.h). The draws themselves, and what they must hold
// for it, are render.cpp's (glow_pass_locked); here is the rest: the compute
// pass that finds the regions (shaders/glow_regions.comp), with its buffer; the
// vertex stage that draws them (shaders/glow_regions.vert); the pixel stage that
// writes the picture's alpha in the others (shaders/glow_regions_alpha.frag); the
// draw itself, a scissor a region; and the share of the screen they come to.
#include "host/gpu_internal.h"
#include "host/glow_regions.h"
#include "host/shaders/glow_regions.spv.h"
#include "host/shaders/glow_regions_alpha_frag.spv.h"
#include "host/shaders/glow_regions_vert.spv.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <mutex>
#include <string>

namespace gpu {
namespace {

constexpr VkDeviceSize kRegionBytes = glow_regions::kCount / 8;

// Made once, by the worker that builds the first pipeline for the regions
// (glow_regions_prepare); read-only from then on.
struct RegionPass {
    std::once_flag once;
    bool ready = false;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline sort = VK_NULL_HANDLE;
    VkShaderModule vertex = VK_NULL_HANDLE, alpha = VK_NULL_HANDLE;
    DevBuffer buffer;  // a bit a region, written again every frame
    DevBuffer counts;  // host-visible: the bits as each sort wrote them, for the share below
} g_region_pass;

// The regions drawn: counted with the diagnostics' switch (BBHOST_TOOLING=1) or
// in compare - the bits copied out behind each sort and read once its
// submission has run.
constexpr std::uint32_t kCountSlots = 256;
bool counting() { return host_tooling() || glow_regions_mode() == glow_regions::kCompare; }
struct CountPending {
    std::uint32_t slot;
    std::uint64_t serial;  // g.flushes of the recording the sort is in
};
std::deque<CountPending> g_count_pending;  // under g.mu, oldest first
std::uint32_t g_count_next = 0;
struct Share {
    std::uint64_t sorts = 0, drawn = 0, none = 0;
    std::uint32_t least = glow_regions::kCount, most = 0;
    void add(std::uint32_t regions) {
        ++sorts;
        drawn += regions;
        none += regions == 0;
        least = std::min(least, regions);
        most = std::max(most, regions);
    }
};
Share g_share_run, g_share_now, g_share_last;  // under g.mu: in the run, since the last report, and the last sort's alone

void harvest_counts_locked() {
    while (!g_count_pending.empty() && g_count_pending.front().serial < g.completed_submits) {
        const CountPending p = g_count_pending.front();
        g_count_pending.pop_front();
        const auto* const words = static_cast<const std::uint32_t*>(g_region_pass.counts.map) + 2 * p.slot;
        const auto n = static_cast<std::uint32_t>(__builtin_popcount(words[0]) + __builtin_popcount(words[1]));
        g_share_run.add(n);
        g_share_now.add(n);
        g_share_last = Share{};
        g_share_last.add(n);
    }
}

bool make_module(const std::uint32_t* words, std::size_t bytes, VkShaderModule& out) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = words;
    return vkCreateShaderModule(g.device, &ci, nullptr, &out) == VK_SUCCESS;
}

const char* make_region_pass() {
    if (!g.viewport_index) return "the device has no viewport chosen by a vertex";
    RegionPass& t = g_region_pass;
    const VkDescriptorSetLayoutBinding binds[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = static_cast<std::uint32_t>(std::size(binds));
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &t.set_layout) != VK_SUCCESS) return "its set layout was refused";
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(glow_regions::Sort)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &t.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &t.layout) != VK_SUCCESS) return "its pipeline layout was refused";
    VkShaderModule module = VK_NULL_HANDLE;
    if (!make_module(k_glow_regions_spv, sizeof(k_glow_regions_spv), module)) return "its shader was refused";
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = t.layout;
    const bool made = vkCreateComputePipelines(g.device, PipelineCacheUse().cache, 1, &ci, nullptr, &t.sort) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    if (!made) return "its pipeline was refused";
    if (!make_module(k_glow_regions_vert_spv, sizeof(k_glow_regions_vert_spv), t.vertex) ||
        !make_module(k_glow_regions_alpha_frag_spv, sizeof(k_glow_regions_alpha_frag_spv), t.alpha)) {
        return "a shader of its draws was refused";
    }
    MemOwner own_mem("glow regions");
    if (!create_dev_buffer(t.buffer, kRegionBytes, false)) return "its buffer was refused";
    if (counting() && !(create_dev_buffer(t.counts, kCountSlots * kRegionBytes, true) && t.counts.map)) return "its counts' buffer was refused";
    return nullptr;
}

}  // namespace

int glow_regions_mode() {
    static const int mode = glow_regions::mode_of(std::getenv("BBHOST_GLOW_REGIONS"));
    return mode;
}

bool glow_regions_prepare() {
    std::call_once(g_region_pass.once, [] {
        const char* const why = make_region_pass();
        g_region_pass.ready = !why;
        host_log("render: the glow by regions (BBHOST_GLOW_REGIONS): %s%s", why ? "not on this device, drawn whole: " : "its sort is ready", why ? why : "");
    });
    return g_region_pass.ready;
}

VkShaderModule glow_regions_vertex_stage() { return g_region_pass.vertex; }

VkShaderModule glow_regions_alpha_stage() { return g_region_pass.alpha; }

std::uint64_t glow_regions_address() { return g_region_pass.buffer.address; }

bool glow_regions_sort_locked(VkImageView light, std::uint32_t width, std::uint32_t height, const glow_regions::Reach& reach, int ground) {
    const RegionPass& t = g_region_pass;
    if (width > glow_regions::kMostSize || height > glow_regions::kMostSize) return false;
    const VkDescriptorSet set = alloc_set_locked(t.set_layout);
    if (!set) return false;
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, light, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorBufferInfo regions{t.buffer.buffer, 0, kRegionBytes};
    VkWriteDescriptorSet w[2] = {};
    for (std::uint32_t k = 0; k < 2; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = k;
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &image;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &regions;
    vkUpdateDescriptorSets(g.device, 2, w, 0, nullptr);

    glow_regions::Sort sort = glow_regions::sort_of(width, height, reach, ground);
    // BBHOST_GLOW_REGIONS_MUTANT=1 (checks): the sort takes each light to go nowhere - what compare must catch.
    static const bool mutant = [] {
        const char* e = std::getenv("BBHOST_GLOW_REGIONS_MUTANT");
        return e && e[0] == '1';
    }();
    if (mutant) sort.reach_x = sort.reach_y = 0;

    begin_recording_locked();
    render_end_pass_locked();  // (its barrier: what the pass drew, the light in it, before every later read)
    const bool count = counting() && g_count_pending.size() < kCountSlots;
    const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | (count ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u);
    // The buffer once the last sort's draws have read it; no region before the
    // workgroups add theirs; the draws after them.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(readers | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    static const std::string profile_name = "glow-regions";  // BBHOST_GPU_PROFILE: beside the passes
    profile_begin_locked(&profile_name);
    static constexpr std::uint32_t kNone[2] = {};
    rec().update_buffer(t.buffer.buffer, 0, sizeof(kNone), kNone);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, t.sort);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, t.layout, 0, 1, &set);
    rec().push_constants(t.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sort), &sort);
    rec().dispatch(glow_regions::groups(width), glow_regions::groups(height), 1);
    profile_end_locked();
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | (count ? VK_ACCESS_TRANSFER_READ_BIT : 0u);
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, readers, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (count) {
        harvest_counts_locked();
        const std::uint32_t slot = g_count_next++ % kCountSlots;
        const VkBufferCopy copy{0, slot * kRegionBytes, kRegionBytes};
        rec().copy_buffer(t.buffer.buffer, t.counts.buffer, 1, &copy);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        g_count_pending.push_back({slot, g.flushes});
    }
    return true;
}

// One of the glow's passes by regions, its pipeline and sets bound: sixteen
// regions a draw, each by a viewport of its own - all of them the pass's whole
// one, over a target `width` x `height` - and by the scissor that is the region.
void record_glow_regions(VkCommandBuffer cmd, std::uint32_t width, std::uint32_t height) {
    using namespace glow_regions;
    const auto w = static_cast<float>(width), h = static_cast<float>(height);
    VkViewport whole[kViewports];
    std::fill(std::begin(whole), std::end(whole), VkViewport{0.0f, h, w, -h, 0.0f, 1.0f});
    vkCmdSetViewport(cmd, 0, kViewports, whole);
    for (std::uint32_t d = 0; d < kDraws; ++d) {
        VkRect2D regions[kViewports];
        for (std::uint32_t k = 0; k < kViewports; ++k) {
            const std::uint32_t x = (d * kViewports + k) % kSide, y = (d * kViewports + k) / kSide;
            const std::uint32_t left = edge(x, width), top = edge(y, height);
            regions[k] = {{static_cast<std::int32_t>(left), static_cast<std::int32_t>(top)}, {edge(x + 1, width) - left, edge(y + 1, height) - top}};
        }
        vkCmdSetScissor(cmd, 0, kViewports, regions);
        vkCmdDraw(cmd, 4, kViewports, 4 * d, 0);
    }
}

std::string glow_regions_share_locked(bool all) {
    harvest_counts_locked();
    const Share s = all ? g_share_run : g_share_now;
    if (!all) g_share_now = Share{};
    if (!s.sorts) return std::string();
    const auto percent = [](double n) { return 100.0 * n / glow_regions::kCount; };
    char b[200];
    std::snprintf(b, sizeof(b), "%llu frames sorted, %.2f%% of the screen drawn (%.2f to %.2f a frame), nothing of it in %llu",
                  static_cast<unsigned long long>(s.sorts), percent(static_cast<double>(s.drawn) / static_cast<double>(s.sorts)), percent(s.least),
                  percent(s.most), static_cast<unsigned long long>(s.none));
    return b;
}

std::string glow_regions_last_locked() {
    harvest_counts_locked();
    if (!g_share_last.sorts) return std::string();
    return "the glow by regions: " + std::to_string(g_share_last.drawn) + " of " + std::to_string(glow_regions::kCount) + " (the last frame that has run)";
}

}  // namespace gpu
