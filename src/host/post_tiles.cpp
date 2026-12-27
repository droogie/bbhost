// BBHOST_POST_TILES: the sun shadow's blur drawn only where a shadow's edge is
// near (the rule and its proof: host/post_tiles.h). The draws themselves, and
// what they must hold for it, are render.cpp's (shadow_blur_pass_locked); here
// is the rest: the compute pass that sorts the tiles and writes the two passes'
// draw arguments, with its buffer (shaders/post_tiles.comp); the vertex stage
// that places them (shaders/post_tiles.vert); the share of the screen they come
// to; and, for compare, the images each pass is drawn whole into.
#include "host/gpu_internal.h"
#include "host/post_tiles.h"
#include "host/shaders/post_tiles.spv.h"
#include "host/shaders/post_tiles_vert.spv.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace gpu {
namespace {

// Made once, by the worker that builds the first pipeline for the tiles
// (post_tiles_prepare); read-only from then on.
struct TilePass {
    std::once_flag once;
    bool ready = false;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline sort = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkShaderModule vertex = VK_NULL_HANDLE;
    DevBuffer buffer;  // post_tiles.h: the two draws' arguments and lists, written again every frame
    DevBuffer counts;  // host-visible: the arguments as each sort wrote them, for the share below
} g_tile_pass;

bool make_module(const std::uint32_t* words, std::size_t bytes, VkShaderModule& out) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = words;
    return vkCreateShaderModule(g.device, &ci, nullptr, &out) == VK_SUCCESS;
}

// The tiles drawn of the image's: counted with the diagnostics' switch
// (BBHOST_TOOLING=1) or in compare, a sort at a time - the two draws'
// arguments copied out behind it and read once its submission has run.
constexpr std::uint32_t kCountSlots = 256;
bool counting() { return host_tooling() || post_tiles_mode() == post_tiles::kCompare; }
struct CountPending {
    std::uint32_t slot;
    std::uint64_t serial;  // g.flushes of the recording the sort is in
    std::uint32_t tiles;   // the image's
    bool once;             // for a blur of one pass, which draws the second list
};
std::deque<CountPending> g_count_pending;  // under g.mu, oldest first
std::uint32_t g_count_next = 0;
struct Share {
    std::uint64_t sorts = 0, tiles = 0, drawn[post_tiles::kPasses] = {};
    double least[post_tiles::kPasses] = {1.0, 1.0}, most[post_tiles::kPasses] = {};
    void add(std::uint32_t image, const std::uint32_t* commands) {
        ++sorts;
        tiles += image;
        for (std::uint32_t p = 0; p < post_tiles::kPasses; ++p) {
            const std::uint32_t n = commands[4 * p] / post_tiles::kTileVertices;
            const double share = static_cast<double>(n) / image;
            drawn[p] += n;
            least[p] = std::min(least[p], share);
            most[p] = std::max(most[p], share);
        }
    }
};
// Under g.mu: in the run and since the last report, of the blurs of two passes and of those of one, and the last sort's alone.
Share g_share_run[2], g_share_now[2], g_share_last;
bool g_share_last_once = false;

void harvest_counts_locked() {
    while (!g_count_pending.empty() && g_count_pending.front().serial < g.completed_submits) {
        const CountPending p = g_count_pending.front();
        g_count_pending.pop_front();
        const auto* const commands = static_cast<const std::uint32_t*>(g_tile_pass.counts.map) + 4 * post_tiles::kPasses * p.slot;
        g_share_run[p.once].add(p.tiles, commands);
        g_share_now[p.once].add(p.tiles, commands);
        g_share_last = Share{};
        g_share_last.add(p.tiles, commands);
        g_share_last_once = p.once;
    }
}

bool make_tile_pass() {
    TilePass& t = g_tile_pass;
    const VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = static_cast<std::uint32_t>(std::size(binds));
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &t.set_layout) != VK_SUCCESS) return false;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(post_tiles::Sort)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &t.set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &t.layout) != VK_SUCCESS) return false;
    // As the blur reads the image: the nearest texel, the edge's past it.
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(g.device, &sci, nullptr, &t.sampler) != VK_SUCCESS) return false;
    VkShaderModule module = VK_NULL_HANDLE;
    if (!make_module(k_post_tiles_spv, sizeof(k_post_tiles_spv), module)) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = t.layout;
    const bool made = vkCreateComputePipelines(g.device, PipelineCacheUse().cache, 1, &ci, nullptr, &t.sort) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    if (!made || !make_module(k_post_tiles_vert_spv, sizeof(k_post_tiles_vert_spv), t.vertex)) return false;
    MemOwner own_mem("shadow blur tiles");
    if (!create_dev_buffer(t.buffer, post_tiles::kBufferBytes, false)) return false;
    return !counting() ||
           (create_dev_buffer(t.counts, std::uint64_t{kCountSlots} * post_tiles::kPasses * post_tiles::kCommandBytes, true) && t.counts.map);
}

// compare: the images the passes are drawn whole into, by pass and size, kept
// for the run. Their addresses are names of our own, in memory the game never
// has.
std::map<std::tuple<int, std::uint32_t, std::uint32_t>, RtImage> g_whole;  // under g.mu
constexpr std::uint64_t kWholeBase = 0x1000;

}  // namespace

int post_tiles_mode() {
    static const int mode = post_tiles::mode_of(std::getenv("BBHOST_POST_TILES"));
    return mode;
}

bool post_tiles_prepare() {
    std::call_once(g_tile_pass.once, [] {
        g_tile_pass.ready = make_tile_pass();
        host_log("render: the sun shadow's blur by tiles (BBHOST_POST_TILES): %s",
                 g_tile_pass.ready ? "its sort is ready" : "not on this device (its pipeline or its buffer was refused): drawn whole");
    });
    return g_tile_pass.ready;
}

VkShaderModule post_tiles_vertex_stage() { return g_tile_pass.vertex; }

const std::vector<std::uint32_t>& post_tiles_vertex_spirv() {
    static const std::vector<std::uint32_t> words(std::begin(k_post_tiles_vert_spv), std::end(k_post_tiles_vert_spv));
    return words;
}

const DevBuffer& post_tiles_buffer() { return g_tile_pass.buffer; }

bool post_tiles_sort_locked(VkImageView shadow, std::uint32_t width, std::uint32_t height, int reach, std::uint32_t passes) {
    const TilePass& t = g_tile_pass;
    const post_tiles::Grid grid = post_tiles::grid_of(width, height);
    if (!grid.fits) return false;
    const VkDescriptorSet set = alloc_set_locked(t.set_layout);
    if (!set) return false;
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, shadow, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo sampler{t.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorBufferInfo tiles{t.buffer.buffer, 0, post_tiles::kBufferBytes};
    VkWriteDescriptorSet w[3] = {};
    for (std::uint32_t k = 0; k < 3; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = k;
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &image;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = &sampler;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[2].pBufferInfo = &tiles;
    vkUpdateDescriptorSets(g.device, 3, w, 0, nullptr);

    post_tiles::Sort sort = post_tiles::sort_of(grid, reach, passes);
    // BBHOST_POST_TILES_MUTANT=1 (checks): the sort looks at each tile alone, not around it - what compare must catch.
    static const bool mutant = [] {
        const char* e = std::getenv("BBHOST_POST_TILES_MUTANT");
        return e && e[0] == '1';
    }();
    if (mutant) sort.around = 0;

    begin_recording_locked();
    render_end_pass_locked();  // (its barrier: what the pass drew, the shadow in it, before every later read)
    const bool count = counting() && g_count_pending.size() < kCountSlots;
    const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         (count ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0u);
    // The buffer once the last sort's draws have read it; its two draws at no
    // tiles before the workgroups add theirs; the draws after them.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(readers | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    static const std::string profile_name = "shadow-blur-tiles";  // BBHOST_GPU_PROFILE: beside the two passes
    profile_begin_locked(&profile_name);
    rec().update_buffer(t.buffer.buffer, 0, sizeof(post_tiles::kNoTiles), post_tiles::kNoTiles);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, t.sort);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, t.layout, 0, 1, &set);
    rec().push_constants(t.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sort), &sort);
    rec().dispatch(grid.groups_x, grid.groups_y, 1);
    profile_end_locked();
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | (count ? VK_ACCESS_TRANSFER_READ_BIT : 0u);
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, readers, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (count) {
        harvest_counts_locked();
        const std::uint32_t slot = g_count_next++ % kCountSlots;
        constexpr std::uint64_t kBytes = std::uint64_t{post_tiles::kPasses} * post_tiles::kCommandBytes;
        const VkBufferCopy copy{post_tiles::command_at(0), slot * kBytes, kBytes};
        rec().copy_buffer(t.buffer.buffer, t.counts.buffer, 1, &copy);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        g_count_pending.push_back({slot, g.flushes, grid.tiles_x * grid.tiles_y, passes == 1});
    }
    return true;
}

std::vector<std::uint32_t> post_tiles_read_locked(int pass) {
    static DevBuffer copy;  // made for the first capture
    if (!copy.buffer) {
        MemOwner own_mem("shadow blur tiles, read back");
        create_dev_buffer(copy, post_tiles::kBufferBytes, true, true);
    }
    if (!copy.map) {
        flush_locked();
        return {};
    }
    begin_recording_locked();
    render_end_pass_locked();
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const VkBufferCopy all{0, 0, post_tiles::kBufferBytes};
    rec().copy_buffer(g_tile_pass.buffer.buffer, copy.buffer, 1, &all);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    flush_locked();
    const std::uint32_t p = post_tiles::list_of(pass);
    const auto* const words = static_cast<const std::uint32_t*>(copy.map);
    const std::uint32_t n = std::min(words[post_tiles::command_at(p) / 4] / post_tiles::kTileVertices, post_tiles::kMostTiles);
    const std::uint32_t* const list = words + post_tiles::list_at(p) / 4;
    return std::vector<std::uint32_t>(list, list + post_tiles::kListHeaderBytes / 4 + n);
}

std::string post_tiles_share_locked(bool all) {
    harvest_counts_locked();
    std::string out;
    for (const bool once : {false, true}) {
        const Share s = all ? g_share_run[once] : g_share_now[once];
        if (!all) g_share_now[once] = Share{};
        if (!s.sorts) continue;
        const auto percent = [&s](std::uint64_t n) { return 100.0 * static_cast<double>(n) / static_cast<double>(s.tiles); };
        char b[240];
        if (once) {
            std::snprintf(b, sizeof(b), "%llu frames sorted for a blur of one pass, which draws %.2f%% of their tiles (%.2f to %.2f a frame) over a copy",
                          static_cast<unsigned long long>(s.sorts), percent(s.drawn[1]), 100 * s.least[1], 100 * s.most[1]);
        } else {
            std::snprintf(b, sizeof(b), "%llu frames sorted, of their tiles %.2f%% drawn by the second pass (%.2f to %.2f a frame) and %.2f%% by the first (%.2f to %.2f)",
                          static_cast<unsigned long long>(s.sorts), percent(s.drawn[1]), 100 * s.least[1], 100 * s.most[1], percent(s.drawn[0]),
                          100 * s.least[0], 100 * s.most[0]);
        }
        out += (out.empty() ? "" : "; ") + std::string(b);
    }
    return out;
}

std::string post_tiles_last_locked() {
    harvest_counts_locked();
    const Share& s = g_share_last;
    if (!s.sorts) return std::string();
    char b[160];
    if (g_share_last_once) {
        std::snprintf(b, sizeof(b), "the sun shadow's blur by tiles: %llu tiles of %llu in its one pass (the last frame that has run)",
                      static_cast<unsigned long long>(s.drawn[1]), static_cast<unsigned long long>(s.tiles));
    } else {
        std::snprintf(b, sizeof(b), "the sun shadow's blur by tiles: %llu tiles of %llu in its first pass, %llu in its second (the last frame that has run)",
                      static_cast<unsigned long long>(s.drawn[0]), static_cast<unsigned long long>(s.tiles), static_cast<unsigned long long>(s.drawn[1]));
    }
    return b;
}

RtImage* post_tiles_whole_locked(int pass, const RtImage& like) {
    const auto key = std::make_tuple(pass, like.width, like.height);
    if (auto it = g_whole.find(key); it != g_whole.end()) return it->second.view ? &it->second : nullptr;
    RtImage& r = g_whole[key];
    r.base = kWholeBase * (static_cast<std::uint64_t>(pass) + 1);
    r.format = like.format;
    r.width = like.width;
    r.height = like.height;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = r.format;
    ici.extent = {r.width, r.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &r.image) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, r.image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    {
        MemOwner own_mem("shadow blur compares");
        if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &r.memory.memory) != VK_SUCCESS) return nullptr;
    }
    r.memory.size = req.size;
    if (vkBindImageMemory(g.device, r.image, r.memory.memory, 0) != VK_SUCCESS) return nullptr;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = r.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = r.format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &r.view) != VK_SUCCESS) {
        r.view = VK_NULL_HANDLE;
        return nullptr;
    }
    return &r;
}

void post_tiles_stain_locked(RtImage& second) {
    target_direct_locked(second, true);
    begin_recording_locked();
    render_end_pass_locked();
    // Half a shadow at a depth nothing near has: a tile drawn from a texel the first pass left out differs by it, in the
    // light and in the shade alike.
    static const VkClearColorValue kStain = {{0.75f, 0.25f, 0.5f, 0.5f}};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    rec().clear_color_image(second.image, VK_IMAGE_LAYOUT_GENERAL, kStain, 1, &range);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

}  // namespace gpu
