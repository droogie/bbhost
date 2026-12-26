// BBHOST_GRADING_TABLE: the colour grading's table in a format that filters fast
// (the rule and its reasons: host/grading_table.h). Here are the small table's
// image, what of a dispatch and of a pass has to hold for it, and the counts.
// The dispatch itself is gpu.cpp's (host_gpu_dispatch), the pass render.cpp's
// (draw_impl). All of it in the order of the command stream, under g.mu.
#include "host/gpu_internal.h"
#include "host/grading_table.h"
#include "log.h"

#include <cstdlib>
#include <map>
#include <string>

namespace gpu {
namespace {

struct SmallTable {
    bool tried = false;
    VkImageView view = VK_NULL_HANDLE;  // null: the device cannot have it
} g_small;
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_UNORM;
grading_table::Held g_held;
std::uint64_t g_passes = 0, g_with_small = 0, g_copies = 0, g_not_compared = 0;
std::map<std::string, std::uint64_t> g_own;  // the passes that read the game's table, by why
const char* g_table_why = "no table written before it";  // of the last dispatch that wrote the game's table and not the small one

// The small table, made at the first copy and kept: outside a pass, as it is given its layout here.
VkImageView small_table_locked() {
    if (g_small.tried) return g_small.view;
    g_small.tried = true;
    constexpr VkFormatFeatureFlags kNeeds =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(g.phys, kFormat, &fp);
    if ((fp.optimalTilingFeatures & kNeeds) != kNeeds) {
        host_log("render: the colour grading's table stays as the game makes it: the device does not store to and filter 16-bit fractions");
        return VK_NULL_HANDLE;
    }
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = kFormat;
    ici.extent = {grading_table::kSize, grading_table::kSize, grading_table::kSize};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    if (vkCreateImage(g.device, &ici, nullptr, &image) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory memory = VK_NULL_HANDLE;
    {
        MemOwner own_mem("the colour grading's table");
        if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &memory) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    vci.format = kFormat;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view = VK_NULL_HANDLE;
    if (vkBindImageMemory(g.device, image, memory, 0) != VK_SUCCESS || vkCreateImageView(g.device, &vci, nullptr, &view) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = image;
    ib.subresourceRange = vci.subresourceRange;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
    host_log("render: the colour grading reads its table in 16-bit fractions (BBHOST_GRADING_TABLE=0: as the game makes it)");
    return g_small.view = view;
}

// Why a dispatch that stores into the table cannot run a second time into the small one, or null.
const char* copy_refusal_locked(const std::vector<std::uint32_t>& words, bool as_game, const GpuDispatch& d, const gcn::TranslateResult& meta,
                                const StageImages& images, const std::uint32_t* table) {
    if (!grading_table::is_copy(words)) return "a table blended of two";
    if (!as_game) return "its copy edited or captured";
    if (d.indirect_va || !grading_table::writes_whole(d.dim)) return "a table copied in part";
    if (!grading_table::channels_in_place(table)) return "a table with its channels moved";
    for (std::size_t k = 0; k < images.images.size() && k < meta.images.size(); ++k) {
        if (meta.images[k].storage) continue;
        const StageImages::Image& im = images.images[k];
        ViewRecord vr;
        // (By its T# and by its view: a texture of a mod's may be of another format than the game's.)
        const bool known = im.resolved && im.view && describe_view_locked(im.view, vr);
        if (!known || !grading_table::is_eight_bit(im.w) ||
            (vr.view_info.format != VK_FORMAT_R8G8B8A8_UNORM && vr.view_info.format != VK_FORMAT_B8G8R8A8_UNORM)) {
            static int said = 0;
            if (said < 4) {
                ++said;
                host_log("render: a colour grading's table of another format stays as the game makes it: data %u, numbers %u, %ux%u, in format %d",
                         im.w[1] >> 20 & 63, im.w[1] >> 26 & 15, (im.w[2] & 0x3fff) + 1, (im.w[2] >> 14 & 0x3fff) + 1,
                         known ? static_cast<int>(vr.view_info.format) : -1);
            }
            return "a table not of 8-bit colours";
        }
    }
    return nullptr;
}

}  // namespace

int grading_table_mode() {
    static const int mode = grading_table::mode_of(std::getenv("BBHOST_GRADING_TABLE"));
    return mode;
}

GradingCopy grading_table_dispatch_locked(const std::vector<std::uint32_t>& words, bool as_game, const GpuDispatch& d, const gcn::TranslateResult& meta,
                                          const StageImages& images) {
    GradingCopy out;
    for (std::size_t k = 0; k < images.images.size() && k < meta.images.size(); ++k) {
        const StageImages::Image& im = images.images[k];
        if (!meta.images[k].storage || !im.resolved || !grading_table::is_table(im.w)) continue;
        out.table = tsharp_base(im.w);
        g_table_why = copy_refusal_locked(words, as_game, d, meta, images, im.w);
        if (!g_table_why) out.small = small_table_locked();
        if (!g_table_why && !out.small) g_table_why = "no small table on this device";
        break;
    }
    return out;
}

void grading_table_written_locked(const GradingCopy& c, bool twice) {
    g_held.written(c.table, twice);
    g_copies += twice;
}

bool grading_table_pass_locked(StageImages& stage, const char* keep) {
    ++g_passes;
    StageImages::Image* table = nullptr;
    for (StageImages::Image& im : stage.images) {
        if (im.resolved && im.view && im.dim == 2 && grading_table::is_table(im.w)) table = &im;
    }
    const bool held = table && g_held.take(tsharp_base(table->w));
    const char* const why = keep                                                  ? keep
                            : !table || !grading_table::channels_in_place(table->w) ? "its table is not as its rules ask"
                            : !held                                               ? (g_table_why ? g_table_why : "a second pass with one table")
                                                                                  : nullptr;
    if (why) {
        ++g_own[why];
        return false;
    }
    table->view = g_small.view;
    table->slot = 0;
    ++g_with_small;
    return true;
}

void grading_table_not_compared_locked() { ++g_not_compared; }

std::string grading_table_report_locked() {
    if (!g_passes) return std::string();
    std::string out = std::string("the colour grading's table (BBHOST_GRADING_TABLE=") + grading_table::mode_name(grading_table_mode()) +
                      "): in 16-bit colours for " + std::to_string(g_with_small) + " of " + std::to_string(g_passes) + " passes, copied " +
                      std::to_string(g_copies) + " times";
    const char* sep = "; the game's: ";
    for (const auto& [why, n] : g_own) {
        out += sep + why + " " + std::to_string(n);
        sep = ", ";
    }
    if (grading_table_mode() == grading_table::kCompare)
        out += "; " + grading_table_compared_locked() + ", passes not drawn with the game's for it " + std::to_string(g_not_compared);
    return out;
}

}  // namespace gpu

// How the colour grading's passes read their table, in the run so far; empty with the switch off or none drawn.
std::string host_gpu_grading_table_report() {
    if (gpu::grading_table_mode() == grading_table::kGame) return std::string();
    std::lock_guard<GpuMutex> lock(gpu::g.mu);
    return gpu::grading_table_report_locked();
}
