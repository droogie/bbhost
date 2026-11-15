// Stage 7's compare (host/mw_native.h: BBHOST_YEBIS_OBJECTS=2): a middleware
// draw drawn both ways - from its GX records (the new path), then today's way -
// from the same contents of its targets, and the two results compared texel by
// texel on the GPU (copy_compare.cpp's shader: a texel differs when its fetched
// bits do). On the command processor's thread, for one token:
//
//   begin    the records' draw: before its pass begins (draw_impl), its colour
//            targets' contents are copied into images of their own ("before"),
//            outside any pass, the clears owed to them made first;
//   between  its result is copied aside ("after") and "before" copied back;
//   end      today's draw has drawn into the targets as they were; each is
//            compared with "after", and a draw for which today's path bound
//            other targets is counted as differing without a texel compare.
//
// A records' draw the compare cannot keep - a target with layers, one in
// layouts of its own or not made yet, a format the compare cannot read the
// same way through two images, depth or stencil it writes, no colour target -
// is not drawn, and today's is drawn alone; each counted by why. The pictures
// stay today's. Nothing here runs unless the switch says 2.
#include "host/gpu_internal.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>

namespace gpu {

thread_local constinit MwCompare* t_mw_compare = nullptr;

namespace {

// What became of a compare: compared, or why not.
enum Outcome : int {
    kCompared,
    kRecordsNotDrawn,  // the records' draw reached no pass and today's did
    kTodayNotDrawn,    // today's reached no pass and the records' did
    kNeitherDrawn,
    kTargetsDiffer,    // today's path bound other colour targets
    kRefusedLayers,
    kRefusedTarget,    // a target in layouts of its own, a depth image, one not made yet
    kRefusedFormat,
    kRefusedDepthWrite,
    kRefusedNoColour,
    kRefusedShadow,    // no image to keep its contents in
    kOutcomes
};
const char* const kOutcomeName[kOutcomes] = {
    "compared", "the records' draw drew nothing (today's did)", "today's drew nothing (the records' did)", "neither drew",
    "other targets bound today's way", "refused: a target with layers", "refused: a target the copies cannot take",
    "refused: a target format the compare cannot read", "refused: it writes depth or stencil", "refused: no colour target",
    "refused: no image to keep a target in"};
std::uint64_t g_outcome[kOutcomes] = {};  // under g.mu
std::uint64_t g_logged = 0;

// The images a target's contents are kept in, by its slot, format and size.
struct Shadow {
    RtImage before, after;
    bool ok = false, fresh = true;  // fresh: still UNDEFINED
};
std::map<std::tuple<int, int, std::uint32_t, std::uint32_t>, Shadow> g_shadows;
thread_local MwCompare t_state;

bool make_image_locked(RtImage& r, VkFormat format, std::uint32_t width, std::uint32_t height) {
    r.base = 0;
    r.format = format;
    r.width = width;
    r.height = height;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &r.image) != VK_SUCCESS) {
        r.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, r.image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    {
        MemOwner own_mem("stage 7 compares");
        if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &r.memory.memory) != VK_SUCCESS) return false;
    }
    r.memory.size = req.size;
    if (vkBindImageMemory(g.device, r.image, r.memory.memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = r.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &r.view) != VK_SUCCESS) {
        r.view = VK_NULL_HANDLE;
        return false;
    }
    r.initialised = true;  // (once the first barrier below has moved it to GENERAL)
    return true;
}

Shadow* shadow_locked(int slot, const RtImage& t) {
    const auto key = std::make_tuple(slot, static_cast<int>(t.format), t.width, t.height);
    if (auto it = g_shadows.find(key); it != g_shadows.end()) return it->second.ok ? &it->second : nullptr;
    Shadow& sh = g_shadows[key];
    sh.ok = make_image_locked(sh.before, t.format, t.width, t.height) && make_image_locked(sh.after, t.format, t.width, t.height);
    if (!sh.ok) host_log("render: stage 7 compare: no image to keep a %ux%u target (format %d) in", t.width, t.height, static_cast<int>(t.format));
    return sh.ok ? &sh : nullptr;
}

// Everything before written and read (attachments, transfers, shaders) before the copies; fresh shadow images to GENERAL.
void before_copies_locked(VkCommandBuffer cmd, Shadow* const* shadows) {
    VkImageMemoryBarrier ib[16] = {};
    std::uint32_t nib = 0;
    for (int t = 0; t < 8; ++t) {
        Shadow* sh = shadows[t];
        if (!sh || !sh->fresh) continue;
        sh->fresh = false;
        for (RtImage* r : {&sh->before, &sh->after}) {
            VkImageMemoryBarrier& b = ib[nib++];
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = r->image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, nib, ib);
}

void after_copies_locked(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void copy_locked(VkCommandBuffer cmd, const RtImage& from, const RtImage& to) {
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {from.width, from.height, 1};
    vkCmdCopyImage(cmd, from.image, VK_IMAGE_LAYOUT_GENERAL, to.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
}

Shadow* shadow_of_locked(int slot, const RtImage& t) {
    const auto it = g_shadows.find(std::make_tuple(slot, static_cast<int>(t.format), t.width, t.height));
    return it != g_shadows.end() && it->second.ok ? &it->second : nullptr;
}

// The bound state: each image and sampler binding of the two draws, by stage and binding - the same view, another
// view of the same image with the same format, type, swizzle and range, or a different one.
std::uint64_t g_bind_same = 0, g_bind_same_image = 0, g_bind_differ = 0, g_bind_lists_differ = 0, g_smp_same = 0, g_smp_equal = 0,
              g_smp_differ = 0, g_bind_logged = 0;

bool same_view_locked(VkImageView a, VkImageView b) {
    if (a == b) return true;
    ViewRecord ra, rb;
    if (!a || !b || !describe_view_locked(a, ra) || !describe_view_locked(b, rb)) return false;
    const VkImageViewCreateInfo &va = ra.view_info, &vb = rb.view_info;
    return ra.image == rb.image && va.viewType == vb.viewType && va.format == vb.format &&
           std::memcmp(&va.components, &vb.components, sizeof(va.components)) == 0 &&
           std::memcmp(&va.subresourceRange, &vb.subresourceRange, sizeof(va.subresourceRange)) == 0;
}

bool same_sampler_locked(VkSampler a, VkSampler b) {
    if (a == b) return true;
    VkSamplerCreateInfo sa{}, sb{};
    if (!a || !b || !describe_sampler_locked(a, sa) || !describe_sampler_locked(b, sb)) return false;
    sa.pNext = sb.pNext = nullptr;
    return std::memcmp(&sa, &sb, sizeof(sa)) == 0;
}

void compare_bindings_locked(const MwCompare& c, const StageImages* today) {
    for (int st = 0; st < 2; ++st) {
        const StageImages& si = today[st];
        if (si.images.size() != c.nimages[st] || si.samplers.size() != c.nsamplers[st]) {
            ++g_bind_lists_differ;
            if (g_bind_logged++ < 8) {
                host_log("render: stage 7 compare: a yebis draw (0x%llx) stage %d bound %u images and %u samplers from its records, %zu and "
                         "%zu today's way",
                         static_cast<unsigned long long>(c.tag), st, c.nimages[st], c.nsamplers[st], si.images.size(), si.samplers.size());
            }
            continue;
        }
        for (int k = 0; k < c.nimages[st]; ++k) {
            const VkImageView a = c.images[st][k], b = si.images[k].view;
            if (a == b) {
                ++g_bind_same;
            } else if (same_view_locked(a, b)) {
                ++g_bind_same_image;
            } else {
                ++g_bind_differ;
                if (g_bind_logged++ < 8) {
                    ViewRecord ra, rb;
                    const bool da = a && describe_view_locked(a, ra), db = b && describe_view_locked(b, rb);
                    host_log("render: stage 7 compare: a yebis draw (0x%llx) stage %d image %d: from its records %s 0x%llx (format %d, %ux%u), "
                             "today's way %s 0x%llx (format %d, %ux%u); T# %08x %08x %08x %08x",
                             static_cast<unsigned long long>(c.tag), st, k, da ? "image of" : "no view", static_cast<unsigned long long>(ra.guest_base),
                             da ? static_cast<int>(ra.view_info.format) : 0, ra.image_info.extent.width, ra.image_info.extent.height,
                             db ? "image of" : "no view", static_cast<unsigned long long>(rb.guest_base), db ? static_cast<int>(rb.view_info.format) : 0,
                             rb.image_info.extent.width, rb.image_info.extent.height, si.images[k].w[0], si.images[k].w[1], si.images[k].w[2],
                             si.images[k].w[3]);
                }
            }
        }
        for (int k = 0; k < c.nsamplers[st]; ++k) {
            const VkSampler a = c.samplers[st][k], b = si.samplers[k];
            if (a == b) {
                ++g_smp_same;
            } else if (same_sampler_locked(a, b)) {
                ++g_smp_equal;
            } else {
                ++g_smp_differ;
                if (g_bind_logged++ < 8) {
                    host_log("render: stage 7 compare: a yebis draw (0x%llx) stage %d sampler %d differs (%s from its records, %s today's way)",
                             static_cast<unsigned long long>(c.tag), st, k, a ? "one" : "none", b ? "one" : "none");
                }
            }
        }
    }
}

}  // namespace

bool mw_compare_at_pass_locked(MwCompare& c, RtImage* const* color, const RtImage* depth, std::uint32_t depth_control, std::uint64_t tag,
                               const StageImages* stage_images) {
    if (c.phase == 2) {
        c.today_drew = true;
        for (int t = 0; t < 8; ++t) c.today[t] = color[t];
        if (c.drew && stage_images) compare_bindings_locked(c, stage_images);
        return true;
    }
    if (c.phase != 1 || c.drew) return true;
    c.drew = true;
    c.tag = tag;
    for (int st = 0; st < 2 && stage_images; ++st) {
        const StageImages& si = stage_images[st];
        c.nimages[st] = static_cast<std::uint8_t>(std::min<std::size_t>(si.images.size(), 16));
        c.nsamplers[st] = static_cast<std::uint8_t>(std::min<std::size_t>(si.samplers.size(), 16));
        for (int k = 0; k < c.nimages[st]; ++k) c.images[st][k] = si.images[k].view;
        for (int k = 0; k < c.nsamplers[st]; ++k) c.samplers[st][k] = si.samplers[k];
    }
    int why = -1, n = 0;
    for (int t = 0; t < 8; ++t) {
        RtImage* const r = color[t];
        c.target[t] = r;
        if (!r) continue;
        ++n;
        if (why >= 0) continue;
        if (r->layers != 1) {
            why = kRefusedLayers;
        } else if (r->managed_layout || r->depth || !r->image || !r->view || !r->initialised) {
            why = kRefusedTarget;
        } else if (!copy_compare_comparable(r->format)) {
            why = kRefusedFormat;
        }
    }
    if (why < 0 && !n) why = kRefusedNoColour;
    if (why < 0 && depth && (depth_control & 5)) why = kRefusedDepthWrite;  // (DB_DEPTH_CONTROL: stencil enable, depth write)
    Shadow* shadows[8] = {};
    for (int t = 0; t < 8 && why < 0; ++t) {
        if (c.target[t] && !(shadows[t] = shadow_locked(t, *c.target[t]))) why = kRefusedShadow;
    }
    if (why >= 0) {
        c.skip = why;
        ++g_outcome[why];
        return false;
    }
    begin_recording_locked();
    render_end_pass_locked();
    for (int t = 0; t < 8; ++t) {
        if (c.target[t]) view_clear_apply_locked(*c.target[t], kVcwCopy);
    }
    VkCommandBuffer cmd = g_cmd();
    before_copies_locked(cmd, shadows);
    for (int t = 0; t < 8; ++t) {
        if (c.target[t]) copy_locked(cmd, *c.target[t], shadows[t]->before);
    }
    after_copies_locked(cmd);
    c.kept = true;
    return true;
}

}  // namespace gpu

using namespace gpu;

void host_gpu_mw_compare(int step) {
    MwCompare& c = t_state;
    if (step == kMwCompareBegin) {
        c = MwCompare{};
        c.phase = 1;
        t_mw_compare = &c;
        return;
    }
    if (step == kMwCompareBetween) c.phase = 2;
    if (step == kMwCompareEnd) t_mw_compare = nullptr;
    std::lock_guard<GpuMutex> lock(g.mu);
    if (!g.ok || !init_locked()) return;
    if (step == kMwCompareBetween) {
        if (!c.kept) return;
        // The records' result aside, the targets' contents back as they were before it.
        begin_recording_locked();
        render_end_pass_locked();
        VkCommandBuffer cmd = g_cmd();
        Shadow* shadows[8] = {};
        for (int t = 0; t < 8; ++t) {
            if (c.target[t]) shadows[t] = shadow_of_locked(t, *c.target[t]);
        }
        before_copies_locked(cmd, shadows);
        for (int t = 0; t < 8; ++t) {
            if (shadows[t]) copy_locked(cmd, *c.target[t], shadows[t]->after);
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};  // the reads of the targets before the writes back into them
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        for (int t = 0; t < 8; ++t) {
            if (shadows[t]) copy_locked(cmd, shadows[t]->before, *c.target[t]);
        }
        after_copies_locked(cmd);
        return;
    }
    // kMwCompareEnd
    if (c.skip >= 0) return;  // (counted when refused)
    if (!c.drew || !c.today_drew) {
        ++g_outcome[!c.drew && !c.today_drew ? kNeitherDrawn : !c.drew ? kRecordsNotDrawn : kTodayNotDrawn];
        if (c.drew != c.today_drew && g_logged++ < 16) {
            host_log("render: stage 7 compare: a yebis draw (0x%llx) %s", static_cast<unsigned long long>(c.tag),
                     c.drew ? "drew from its records, not today's way" : "drew today's way, not from its records");
        }
        return;
    }
    for (int t = 0; t < 8; ++t) {
        if (c.today[t] != c.target[t]) {
            ++g_outcome[kTargetsDiffer];
            if (g_logged++ < 16) {
                host_log("render: stage 7 compare: a yebis draw (0x%llx) bound target %d 0x%llx from its records, 0x%llx today's way",
                         static_cast<unsigned long long>(c.tag), t, static_cast<unsigned long long>(c.target[t] ? c.target[t]->base : 0),
                         static_cast<unsigned long long>(c.today[t] ? c.today[t]->base : 0));
            }
            return;
        }
    }
    if (!c.kept) return;
    begin_recording_locked();
    render_end_pass_locked();
    for (int t = 0; t < 8; ++t) {
        if (!c.target[t]) continue;
        if (Shadow* sh = shadow_of_locked(t, *c.target[t])) mw_compare_record_locked(*c.target[t], sh->after, "yebis", c.tag);
    }
    ++g_outcome[kCompared];
}

std::string host_gpu_mw_compare_report() {
    std::lock_guard<GpuMutex> lock(g.mu);
    std::string out;
    for (int k = 0; k < kOutcomes; ++k) {
        if (!g_outcome[k]) continue;
        char b[160];
        std::snprintf(b, sizeof(b), "%s%s %llu", out.empty() ? "" : ", ", kOutcomeName[k], static_cast<unsigned long long>(g_outcome[k]));
        out += b;
    }
    if (out.empty()) return std::string();
    char b[400];
    std::snprintf(b, sizeof(b),
                  "; bound images: the same view %llu, another view of the same image %llu, different %llu (lists of another length %llu); "
                  "samplers: the same %llu, equal %llu, different %llu",
                  static_cast<unsigned long long>(g_bind_same), static_cast<unsigned long long>(g_bind_same_image),
                  static_cast<unsigned long long>(g_bind_differ), static_cast<unsigned long long>(g_bind_lists_differ),
                  static_cast<unsigned long long>(g_smp_same), static_cast<unsigned long long>(g_smp_equal), static_cast<unsigned long long>(g_smp_differ));
    return "draws: " + out + "; targets: " + mw_compare_texels_report_locked() + b + "; " + std::to_string(g_shadows.size()) + " image pairs kept";
}
