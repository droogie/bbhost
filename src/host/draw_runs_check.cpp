// BBHOST_MESH_RUNS=2: what the draws leave out of their meshes (host/draw_runs.h), drawn after them all the same.
//
// Each cut draw is followed by the ranges it left out, in an occlusion query of their own, at the depth nothing lies in front
// of: a query that counted a sample stands for a draw that left out something of what is on the screen, hidden by other things
// or not. With none the picture is the one the game draws. The report names the pipelines.
#include "host/gpu_internal.h"
#include "hle/modules.h"
#include "log.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gpu {
namespace {

// A query is read when its turn comes round again, a hundred frames later and more: nobody waits for one. (One without an answer
// by then has none: AMD's driver under Windows gives a windowed game's none, occlusion.cpp.)
constexpr std::uint32_t kQueries = 1u << 16;

struct Asked {
    const std::string* who = nullptr;  // the draw's pipeline; null: not in use yet
    std::uint64_t flip = 0;
    bool counted = false;  // its answer (by the report, while draws went on)
};
struct Check {
    std::mutex mu;
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<Asked> asked;
    std::uint64_t next = 0, triangles = 0, in_front = 0;
    std::uint64_t answered = 0, unanswered = 0, seen = 0, most = 0;
    std::map<std::string, std::uint64_t> seen_by;
} g_check;

// The query's answer, if it has one by now.
bool read_locked(Check& c, std::uint32_t k) {
    std::uint64_t r[2] = {};  // the samples, and whether they are known
    vkGetQueryPoolResults(g.device, c.pool, k, 1, sizeof(r), r, sizeof(r), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (!r[1]) return false;
    ++c.answered;
    if (!r[0]) return true;
    ++c.seen;
    c.most = std::max(c.most, r[0]);
    ++c.seen_by[*c.asked[k].who];
    if (c.seen <= 16)
        host_log("render: MESH RUNS: %llu samples of what a draw of %s at flip %llu left out of its mesh are on the screen",
                 static_cast<unsigned long long>(r[0]), c.asked[k].who->c_str(), static_cast<unsigned long long>(c.asked[k].flip));
    return true;
}

}  // namespace

void record_left_out(VkCommandBuffer cmd, const DrawCall& call, const VkViewport* viewport) {
    Check& c = g_check;
    std::lock_guard<std::mutex> lock(c.mu);
    if (c.asked.empty()) {
        c.asked.resize(kQueries);
        VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        ci.queryType = VK_QUERY_TYPE_OCCLUSION;
        ci.queryCount = kQueries;
        if (vkCreateQueryPool(g.device, &ci, nullptr, &c.pool) != VK_SUCCESS) c.pool = VK_NULL_HANDLE;
        else vkResetQueryPool(g.device, c.pool, 0, kQueries);
    }
    const std::uint32_t k = static_cast<std::uint32_t>(c.next++ % kQueries);
    if (c.pool) {
        if (c.asked[k].who) {
            if (!c.asked[k].counted && !read_locked(c, k)) ++c.unanswered;
            vkResetQueryPool(g.device, c.pool, k, 1);
        }
        c.asked[k] = {call.who, hle_video_flip_count()};
        vkCmdBeginQuery(cmd, c.pool, k, 0);
    }
    const bool in_front = viewport && call.nearest >= 0.0f;
    if (in_front) {
        VkViewport v = *viewport;
        v.minDepth = v.maxDepth = call.nearest;
        vkCmdSetViewport(cmd, 0, 1, &v);
        ++c.in_front;
    }
    std::uint32_t n = 0;
    for (std::uint32_t instance = 0; instance < call.instances; ++instance) {
        for (std::uint32_t at = 0; at < call.count;) {
            const bool drawn = n < call.nranges && call.ranges[n].instance == instance;
            const std::uint32_t end = drawn ? call.ranges[n].first : call.count;
            if (end > at) vkCmdDrawIndexed(cmd, end - at, 1, at, call.vertex_offset, instance);
            c.triangles += (end - at) / 3;
            at = drawn ? end + call.ranges[n++].count : end;
        }
    }
    if (in_front) vkCmdSetViewport(cmd, 0, 1, viewport);
    if (c.pool) vkCmdEndQuery(cmd, c.pool, k);
}

std::string left_out_report() {
    Check& c = g_check;
    std::lock_guard<std::mutex> lock(c.mu);
    if (!c.next) return {};
    std::uint64_t open = 0;
    for (std::uint32_t k = 0; k < c.asked.size() && c.pool; ++k) {
        if (!c.asked[k].who || c.asked[k].counted) continue;
        c.asked[k].counted = read_locked(c, k);
        if (!c.asked[k].counted) ++open;
    }
    std::string s = "what the draws left out of their meshes, drawn to be checked: " + std::to_string(c.next) + " draws (" +
                    std::to_string(c.in_front) + " in front of all there was), " + std::to_string(c.triangles / 1000000) + " M triangles; " +
                    std::to_string(c.answered) + " answered, " + std::to_string(c.seen) +
                    " of them with samples on the screen" + (c.seen ? " (at most " + std::to_string(c.most) + ")" : "") + ", " +
                    std::to_string(c.unanswered) + " never answered, " + std::to_string(open) + " not yet";
    std::vector<std::pair<std::uint64_t, std::string>> top;
    for (const auto& [who, n] : c.seen_by) top.emplace_back(n, who);
    std::sort(top.rbegin(), top.rend());
    for (std::size_t n = 0; n < top.size() && n < 8; ++n) s += (n ? ", " : ": ") + top[n].second + " x" + std::to_string(top[n].first);
    return s;
}

}  // namespace gpu
