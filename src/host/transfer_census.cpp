// BBHOST_TRANSFER_CENSUS=1 (host/gpu_internal.h's macros): every buffer copy, fill and update and every buffer-image
// copy recorded in the files that include gpu_internal.h, counted with its bytes by whether it reads or writes host
// memory - a buffer bound to memory outside the device-local heaps, or to imported guest memory (the game's own RAM)
// - and the transfer batches, the runs of transfer commands between two pipeline barriers in one command buffer on
// one thread, that hold any such command; and the same by each command's call site. A diagnostic for the transfers a GPU reads or writes host memory in (an
// RTX 2060 under Windows lost its device in such batches): off, nothing is counted and each wrapper calls straight
// through. This file includes the Vulkan header without the macros, so the real calls are made.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "host/gpu_memtrack.h"

namespace {
const bool g_tc_on = [] {
    const char* e = std::getenv("BBHOST_TRANSFER_CENSUS");
    return e && e[0] == '1';
}();
// A buffer's handle -> 1 host memory (a type outside the device-local heaps, or imported guest memory), 0 device-local,
// by the memory it was bound to; a buffer bound where the macros do not reach is not in it (counted as unknown).
std::shared_mutex g_tc_mu;
std::unordered_map<std::uint64_t, std::uint8_t> g_tc_buffers;
std::atomic<std::uint64_t> g_tc[kTcCounts];
// The run of transfer commands this thread is recording into a command buffer since its last pipeline barrier there:
// one transfer batch, counted at its first command, and as one that touches host memory at its first such command.
struct TcRun {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    bool open = false, host = false;
};
thread_local TcRun t_tc;

// The census by call site (the macros' __FILE__ and __LINE__): each site's transfers, and those reading and writing host
// memory with their bytes. A fixed table, its slots claimed under a mutex and found without one (a slot is never
// given back, so a site lies before the first free slot of its probe); a site past the table is counted lost.
enum SiteCount { kSiteOps, kSiteHostReadOps, kSiteHostWriteOps, kSiteHostReadBytes, kSiteHostWriteBytes, kSiteCounts };
struct Site {
    std::atomic<bool> used{false};
    const char* file = nullptr;  // (written before `used` is published)
    int line = 0;
    std::atomic<std::uint64_t> n[kSiteCounts];
};
constexpr std::uint32_t kSites = 512;
Site g_sites[kSites];
std::mutex g_sites_mu;
std::atomic<std::uint64_t> g_sites_lost{0};

Site* site_of(const char* file, int line) {
    const std::uint64_t k = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(file)) * 0x9e3779b97f4a7c15ull ^
                            static_cast<std::uint64_t>(static_cast<std::uint32_t>(line)) * 0xc2b2ae3d27d4eb4full;
    const std::uint32_t h = static_cast<std::uint32_t>(k >> 40);
    for (std::uint32_t probe = 0; probe < kSites; ++probe) {
        Site& s = g_sites[(h + probe) & (kSites - 1)];
        if (!s.used.load(std::memory_order_acquire)) break;
        if (s.file == file && s.line == line) return &s;
    }
    std::lock_guard<std::mutex> lk(g_sites_mu);
    for (std::uint32_t probe = 0; probe < kSites; ++probe) {
        Site& s = g_sites[(h + probe) & (kSites - 1)];
        if (!s.used.load(std::memory_order_relaxed)) {
            s.file = file;
            s.line = line;
            s.used.store(true, std::memory_order_release);
            return &s;
        }
        if (s.file == file && s.line == line) return &s;
    }
    return nullptr;
}

int tc_host(VkBuffer b) {
    if (b == VK_NULL_HANDLE) return -1;
    std::shared_lock<std::shared_mutex> lk(g_tc_mu);
    const auto it = g_tc_buffers.find(reinterpret_cast<std::uint64_t>(b));
    return it == g_tc_buffers.end() ? -1 : it->second;
}

void tc_add(int k, std::uint64_t n) { g_tc[k].fetch_add(n, std::memory_order_relaxed); }

// One transfer command: `src` / `dst` 1 host memory, 0 device-local, -1 unknown or none (a fill's source, an image);
// recorded at `file`:`line`.
void tc_note(VkCommandBuffer cmd, int src, int dst, std::uint64_t bytes, bool image, const char* file, int line) {
    TcRun& t = t_tc;
    if (!t.open || t.cmd != cmd) {
        t.cmd = cmd;
        t.open = true;
        t.host = false;
        tc_add(kTcBatches, 1);
    }
    tc_add(image ? kTcImageOps : kTcOps, 1);
    tc_add(kTcBytes, bytes);
    if (src == 1) {
        tc_add(kTcHostReadOps, 1);
        tc_add(kTcHostReadBytes, bytes);
    }
    if (dst == 1) {
        tc_add(kTcHostWriteOps, 1);
        tc_add(kTcHostWriteBytes, bytes);
    }
    if (src < 0 && dst < 0 && !image) tc_add(kTcUnknown, 1);
    if ((src == 1 || dst == 1) && !t.host) {
        t.host = true;
        tc_add(kTcHostBatches, 1);
    }
    Site* site = site_of(file, line);
    if (!site) {
        g_sites_lost.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    site->n[kSiteOps].fetch_add(1, std::memory_order_relaxed);
    if (src == 1) {
        site->n[kSiteHostReadOps].fetch_add(1, std::memory_order_relaxed);
        site->n[kSiteHostReadBytes].fetch_add(bytes, std::memory_order_relaxed);
    }
    if (dst == 1) {
        site->n[kSiteHostWriteOps].fetch_add(1, std::memory_order_relaxed);
        site->n[kSiteHostWriteBytes].fetch_add(bytes, std::memory_order_relaxed);
    }
}
}  // namespace

bool bb_transfer_census_on() { return g_tc_on; }

void bb_transfer_census(std::uint64_t out[kTcCounts]) {
    for (int k = 0; k < kTcCounts; ++k) out[k] = g_tc[k].load(std::memory_order_relaxed);
}

std::string bb_transfer_census_line(const std::uint64_t now[kTcCounts], const std::uint64_t before[kTcCounts], std::uint64_t flips) {
    std::uint64_t d[kTcCounts];
    for (int k = 0; k < kTcCounts; ++k) d[k] = now[k] - before[k];
    const double f = flips ? static_cast<double>(flips) : 1.0;
    char b[640];
    std::snprintf(b, sizeof(b),
                  "%llu buffer transfers (%.1f a flip, %.1f KiB a flip) and %llu buffer-image copies in %llu batches (%.2f a flip); reading host "
                  "memory %llu (%.2f a flip, %.2f KiB a flip), writing host memory %llu (%.2f a flip, %.2f KiB a flip); batches with any "
                  "%llu (%.2f a flip); buffers not known %llu",
                  static_cast<unsigned long long>(d[kTcOps]), d[kTcOps] / f, d[kTcBytes] / f / 1024.0, static_cast<unsigned long long>(d[kTcImageOps]),
                  static_cast<unsigned long long>(d[kTcBatches]), d[kTcBatches] / f, static_cast<unsigned long long>(d[kTcHostReadOps]),
                  d[kTcHostReadOps] / f, d[kTcHostReadBytes] / f / 1024.0, static_cast<unsigned long long>(d[kTcHostWriteOps]), d[kTcHostWriteOps] / f,
                  d[kTcHostWriteBytes] / f / 1024.0, static_cast<unsigned long long>(d[kTcHostBatches]), d[kTcHostBatches] / f,
                  static_cast<unsigned long long>(d[kTcUnknown]));
    return b;
}

std::vector<std::string> bb_transfer_census_sites(std::size_t most) {
    struct Row {
        std::string where;
        std::uint64_t n[kSiteCounts];
    };
    std::vector<Row> rows;
    for (Site& s : g_sites) {
        if (!s.used.load(std::memory_order_acquire)) continue;
        Row r;
        const char* base = s.file;
        for (const char* c = s.file; *c; ++c) {
            if (*c == '/' || *c == '\\') base = c + 1;
        }
        r.where = std::string(base) + ":" + std::to_string(s.line);
        for (int k = 0; k < kSiteCounts; ++k) r.n[k] = s.n[k].load(std::memory_order_relaxed);
        if (!r.n[kSiteOps]) continue;
        // (One site seen through two copies of its file's name: one row.)
        auto same = std::find_if(rows.begin(), rows.end(), [&](const Row& o) { return o.where == r.where; });
        if (same != rows.end()) {
            for (int k = 0; k < kSiteCounts; ++k) same->n[k] += r.n[k];
        } else {
            rows.push_back(std::move(r));
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.where < b.where; });
    // Lines of at most `most` characters, each entry "file:line ops host-read-ops host-write-ops host-read-bytes
    // host-write-bytes", entries apart by "; " (counts since the start).
    std::vector<std::string> out(1);
    for (const Row& r : rows) {
        char e[192];
        std::snprintf(e, sizeof(e), "%s %llu %llu %llu %llu %llu", r.where.c_str(), static_cast<unsigned long long>(r.n[kSiteOps]),
                      static_cast<unsigned long long>(r.n[kSiteHostReadOps]), static_cast<unsigned long long>(r.n[kSiteHostWriteOps]),
                      static_cast<unsigned long long>(r.n[kSiteHostReadBytes]), static_cast<unsigned long long>(r.n[kSiteHostWriteBytes]));
        if (!out.back().empty() && out.back().size() + 2 + std::strlen(e) > most) out.emplace_back();
        if (!out.back().empty()) out.back() += "; ";
        out.back() += e;
    }
    const std::uint64_t lost = g_sites_lost.load(std::memory_order_relaxed);
    if (lost) {
        if (!out.back().empty()) out.back() += "; ";
        out.back() += "lost " + std::to_string(lost);
    }
    return out;
}

VkResult bb_bind_buffer_memory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    const VkResult r = vkBindBufferMemory(device, buffer, memory, offset);
    if (g_tc_on && r == VK_SUCCESS) {
        const int host = bb_memory_host(reinterpret_cast<std::uint64_t>(memory));
        if (host >= 0) {
            std::unique_lock<std::shared_mutex> lk(g_tc_mu);
            g_tc_buffers[reinterpret_cast<std::uint64_t>(buffer)] = static_cast<std::uint8_t>(host);
        }
    }
    return r;
}

void bb_destroy_buffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* cb) {
    if (g_tc_on && buffer != VK_NULL_HANDLE) {
        std::unique_lock<std::shared_mutex> lk(g_tc_mu);
        g_tc_buffers.erase(reinterpret_cast<std::uint64_t>(buffer));
    }
    vkDestroyBuffer(device, buffer, cb);
}

void bb_cmd_copy_buffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, std::uint32_t n, const VkBufferCopy* regions, const char* file, int line) {
    if (g_tc_on) {
        std::uint64_t bytes = 0;
        for (std::uint32_t i = 0; i < n; ++i) bytes += regions[i].size;
        tc_note(cmd, tc_host(src), tc_host(dst), bytes, false, file, line);
    }
    vkCmdCopyBuffer(cmd, src, dst, n, regions);
}

void bb_cmd_fill_buffer(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, std::uint32_t data, const char* file, int line) {
    if (g_tc_on) tc_note(cmd, -1, tc_host(dst), size == VK_WHOLE_SIZE ? 0 : size, false, file, line);
    vkCmdFillBuffer(cmd, dst, offset, size, data);
}

void bb_cmd_update_buffer(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const void* data, const char* file, int line) {
    if (g_tc_on) tc_note(cmd, -1, tc_host(dst), size, false, file, line);
    vkCmdUpdateBuffer(cmd, dst, offset, size, data);
}

void bb_cmd_copy_buffer_to_image(VkCommandBuffer cmd, VkBuffer src, VkImage image, VkImageLayout layout, std::uint32_t n,
                                 const VkBufferImageCopy* regions, const char* file, int line) {
    if (g_tc_on) tc_note(cmd, tc_host(src), -1, 0, true, file, line);
    vkCmdCopyBufferToImage(cmd, src, image, layout, n, regions);
}

void bb_cmd_copy_image_to_buffer(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, VkBuffer dst, std::uint32_t n,
                                 const VkBufferImageCopy* regions, const char* file, int line) {
    if (g_tc_on) tc_note(cmd, -1, tc_host(dst), 0, true, file, line);
    vkCmdCopyImageToBuffer(cmd, image, layout, dst, n, regions);
}

void bb_cmd_pipeline_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep, std::uint32_t nm,
                             const VkMemoryBarrier* m, std::uint32_t nb, const VkBufferMemoryBarrier* b, std::uint32_t ni,
                             const VkImageMemoryBarrier* i) {
    if (g_tc_on && t_tc.cmd == cmd) t_tc.open = false;
    vkCmdPipelineBarrier(cmd, src, dst, dep, nm, m, nb, b, ni, i);
}
