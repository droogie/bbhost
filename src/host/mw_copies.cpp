// Stage 7 (host/mw_native.h): the middleware's
// vertex and index bytes whose answers are known - its library writes them
// on the CPU before the draw and keeps them until the draw has run (YEBIS's
// Map contract) - copied once each into a buffer of their own, found again
// by their bytes. A YEBIS draw's geometry is the same few hundred bytes at
// every draw of every frame (its full-screen triangles), so the copies are
// few and made once.
//
// The command processor makes them (as it draws such a draw in order, under
// g.mu); the pool's commits (S7.2, BBHOST_YEBIS_LISTS) find them from any
// thread (find, without a lock), by the guest range and a hash of the bytes
// the range holds now -
// a range whose bytes changed is another copy, never this one. An entry is
// written whole before it is published (its address stored last, release)
// and never changes after; the buffer is never written where an entry lies.
// Full (its slots or its bytes), no copy is made: the draw takes today's
// lookups in order.
//
// Bytes are copied the second time they are seen, at a later flip than the
// first: a range its library rewrites every frame (a sprite that moves) is
// drawn from its snapshot as before and never fills the buffer, while the
// full-screen triangles every frame draws are copied at their second frame.
// BBHOST_MW_COPIES=0: none made - every such range is copied as its draw
// records (the snapshot ring), as one seen for the first time is.
//
// The buffer is memory the CPU writes and the GPU only reads: on a discrete
// GPU staged (rings_staged: device-local, a copy going across with the
// recording that made it); video memory on an integrated GPU, or where the
// rings go in video memory the CPU writes (rings_in_vram) while its heap's
// budget leaves room, host memory otherwise - the per-draw snapshot (and,
// with its ring in host memory, the staging copy of it into video memory)
// these records took before is made once.
#include "hle/modules.h"
#include "host/gpu_internal.h"
#include "host/vertex_plan.h"
#include "log.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace gpu {
namespace mw_copies {
namespace {

constexpr std::uint32_t kSlots = 8192;  // open addressing, never removed
constexpr VkDeviceSize kBytes = 4ull << 20;
constexpr VkDeviceSize kAlign = 256;

struct Slot {
    std::atomic<std::uint64_t> h1{0};  // 0: empty; stored last
    std::uint64_t h2 = 0;
    std::uint32_t bytes = 0, at = 0;
};
Slot g_slots[kSlots];
std::atomic<VkBuffer> g_buffer{VK_NULL_HANDLE};
VkDeviceMemory g_memory = VK_NULL_HANDLE;
std::uint8_t* g_map = nullptr;
bool g_failed = false;
VkDeviceSize g_used = 0;   // under g.mu
std::uint32_t g_slots_used = 0;  // under g.mu
std::atomic<std::uint64_t> g_made{0}, g_found{0}, g_missed{0}, g_full{0}, g_first{0};
// The bytes seen once (their key and flip), by slot: under g.mu.
struct Seen {
    std::uint64_t h1 = 0, flip = 0;
};
Seen g_seen[kSlots];

std::uint32_t slot_of(const Key& k, std::uint32_t bytes) {
    return static_cast<std::uint32_t>((k.h1 ^ (static_cast<std::uint64_t>(bytes) << 40)) >> 32) & (kSlots - 1);
}

bool make_buffer_locked() {
    // Staged (rings_staged): device-local, each copy going across with the recording that made it.
    if (rings_staged()) {
        DevBuffer mb;
        if (create_staged_ring(kStagedMw, mb, kBytes,
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               "the middleware's geometry copies", "middleware geometry copies")) {
            g_memory = mb.memory;
            g_map = static_cast<std::uint8_t*>(mb.map);
            g_buffer.store(mb.buffer, std::memory_order_release);
            host_log("render: the middleware's known geometry is copied once by its contents into a %llu MiB buffer staged into video "
                     "memory (stage 7)",
                     static_cast<unsigned long long>(kBytes >> 20));
            return true;
        }
    }
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kBytes;
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(g.device, &bci, nullptr, &buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g.device, buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t type = UINT32_MAX;
    std::string note;
    if (g.integrated || rings_in_vram()) type = find_memory_type(req.memoryTypeBits, visible | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type != UINT32_MAX && !ring_fits_budget(type, req.size, "the middleware's geometry copies", &note)) type = UINT32_MAX;
    const bool device_local = type != UINT32_MAX;
    if (type == UINT32_MAX) type = find_memory_type(req.memoryTypeBits, visible);
    mai.memoryTypeIndex = type;
    {
        MemOwner own_mem("middleware geometry copies");
        if (type == UINT32_MAX || vkAllocateMemory(g.device, &mai, nullptr, &g_memory) != VK_SUCCESS) {
            vkDestroyBuffer(g.device, buffer, nullptr);
            return false;
        }
    }
    vkBindBufferMemory(g.device, buffer, g_memory, 0);
    void* p = nullptr;
    if (vkMapMemory(g.device, g_memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
    g_map = static_cast<std::uint8_t*>(p);
    g_buffer.store(buffer, std::memory_order_release);
    host_log("render: the middleware's known geometry is copied once by its contents into a %llu MiB buffer in %s (stage 7)",
             static_cast<unsigned long long>(kBytes >> 20), device_local ? "video memory the CPU writes" : "host memory the GPU reads");
    return true;
}

}  // namespace

Key key_of(std::uint64_t va, std::uint32_t bytes) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va));
    std::uint64_t h1 = 1469598103934665603ull ^ bytes, h2 = 0x6a09e667f3bcc909ull ^ (static_cast<std::uint64_t>(bytes) << 17);
    std::uint32_t k = 0;
    for (; k + 8 <= bytes; k += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + k, 8);
        h1 = (h1 ^ w) * 1099511628211ull;
        h2 = (h2 + w) * 0x9e3779b97f4a7c15ull;
        h2 ^= h2 >> 29;
    }
    for (; k < bytes; ++k) {
        h1 = (h1 ^ p[k]) * 1099511628211ull;
        h2 = (h2 + p[k]) * 0xbf58476d1ce4e5b9ull;
        h2 ^= h2 >> 31;
    }
    return {h1 | 1, h2};
}

bool find(std::uint32_t bytes, const Key& key, Located& out) {
    const VkBuffer buffer = g_buffer.load(std::memory_order_acquire);
    if (!buffer || !bytes) return false;
    for (std::uint32_t i = 0, s = slot_of(key, bytes); i < kSlots; ++i, s = (s + 1) & (kSlots - 1)) {
        const std::uint64_t h1 = g_slots[s].h1.load(std::memory_order_acquire);
        if (!h1) break;
        if (h1 == key.h1 && g_slots[s].h2 == key.h2 && g_slots[s].bytes == bytes) {
            put_place(out, buffer, g_slots[s].at, bytes);
            g_found.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    g_missed.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool on() {
    static const bool v = [] {
        const char* e = std::getenv("BBHOST_MW_COPIES");
        return !(e && e[0] == '0');
    }();
    return v;
}

bool make_locked(std::uint64_t va, std::uint32_t bytes, Located& out, bool index) {
    if (!on() || !va || !bytes || bytes > (1u << 20) || !hle_kernel_va_mapped(va, bytes)) return false;
    // A vertex record's copy lies on its own low byte (host/vertex_plan.h vertex_copy_pad): the same bytes at
    // another low byte are another copy.
    Key key = key_of(va, bytes);
    const VkDeviceSize pad = index ? 0 : vertex_copy_pad(0, va);
    if (!index) key.h2 ^= (pad + 1) * 0x9e3779b97f4a7c15ull;
    if (find(bytes, key, out)) return true;
    if (g_failed) return false;
    {
        Seen& seen = g_seen[slot_of(key, bytes)];
        const std::uint64_t flip = hle_video_flip_count();
        if (seen.h1 != key.h1 || seen.flip == flip) {  // (first seen, or again within its first flip)
            if (seen.h1 != key.h1) seen = {key.h1, flip};
            g_first.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    if (!g_buffer.load(std::memory_order_relaxed) && !make_buffer_locked()) {
        g_failed = true;
        return false;
    }
    const VkDeviceSize need = (pad + static_cast<VkDeviceSize>(bytes) + kAlign - 1) & ~(kAlign - 1);
    if (g_used + need > kBytes || g_slots_used >= kSlots / 2) {  // (full: its draws take the snapshot as they record)
        g_full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::uint32_t s = slot_of(key, bytes);
    while (g_slots[s].h1.load(std::memory_order_relaxed)) s = (s + 1) & (kSlots - 1);
    const std::uint32_t at = static_cast<std::uint32_t>(g_used + pad);
    std::memcpy(g_map + at, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), bytes);
    staged_note(kStagedMw, at, bytes);  // (staged: across with this recording, before any draw reads it)
    g_used += need;
    ++g_slots_used;
    g_slots[s].h2 = key.h2;
    g_slots[s].bytes = bytes;
    g_slots[s].at = at;
    g_slots[s].h1.store(key.h1, std::memory_order_release);
    g_made.fetch_add(1, std::memory_order_relaxed);
    put_place(out, g_buffer.load(std::memory_order_relaxed), at, bytes);
    return true;
}

std::string report() {
    if (!g_made.load() && !g_missed.load()) return std::string();
    char b[260];
    std::snprintf(b, sizeof(b), "copies made %llu (%llu KiB), found %llu, not found %llu (first seen: their snapshot %llu), not made (full) %llu",
                  static_cast<unsigned long long>(g_made.load()), static_cast<unsigned long long>(g_used >> 10),
                  static_cast<unsigned long long>(g_found.load()), static_cast<unsigned long long>(g_missed.load()),
                  static_cast<unsigned long long>(g_first.load()), static_cast<unsigned long long>(g_full.load()));
    return b;
}

}  // namespace mw_copies
}  // namespace gpu
