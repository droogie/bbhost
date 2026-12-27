// The device memory tracker's owners and heap classes (host/gpu_memtrack.cpp),
// without a GPU: vkAllocateMemory and vkFreeMemory are this file's fakes, so
// the tracker's bookkeeping is all that runs.
#include <vulkan/vulkan.h>

#include "host/gpu_memtrack.h"
#include "host/slow_calls.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

VkResult bb_alloc_memory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* cb, VkDeviceMemory* out,
                         const char* file, int line, const slow_calls::Site& site);
void bb_free_memory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* cb, const slow_calls::Site& site);
void bb_memory_set_local_types(std::uint32_t types);
std::uint64_t bb_memory_local_bytes();
void bb_memory_test_limit(std::uint32_t types, std::uint64_t bytes);

namespace {
std::uint64_t g_next = 0x1000;
int g_failures = 0;
}  // namespace

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
                                                           VkDeviceMemory* out) {
    *out = reinterpret_cast<VkDeviceMemory>(g_next);
    g_next += 0x1000;
    return VK_SUCCESS;
}
extern "C" VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {}
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void**) {
    return VK_ERROR_MEMORY_MAP_FAILED;
}
// What the allocations' timing (host/slow_calls.cpp) asks the rest of bbhost.
std::uint64_t hle_gnm_flip_calls() { return 0; }
bool host_thread_name(char*, std::size_t) { return false; }
void host_gpu_phase_add(int, std::uint64_t) {}

namespace {
constexpr std::uint64_t kMiB = 1ull << 20;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

constexpr slow_calls::Site kSite{slow_calls::kAllocateMemory, "src/host/fake.cpp", 1};
constexpr slow_calls::Site kFreeSite{slow_calls::kFreeMemory, "src/host/fake.cpp", 2};

VkDeviceMemory alloc(std::uint32_t type, std::uint64_t bytes, int line) {
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = bytes;
    mai.memoryTypeIndex = type;
    VkDeviceMemory m = VK_NULL_HANDLE;
    if (bb_alloc_memory(VK_NULL_HANDLE, &mai, nullptr, &m, "src/host/fake.cpp", line, kSite) != VK_SUCCESS) return VK_NULL_HANDLE;
    return m;
}

const MemOwnerTotal* find(const std::vector<MemOwnerTotal>& v, const std::string& name) {
    for (const MemOwnerTotal& t : v) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

constexpr VkMemoryPropertyFlags kLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kWritten = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

struct Type {
    std::uint32_t heap;
    VkMemoryPropertyFlags flags;
};
// A device's memory: whether each heap is device-local, and the types.
VkPhysicalDeviceMemoryProperties device(const std::vector<bool>& heaps, const std::vector<Type>& types) {
    VkPhysicalDeviceMemoryProperties mp{};
    for (const bool local : heaps) mp.memoryHeaps[mp.memoryHeapCount++].flags = local ? VK_MEMORY_HEAP_DEVICE_LOCAL_BIT : 0;
    for (const Type& t : types) mp.memoryTypes[mp.memoryTypeCount++] = {t.flags, t.heap};
    return mp;
}

// Where an allocation goes when the type it asked for has no room (written_host_type).
void host_types() {
    // NVIDIA's: host memory's first type is one the CPU cannot map; the window of video memory the CPU writes comes last.
    const auto nvidia = device({true, false, true}, {{1, 0}, {0, kLocal}, {1, kWritten}, {1, kWritten | kCached}, {2, kLocal | kWritten}});
    check(written_host_type(nvidia, ~0u) == 2, "NVIDIA: the first type in host memory the CPU writes");
    check(written_host_type(nvidia, ~(1u << 2)) == 3, "a type the buffer cannot take is passed over");
    check(written_host_type(nvidia, 1u << 4) == UINT32_MAX && written_host_type(nvidia, 1u << 0) == UINT32_MAX && written_host_type(nvidia, 0) == UINT32_MAX,
          "never video memory, nor host memory the CPU cannot write");
    // A driver that lists the window of video memory first.
    const auto window_first = device({true, false}, {{0, kLocal}, {0, kLocal | kWritten}, {1, kWritten}, {1, kWritten | kCached}});
    check(written_host_type(window_first, ~0u) == 2, "a window of video memory listed first is passed over");
    // Host memory that is visible and not coherent: its writes would need flushing.
    const auto flushed = device({true, false}, {{0, kLocal}, {1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | kCached}});
    check(written_host_type(flushed, ~0u) == UINT32_MAX, "not coherent: not taken");
    // One heap, the machine's memory (Intel's built-in graphics, the software driver): nowhere else to go.
    const auto one_heap = device({true}, {{0, kLocal}, {0, kLocal | kWritten}});
    check(written_host_type(one_heap, ~0u) == UINT32_MAX, "one heap: none");
}

// BBHOST_TEST_ALLOC_FAIL: one owner's device-local allocations fail, nothing else, and nothing of them is counted.
void failing_owner() {
    const std::uint64_t held = bb_memory_local_bytes();
    bb_memory_test_fail("lists");
    {
        MemOwner own("lists");
        check(alloc(0, 1 * kMiB, 60) == VK_NULL_HANDLE, "the owner's in video memory fail");
        check(alloc(1, 1 * kMiB, 61) == VK_NULL_HANDLE, "and in the window the CPU writes");
        check(alloc(2, 1 * kMiB, 62) != VK_NULL_HANDLE, "not in host memory");
        MemOwner inner("lists of another");
        check(alloc(1, 1 * kMiB, 63) != VK_NULL_HANDLE, "another owner's do not");
        bb_memory_test_fail("lists_of_another");
        check(alloc(1, 1 * kMiB, 66) == VK_NULL_HANDLE, "a name of several words, as a run's settings write it");
        bb_memory_test_fail("lists");
    }
    check(alloc(1, 1 * kMiB, 64) != VK_NULL_HANDLE, "nor those without an owner");
    check(bb_memory_local_bytes() == held, "a failed one is not counted");
    for (const char* none : {static_cast<const char*>(nullptr), ""}) {
        bb_memory_test_fail(none);
        MemOwner own("lists");
        check(alloc(1, 1 * kMiB, 65) != VK_NULL_HANDLE, "switched off");
    }
}
}  // namespace

int main() {
    // Type 0 is the video memory heap's, type 1 another device-local heap's
    // (a BAR window), type 2 host memory's.
    bb_memory_set_local_types(1u << 0);
    bb_memory_set_heap_classes((1u << 1) | (1u << 0));  // the video memory heap's own type is left out of class 1

    VkDeviceMemory a0, a1, a2, b0, s0;
    {
        MemOwner own("rings");
        a0 = alloc(0, 10 * kMiB, 10);
        a1 = alloc(1, 2 * kMiB, 11);
        {
            MemOwner inner("mirrors");
            b0 = alloc(0, 64 * kMiB, 12);
        }
        a2 = alloc(2, 5 * kMiB, 13);  // back to "rings" once the inner scope ends
    }
    s0 = alloc(0, 1 * kMiB, 42);  // no owner: its site stands for it

    std::vector<MemOwnerTotal> v = bb_memory_owner_totals();
    const MemOwnerTotal* rings = find(v, "rings");
    const MemOwnerTotal* mirrors = find(v, "mirrors");
    const MemOwnerTotal* site = find(v, "fake.cpp:42");
    check(rings && rings->bytes[0] == 10 * kMiB && rings->bytes[1] == 2 * kMiB && rings->bytes[2] == 5 * kMiB && rings->count == 3,
          "an owner's bytes by heap class");
    check(mirrors && mirrors->bytes[0] == 64 * kMiB && mirrors->count == 1, "a nested owner");
    check(site && site->bytes[0] == 1 * kMiB, "no owner: the site");
    check(!v.empty() && v[0].name == "mirrors", "largest in video memory first");
    check(bb_memory_local_bytes() == 75 * kMiB, "video memory bytes: classes 0 only");
    std::uint64_t local_peak = 0, device_peak = 0;
    bb_memory_peaks(&local_peak, &device_peak);
    check(local_peak == 75 * kMiB && device_peak == 77 * kMiB, "the peaks");

    // Freed: the owner's bytes go, its peak stays.
    bb_free_memory(VK_NULL_HANDLE, b0, nullptr, kFreeSite);
    bb_free_memory(VK_NULL_HANDLE, a0, nullptr, kFreeSite);
    v = bb_memory_owner_totals();
    mirrors = find(v, "mirrors");
    rings = find(v, "rings");
    check(!mirrors || (mirrors->bytes[0] == 0 && mirrors->peak == 64 * kMiB), "a freed owner keeps its peak");
    check(rings && rings->bytes[0] == 0 && rings->bytes[1] == 2 * kMiB && rings->peak == 12 * kMiB, "an owner after a free");
    check(bb_memory_local_bytes() == 1 * kMiB, "video memory bytes after the frees");
    bb_memory_peaks(&local_peak, &device_peak);
    check(local_peak == 75 * kMiB, "the peak after the frees");

    // BBHOST_TEST_VRAM_MB's limit still refuses past it, and counts nothing.
    bb_memory_test_limit(1u << 0, 4 * kMiB);
    check(alloc(0, 2 * kMiB, 50) != VK_NULL_HANDLE, "within the test limit");
    check(alloc(0, 3 * kMiB, 51) == VK_NULL_HANDLE, "past the test limit");
    check(bb_memory_local_bytes() == 3 * kMiB, "a refused allocation is not counted");

    host_types();
    failing_owner();

    bb_free_memory(VK_NULL_HANDLE, a1, nullptr, kFreeSite);
    bb_free_memory(VK_NULL_HANDLE, a2, nullptr, kFreeSite);
    bb_free_memory(VK_NULL_HANDLE, s0, nullptr, kFreeSite);
    if (g_failures) return 1;
    std::printf("gpu_memtrack_test: ok\n");
    return 0;
}
