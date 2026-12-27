#pragma once

// Who holds the device memory our allocations take (gpu_memtrack.cpp): every
// vkAllocateMemory in the files that include gpu_internal.h goes through
// bb_alloc_memory, which keeps its site (file:line) and, when one is set on
// the allocating thread, its owner - the report's name for what the memory is
// for ("upload staging", "image heap blocks"). Allocations made in a helper
// that many callers share (create_dev_buffer) are told apart that way.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

// The owner the allocations made on this thread inside its scope are counted
// under. `owner` must outlive the allocation (a string literal).
class MemOwner {
public:
    explicit MemOwner(const char* owner);
    ~MemOwner();
    MemOwner(const MemOwner&) = delete;
    MemOwner& operator=(const MemOwner&) = delete;

private:
    const char* prev_;
};
// The owner set on this thread now (MemOwner), or null.
const char* bb_memory_owner_now();

// What our allocations hold for one owner (or one site without an owner), by
// heap class: [0] the video memory heap (bb_memory_set_local_types), [1] other
// device-local heaps (a BAR window: video memory the CPU writes), [2] host
// memory (imports, staging). `peak`: the most it held in [0] and [1].
struct MemOwnerTotal {
    std::string name;
    std::uint64_t bytes[3] = {};
    std::uint64_t count = 0;
    std::uint64_t peak = 0;
};
std::vector<MemOwnerTotal> bb_memory_owner_totals();  // largest in video memory first
// The memory types of the device-local heaps other than the video memory
// heap's (a BAR window): what our allocations hold there is class 1.
void bb_memory_set_heap_classes(std::uint32_t other_device_types);
// The most our allocations have held in the video memory heap, and in every
// device-local heap together.
void bb_memory_peaks(std::uint64_t* local_peak, std::uint64_t* device_peak);

// The memory type of `type_bits` an allocation goes to when the one it asked for has no room: the first the CPU writes
// (host-visible and coherent) in a heap that is no video memory. UINT32_MAX where there is none (a GPU whose one heap is
// the machine's memory).
std::uint32_t written_host_type(const VkPhysicalDeviceMemoryProperties& mp, std::uint32_t type_bits);

// BBHOST_TEST_ALLOC_FAIL=<owner> (a test switch): the allocations of that owner (MemOwner's name, an underscore for a
// space: particle_quad_indices) in device-local memory fail with VK_ERROR_OUT_OF_DEVICE_MEMORY, as on a full card, so
// what falls back to host memory can be seen to. Null or empty: none do.
void bb_memory_test_fail(const char* owner);

// 1: `memory` (a VkDeviceMemory's handle) is host memory - a type outside the device-local heaps, or imported guest
// memory; 0: device-local; -1: not one of ours (allocated where gpu_internal.h's macros do not reach).
int bb_memory_host(std::uint64_t memory);

// BBHOST_TRANSFER_CENSUS=1 (host/transfer_census.cpp, gpu_internal.h's macros): the transfers recorded, by whether
// they read or write host memory. The counters, cumulative.
enum TransferCount : int {
    kTcOps,             // buffer copies, fills and updates
    kTcImageOps,        // buffer-image copies (counted, their bytes not)
    kTcBytes,           // the buffer transfers' bytes
    kTcBatches,         // transfer batches: runs of transfer commands between two pipeline barriers
    kTcHostReadOps,     // transfers reading host memory, and their bytes
    kTcHostReadBytes,
    kTcHostWriteOps,    // transfers writing host memory, and their bytes
    kTcHostWriteBytes,
    kTcHostBatches,     // batches holding any transfer that reads or writes host memory
    kTcUnknown,         // buffer transfers whose buffers the census does not know
    kTcCounts
};
bool bb_transfer_census_on();
void bb_transfer_census(std::uint64_t out[kTcCounts]);
// The difference of two readings over `flips` flips, as words.
std::string bb_transfer_census_line(const std::uint64_t now[kTcCounts], const std::uint64_t before[kTcCounts], std::uint64_t flips);
// The same by call site, counts since the start: entries "file:line ops host-read-ops host-write-ops host-read-bytes
// host-write-bytes" apart by "; ", in lines of at most `most` characters.
std::vector<std::string> bb_transfer_census_sites(std::size_t most);
