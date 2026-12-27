// The driver's pipeline cache as a file (host/gpu.cpp): whose it is, and when what the driver holds now is worth writing over
// it while the game runs. Pure: tests/pipeline_cache_file_test.cpp.
//
// A driver takes no data of another version's or another device's, and does not say so: vkCreatePipelineCache succeeds and the
// cache starts empty. Taken at its word, the file's size stood for what was saved, and the pipelines built again after a driver
// update were written only at the exit - never while the game ran, as the new cache stayed smaller than the old file - so a
// session that ended any other way built them all once more.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pipeline_cache_file {

// The device and the driver a cache belongs to (VkPhysicalDeviceProperties' vendorID, deviceID, pipelineCacheUUID).
struct Id {
    std::uint32_t vendor = 0;
    std::uint32_t device = 0;
    std::uint8_t uuid[16] = {};
};

// Whether the bytes begin with this device's and driver's header: Vulkan's VkPipelineCacheHeaderVersionOne, little endian - its
// length (32 or more), its version (1), the vendor, the device, the driver's cache id.
inline bool is_ours(const char* data, std::size_t size, const Id& ours) {
    std::uint32_t head[4];
    if (size < sizeof head + sizeof ours.uuid) return false;
    std::memcpy(head, data, sizeof head);
    return head[0] >= sizeof head + sizeof ours.uuid && head[0] <= size && head[1] == 1 && head[2] == ours.vendor && head[3] == ours.device &&
           std::memcmp(data + sizeof head, ours.uuid, sizeof ours.uuid) == 0;
}

// Whether a save while the game runs writes the file: only for 4 MiB or 2% more than it holds, as it is written whole. A cache
// under half the file holds none of it (the driver did not take it): what is there is all new. One a little smaller is the
// file taken (AMD's Windows driver can give back a few KiB less than it read: 41,797 KiB in, 41,788 out).
inline bool worth_writing(std::size_t size, std::size_t saved) {
    if (size < saved / 2) saved = 0;
    return size >= saved + std::max<std::size_t>(std::size_t{4} << 20, saved / 50);
}

}  // namespace pipeline_cache_file
