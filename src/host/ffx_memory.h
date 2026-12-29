#pragma once

// AMD's FidelityFX library, kept out of the memory a GPU does not cache.
//
// The Vulkan backend of AMD's FidelityFX SDK (backend/vk/ffx_vk.cpp, findMemoryTypeIndex) puts the pictures FSR works on
// into the LAST memory type that is device-local and that the host does not see. Mesa's driver for AMD's GPUs lists the
// types of VK_AMD_device_coherent_memory behind the ordinary ones and offers them for every buffer and image, so there the
// last is one that no cache of the GPU holds: each texel written, and each atomic, goes out to the memory. On a Steam
// Deck, for a picture of 1280x800, FSR 3 took 6.6 ms a frame at Native AA where it takes 3.5 in ordinary memory, 4.0 at
// Quality where it takes 2.9, and frame generation 23 ms a picture where it takes 5.4 to 5.7. (Nor may a device made
// without that extension's feature, as bbhost's is, allocate from them at all. AMD's own driver for Windows lists them
// too, but offers them for nothing.)
//
// The backend asks for its Vulkan functions at a look-up it is handed. The one made here is the device's own, except that
// the memory requirements of a buffer or an image leave those types out: the last that is left is an ordinary one.
//   BBHOST_FFX_UNCACHED=1   as the library has it, for a comparison

#include "log.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ffx_memory {

// The device's memory types that its GPU does not cache, a bit each.
inline std::uint32_t uncached_types(const VkPhysicalDeviceMemoryProperties& mp) {
    std::uint32_t types = 0;
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD)) types |= 1u << i;
    return types;
}

// The types a resource may lie in, without the `uncached` ones - with them where there is no other.
inline std::uint32_t kept(std::uint32_t types, std::uint32_t uncached) { return types & ~uncached ? types & ~uncached : types; }

namespace detail {

inline std::atomic<std::uint32_t> g_uncached{0};
inline std::atomic<PFN_vkGetBufferMemoryRequirements> g_buffer{nullptr};
inline std::atomic<PFN_vkGetBufferMemoryRequirements2> g_buffer2{nullptr};
inline std::atomic<PFN_vkGetImageMemoryRequirements> g_image{nullptr};

inline void leave_out(VkMemoryRequirements& r) {
    const std::uint32_t uncached = g_uncached.load(std::memory_order_relaxed), types = kept(r.memoryTypeBits, uncached);
    if (types == r.memoryTypeBits) return;
    r.memoryTypeBits = types;
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
        host_log("upscaler: AMD's library is kept out of the memory this GPU does not cache (its types %#x; host/ffx_memory.h)", uncached);
}
inline VKAPI_ATTR void VKAPI_CALL of_buffer(VkDevice device, VkBuffer buffer, VkMemoryRequirements* r) {
    g_buffer.load(std::memory_order_acquire)(device, buffer, r);
    leave_out(*r);
}
inline VKAPI_ATTR void VKAPI_CALL of_buffer2(VkDevice device, const VkBufferMemoryRequirementsInfo2* buffer, VkMemoryRequirements2* r) {
    g_buffer2.load(std::memory_order_acquire)(device, buffer, r);
    leave_out(r->memoryRequirements);
}
inline VKAPI_ATTR void VKAPI_CALL of_image(VkDevice device, VkImage image, VkMemoryRequirements* r) {
    g_image.load(std::memory_order_acquire)(device, image, r);
    leave_out(*r);
}

// The device's function `f`, kept in `at`, and `ours` in its place; none where the device has none.
template <class Fn>
PFN_vkVoidFunction in_place_of(PFN_vkVoidFunction f, std::atomic<Fn>& at, Fn ours) {
    if (!f) return nullptr;
    at.store(reinterpret_cast<Fn>(f), std::memory_order_release);
    return reinterpret_cast<PFN_vkVoidFunction>(ours);
}
inline VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL look_up(VkDevice device, const char* name) {
    const PFN_vkVoidFunction f = vkGetDeviceProcAddr(device, name);
    if (!std::strcmp(name, "vkGetBufferMemoryRequirements")) return in_place_of(f, g_buffer, &of_buffer);
    if (!std::strcmp(name, "vkGetBufferMemoryRequirements2") || !std::strcmp(name, "vkGetBufferMemoryRequirements2KHR"))
        return in_place_of(f, g_buffer2, &of_buffer2);
    if (!std::strcmp(name, "vkGetImageMemoryRequirements")) return in_place_of(f, g_image, &of_image);
    return f;
}

}  // namespace detail

// The look-up of device functions to hand to AMD's library, for a device whose memory is `mp`: vkGetDeviceProcAddr itself
// where the GPU caches all of it.
inline PFN_vkGetDeviceProcAddr look_up(const VkPhysicalDeviceMemoryProperties& mp) {
    const char* e = std::getenv("BBHOST_FFX_UNCACHED");
    const std::uint32_t uncached = e && e[0] == '1' ? 0 : uncached_types(mp);
    detail::g_uncached.store(uncached, std::memory_order_relaxed);
    return uncached ? &detail::look_up : &vkGetDeviceProcAddr;
}

}  // namespace ffx_memory
