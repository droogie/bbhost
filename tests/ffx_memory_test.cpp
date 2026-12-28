// host/ffx_memory.h: AMD's FidelityFX library kept out of the memory a GPU
// does not cache. The library's own rule for a picture of its own - the last
// memory type that is device-local and not host-visible - picks from what the
// look-up handed to it says, on the memory types of a Steam Deck, of a card
// without such types and of a driver with one type; what the look-up answers
// for the memory requirements and for everything else; and the switch.
#include "host/ffx_memory.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fail;
}

constexpr VkMemoryPropertyFlags kLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, kVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                kCoherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, kCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                kUncached = VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

VkPhysicalDeviceMemoryProperties types(std::initializer_list<VkMemoryPropertyFlags> flags) {
    VkPhysicalDeviceMemoryProperties mp{};
    for (const VkMemoryPropertyFlags f : flags) mp.memoryTypes[mp.memoryTypeCount++].propertyFlags = f;
    return mp;
}
// A Steam Deck's under Mesa 25, in its driver's order.
VkPhysicalDeviceMemoryProperties deck() {
    return types({kLocal, kLocal, kVisible | kCoherent, kLocal | kVisible | kCoherent, kLocal | kVisible | kCoherent, kVisible | kCoherent | kCached,
                  kVisible | kCoherent | kCached, kLocal | kUncached, kVisible | kCoherent | kUncached, kLocal | kVisible | kCoherent | kUncached,
                  kVisible | kCoherent | kCached | kUncached});
}

// A Radeon 680M's under AMD's own driver for Windows (26.7): every type twice, the uncached ones behind either set. It lets a
// buffer or an image lie in the first four alone.
VkPhysicalDeviceMemoryProperties radeon_windows() {
    const VkMemoryPropertyFlags v = kVisible | kCoherent;
    return types({kLocal, v, kLocal | v, v | kCached, kLocal | kUncached, v | kUncached, kLocal | v | kUncached, v | kCached | kUncached,
                  kLocal, v, kLocal | v, v | kCached, kLocal | kUncached, v | kUncached, kLocal | v | kUncached, v | kCached | kUncached});
}

// The type AMD's backend takes for a picture on the device (ffx_vk.cpp, findMemoryTypeIndex): every type that fits, the last one kept.
int amds_choice(const VkPhysicalDeviceMemoryProperties& mp, std::uint32_t allowed) {
    int best = -1;
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((allowed & (1u << i)) && (mp.memoryTypes[i].propertyFlags & kLocal) && !(mp.memoryTypes[i].propertyFlags & kVisible)) best = static_cast<int>(i);
    return best;
}

// The device: what its driver says of every buffer and image, and which of its functions it has.
constexpr VkMemoryRequirements kSaid{0x12340, 0x100, 0x7ff};
std::uint32_t g_types = kSaid.memoryTypeBits;
bool g_has_khr = true;
int g_asked = 0;
VKAPI_ATTR void VKAPI_CALL driver_buffer(VkDevice, VkBuffer, VkMemoryRequirements* r) { ++g_asked, *r = kSaid, r->memoryTypeBits = g_types; }
VKAPI_ATTR void VKAPI_CALL driver_image(VkDevice, VkImage, VkMemoryRequirements* r) { ++g_asked, *r = kSaid, r->memoryTypeBits = g_types, r->size *= 2; }
VKAPI_ATTR void VKAPI_CALL driver_buffer2(VkDevice, const VkBufferMemoryRequirementsInfo2*, VkMemoryRequirements2* r) {
    ++g_asked, r->memoryRequirements = kSaid, r->memoryRequirements.memoryTypeBits = g_types, r->memoryRequirements.size *= 3;
}
VKAPI_ATTR void VKAPI_CALL driver_other(VkDevice) {}

template <class Fn>
Fn of(PFN_vkGetDeviceProcAddr look_up, const char* name) {
    return reinterpret_cast<Fn>(look_up(VK_NULL_HANDLE, name));
}
bool as_said(const VkMemoryRequirements& r, std::uint32_t times, std::uint32_t allowed) {
    return r.size == kSaid.size * times && r.alignment == kSaid.alignment && r.memoryTypeBits == allowed;
}
}  // namespace

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice, const char* name) {
    if (!std::strcmp(name, "vkGetBufferMemoryRequirements")) return reinterpret_cast<PFN_vkVoidFunction>(&driver_buffer);
    if (!std::strcmp(name, "vkGetImageMemoryRequirements")) return reinterpret_cast<PFN_vkVoidFunction>(&driver_image);
    if (!std::strcmp(name, "vkGetBufferMemoryRequirements2")) return reinterpret_cast<PFN_vkVoidFunction>(&driver_buffer2);
    if (!std::strcmp(name, "vkGetBufferMemoryRequirements2KHR")) return g_has_khr ? reinterpret_cast<PFN_vkVoidFunction>(&driver_buffer2) : nullptr;
    if (!std::strcmp(name, "vkGetImageMemoryRequirements2")) return nullptr;
    return !std::strncmp(name, "vk", 2) ? reinterpret_cast<PFN_vkVoidFunction>(&driver_other) : nullptr;
}

int main() {
    host_log_decide(true);
    unsetenv("BBHOST_FFX_UNCACHED");

    // The rule by itself.
    const VkPhysicalDeviceMemoryProperties d = deck();
    check(ffx_memory::uncached_types(d) == 0x780, "a Deck's types 7 to 10 are the uncached ones");
    check(amds_choice(d, 0x7ff) == 7, "as the driver has it, AMD's library takes a Deck's type 7, an uncached one");
    check(amds_choice(d, ffx_memory::kept(0x7ff, 0x780)) == 1, "without them it takes type 1, an ordinary one");
    check(ffx_memory::kept(0x7ff, 0x780) == 0x7f, "every other type stays");
    check(ffx_memory::kept(0x700, 0x780) == 0x700, "what can lie in uncached memory alone keeps all it had");
    check(ffx_memory::kept(0x781, 0x780) == 0x1, "one ordinary type is enough");
    check(ffx_memory::kept(0x55, 0) == 0x55, "nothing to leave out, nothing left out");
    const VkPhysicalDeviceMemoryProperties w = radeon_windows();
    check(ffx_memory::uncached_types(w) == 0xf0f0, "the Radeon's under Windows: types 4 to 7 and 12 to 15");
    check(amds_choice(w, 0xf) == 0 && ffx_memory::kept(0xf, 0xf0f0) == 0xf, "there AMD's library takes type 0, an ordinary one, and nothing is left out");
    check(amds_choice(w, ffx_memory::kept(0xffff, 0xf0f0)) == 8, "nor would it take another if all of them were offered");
    // Either flag by itself makes a type one of them.
    check(ffx_memory::uncached_types(types({kLocal, kLocal | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD, kLocal | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD})) == 0x6,
          "device-coherent and device-uncached, each by itself");

    // A card without such types, and a driver with one: the device's own look-up, nothing in between.
    check(ffx_memory::look_up(types({0, kLocal, kVisible | kCoherent, kVisible | kCoherent | kCached, kLocal | kVisible | kCoherent})) == &vkGetDeviceProcAddr,
          "no such types: the device's own look-up");
    check(ffx_memory::look_up(types({kLocal | kVisible | kCoherent | kCached})) == &vkGetDeviceProcAddr, "one type: the device's own look-up");
    check(ffx_memory::look_up(VkPhysicalDeviceMemoryProperties{}) == &vkGetDeviceProcAddr, "types not known: the device's own look-up");

    // The Deck's: the three requirements by our functions, everything else the device's.
    const PFN_vkGetDeviceProcAddr ours = ffx_memory::look_up(d);
    check(ours != &vkGetDeviceProcAddr, "a Deck: a look-up of ours");
    check(ours(VK_NULL_HANDLE, "vkCmdDispatch") == reinterpret_cast<PFN_vkVoidFunction>(&driver_other), "a function of no interest is the device's own");
    check(ours(VK_NULL_HANDLE, "vkGetImageMemoryRequirements2") == nullptr && ours(VK_NULL_HANDLE, "nothing") == nullptr, "one the device lacks stays absent");
    VkMemoryRequirements r{};
    of<PFN_vkGetBufferMemoryRequirements>(ours, "vkGetBufferMemoryRequirements")(VK_NULL_HANDLE, VK_NULL_HANDLE, &r);
    check(as_said(r, 1, 0x7f), "a buffer's requirements, without the uncached types");
    of<PFN_vkGetImageMemoryRequirements>(ours, "vkGetImageMemoryRequirements")(VK_NULL_HANDLE, VK_NULL_HANDLE, &r);
    check(as_said(r, 2, 0x7f), "an image's");
    for (const char* name : {"vkGetBufferMemoryRequirements2", "vkGetBufferMemoryRequirements2KHR"}) {
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
        VkMemoryRequirements2 r2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dedicated, {}};
        const VkBufferMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2, nullptr, VK_NULL_HANDLE};
        of<PFN_vkGetBufferMemoryRequirements2>(ours, name)(VK_NULL_HANDLE, &info, &r2);
        check(as_said(r2.memoryRequirements, 3, 0x7f) && r2.pNext == &dedicated && r2.sType == VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, name);
    }
    check(g_asked == 4, "the device was asked each time, once");
    g_types = 0x700;
    of<PFN_vkGetImageMemoryRequirements>(ours, "vkGetImageMemoryRequirements")(VK_NULL_HANDLE, VK_NULL_HANDLE, &r);
    check(as_said(r, 2, 0x700), "an image that can lie nowhere else keeps its types");
    g_types = kSaid.memoryTypeBits;
    g_has_khr = false;
    check(ours(VK_NULL_HANDLE, "vkGetBufferMemoryRequirements2KHR") == nullptr, "the extension's name on a device without it: absent");
    VkMemoryRequirements2 r2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
    const VkBufferMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2, nullptr, VK_NULL_HANDLE};
    of<PFN_vkGetBufferMemoryRequirements2>(ours, "vkGetBufferMemoryRequirements2")(VK_NULL_HANDLE, &info, &r2);
    check(as_said(r2.memoryRequirements, 3, 0x7f), "... and its other name works on");

    // The switch: as the library has it.
    setenv("BBHOST_FFX_UNCACHED", "1", 1);
    check(ffx_memory::look_up(d) == &vkGetDeviceProcAddr, "BBHOST_FFX_UNCACHED=1: the device's own look-up");
    setenv("BBHOST_FFX_UNCACHED", "0", 1);
    check(ffx_memory::look_up(d) != &vkGetDeviceProcAddr, "BBHOST_FFX_UNCACHED=0: ours");

    if (g_fail) return 1;
    std::printf("ffx_memory_test: ok\n");
    return 0;
}
