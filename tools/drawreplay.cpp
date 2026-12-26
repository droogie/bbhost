// drawreplay: run a BBHOST_CAPTURE_DRAW capture on its own Vulkan device from
// its manifest and blobs alone.
//
//   drawreplay <capture-dir> [--out DIR] [--atol X] [--rtol Y] [--ps FILE.spv] [--vs FILE.spv]
//              [--no-live] [--validate] [--zero-past-range]
//
// Runs, each into fresh targets initialised from the captured contents:
//   A, B       the captured modules twice; A must equal B.
//   live       A against the game's own output of the draw. This is the check
//              that the capture holds everything the draw's output depends on.
//   sentinel   the page table's sink page filled with varied values: a
//              difference from A means the shaders read guest memory the
//              capture lacks. Supplementary only: a missing vertex page whose
//              sentinel geometry is clipped or depth-rejected leaves the
//              output unchanged, and only `live` catches it.
//   perturbed  one texel of the first colour target's initial contents changed:
//              the comparison must flag exactly that texel. A perturbed copy of
//              A's output checks the comparator the same way.
//   variant    --ps: the same draw with another pixel shader, against A.
// A capture whose modules read constant buffers as uniform buffers (a lift under
// gcn::cb_uniform_plan, BBHOST_CB_UNIFORM's default): set 2 is laid out as the
// run's modules declare it - each uniform buffer from a copy of its stage's
// max_dw dwords from the binding's first byte, each storage buffer whole - so a
// --ps or --vs variant may read the same buffers either way. --zero-past-range:
// a buffer bound as a uniform buffer gets 0 in its storage copy at and past its
// V#'s range (the stage's cb_stride), which the uniform reads return there; a
// storage-buffer variant then reads what the captured uniform module does.
// --specialize: every run's stages take the specialization constants bbhost's
// optimized relink gives them (render.cpp relink_pipeline): the vertex
// formats as constants for a vertex shader that reads them from its params,
// and the indexed loads' words 3 and strides from the stage params.
// A draw that took Vulkan vertex input replays with the captured bindings'
// bytes as vertex buffers and the captured bindings and attributes.
// A game-hull draw captured on its native hull pipeline (the default;
// tessellation.native) replays as it was drawn: the LS lifted onto stage I/O as
// the vertex stage on the LS's captured vertex input, the hull lifted as the
// control stage, their params in set 4 resolved from the captured user data
// and memory as bbhost resolved them and their buffers' bytes as the capture
// carries them (a capture that does not carry them cannot be replayed: zeros
// for a constant buffer drew another draw), the domain shader as the
// evaluation stage, and the game's own draw, whole. One captured on the LS pass
// replays with its ring; --native DIR (gcnlift --native) draws it natively too.
// A pass of the sun shadow's blur drawn by tiles (the manifest's "tiles") replays
// with the host's vertex stage, as a direct draw of the list the capture holds.
// Every run restores the guest pages and buffers from the blobs and checks
// afterwards that the draw left them unchanged - except a storage buffer the
// shaders store to (the manifest's "written": translate.cpp store_bound): its
// contents after each run are an output, compared byte for byte between A and
// B and between A and the variant like the targets. Writes report.json, the runs'
// raw target contents and error heatmaps to --out (default <capture>/replay-N).
//
// A BBHOST_CAPTURE_DISPATCH capture (a compute dispatch) replays in dispatch
// mode: the captured module runs twice (A, B) from the captured guest pages,
// params and images, and against the pages the game's own dispatch left
// (live); then once with the sink page full of sentinel words. Counter words
// (the GDS counters the dispatch counted in) must match exactly; a buffer it
// stores through may hold its records in another order - an append buffer's
// order is the order its subgroups' atomics landed - and is compared as the
// multiset of its records; every other byte of every page exactly. --cs
// FILE.spv: the dispatch again with another compute module (the lift against
// a captured translation, or the reverse), against A by the same rules.
// --cs-buffers FILE.json (gcnlift --lean's lean-buffers.json): the variant is
// a lean module, which reads storage buffers the renderer binds: each
// binding's V# or pointer resolved from the captured user data and pages and
// bound over the pages it covers, with its bias, stride and valid bit in a
// params block of its own (render.cpp resolve_stage_buffers). --cs-base
// FILE.spv: A and B run this module instead of the captured one (the walking
// translation today's translator makes, gcnlift's reference.spv).
//
// Exit 0: every check passed; 1: a check failed; 2: bad capture or Vulkan error.
#include "core/sha256.h"
#include "gcn/translate.h"
#include "replay/compare.h"
#include "replay/json.h"

#include <vulkan/vulkan.h>
#if defined(DRAWREPLAY_HAVE_SPIRV_TOOLS)
#include <spirv-tools/libspirv.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::uint64_t kPage = 1ull << gcn::kPageShift;
// gcnlift --native's layout of a game-hull draw's LS and hull on stage I/O: a
// set of their own (4), their params at 0 and 1, buffers from 16 and 32.
constexpr std::uint32_t kNativeSet = 4, kNativeLsParams = 0, kNativeHsParams = 1, kNativeLsBuffers = 16, kNativeHsBuffers = 32;
// The sentinel run's sink page: varied finite floats in [-1, 1]. A single
// repeated word is not enough - vertices read from an uncaptured page would
// all be equal, the draw would cover nothing, and the run would match A.
std::uint32_t sentinel_word(std::uint64_t k) {
    const float f = static_cast<float>(static_cast<int>(((k * 2654435761u) >> 8) % 2001) - 1000) / 1000.0f;
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    return bits;
}

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) fail(std::string(what) + " failed (VkResult " + std::to_string(r) + ")");
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot read " + path.string());
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    f.seekg(0);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    if (size > 0 && !f.read(reinterpret_cast<char*>(data.data()), size)) fail("cannot read " + path.string());
    return data;
}

void write_file(const fs::path& path, const std::uint8_t* data, std::size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f || !f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes))) fail("cannot write " + path.string());
}

std::int64_t integer(const json::Value& v, const char* what) {
    if (v.type != json::Value::Type::Number || v.number != std::floor(v.number) || std::fabs(v.number) > 9.0e15) {
        fail(std::string("manifest value '") + what + "' must be an integer");
    }
    return static_cast<std::int64_t>(v.number);
}

std::uint32_t u32_of(const json::Value& v, const char* what) {
    const std::uint64_t x = json::as_u64(v, what);
    if (x > 0xffffffffull) fail(std::string("manifest value '") + what + "' exceeds 32 bits");
    return static_cast<std::uint32_t>(x);
}

bool is_null(const json::Value& obj, const char* key) {
    const json::Value* v = obj.find(key);
    return !v || v->type == json::Value::Type::Null;
}

VkImageAspectFlags full_aspect(VkFormat f) {
    switch (f) {
    case VK_FORMAT_D16_UNORM: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_X8_D24_UNORM_PACK32: return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VK_FORMAT_S8_UINT: return VK_IMAGE_ASPECT_STENCIL_BIT;
    case VK_FORMAT_D16_UNORM_S8_UINT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default: return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

// ---- capture --------------------------------------------------------------------

struct Capture {
    fs::path dir;
    json::Value m;
    std::map<std::string, std::vector<std::uint8_t>> blobs;

    const std::vector<std::uint8_t>& blob(const std::string& name) const {
        auto it = blobs.find(name);
        if (it == blobs.end()) fail("manifest refers to blob '" + name + "', which it does not list");
        return it->second;
    }
};

Capture load_capture(const fs::path& dir) {
    Capture c;
    c.dir = dir;
    const std::vector<std::uint8_t> text = read_file(dir / "manifest.json");
    std::string error;
    if (!json::parse(std::string(text.begin(), text.end()), c.m, error)) fail("manifest.json: " + error);
    if (json::str(c.m, "schema") != "bbhost-draw-capture" && json::str(c.m, "schema") != "bbhost-dispatch-capture") {
        fail("manifest.json is not a bbhost draw or dispatch capture");
    }
    if (json::u64(c.m, "version") != 1) fail("unsupported capture version " + std::to_string(json::u64(c.m, "version")));
    for (const auto& [name, b] : json::member(c.m, "blobs").object) {
        const bool plain = !name.empty() && std::all_of(name.begin(), name.end(), [](char ch) {
            return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_';
        });
        const std::string& file = json::str(b, "file");
        if (!plain || file != "blobs/" + name + ".bin") fail("blob '" + name + "' has an unexpected name or file " + file);
        std::vector<std::uint8_t> data = read_file(dir / file);
        if (data.size() != json::u64(b, "bytes")) {
            fail("blob " + file + " holds " + std::to_string(data.size()) + " bytes; the manifest says " + std::to_string(json::u64(b, "bytes")));
        }
        if (sha256_hex(data.data(), data.size()) != json::str(b, "sha256")) fail("blob " + file + " does not match its SHA-256");
        c.blobs.emplace(name, std::move(data));
    }
    return c;
}

std::vector<std::uint32_t> words_of(const std::vector<std::uint8_t>& bytes, const std::string& what) {
    if (bytes.size() % 4 || bytes.size() < 20) fail(what + " is not a SPIR-V module");
    std::vector<std::uint32_t> w(bytes.size() / 4);
    std::memcpy(w.data(), bytes.data(), bytes.size());
    if (w[0] != 0x07230203u) fail(what + " does not start with the SPIR-V magic number");
    return w;
}

// The constant buffers a module declares in descriptor set 2 (bbhost's pushed set): each binding, and whether as a
// uniform buffer (a lift's under gcn::cb_uniform_plan) or a storage buffer.
struct CbDecl {
    std::uint32_t binding = 0;
    bool uniform = false;
};
std::vector<CbDecl> cb_decls(const std::vector<std::uint32_t>& w) {
    std::map<std::uint32_t, std::uint32_t> set, binding;  // id -> its DescriptorSet / Binding
    std::map<std::uint32_t, std::uint32_t> sc;            // variable id -> its storage class
    for (std::size_t i = 5; i < w.size();) {
        const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (n == 0 || i + n > w.size()) break;
        if (op == 71 /* OpDecorate */ && n >= 4 && w[i + 2] == 34) set[w[i + 1]] = w[i + 3];
        if (op == 71 && n >= 4 && w[i + 2] == 33) binding[w[i + 1]] = w[i + 3];
        if (op == 59 /* OpVariable */ && n >= 4 && (w[i + 3] == 2 /* Uniform */ || w[i + 3] == 12 /* StorageBuffer */)) sc[w[i + 2]] = w[i + 3];
        i += n;
    }
    std::vector<CbDecl> out;
    for (const auto& [id, c] : sc) {
        const auto s = set.find(id), b = binding.find(id);
        if (s == set.end() || b == binding.end() || s->second != 2) continue;
        if (b->second < gcn::kBindingStorageBuffer0 || b->second >= gcn::kBindingStorageBuffer0 + 64) continue;
        out.push_back({b->second, c == 2});
    }
    std::sort(out.begin(), out.end(), [](const CbDecl& x, const CbDecl& y) { return x.binding < y.binding; });
    return out;
}

// Whether a module decorates anything into descriptor set `set` (bbhost puts
// constant buffers in a push-descriptor set 2 of their own, vertex stage from
// binding 112 and pixel stage from 128; older captures kept them in the
// stage's own set).
bool spirv_uses_set(const std::vector<std::uint32_t>& w, std::uint32_t set) {
    for (std::size_t i = 5; i < w.size();) {
        const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (n == 0) break;
        if (op == 71 /* OpDecorate */ && n >= 4 && w[i + 2] == 34 /* DescriptorSet */ && w[i + 3] == set) return true;
        i += n;
    }
    return false;
}

std::string validate_spirv(const std::vector<std::uint32_t>& words) {
#if defined(DRAWREPLAY_HAVE_SPIRV_TOOLS)
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string msg;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* message) {
        if (msg.empty()) msg = "word " + std::to_string(pos.index) + ": " + message;
    });
    spvtools::ValidatorOptions vo;
    vo.SetAllowOffsetTextureOperand(true);  // as gcn2spv: VK_KHR_maintenance8 per-lane offsets
    if (!tools.Validate(words.data(), words.size(), vo)) return msg.empty() ? "invalid" : msg;
    return "valid";
#else
    (void)words;
    return "not checked (built without SPIRV-Tools)";
#endif
}

// ---- device ----------------------------------------------------------------------

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* map = nullptr;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageCreateInfo info{};
};

VkBool32 VKAPI_PTR on_validation(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                 const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    auto* messages = static_cast<std::vector<std::string>*>(user);
    if (messages->size() < 64 && data && data->pMessage) messages->push_back(data->pMessage);
    return VK_FALSE;
}

class Device {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};
    bool depth_bounds = false;
    bool gpl = false;                  // VK_EXT_graphics_pipeline_library (--library)
    float timestamp_period_ns = 0.0f;  // 0: the queue has no timestamp queries
    std::string name;
    std::vector<std::string> validation;

    void init(const std::string& prefer, bool validate) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "drawreplay";
        app.apiVersion = VK_API_VERSION_1_3;
        std::vector<const char*> layers, exts;
        if (validate) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
        ici.ppEnabledLayerNames = layers.data();
        ici.enabledExtensionCount = static_cast<std::uint32_t>(exts.size());
        ici.ppEnabledExtensionNames = exts.data();
        check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
        if (validate) {
            VkDebugUtilsMessengerCreateInfoEXT mci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            mci.pfnUserCallback = on_validation;
            mci.pUserData = &validation;
            // The loader resolves extension entry points per instance.
            const auto create = reinterpret_cast<VkResult (*)(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*,
                                                               VkDebugUtilsMessengerEXT*)>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
            if (!create) fail("the validation layer's debug messenger is unavailable");
            check(create(instance, &mci, nullptr, &messenger), "vkCreateDebugUtilsMessengerEXT");
        }
        std::uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> devices(n);
        check(vkEnumeratePhysicalDevices(instance, &n, devices.data()), "vkEnumeratePhysicalDevices");
        std::uint32_t family = 0;
        for (int pass = 0; pass < 2 && !phys; ++pass) {
            for (VkPhysicalDevice d : devices) {
                VkPhysicalDeviceProperties p{};
                vkGetPhysicalDeviceProperties(d, &p);
                if (p.apiVersion < VK_API_VERSION_1_3 || (pass == 0 && prefer != p.deviceName)) continue;
                std::uint32_t nq = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(d, &nq, nullptr);
                std::vector<VkQueueFamilyProperties> qs(nq);
                vkGetPhysicalDeviceQueueFamilyProperties(d, &nq, qs.data());
                for (std::uint32_t i = 0; i < nq; ++i) {
                    if (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                        phys = d;
                        family = i;
                        name = p.deviceName;
                        if (qs[i].timestampValidBits) timestamp_period_ns = p.limits.timestampPeriod;
                        break;
                    }
                }
                if (phys) break;
            }
        }
        if (!phys) fail("no Vulkan 1.3 device with a graphics queue");
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        VkPhysicalDeviceFeatures supported{};
        vkGetPhysicalDeviceFeatures(phys, &supported);
        depth_bounds = supported.depthBounds == VK_TRUE;
        std::uint32_t next = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, nullptr);
        std::vector<VkExtensionProperties> props(next);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &next, props.data());
        std::vector<const char*> dext;
        bool gpl_ext = false, lib_ext = false;
        for (const VkExtensionProperties& e : props) {
            if (std::strcmp(e.extensionName, "VK_KHR_maintenance8") == 0) dext.push_back("VK_KHR_maintenance8");
            if (std::strcmp(e.extensionName, "VK_EXT_graphics_pipeline_library") == 0) gpl_ext = true;
            if (std::strcmp(e.extensionName, "VK_KHR_pipeline_library") == 0) lib_ext = true;
        }
        gpl = gpl_ext && lib_ext;
        if (gpl) {  // bbhost's BBHOST_PIPELINE_LIBRARY path, replayed with --library
            dext.push_back("VK_KHR_pipeline_library");
            dext.push_back("VK_EXT_graphics_pipeline_library");
        }
        // The feature set bbhost creates its device with (src/host/gpu.cpp).
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.dynamicRendering = VK_TRUE;
        f13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT fgpl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
        fgpl.graphicsPipelineLibrary = VK_TRUE;
        if (gpl) f13.pNext = &fgpl;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext = &f13;
        f12.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f12;
        f2.features.shaderInt64 = VK_TRUE;
        f2.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
        f2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        f2.features.geometryShader = VK_TRUE;
        f2.features.tessellationShader = supported.tessellationShader;  // as bbhost: its host tessellator's stages
        f2.features.independentBlend = VK_TRUE;
        f2.features.fillModeNonSolid = VK_TRUE;
        f2.features.depthClamp = VK_TRUE;
        f2.features.dualSrcBlend = VK_TRUE;
        f2.features.shaderClipDistance = VK_TRUE;
        f2.features.shaderCullDistance = VK_TRUE;
        f2.features.samplerAnisotropy = VK_TRUE;
        f2.features.fragmentStoresAndAtomics = VK_TRUE;
        f2.features.vertexPipelineStoresAndAtomics = VK_TRUE;
        f2.features.depthBounds = supported.depthBounds;
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<std::uint32_t>(dext.size());
        dci.ppEnabledExtensionNames = dext.data();
        check(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice (bbhost's feature set)");
        vkGetDeviceQueue(device, family, 0, &queue);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pci, nullptr, &pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &cai, &cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fci, nullptr, &fence), "vkCreateFence");
    }

    ~Device() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger) {
            const auto destroy = reinterpret_cast<void (*)(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*)>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (destroy) destroy(instance, messenger, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    std::uint32_t memory_type(std::uint32_t bits, VkMemoryPropertyFlags flags) const {
        for (std::uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) return i;
        }
        fail("no memory type with properties " + std::to_string(flags));
    }

    // Host-visible, device-addressable.
    Buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
        Buffer b;
        b.size = std::max<VkDeviceSize>(size, 4);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        check(vkCreateBuffer(device, &bci, nullptr, &b.buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &flags;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkAllocateMemory(device, &mai, nullptr, &b.memory), "vkAllocateMemory (buffer)");
        check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bai.buffer = b.buffer;
        b.address = vkGetBufferDeviceAddress(device, &bai);
        std::memset(b.map, 0, b.size);
        return b;
    }

    // Device-local, device-addressable, not mapped: filled and read by copies.
    Buffer device_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
        Buffer b;
        b.size = std::max<VkDeviceSize>(size, 4);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        check(vkCreateBuffer(device, &bci, nullptr, &b.buffer), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &flags;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(device, &mai, nullptr, &b.memory), "vkAllocateMemory (device-local buffer)");
        check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
        VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bai.buffer = b.buffer;
        b.address = vkGetBufferDeviceAddress(device, &bai);
        return b;
    }

    void destroy(Buffer& b) {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = Buffer{};
    }

    Image image(const VkImageCreateInfo& info) {
        Image img;
        img.info = info;
        check(vkCreateImage(device, &info, nullptr, &img.image), "vkCreateImage");
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, img.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(device, &mai, nullptr, &img.memory), "vkAllocateMemory (image)");
        check(vkBindImageMemory(device, img.image, img.memory, 0), "vkBindImageMemory");
        return img;
    }

    void destroy(Image& img) {
        if (img.image) vkDestroyImage(device, img.image, nullptr);
        if (img.memory) vkFreeMemory(device, img.memory, nullptr);
        img = Image{};
    }

    void submit(const std::function<void(VkCommandBuffer)>& record) {
        check(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        record(cmd);
        check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        check(vkResetFences(device, 1, &fence), "vkResetFences");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit");
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, 60'000'000'000ull), "waiting for the replay submission");
    }
};

void transition(VkCommandBuffer cmd, const Image& img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {full_aspect(img.info.format), 0, img.info.mipLevels, 0, img.info.arrayLayers};
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct Subresource {
    std::uint32_t level = 0, layer = 0, w = 1, h = 1, d = 1;
    std::uint64_t offset = 0, bytes = 0;
};

// Copies `data` into the image (which must be in `from` layout) and leaves it
// in GENERAL.
void upload(Device& dev, const Image& img, VkImageAspectFlags aspect, const std::vector<std::uint8_t>& data,
            const std::vector<Subresource>& subs, VkImageLayout from) {
    Buffer staging = dev.buffer(data.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::memcpy(staging.map, data.data(), data.size());
    std::vector<VkBufferImageCopy> regions;
    for (const Subresource& s : subs) {
        if (s.offset > data.size() || s.bytes > data.size() - s.offset) fail("subresource lies outside its blob");
        if (s.bytes != replay::subresource_bytes(img.info.format, aspect, s.w, s.h, s.d)) fail("subresource size does not match its format and extent");
        if (s.level >= img.info.mipLevels || s.layer >= img.info.arrayLayers) fail("subresource outside the image");
        VkBufferImageCopy r{};
        r.bufferOffset = s.offset;
        r.imageSubresource = {aspect, s.level, s.layer, 1};
        r.imageExtent = {s.w, s.h, s.d};
        regions.push_back(r);
    }
    dev.submit([&](VkCommandBuffer cmd) {
        transition(cmd, img, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<std::uint32_t>(regions.size()),
                               regions.data());
        transition(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    });
    dev.destroy(staging);
}

// The subresources `subs` of an image in GENERAL layout, back to the host in
// the blob's layout (the image stays in GENERAL).
std::vector<std::uint8_t> download(Device& dev, const Image& img, VkImageAspectFlags aspect, const std::vector<Subresource>& subs) {
    std::uint64_t total = 0;
    for (const Subresource& s : subs) total = std::max(total, s.offset + s.bytes);
    Buffer staging = dev.buffer(std::max<std::uint64_t>(total, 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::vector<VkBufferImageCopy> regions;
    for (const Subresource& s : subs) {
        VkBufferImageCopy r{};
        r.bufferOffset = s.offset;
        r.imageSubresource = {aspect, s.level, s.layer, 1};
        r.imageExtent = {s.w, s.h, s.d};
        regions.push_back(r);
    }
    dev.submit([&](VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, static_cast<std::uint32_t>(regions.size()), regions.data());
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    });
    std::vector<std::uint8_t> out(static_cast<const std::uint8_t*>(staging.map), static_cast<const std::uint8_t*>(staging.map) + total);
    dev.destroy(staging);
    return out;
}

VkImageCreateInfo image_info_from(const json::Value& j) {
    VkImageCreateInfo i{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    i.flags = json::u32(j, "flags") & (VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    i.imageType = static_cast<VkImageType>(json::u32(j, "type"));
    i.format = static_cast<VkFormat>(json::u32(j, "format"));
    const auto& ext = json::arr(j, "extent");
    if (ext.size() != 3) fail("image extent must have three members");
    i.extent = {u32_of(ext[0], "extent"), u32_of(ext[1], "extent"), u32_of(ext[2], "extent")};
    i.mipLevels = json::u32(j, "mip_levels");
    i.arrayLayers = json::u32(j, "array_layers");
    if (json::u32(j, "samples") != 1) fail("multisampled images are not supported");
    if (!i.extent.width || !i.extent.height || !i.extent.depth || i.extent.width > 16384 || i.extent.height > 16384 ||
        i.extent.depth > 2048 || !i.mipLevels || i.mipLevels > 16 || !i.arrayLayers || i.arrayLayers > 2048) {
        fail("image dimensions out of range");
    }
    i.samples = VK_SAMPLE_COUNT_1_BIT;
    i.tiling = VK_IMAGE_TILING_OPTIMAL;
    i.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    i.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return i;
}

VkImageViewCreateInfo view_info_from(const json::Value& j, VkImage image) {
    VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image = image;
    v.viewType = static_cast<VkImageViewType>(json::u32(j, "type"));
    v.format = static_cast<VkFormat>(json::u32(j, "format"));
    const auto& comp = json::arr(j, "components");
    if (comp.size() != 4) fail("view components must have four members");
    v.components = {static_cast<VkComponentSwizzle>(u32_of(comp[0], "components")), static_cast<VkComponentSwizzle>(u32_of(comp[1], "components")),
                    static_cast<VkComponentSwizzle>(u32_of(comp[2], "components")), static_cast<VkComponentSwizzle>(u32_of(comp[3], "components"))};
    v.subresourceRange = {json::u32(j, "aspect"), json::u32(j, "base_level"), json::u32(j, "levels"), json::u32(j, "base_layer"),
                          json::u32(j, "layers")};
    return v;
}

std::vector<Subresource> subresources_from(const json::Value& list) {
    std::vector<Subresource> out;
    for (const json::Value& s : list.array) {
        Subresource r;
        r.level = json::u32(s, "level");
        r.layer = json::u32(s, "layer");
        const auto& ext = json::arr(s, "extent");
        if (ext.size() != 3) fail("subresource extent must have three members");
        r.w = u32_of(ext[0], "extent");
        r.h = u32_of(ext[1], "extent");
        r.d = u32_of(ext[2], "extent");
        r.offset = json::u64(s, "offset");
        r.bytes = json::u64(s, "bytes");
        out.push_back(r);
    }
    return out;
}

// ---- replay ------------------------------------------------------------------------

struct Output {
    std::string target;  // color<slot>, depth, stencil
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t aspect = 0;
    std::uint32_t width = 0, height = 0;
    std::vector<std::uint8_t> bytes;
};

struct RunResult {
    std::string name;
    std::vector<Output> outputs;
    std::vector<std::string> writes;  // guest memory or buffers the draw changed
    // The written storage buffers' contents after the run, in stage and binding
    // order (StageData::buffer_written).
    std::vector<std::vector<std::uint8_t>> stored;
    double gpu_ms = -1.0;             // RunOptions::timed: GPU time of the draws
};

struct RunOptions {
    std::string name;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool sentinel = false;  // fill the sink page with sentinel_word()
    bool perturb_initial = false;
    std::uint32_t px = 0, py = 0;
    std::uint32_t repeat = 1;  // --bench: the draw recorded this many times
    bool timed = false;        // timestamps around the draws
    bool library = false;      // the pipeline is linked from libraries: independent sets, depth/stencil/cull state set per draw
    bool native = false;       // --native: the game-hull draw's three lifted stages on stage I/O (Replayer::native_pipeline)
    bool ls_set4 = false;      // --ls-set4: the variant's LS binds its constant buffers in set 4 (Replayer::load_ls_set4)
};

struct ColorTarget {
    int slot = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0;
    std::string initial, live;
};

class Replayer {
public:
    Replayer(const Capture& cap, Device& dev) : cap_(cap), dev_(dev) {
        const json::Value& m = cap.m;
        load_targets();
        build_memory();
        build_layout();
        build_resources();
        build_stages();
        const json::Value& draw = json::member(m, "draw");
        if (json::flag(draw, "indexed")) {
            const auto& indices = cap.blob(json::str(draw, "index_blob"));
            index_ = dev.buffer(indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            std::memcpy(index_.map, indices.data(), indices.size());
        }
        // A draw that took vertex input: its bindings' bytes as vertex buffers.
        const auto load_vertex_input = [&](const json::Value& vinput, std::vector<Buffer>& buffers,
                                           std::vector<VkVertexInputBindingDescription>& bindings,
                                           std::vector<VkVertexInputAttributeDescription>& attributes) {
            for (const json::Value& b : json::arr(vinput, "bindings")) {
                if (json::u32(b, "binding") != buffers.size()) fail("vertex input bindings are not numbered in order");
                const auto& bytes = cap.blob(json::str(b, "blob"));
                Buffer vb = dev.buffer(bytes.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
                std::memcpy(vb.map, bytes.data(), bytes.size());
                buffers.push_back(vb);
                bindings.push_back({json::u32(b, "binding"), json::u32(b, "stride"), VK_VERTEX_INPUT_RATE_VERTEX});
            }
            for (const json::Value& a : json::arr(vinput, "attributes")) {
                attributes.push_back({json::u32(a, "location"), json::u32(a, "binding"), static_cast<VkFormat>(json::u32(a, "format")), json::u32(a, "offset")});
            }
        };
        const json::Value* vinput = m.find("vertex_input");
        if (vinput && vinput->type == json::Value::Type::Object) load_vertex_input(*vinput, vertex_buffers_, vertex_bindings_, vertex_attributes_);
        // A tessellated draw's LS elements as vertex input: what an LS lifted
        // on vertex input (--ls) takes in place of its fetch shader.
        if (const json::Value* t = tessellation()) {
            const json::Value* lvi = t->find("ls_vertex_input");
            if (lvi && lvi->type == json::Value::Type::Object) load_vertex_input(*lvi, ls_vertex_buffers_, ls_vertex_bindings_, ls_vertex_attributes_);
            // A native hull pipeline's capture: the LS's and hull's set, resolved as the draw's - every run draws it so.
            const json::Value* nj = t->find("native");
            if (nj && nj->type == json::Value::Type::Object) {
                if (ls_vertex_bindings_.empty()) fail("a native hull pipeline's capture without the LS's vertex input");
                set4_from_capture_ = true;  // its set-4 buffers' bytes are the capture's (load_set4_stage)
                load_native(*nj);
                native_capture_ = true;
            }
        }
    }
    bool native_capture() const { return native_capture_; }

    ~Replayer() {
        vkDeviceWaitIdle(dev_.device);
        for (VkPipeline p : pipelines_) vkDestroyPipeline(dev_.device, p, nullptr);
        for (VkShaderModule s : modules_) vkDestroyShaderModule(dev_.device, s, nullptr);
        for (auto& [id, v] : views_) vkDestroyImageView(dev_.device, v, nullptr);
        for (auto& [id, img] : images_) dev_.destroy(img);
        for (auto& [id, s] : samplers_) vkDestroySampler(dev_.device, s, nullptr);
        if (pool_) vkDestroyDescriptorPool(dev_.device, pool_, nullptr);
        if (layout_) vkDestroyPipelineLayout(dev_.device, layout_, nullptr);
        if (native_layout_) vkDestroyPipelineLayout(dev_.device, native_layout_, nullptr);
        if (tess_set_layout_) vkDestroyDescriptorSetLayout(dev_.device, tess_set_layout_, nullptr);
        if (empty_set_layout_) vkDestroyDescriptorSetLayout(dev_.device, empty_set_layout_, nullptr);
        for (VkPipelineLayout l : {pre_layout_, frag_layout_, indep_layout_}) {
            if (l) vkDestroyPipelineLayout(dev_.device, l, nullptr);
        }
        if (set_layout_) vkDestroyDescriptorSetLayout(dev_.device, set_layout_, nullptr);
        if (cb_set_layout_) vkDestroyDescriptorSetLayout(dev_.device, cb_set_layout_, nullptr);
        for (auto& st : stages_) {
            dev_.destroy(st.params);
            for (Buffer& b : st.buffers) dev_.destroy(b);
        }
        dev_.destroy(index_);
        dev_.destroy(lds_);
        dev_.destroy(native_index_);
        for (NativeStage& ns : native_) {
            dev_.destroy(ns.params);
            for (Buffer& b : ns.buffers) dev_.destroy(b);
        }
        for (Buffer& b : vertex_buffers_) dev_.destroy(b);
        for (Buffer& b : ls_vertex_buffers_) dev_.destroy(b);
        dev_.destroy(pages_);
        dev_.destroy(sink_);
        dev_.destroy(sink_l2_);
        dev_.destroy(l1_);
        for (auto& [i, b] : l2_) dev_.destroy(b);
    }

    const std::vector<ColorTarget>& colors() const { return colors_; }
    std::map<std::string, std::string> spirv_checks;

    // The manifest's tessellation object (draw_capture.h CaptureTess), or null.
    const json::Value* tessellation() const {
        const json::Value* t = cap_.m.find("tessellation");
        return t && t->type == json::Value::Type::Object ? t : nullptr;
    }

    // --native (gcnlift --native's native.json), or a native hull pipeline's
    // capture (tessellation.native, the same layout): the LS's and hull's own
    // params and buffers, resolved from their captured user data and guest
    // memory as bbhost resolves a binding (render.cpp resolve_resource_impl),
    // each bound whole at its V#'s base; and the game's own draw.
    std::vector<std::string> native_notes;
    void load_native(const json::Value& nj) {
        const json::Value* t = tessellation();
        if (!t || json::str(*t, "kind") != "hull") fail("--native needs a game-hull draw");
        for (int k = 0; k < 2; ++k) load_set4_stage(k, json::member(nj, k ? "hs" : "ls"));
        const json::Value& nd = json::member(*t, "draw");
        if (!json::flag(nd, "indexed")) fail("--native: the game's draw has no index buffer");
        const auto& indices = cap_.blob(json::str(nd, "index_blob"));
        native_index_ = dev_.buffer(indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        std::memcpy(native_index_.map, indices.data(), indices.size());
        native_ready_ = true;
    }
    // --ls-set4 (gcnlift --ls's ls-set4.json): a particle LS lifted with its
    // constant buffers in set 4 (render.cpp, the point sprites' LS), resolved
    // from its captured user data; its params stay the evaluation stage's.
    void load_ls_set4(const json::Value& j) {
        const json::Value* t = tessellation();
        if (!t || json::str(*t, "kind") != "attributes") fail("--ls-set4 needs a draw whose control point is carried as attributes");
        load_set4_stage(0, json::member(j, "ls"));
        ls_set4_ready_ = true;
    }
    void load_set4_stage(int k, const json::Value& st) {
        const json::Value* t = tessellation();
        {
            NativeStage& ns = native_[k];
            ns.params_binding = json::u32(st, "params_binding");
            std::uint32_t user[16];
            for (int i = 0; i < 16; ++i) user[i] = static_cast<std::uint32_t>(json::as_u64(json::arr(*t, k ? "hs_user" : "ls_user").at(i), "user"));
            gcn::StageParams sp{};
            sp.l1_table = l1_.address;
            std::memcpy(sp.user_sgpr, user, sizeof(user));
            const auto& bufs = json::arr(st, "buffers");
            for (std::size_t i = 0; i < bufs.size() && i < 16; ++i) {
                const json::Value& b = bufs[i];
                const bool pointer = json::flag(b, "pointer"), indexed = json::flag(b, "indexed"), ranged = json::flag(b, "ranged");
                const int ndw = pointer ? 2 : 4;
                std::uint32_t w[4] = {};
                const int us = static_cast<int>(integer(json::member(b, "user_sgpr"), "user_sgpr"));
                bool ok = us >= 0 && us + ndw <= 16;
                if (ok && json::flag(b, "immediate")) {
                    std::memcpy(w, user + us, static_cast<std::size_t>(ndw) * 4);
                } else if (ok) {
                    std::uint32_t cur[4] = {user[us], user[us + 1], us + 3 < 16 ? user[us + 2] : 0u, us + 3 < 16 ? user[us + 3] : 0u};
                    const auto base_of = [](const std::uint32_t* x, bool vsharp) {
                        return vsharp ? (static_cast<std::uint64_t>(x[0]) | (static_cast<std::uint64_t>(x[1] & 0xff) << 32))
                                      : (static_cast<std::uint64_t>(x[0]) | (static_cast<std::uint64_t>(x[1]) << 32));
                    };
                    for (const json::Value& l : json::arr(b, "loads")) {
                        ok = ok && guest_read(base_of(cur, json::flag(l, "vsharp")) + json::u64(l, "offset_dw") * 4, cur, 16);
                    }
                    ok = ok && guest_read(base_of(cur, json::flag(b, "final_vsharp")) + json::u64(b, "final_offset_dw") * 4, w, static_cast<std::size_t>(ndw) * 4);
                }
                if (!ok) fail(std::string(k ? "hull" : "LS") + " binding " + json::str(b, "path") + " does not resolve in the captured memory");
                std::uint64_t base = 0, bytes = static_cast<std::uint64_t>(json::u32(b, "max_dw")) * 4;
                if (pointer) {
                    base = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1]) << 32);
                } else {
                    base = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32);
                    if (indexed) {
                        bytes = static_cast<std::uint64_t>(w[2]) * ((w[1] >> 16) & 0x3fff);
                        sp.cb_stride[i] = (w[1] >> 16) & 0x3fff;
                        sp.cb_w3[i] = w[3];
                    } else if (ranged) {
                        sp.cb_stride[i] = static_cast<std::uint32_t>(gcn::vsharp_range_dwords(w[1], w[2]));
                        bytes = static_cast<std::uint64_t>(sp.cb_stride[i]) * 4;
                    }
                }
                std::vector<std::uint8_t> data(std::max<std::uint64_t>(bytes, 4), 0);
                const json::Value* blob = b.find("blob");
                if (blob && blob->type == json::Value::Type::String) {
                    // The bytes as the draw bound them, carried by the capture (from the first byte the shader reads).
                    const auto& got = cap_.blob(json::str(b, "blob"));
                    if (got.size() < bytes) {
                        fail(std::string(k ? "hull" : "LS") + " binding " + json::str(b, "path") + ": its blob holds " + std::to_string(got.size()) +
                             " bytes, the shader reads " + std::to_string(bytes));
                    }
                    std::memcpy(data.data(), got.data(), std::min<std::size_t>(data.size(), got.size()));
                } else if (bytes && !guest_read(base, data.data(), bytes)) {
                    // A native capture made before its set 4's bytes were carried: what the shader reads is not all in
                    // it, and zeros in its place would draw another draw.
                    if (set4_from_capture_) {
                        fail(std::string(k ? "hull" : "LS") + " binding " + json::str(b, "path") + ": " + std::to_string(bytes) + " bytes at " +
                             json::hex(base) + " are not in the capture (one made before set 4's bytes were carried): it cannot be replayed");
                    }
                    native_notes.push_back(std::string(k ? "hull" : "LS") + " binding " + json::str(b, "path") + ": " + std::to_string(bytes) +
                                           " bytes at " + json::hex(base) + " not all in the captured memory (zeros where missing)");
                    guest_read_partial(base, data.data(), bytes);
                }
                Buffer buf = dev_.buffer(data.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                std::memcpy(buf.map, data.data(), data.size());
                ns.buffers.push_back(buf);
                ns.bindings.push_back(json::u32(b, "binding"));
                ns.sizes.push_back(data.size());
                sp.cb_valid |= 1u << i;
            }
            ns.params = dev_.buffer((sizeof(gcn::StageParams) + 255) & ~std::size_t{255}, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            std::memcpy(ns.params.map, &sp, sizeof(sp));
        }
    }

    // The captured modules, or the captured draw with `ps` as its pixel shader.
    // A tessellated draw's stages[0] is its domain shader, bound as the
    // evaluation stage (`vs_override` replaces it), between the captured
    // vertex and control stages (`ls_override`, `hs_override`).
    VkPipeline pipeline(const std::vector<std::uint32_t>* ps_override, const std::vector<std::uint32_t>* vs_override = nullptr, bool library = false,
                        const std::vector<std::uint32_t>* ls_override = nullptr, const std::vector<std::uint32_t>* hs_override = nullptr,
                        bool native = false, bool set4 = false) {
        const json::Value& m = cap_.m;
        const json::Value& p = json::member(m, "pipeline");
        const auto& stages = json::arr(m, "stages");
        if (stages.size() != 2) fail("a capture has a vertex and a pixel stage entry");
        const json::Value* tess = tessellation();
        if (tess && library) fail("--library: tessellated pipelines are replayed whole");
        if (native_capture_) native = true;  // its captured stages are the native pipeline's
        std::vector<VkPipelineShaderStageCreateInfo> infos;
        const auto add = [&](VkShaderStageFlagBits bit, const std::vector<std::uint32_t>& words, const std::string& label) {
            spirv_checks[label] = validate_spirv(words);
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = words.size() * 4;
            smci.pCode = words.data();
            VkShaderModule module = VK_NULL_HANDLE;
            check(vkCreateShaderModule(dev_.device, &smci, nullptr, &module), ("vkCreateShaderModule " + label).c_str());
            modules_.push_back(module);
            VkPipelineShaderStageCreateInfo si{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            si.stage = bit;
            si.module = module;
            si.pName = "main";
            infos.push_back(si);
        };
        if (!json::flag(stages[0], "present")) fail("the capture has no vertex shader");
        if (specialize && !tess) specialization();  // bbhost does not relink tessellated pipelines
        if (tess) {
            if (ls_override) {
                add(VK_SHADER_STAGE_VERTEX_BIT, *ls_override, "tess vertex (variant)");
            } else {
                add(VK_SHADER_STAGE_VERTEX_BIT, words_of(cap_.blob(json::str(*tess, "vertex_spirv")), "tess vertex SPIR-V"), "tess vertex");
            }
            if (hs_override) {
                add(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, *hs_override, "tess control (variant)");
            } else {
                add(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, words_of(cap_.blob(json::str(*tess, "control_spirv")), "tess control SPIR-V"),
                    "tess control");
            }
            if (vs_override) {
                add(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, *vs_override, "tess evaluation (variant)");
            } else {
                add(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, words_of(cap_.blob(json::str(stages[0], "spirv")), "tess evaluation SPIR-V"),
                    "tess evaluation");
            }
        } else if (vs_override) {
            add(VK_SHADER_STAGE_VERTEX_BIT, *vs_override, "vertex (variant)");
        } else {
            add(VK_SHADER_STAGE_VERTEX_BIT, words_of(cap_.blob(json::str(stages[0], "spirv")), "vertex SPIR-V"), "vertex");
        }
        const json::Value& shaders = json::member(m, "shaders");
        if (!is_null(shaders, "geometry")) {
            add(VK_SHADER_STAGE_GEOMETRY_BIT, words_of(cap_.blob(json::str(shaders, "geometry")), "geometry SPIR-V"), "geometry");
        }
        if (ps_override) {
            add(VK_SHADER_STAGE_FRAGMENT_BIT, *ps_override, "pixel (variant)");
        } else if (json::flag(stages[1], "present")) {
            add(VK_SHADER_STAGE_FRAGMENT_BIT, words_of(cap_.blob(json::str(stages[1], "spirv")), "pixel SPIR-V"), "pixel");
        }
        if (specialize && !tess) {
            for (VkPipelineShaderStageCreateInfo& si : infos) {
                if (si.stage == VK_SHADER_STAGE_VERTEX_BIT) si.pSpecializationInfo = &vs_spec_info_;
                if (si.stage == VK_SHADER_STAGE_FRAGMENT_BIT) si.pSpecializationInfo = &ps_spec_info_;
            }
        }

        // An LS variant takes the LS's elements as vertex input (gcnlift --ls), and so does a native pipeline's LS.
        const bool ls_input = tess && (ls_override || native) && !ls_vertex_bindings_.empty();
        // DRAWREPLAY_DYNAMIC_STRIDE=1 (a check of bbhost's BBHOST_TESS_DYNAMIC_STRIDE): the strides dynamic, the
        // pipeline's own zeroed - only the bind's (vkCmdBindVertexBuffers2) can draw the capture right.
        std::vector<VkVertexInputBindingDescription> zeroed = ls_input ? ls_vertex_bindings_ : vertex_bindings_;
        if (dynamic_stride_) {
            for (VkVertexInputBindingDescription& b : zeroed) b.stride = 0;
        }
        const auto& vbind = dynamic_stride_ ? zeroed : ls_input ? ls_vertex_bindings_ : vertex_bindings_;
        const auto& vattr = ls_input ? ls_vertex_attributes_ : vertex_attributes_;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = static_cast<std::uint32_t>(vbind.size());
        vi.pVertexBindingDescriptions = vbind.data();
        vi.vertexAttributeDescriptionCount = static_cast<std::uint32_t>(vattr.size());
        vi.pVertexAttributeDescriptions = vattr.data();
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = static_cast<VkPrimitiveTopology>(json::u32(p, "topology"));
        VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        if (tess) {
            // bbhost builds the host tessellator's pipelines as patch lists whatever
            // the fixed state's topology says (render.cpp create_gfx_pipeline).
            ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
            ts.patchControlPoints = std::max<std::uint32_t>(1, json::u32(*tess, "control_points"));
        }
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = static_cast<VkPolygonMode>(json::u32(p, "polygon_mode"));
        rs.cullMode = json::u32(p, "cull_mode");
        rs.frontFace = static_cast<VkFrontFace>(json::u32(p, "front_face"));
        rs.lineWidth = 1.0f;
        rs.depthClampEnable = json::flag(p, "depth_clamp") ? VK_TRUE : VK_FALSE;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = json::flag(p, "depth_test") ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = json::flag(p, "depth_write") ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = static_cast<VkCompareOp>(json::u32(p, "depth_compare"));
        ds.stencilTestEnable = json::flag(p, "stencil_test") ? VK_TRUE : VK_FALSE;
        ds.depthBoundsTestEnable = json::flag(p, "depth_bounds_test") ? VK_TRUE : VK_FALSE;
        if (ds.depthBoundsTestEnable && !dev_.depth_bounds) fail("the draw uses the depth-bounds test, which this device lacks");
        const auto stencil_state = [](const json::Value& s) {
            VkStencilOpState o{};
            o.failOp = static_cast<VkStencilOp>(json::u32(s, "fail_op"));
            o.passOp = static_cast<VkStencilOp>(json::u32(s, "pass_op"));
            o.depthFailOp = static_cast<VkStencilOp>(json::u32(s, "depth_fail_op"));
            o.compareOp = static_cast<VkCompareOp>(json::u32(s, "compare_op"));
            return o;
        };
        ds.front = stencil_state(json::member(p, "stencil_front"));
        ds.back = stencil_state(json::member(p, "stencil_back"));
        std::vector<VkPipelineColorBlendAttachmentState> blends;
        std::vector<VkFormat> formats;
        const auto& atts = json::arr(p, "attachments");
        if (atts.size() != colors_.size()) fail("pipeline attachments and colour targets disagree");
        for (std::size_t a = 0; a < atts.size(); ++a) {
            const json::Value& at = atts[a];
            if (integer(json::member(at, "slot"), "slot") != colors_[a].slot || json::u32(at, "format") != static_cast<std::uint32_t>(colors_[a].format)) {
                fail("attachment " + std::to_string(a) + " does not match its colour target");
            }
            VkPipelineColorBlendAttachmentState b{};
            b.blendEnable = json::flag(at, "blend_enable") ? VK_TRUE : VK_FALSE;
            b.srcColorBlendFactor = static_cast<VkBlendFactor>(json::u32(at, "src_color"));
            b.dstColorBlendFactor = static_cast<VkBlendFactor>(json::u32(at, "dst_color"));
            b.colorBlendOp = static_cast<VkBlendOp>(json::u32(at, "color_op"));
            b.srcAlphaBlendFactor = static_cast<VkBlendFactor>(json::u32(at, "src_alpha"));
            b.dstAlphaBlendFactor = static_cast<VkBlendFactor>(json::u32(at, "dst_alpha"));
            b.alphaBlendOp = static_cast<VkBlendOp>(json::u32(at, "alpha_op"));
            b.colorWriteMask = json::u32(at, "write_mask");
            blends.push_back(b);
            formats.push_back(colors_[a].format);
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = static_cast<std::uint32_t>(blends.size());
        cb.pAttachments = blends.data();
        std::vector<VkDynamicState> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                           VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                           VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        if (dynamic_stride_) dyn.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE);
        if (!is_null(json::member(m, "dynamic"), "depth_bounds")) {
            if (!dev_.depth_bounds) fail("the capture sets depth bounds, which this device lacks");
            dyn.push_back(VK_DYNAMIC_STATE_DEPTH_BOUNDS);
        }
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = static_cast<std::uint32_t>(dyn.size());
        dsi.pDynamicStates = dyn.data();
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = static_cast<std::uint32_t>(formats.size());
        ri.pColorAttachmentFormats = formats.data();
        ri.depthAttachmentFormat = static_cast<VkFormat>(json::u32(p, "depth_format"));
        ri.stencilAttachmentFormat = static_cast<VkFormat>(json::u32(p, "stencil_format"));
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.pNext = &ri;
        gpci.stageCount = static_cast<std::uint32_t>(infos.size());
        gpci.pStages = infos.data();
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        if (tess) gpci.pTessellationState = &ts;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dsi;
        gpci.layout = native || set4 ? native_layout_ : layout_;  // --native, --ls-set4: set 4 too
        // A module that reads uniform constant buffers (a lift under gcn::cb_uniform_plan): set 2 laid out as the
        // pipeline's modules declare it.
        PipelineCbs cbs;
        if (!tess && !native && !set4) {
            cbs.decl[0] = cb_decls(vs_override ? *vs_override : words_of(cap_.blob(json::str(stages[0], "spirv")), "vertex SPIR-V"));
            if (ps_override) cbs.decl[1] = cb_decls(*ps_override);
            else if (json::flag(stages[1], "present")) cbs.decl[1] = cb_decls(words_of(cap_.blob(json::str(stages[1], "spirv")), "pixel SPIR-V"));
            const auto any_uniform = [](const std::vector<CbDecl>& d) { return std::any_of(d.begin(), d.end(), [](const CbDecl& c) { return c.uniform; }); };
            if (any_uniform(cbs.decl[0]) || any_uniform(cbs.decl[1])) {
                if (library) fail("--library: a module reads uniform constant buffers");
                const auto made = cb_layout_for(cbs.decl[0], cbs.decl[1]);
                cbs.set2 = made.first;
                cbs.layout = made.second;
                gpci.layout = made.second;
            }
        }
        VkPipeline pipeline = VK_NULL_HANDLE;
        if (!library) {
            check(vkCreateGraphicsPipelines(dev_.device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline), "vkCreateGraphicsPipelines");
            pipelines_.push_back(pipeline);
            if (cbs.set2) pipeline_cbs_[pipeline] = cbs;
            if (ls_input) ls_input_pipelines_.insert(pipeline);
            return pipeline;
        }
        // --library: bbhost's BBHOST_PIPELINE_LIBRARY split (src/host/render.cpp
        // link_gfx_pipeline), fast-linked from four libraries that all use the
        // pipeline's full layout, with cull, front face, depth and stencil state
        // dynamic. (Partial layouts with independent sets lost the device.)
        if (!dev_.gpl) fail("--library: the device lacks VK_EXT_graphics_pipeline_library");
        const bool lto = std::getenv("DRAWREPLAY_LIB_LTO") != nullptr;  // diagnostics: link with link-time optimization
        const auto make = [&](VkGraphicsPipelineCreateInfo& info, VkGraphicsPipelineLibraryFlagsEXT flags, void* next) {
            VkGraphicsPipelineLibraryCreateInfoEXT li{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
            li.flags = flags;
            li.pNext = next;
            info.pNext = &li;
            info.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | (lto ? VK_PIPELINE_CREATE_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT : 0);
            VkPipeline lib = VK_NULL_HANDLE;
            check(vkCreateGraphicsPipelines(dev_.device, VK_NULL_HANDLE, 1, &info, nullptr, &lib), "vkCreateGraphicsPipelines (library)");
            pipelines_.push_back(lib);
            return lib;
        };
        VkGraphicsPipelineCreateInfo vii{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        vii.pVertexInputState = &vi;
        vii.pInputAssemblyState = &ia;
        const VkPipeline l_vi = make(vii, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, nullptr);
        std::vector<VkPipelineShaderStageCreateInfo> pre, frag;
        for (const VkPipelineShaderStageCreateInfo& si : infos) (si.stage == VK_SHADER_STAGE_FRAGMENT_BIT ? frag : pre).push_back(si);
        const VkDynamicState pr_dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE};
        VkPipelineDynamicStateCreateInfo pr_dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        pr_dsi.dynamicStateCount = 4;
        pr_dsi.pDynamicStates = pr_dyn;
        VkPipelineRasterizationStateCreateInfo prs = rs;
        prs.cullMode = VK_CULL_MODE_NONE;
        prs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        VkGraphicsPipelineCreateInfo pri{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pri.stageCount = static_cast<std::uint32_t>(pre.size());
        pri.pStages = pre.data();
        pri.pViewportState = &vp;
        pri.pRasterizationState = &prs;
        pri.pDynamicState = &pr_dsi;
        pri.layout = pre_layout_ ? pre_layout_ : layout_;
        // Like the fragment shader, pre-rasterization takes no target formats:
        // bbhost compiles vertex shaders before any draw names its targets.
        VkPipelineRenderingCreateInfo pr_no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        const VkPipeline l_pr = make(pri, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, &pr_no_formats);
        std::vector<VkDynamicState> fs_dyn = {VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,    VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
                                              VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,  VK_DYNAMIC_STATE_STENCIL_OP,         VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                              VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
        if (dev_.depth_bounds) {
            fs_dyn.push_back(VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE);
            fs_dyn.push_back(VK_DYNAMIC_STATE_DEPTH_BOUNDS);
        }
        VkPipelineDynamicStateCreateInfo fs_dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        fs_dsi.dynamicStateCount = static_cast<std::uint32_t>(fs_dyn.size());
        fs_dsi.pDynamicStates = fs_dyn.data();
        VkPipelineDepthStencilStateCreateInfo fds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkGraphicsPipelineCreateInfo fsi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        fsi.stageCount = static_cast<std::uint32_t>(frag.size());
        fsi.pStages = frag.data();
        fsi.pMultisampleState = &ms;
        fsi.pDepthStencilState = &fds;
        fsi.pDynamicState = &fs_dsi;
        fsi.layout = frag_layout_ ? frag_layout_ : layout_;
        // No target formats: bbhost compiles the fragment-shader library before a draw knows them.
        VkPipelineRenderingCreateInfo fs_no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        const VkPipeline l_fs = make(fsi, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, &fs_no_formats);
        const VkDynamicState fo_dyn[] = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipelineDynamicStateCreateInfo fo_dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        fo_dsi.dynamicStateCount = 1;
        fo_dsi.pDynamicStates = fo_dyn;
        VkGraphicsPipelineCreateInfo foi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        foi.pColorBlendState = &cb;
        foi.pMultisampleState = &ms;
        foi.pDynamicState = &fo_dsi;
        const VkPipeline l_fo = make(foi, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, &ri);
        const VkPipeline libs[4] = {l_vi, l_pr, l_fs, l_fo};
        VkPipelineLibraryCreateInfoKHR lci{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
        lci.libraryCount = 4;
        lci.pLibraries = libs;
        VkGraphicsPipelineCreateInfo link{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        link.pNext = &lci;
        link.layout = indep_layout_ ? indep_layout_ : layout_;
        if (lto) link.flags = VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT;
        check(vkCreateGraphicsPipelines(dev_.device, VK_NULL_HANDLE, 1, &link, nullptr, &pipeline), "vkCreateGraphicsPipelines (link)");
        pipelines_.push_back(pipeline);
        return pipeline;
    }

    RunResult run(const RunOptions& given) {
        RunOptions own = given;
        if (native_capture_) own.native = true;  // set 4 bound and the game's draw, in every run
        const RunOptions& ro = own;
        const json::Value& m = cap_.m;
        reset_inputs(ro.sentinel);
        // Targets from the captured initial contents.
        std::vector<Image> color_images;
        std::vector<VkImageView> color_views;
        for (const ColorTarget& t : colors_) {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = t.format;
            ici.extent = {t.width, t.height, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            color_images.push_back(dev_.image(ici));
            std::vector<std::uint8_t> initial = cap_.blob(t.initial);
            if (ro.perturb_initial && &t == &colors_.front()) perturb_texel(initial, t.format, replay::kAspectColor, t.width, ro.px, ro.py);
            upload(dev_, color_images.back(), VK_IMAGE_ASPECT_COLOR_BIT, initial, {whole(t.format, replay::kAspectColor, t.width, t.height)},
                   VK_IMAGE_LAYOUT_UNDEFINED);
            color_views.push_back(make_view(color_images.back().image, t.format, VK_IMAGE_ASPECT_COLOR_BIT));
        }
        Image depth_image;
        VkImageView depth_view = VK_NULL_HANDLE;
        std::vector<VkImageView> run_views;
        if (has_depth_) {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = depth_format_;
            ici.extent = {depth_w_, depth_h_, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            depth_image = dev_.image(ici);
            upload(dev_, depth_image, VK_IMAGE_ASPECT_DEPTH_BIT, cap_.blob(depth_initial_), {whole(depth_format_, replay::kAspectDepth, depth_w_, depth_h_)},
                   VK_IMAGE_LAYOUT_UNDEFINED);
            if (has_stencil_) {
                upload(dev_, depth_image, VK_IMAGE_ASPECT_STENCIL_BIT, cap_.blob(stencil_initial_),
                       {whole(depth_format_, replay::kAspectStencil, depth_w_, depth_h_)}, VK_IMAGE_LAYOUT_GENERAL);
            }
            depth_view = make_view(depth_image.image, depth_format_, full_aspect(depth_format_));
        }

        // Descriptor sets; views that alias the depth target view this run's image.
        check(vkResetDescriptorPool(dev_.device, pool_, 0), "vkResetDescriptorPool");
        VkDescriptorSet sets[4] = {};
        const auto own_cbs = pipeline_cbs_.find(ro.pipeline);
        const PipelineCbs* const cbs = own_cbs == pipeline_cbs_.end() ? nullptr : &own_cbs->second;
        VkDescriptorSetLayout layouts[4] = {set_layout_, set_layout_, cbs ? cbs->set2 : cb_set_layout_, tess_set_layout_};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = pool_;
        dsai.descriptorSetCount = ro.native || ro.ls_set4 ? 4 : 3;
        dsai.pSetLayouts = layouts;
        check(vkAllocateDescriptorSets(dev_.device, &dsai, sets), "vkAllocateDescriptorSets");
        std::vector<VkWriteDescriptorSet> writes;
        std::vector<VkDescriptorImageInfo> image_infos;
        std::vector<VkDescriptorBufferInfo> buffer_infos;
        image_infos.reserve(256);
        buffer_infos.reserve(128);  // pointers into it go into `writes`: never reallocated
        const auto& stages = json::arr(m, "stages");
        for (int st = 0; st < 2; ++st) {
            const StageData& sd = stages_[st];
            buffer_infos.push_back({sd.params.buffer, 0, sizeof(gcn::StageParams)});
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = sets[st];
            w.dstBinding = gcn::kBindingParams;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &buffer_infos.back();
            writes.push_back(w);
            if (!json::flag(stages[st], "present")) continue;
            for (const json::Value& b : json::arr(stages[st], "images")) {
                const std::uint32_t binding = json::u32(b, "binding");
                if (binding < gcn::kBindingImage0 || binding >= gcn::kBindingImage0 + 32) fail("image binding out of range");
                const std::string& id = json::str(b, "image");
                VkImageView view = VK_NULL_HANDLE;
                const json::Value& res = json::member(json::member(m, "images"), id.c_str());
                if (!is_null(res, "alias")) {
                    if (json::str(res, "alias") != "depth" || !has_depth_) fail("image " + id + " aliases an unknown target");
                    VkImageViewCreateInfo vci = view_info_from(json::member(res, "view"), depth_image.image);
                    check(vkCreateImageView(dev_.device, &vci, nullptr, &view), "vkCreateImageView (depth alias)");
                    run_views.push_back(view);
                } else {
                    view = views_.at(id);
                }
                image_infos.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
                VkWriteDescriptorSet wi{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wi.dstSet = sets[st];
                wi.dstBinding = binding;
                wi.descriptorCount = 1;
                wi.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                wi.pImageInfo = &image_infos.back();
                writes.push_back(wi);
            }
            for (const json::Value& b : json::arr(stages[st], "samplers")) {
                const std::uint32_t binding = json::u32(b, "binding");
                if (binding < gcn::kBindingSampler0 || binding >= gcn::kBindingSampler0 + 32) fail("sampler binding out of range");
                image_infos.push_back({samplers_.at(json::str(b, "sampler")), VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
                VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                ws.dstSet = sets[st];
                ws.dstBinding = binding;
                ws.descriptorCount = 1;
                ws.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
                ws.pImageInfo = &image_infos.back();
                writes.push_back(ws);
            }
            if (cbs) {
                // As the pipeline's modules declare them: a uniform buffer from its uniform copy, a storage buffer whole.
                for (const CbDecl& c : cbs->decl[st]) {
                    const std::size_t i = cb_buffer_of(st, cbs->decl[st], c);
                    buffer_infos.push_back(c.uniform ? VkDescriptorBufferInfo{sd.ubufs[i].buffer, 0, sd.ubytes[i]}
                                                     : VkDescriptorBufferInfo{sd.buffers[i].buffer, 0, sd.buffer_bytes[i]});
                    VkWriteDescriptorSet wb{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                    wb.dstSet = sets[2];
                    wb.dstBinding = c.binding;
                    wb.descriptorCount = 1;
                    wb.descriptorType = c.uniform ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    wb.pBufferInfo = &buffer_infos.back();
                    writes.push_back(wb);
                }
                continue;
            }
            const auto& buffers = json::arr(stages[st], "buffers");
            for (std::size_t i = 0; i < buffers.size(); ++i) {
                const std::uint32_t binding = json::u32(buffers[i], "binding");
                if (binding < gcn::kBindingStorageBuffer0 || binding >= gcn::kBindingStorageBuffer0 + 2 * gcn::kMaxBuffers) fail("buffer binding out of range");
                const bool in_set2 = spirv_uses_set(words_of(cap_.blob(json::str(stages[st], "spirv")), "stage SPIR-V"), 2);
                if (!in_set2 && binding >= gcn::kBindingStorageBuffer0 + gcn::kMaxBuffers) fail("buffer binding out of range");
                buffer_infos.push_back({sd.buffers[i].buffer, 0, sd.buffer_bytes[i]});
                VkWriteDescriptorSet wb{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                wb.dstSet = in_set2 ? sets[2] : sets[st];
                wb.dstBinding = binding;
                wb.descriptorCount = 1;
                wb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wb.pBufferInfo = &buffer_infos.back();
                writes.push_back(wb);
            }
        }
        if (ro.native || ro.ls_set4) {
            if (ro.native ? !native_ready_ : !ls_set4_ready_) fail("set 4's resources were not loaded");
            for (int k = 0; k < (ro.native ? 2 : 1); ++k) {
                const NativeStage& ns = native_[k];
                for (std::size_t i = 0; i < ns.buffers.size() && !ro.native; ++i) {  // --ls-set4: the LS's buffers alone
                    buffer_infos.push_back({ns.buffers[i].buffer, 0, ns.sizes[i]});
                    VkWriteDescriptorSet wb{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                    wb.dstSet = sets[3];
                    wb.dstBinding = ns.bindings[i];
                    wb.descriptorCount = 1;
                    wb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    wb.pBufferInfo = &buffer_infos.back();
                    writes.push_back(wb);
                }
                if (!ro.native) continue;
                buffer_infos.push_back({ns.params.buffer, 0, sizeof(gcn::StageParams)});
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = sets[3];  // set 4 of the native layout
                w.dstBinding = ns.params_binding;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                w.pBufferInfo = &buffer_infos.back();
                writes.push_back(w);
                for (std::size_t i = 0; i < ns.buffers.size(); ++i) {
                    buffer_infos.push_back({ns.buffers[i].buffer, 0, ns.sizes[i]});
                    VkWriteDescriptorSet wb{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                    wb.dstSet = sets[3];
                    wb.dstBinding = ns.bindings[i];
                    wb.descriptorCount = 1;
                    wb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    wb.pBufferInfo = &buffer_infos.back();
                    writes.push_back(wb);
                }
            }
        }
        vkUpdateDescriptorSets(dev_.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

        // Readback staging for every target plane.
        struct Plane {
            Output out;
            VkImage image;
            Buffer staging;
        };
        std::vector<Plane> planes;
        for (std::size_t a = 0; a < colors_.size(); ++a) {
            Plane p;
            p.out = {"color" + std::to_string(colors_[a].slot), colors_[a].format, replay::kAspectColor, colors_[a].width, colors_[a].height, {}};
            p.image = color_images[a].image;
            planes.push_back(p);
        }
        if (has_depth_) {
            Plane p;
            p.out = {"depth", depth_format_, replay::kAspectDepth, depth_w_, depth_h_, {}};
            p.image = depth_image.image;
            planes.push_back(p);
            if (has_stencil_) {
                p.out = {"stencil", depth_format_, replay::kAspectStencil, depth_w_, depth_h_, {}};
                planes.push_back(p);
            }
        }
        for (Plane& p : planes) {
            p.staging = dev_.buffer(replay::subresource_bytes(p.out.format, p.out.aspect, p.out.width, p.out.height, 1),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }

        const json::Value& dyn = json::member(m, "dynamic");
        const json::Value& draw = json::member(m, "draw");
        VkQueryPool qpool = VK_NULL_HANDLE;
        if (ro.timed) {
            if (!dev_.timestamp_period_ns) fail("timing needs timestamp queries, which this queue lacks");
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = 2;
            check(vkCreateQueryPool(dev_.device, &qci, nullptr, &qpool), "vkCreateQueryPool");
        }
        dev_.submit([&](VkCommandBuffer cmd) {
            if (qpool) vkCmdResetQueryPool(cmd, qpool, 0, 2);
            std::vector<VkRenderingAttachmentInfo> atts;
            for (VkImageView v : color_views) {
                VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                a.imageView = v;
                a.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                atts.push_back(a);
            }
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            depth.imageView = depth_view;
            depth.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            const auto& area = json::arr(dyn, "render_area");
            if (area.size() != 2) fail("render_area must have two members");
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {u32_of(area[0], "render_area"), u32_of(area[1], "render_area")}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = static_cast<std::uint32_t>(atts.size());
            ri.pColorAttachments = atts.data();
            if (has_depth_) ri.pDepthAttachment = &depth;
            if (has_stencil_) ri.pStencilAttachment = &depth;
            vkCmdBeginRendering(cmd, &ri);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ro.pipeline);
            const bool set4 = ro.native || ro.ls_set4;
            // Through the layout the pipeline was made with: its own where its set 2 is laid out as its modules declare
            // their constant buffers (cb_layout_for) - the general layout's set 2 is not compatible with that one.
            const VkPipelineLayout bind_layout = set4                       ? native_layout_
                                                 : cbs && cbs->layout       ? cbs->layout
                                                 : indep_layout_ && ro.library ? indep_layout_
                                                                              : layout_;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bind_layout, 0, 3, sets, 0, nullptr);
            if (set4) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, native_layout_, kNativeSet, 1, &sets[3], 0, nullptr);
            if (ro.library) {  // the state bbhost sets per draw for a pipeline linked from libraries
                const json::Value& pj = json::member(m, "pipeline");
                const auto ops = [&](VkStencilFaceFlags face, const json::Value& s) {
                    vkCmdSetStencilOp(cmd, face, static_cast<VkStencilOp>(json::u32(s, "fail_op")), static_cast<VkStencilOp>(json::u32(s, "pass_op")),
                                      static_cast<VkStencilOp>(json::u32(s, "depth_fail_op")), static_cast<VkCompareOp>(json::u32(s, "compare_op")));
                };
                vkCmdSetCullMode(cmd, json::u32(pj, "cull_mode"));
                vkCmdSetFrontFace(cmd, static_cast<VkFrontFace>(json::u32(pj, "front_face")));
                vkCmdSetDepthTestEnable(cmd, json::flag(pj, "depth_test") ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthWriteEnable(cmd, json::flag(pj, "depth_write") ? VK_TRUE : VK_FALSE);
                vkCmdSetDepthCompareOp(cmd, static_cast<VkCompareOp>(json::u32(pj, "depth_compare")));
                vkCmdSetStencilTestEnable(cmd, json::flag(pj, "stencil_test") ? VK_TRUE : VK_FALSE);
                ops(VK_STENCIL_FACE_FRONT_BIT, json::member(pj, "stencil_front"));
                ops(VK_STENCIL_FACE_BACK_BIT, json::member(pj, "stencil_back"));
                if (dev_.depth_bounds) {
                    vkCmdSetDepthBoundsTestEnable(cmd, json::flag(pj, "depth_bounds_test") ? VK_TRUE : VK_FALSE);
                    if (is_null(dyn, "depth_bounds")) vkCmdSetDepthBounds(cmd, 0.0f, 1.0f);
                }
            }
            const json::Value& vpj = json::member(dyn, "viewport");
            VkViewport viewport{json::read_f32(vpj, "x"), json::read_f32(vpj, "y"), json::read_f32(vpj, "width"),
                                json::read_f32(vpj, "height"), json::read_f32(vpj, "min_depth"), json::read_f32(vpj, "max_depth")};
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            const auto& sc = json::arr(dyn, "scissor");
            if (sc.size() != 4) fail("scissor must have four members");
            VkRect2D scissor{{static_cast<std::int32_t>(integer(sc[0], "scissor")), static_cast<std::int32_t>(integer(sc[1], "scissor"))},
                             {u32_of(sc[2], "scissor"), u32_of(sc[3], "scissor")}};
            vkCmdSetScissor(cmd, 0, 1, &scissor);
            const json::Value& stencil = json::member(dyn, "stencil");
            vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, json::u32(stencil, "reference_front"));
            vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, json::u32(stencil, "reference_back"));
            vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, json::u32(stencil, "compare_mask_front"));
            vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, json::u32(stencil, "compare_mask_back"));
            vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, json::u32(stencil, "write_mask_front"));
            vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, json::u32(stencil, "write_mask_back"));
            const auto& bc = json::arr(dyn, "blend_constants");
            if (bc.size() != 4) fail("blend_constants must have four members");
            const float blend[4] = {json::as_f32(bc[0], "blend_constants"), json::as_f32(bc[1], "blend_constants"),
                                    json::as_f32(bc[2], "blend_constants"), json::as_f32(bc[3], "blend_constants")};
            vkCmdSetBlendConstants(cmd, blend);
            if (!is_null(dyn, "depth_bounds")) {
                const auto& bounds = json::arr(dyn, "depth_bounds");
                if (bounds.size() != 2) fail("depth_bounds must have two members");
                vkCmdSetDepthBounds(cmd, json::as_f32(bounds[0], "depth_bounds"), json::as_f32(bounds[1], "depth_bounds"));
            }
            const std::uint32_t count = json::u32(draw, "vertex_count"), instances = json::u32(draw, "instance_count");
            const std::int32_t base_vertex = static_cast<std::int32_t>(integer(json::member(draw, "base_vertex"), "base_vertex"));
            const bool indexed = json::flag(draw, "indexed");
            const bool ls_bound = ls_input_pipelines_.count(ro.pipeline) != 0;
            const std::vector<Buffer>& vbufs = ls_bound ? ls_vertex_buffers_ : vertex_buffers_;
            if (!vbufs.empty()) {
                std::vector<VkBuffer> vbs;
                for (const Buffer& b : vbufs) vbs.push_back(b.buffer);
                const std::vector<VkDeviceSize> offsets(vbs.size(), 0);
                if (dynamic_stride_) {
                    const auto& binds = ls_bound ? ls_vertex_bindings_ : vertex_bindings_;
                    std::vector<VkDeviceSize> strides(vbs.size(), 0);
                    for (const VkVertexInputBindingDescription& b : binds) {
                        if (b.binding < strides.size()) strides[b.binding] = b.stride;
                    }
                    vkCmdBindVertexBuffers2(cmd, 0, static_cast<std::uint32_t>(vbs.size()), vbs.data(), offsets.data(), nullptr, strides.data());
                } else {
                    vkCmdBindVertexBuffers(cmd, 0, static_cast<std::uint32_t>(vbs.size()), vbs.data(), offsets.data());
                }
            }
            if (indexed) {
                const VkIndexType type = json::str(draw, "index_type") == "uint32" ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                if (index_.size < static_cast<VkDeviceSize>(count) * (type == VK_INDEX_TYPE_UINT32 ? 4 : 2)) fail("index blob shorter than the draw");
                vkCmdBindIndexBuffer(cmd, index_.buffer, 0, type);
            }
            if (qpool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            if (ro.native) {
                // The game's draw (tessellation.draw): its index range, instances and base vertex.
                const json::Value& nd = json::member(*tessellation(), "draw");
                const VkIndexType type = json::str(nd, "index_type") == "uint32" ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                vkCmdBindIndexBuffer(cmd, native_index_.buffer, 0, type);
                const std::int32_t bv = static_cast<std::int32_t>(integer(json::member(nd, "base_vertex"), "base_vertex"));
                for (std::uint32_t k = 0; k < std::max(ro.repeat, 1u); ++k) {
                    vkCmdDrawIndexed(cmd, json::u32(nd, "count"), std::max(1u, json::u32(nd, "instances")), 0, bv, json::u32(nd, "first_instance"));
                }
            } else {
                for (std::uint32_t k = 0; k < std::max(ro.repeat, 1u); ++k) {
                    if (indexed) vkCmdDrawIndexed(cmd, count, instances, 0, base_vertex, 0);
                    else vkCmdDraw(cmd, count, instances, static_cast<std::uint32_t>(base_vertex), 0);
                }
            }
            if (qpool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
            vkCmdEndRendering(cmd);
            // The targets are read once the draw has written them. Without this an AMD GPU copied them while pixels were still being shaded: blocks
            // of 8x4 with garbage, the more of them the longer the shader ran. (NVIDIA's driver waits there by itself.)
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            for (Plane& p : planes) {
                VkBufferImageCopy r{};
                r.imageSubresource = {p.out.aspect, 0, 0, 1};
                r.imageExtent = {p.out.width, p.out.height, 1};
                vkCmdCopyImageToBuffer(cmd, p.image, VK_IMAGE_LAYOUT_GENERAL, p.staging.buffer, 1, &r);
            }
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        });

        RunResult result;
        result.name = ro.name;
        if (qpool) {
            std::uint64_t ts[2] = {};
            check(vkGetQueryPoolResults(dev_.device, qpool, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                  "vkGetQueryPoolResults");
            vkDestroyQueryPool(dev_.device, qpool, nullptr);
            result.gpu_ms = ts[1] > ts[0] ? static_cast<double>(ts[1] - ts[0]) * dev_.timestamp_period_ns / 1e6 : 0.0;
        }
        for (Plane& p : planes) {
            const std::size_t bytes = static_cast<std::size_t>(replay::subresource_bytes(p.out.format, p.out.aspect, p.out.width, p.out.height, 1));
            p.out.bytes.assign(static_cast<const std::uint8_t*>(p.staging.map), static_cast<const std::uint8_t*>(p.staging.map) + bytes);
            dev_.destroy(p.staging);
            result.outputs.push_back(std::move(p.out));
        }
        result.writes = changed_inputs(ro.sentinel);
        result.stored = stored_buffers();
        for (VkImageView v : run_views) vkDestroyImageView(dev_.device, v, nullptr);
        for (VkImageView v : color_views) vkDestroyImageView(dev_.device, v, nullptr);
        if (depth_view) vkDestroyImageView(dev_.device, depth_view, nullptr);
        for (Image& img : color_images) dev_.destroy(img);
        dev_.destroy(depth_image);
        return result;
    }

    // The game's own output of the draw, laid out like a run's outputs.
    std::vector<Output> live() const {
        std::vector<Output> out;
        for (const ColorTarget& t : colors_) {
            out.push_back({"color" + std::to_string(t.slot), t.format, replay::kAspectColor, t.width, t.height, cap_.blob(t.live)});
        }
        if (has_depth_) {
            out.push_back({"depth", depth_format_, replay::kAspectDepth, depth_w_, depth_h_, cap_.blob(depth_live_)});
            if (has_stencil_) out.push_back({"stencil", depth_format_, replay::kAspectStencil, depth_w_, depth_h_, cap_.blob(stencil_live_)});
        }
        return out;
    }

    static void perturb_texel(std::vector<std::uint8_t>& bytes, VkFormat format, std::uint32_t aspect, std::uint32_t width, std::uint32_t x,
                              std::uint32_t y) {
        std::uint32_t texel = 0, bw = 1, bh = 1;
        if (!replay::texel_layout(format, aspect, texel, bw, bh)) fail("cannot perturb an unknown texel layout");
        const std::size_t at = (static_cast<std::size_t>(y) * width + x) * texel + (texel > 1 ? 1 : 0);
        if (at >= bytes.size()) fail("perturbed texel outside the plane");
        bytes[at] ^= 0x40;  // an exponent or high-order bit in every layout the targets use
    }

private:
    struct StageData {
        Buffer params;
        std::vector<Buffer> buffers;
        std::vector<VkDeviceSize> buffer_bytes;
        // Each buffer's uniform copy - its stage's max_dw dwords from the binding's first byte (bias_dw in) - for a module
        // that declares it as a uniform buffer; its binding in the storage layout (`binding`) and, captured from a
        // pipeline on the uniform layout, there (`layout_binding`); whether it was bound as a uniform buffer; its bias and
        // dwords; and the stage's cb_stride (a uniform buffer's V# range in dwords).
        std::vector<Buffer> ubufs;
        std::vector<VkDeviceSize> ubytes;
        std::vector<std::uint32_t> legacy_binding, layout_binding, ubias, umax_dw;
        std::vector<bool> has_layout_binding, uniform_cap;
        std::uint32_t cb_stride[16] = {};
        std::vector<std::string> buffer_blobs;
        std::vector<bool> buffer_written;  // the shaders store to it (an output, not an input)
    };

    static Subresource whole(VkFormat format, std::uint32_t aspect, std::uint32_t w, std::uint32_t h) {
        Subresource s;
        s.w = w;
        s.h = h;
        s.bytes = replay::subresource_bytes(format, aspect, w, h, 1);
        return s;
    }

    VkImageView make_view(VkImage image, VkFormat format, VkImageAspectFlags aspect) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = format;
        vci.subresourceRange = {aspect, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        check(vkCreateImageView(dev_.device, &vci, nullptr, &view), "vkCreateImageView (target)");
        return view;
    }

    void load_targets() {
        const json::Value& targets = json::member(cap_.m, "targets");
        for (const json::Value& t : json::arr(targets, "color")) {
            ColorTarget c;
            c.slot = static_cast<int>(integer(json::member(t, "slot"), "slot"));
            c.format = static_cast<VkFormat>(json::u32(t, "format"));
            const auto& ext = json::arr(t, "extent");
            if (ext.size() != 2) fail("target extent must have two members");
            c.width = u32_of(ext[0], "extent");
            c.height = u32_of(ext[1], "extent");
            c.initial = json::str(t, "initial");
            c.live = json::str(t, "live");
            for (const std::string* b : {&c.initial, &c.live}) {
                if (cap_.blob(*b).size() != replay::subresource_bytes(c.format, replay::kAspectColor, c.width, c.height, 1)) {
                    fail("colour target blob " + *b + " does not match its format and extent");
                }
            }
            colors_.push_back(c);
        }
        if (is_null(targets, "depth")) return;
        const json::Value& d = json::member(targets, "depth");
        has_depth_ = true;
        depth_format_ = static_cast<VkFormat>(json::u32(d, "format"));
        const auto& ext = json::arr(d, "extent");
        if (ext.size() != 2) fail("depth extent must have two members");
        depth_w_ = u32_of(ext[0], "extent");
        depth_h_ = u32_of(ext[1], "extent");
        depth_initial_ = json::str(d, "depth_initial");
        depth_live_ = json::str(d, "depth_live");
        has_stencil_ = json::u32(json::member(cap_.m, "pipeline"), "stencil_format") != VK_FORMAT_UNDEFINED;
        if (has_stencil_) {
            stencil_initial_ = json::str(d, "stencil_initial");
            stencil_live_ = json::str(d, "stencil_live");
        }
    }

    void build_memory() {
        const json::Value& memory = json::member(cap_.m, "memory");
        if (json::u64(memory, "page_bytes") != kPage) fail("capture page size differs from the translator's");
        const auto& blob = cap_.blob(json::str(memory, "blob"));
        for (const json::Value& p : json::arr(memory, "pages")) {
            const std::uint64_t va = json::as_u64(p, "pages");
            if (va & (kPage - 1) || (va >> 32) >= gcn::kL1Entries) fail("guest page address out of range");
            page_vas_.push_back(va);
        }
        if (blob.size() != page_vas_.size() * kPage) fail("memory blob does not hold one 64 KiB block per page");
        pages_ = dev_.buffer(std::max<std::uint64_t>(blob.size(), kPage), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        sink_ = dev_.buffer(kPage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        sink_l2_ = dev_.buffer(gcn::kL2Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        l1_ = dev_.buffer(gcn::kL1Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const auto fill_l2 = [&](Buffer& t) {
            auto* e = static_cast<std::uint64_t*>(t.map);
            for (std::uint32_t k = 0; k < gcn::kL2Entries; ++k) e[k] = sink_.address;
        };
        fill_l2(sink_l2_);
        for (std::uint32_t k = 0; k < gcn::kL1Entries; ++k) static_cast<std::uint64_t*>(l1_.map)[k] = sink_l2_.address;
        for (std::size_t i = 0; i < page_vas_.size(); ++i) page_index_[page_vas_[i]] = i;
        for (std::size_t i = 0; i < page_vas_.size(); ++i) {
            const std::uint32_t i1 = static_cast<std::uint32_t>(page_vas_[i] >> 32);
            auto it = l2_.find(i1);
            if (it == l2_.end()) {
                Buffer t = dev_.buffer(gcn::kL2Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                fill_l2(t);
                static_cast<std::uint64_t*>(l1_.map)[i1] = t.address;
                it = l2_.emplace(i1, t).first;
            }
            static_cast<std::uint64_t*>(it->second.map)[(page_vas_[i] >> gcn::kPageShift) & (gcn::kL2Entries - 1)] = pages_.address + i * kPage;
        }
    }

    void build_layout() {
        // bbhost's set layout (src/host/gpu.cpp): the modules were translated against it.
        std::vector<VkDescriptorSetLayoutBinding> binds;
        binds.push_back({gcn::kBindingParams, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        for (std::uint32_t k = 0; k < 32; ++k) {
            binds.push_back({gcn::kBindingImage0 + k, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_ALL, nullptr});
            binds.push_back({gcn::kBindingSampler0 + k, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, nullptr});
            binds.push_back({gcn::kBindingStorageImage0 + k, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        for (std::uint32_t k = 0; k < gcn::kMaxBuffers; ++k) {
            binds.push_back({gcn::kBindingStorageBuffer0 + k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = static_cast<std::uint32_t>(binds.size());
        lci.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout(dev_.device, &lci, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");
        // Set 2: the constant buffers, both stages' bindings (spirv_uses_set).
        std::vector<VkDescriptorSetLayoutBinding> cbs;
        for (std::uint32_t k = 0; k < 2 * gcn::kMaxBuffers; ++k) {
            cbs.push_back({gcn::kBindingStorageBuffer0 + k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo cci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        cci.bindingCount = static_cast<std::uint32_t>(cbs.size());
        cci.pBindings = cbs.data();
        check(vkCreateDescriptorSetLayout(dev_.device, &cci, nullptr, &cb_set_layout_), "vkCreateDescriptorSetLayout");
        VkDescriptorSetLayout three[3] = {set_layout_, set_layout_, cb_set_layout_};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 3;
        plci.pSetLayouts = three;
        check(vkCreatePipelineLayout(dev_.device, &plci, nullptr, &layout_), "vkCreatePipelineLayout");
        // --native: the LS's and hull's own set (gcnlift --native, render.cpp
        // kTessNativeSet): their params at 0 and 1, buffers from 16 and 32;
        // set 3 (bindless in bbhost) empty here.
        std::vector<VkDescriptorSetLayoutBinding> tb;
        tb.push_back({kNativeLsParams, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        tb.push_back({kNativeHsParams, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        for (std::uint32_t k = 0; k < 2 * gcn::kMaxBuffers; ++k) {
            tb.push_back({kNativeLsBuffers + k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo tci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        tci.bindingCount = static_cast<std::uint32_t>(tb.size());
        tci.pBindings = tb.data();
        check(vkCreateDescriptorSetLayout(dev_.device, &tci, nullptr, &tess_set_layout_), "vkCreateDescriptorSetLayout (tess)");
        VkDescriptorSetLayoutCreateInfo eci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        check(vkCreateDescriptorSetLayout(dev_.device, &eci, nullptr, &empty_set_layout_), "vkCreateDescriptorSetLayout (empty)");
        VkDescriptorSetLayout five[5] = {set_layout_, set_layout_, cb_set_layout_, empty_set_layout_, tess_set_layout_};
        plci.setLayoutCount = 5;
        plci.pSetLayouts = five;
        check(vkCreatePipelineLayout(dev_.device, &plci, nullptr, &native_layout_), "vkCreatePipelineLayout (native)");
        // DRAWREPLAY_LIB_PARTIAL=null|empty (a diagnostic, with --library, on lavapipe only): the libraries laid out
        // as per-shader compiles' step 3 first did (2026-09-15) - each stage library with its own set only, the other
        // stage's set null or an empty layout, independent sets - which fast-linked into pipelines that lost the
        // device on the RTX 4070 with no validation message. Replayed here for the validation layers' view of it.
        if (const char* e = std::getenv("DRAWREPLAY_LIB_PARTIAL")) {
            if (dev_.name.find("llvmpipe") == std::string::npos) fail("DRAWREPLAY_LIB_PARTIAL runs on lavapipe only (it lost the device on the RTX 4070)");
            const VkDescriptorSetLayout other = std::strcmp(e, "empty") == 0 ? empty_set_layout_ : VK_NULL_HANDLE;
            VkPipelineLayoutCreateInfo ici{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            ici.flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT;
            ici.setLayoutCount = 3;
            VkDescriptorSetLayout pre[3] = {set_layout_, other, cb_set_layout_}, frag[3] = {other, set_layout_, cb_set_layout_};
            ici.pSetLayouts = pre;
            check(vkCreatePipelineLayout(dev_.device, &ici, nullptr, &pre_layout_), "vkCreatePipelineLayout (partial, pre-rasterization)");
            ici.pSetLayouts = frag;
            check(vkCreatePipelineLayout(dev_.device, &ici, nullptr, &frag_layout_), "vkCreatePipelineLayout (partial, fragment)");
            ici.pSetLayouts = three;
            check(vkCreatePipelineLayout(dev_.device, &ici, nullptr, &indep_layout_), "vkCreatePipelineLayout (independent sets)");
            std::fprintf(stderr, "drawreplay: DRAWREPLAY_LIB_PARTIAL=%s: own-set library layouts, the other set %s, independent sets\n", e,
                         other ? "an empty layout" : "null");
        }
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6 + 2 * gcn::kMaxBuffers},  // (and a lift's uniform constant buffers in set 2)
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64}, {VK_DESCRIPTOR_TYPE_SAMPLER, 64},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 * gcn::kMaxBuffers},
        };
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 4;
        dpci.poolSizeCount = 5;
        dpci.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(dev_.device, &dpci, nullptr, &pool_), "vkCreateDescriptorPool");
    }

    void build_resources() {
        for (const auto& [id, res] : json::member(cap_.m, "images").object) {
            if (!is_null(res, "alias")) continue;
            const VkImageCreateInfo ici = image_info_from(json::member(res, "image"));
            Image img = dev_.image(ici);
            images_[id] = img;
            const json::Value& view = json::member(res, "view");
            upload(dev_, img, json::u32(view, "aspect"), cap_.blob(json::str(res, "blob")), subresources_from(json::member(res, "subresources")),
                   VK_IMAGE_LAYOUT_UNDEFINED);
            VkImageViewCreateInfo vci = view_info_from(view, img.image);
            VkImageView v = VK_NULL_HANDLE;
            check(vkCreateImageView(dev_.device, &vci, nullptr, &v), ("vkCreateImageView " + id).c_str());
            views_[id] = v;
        }
        for (const auto& [id, s] : json::member(cap_.m, "samplers").object) {
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.flags = json::u32(s, "flags");
            sci.magFilter = static_cast<VkFilter>(json::u32(s, "mag_filter"));
            sci.minFilter = static_cast<VkFilter>(json::u32(s, "min_filter"));
            sci.mipmapMode = static_cast<VkSamplerMipmapMode>(json::u32(s, "mipmap_mode"));
            sci.addressModeU = static_cast<VkSamplerAddressMode>(json::u32(s, "address_u"));
            sci.addressModeV = static_cast<VkSamplerAddressMode>(json::u32(s, "address_v"));
            sci.addressModeW = static_cast<VkSamplerAddressMode>(json::u32(s, "address_w"));
            sci.mipLodBias = json::read_f32(s, "mip_lod_bias");
            sci.anisotropyEnable = json::flag(s, "anisotropy_enable") ? VK_TRUE : VK_FALSE;
            sci.maxAnisotropy = json::read_f32(s, "max_anisotropy");
            sci.compareEnable = json::flag(s, "compare_enable") ? VK_TRUE : VK_FALSE;
            sci.compareOp = static_cast<VkCompareOp>(json::u32(s, "compare_op"));
            sci.minLod = json::read_f32(s, "min_lod");
            sci.maxLod = json::read_f32(s, "max_lod");
            sci.borderColor = static_cast<VkBorderColor>(json::u32(s, "border_color"));
            sci.unnormalizedCoordinates = json::flag(s, "unnormalized_coordinates") ? VK_TRUE : VK_FALSE;
            VkSampler smp = VK_NULL_HANDLE;
            check(vkCreateSampler(dev_.device, &sci, nullptr, &smp), ("vkCreateSampler " + id).c_str());
            samplers_[id] = smp;
        }
    }

    void build_stages() {
        const auto& stages = json::arr(cap_.m, "stages");
        if (stages.size() != 2) fail("a capture has a vertex and a pixel stage entry");
        std::vector<std::uint8_t> fallback_params;
        for (int st = 0; st < 2; ++st) {
            StageData& sd = stages_[st];
            sd.params = dev_.buffer((sizeof(gcn::StageParams) + 255) & ~std::size_t{255}, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            // A stage without a module still gets a set with a params block,
            // as in bbhost; nothing reads it.
            const bool present = json::flag(stages[st], "present");
            const json::Value& ref = present ? stages[st] : stages[0];
            const auto& params = cap_.blob(json::str(json::member(ref, "params"), "blob"));
            // Captures from before StageParams::vertex_formats hold the 288 bytes up to it.
            if (params.size() != sizeof(gcn::StageParams) && params.size() != offsetof(gcn::StageParams, vertex_formats)) {
                fail("stage params blob has the wrong size");
            }
            gcn::StageParams sp{};
            std::memcpy(&sp, params.data(), params.size());
            sp.l1_table = l1_.address;
            // The game's hull: the evaluation and control stages reach the LDS
            // the LS pass wrote through the params' address, here our copy.
            if (st == 0 && tessellation() && tessellation()->find("lds") && tessellation()->find("lds")->type == json::Value::Type::Object) {
                const json::Value& lds = json::member(*tessellation(), "lds");
                lds_blob_ = json::str(lds, "blob");
                const auto& bytes = cap_.blob(lds_blob_);
                if (bytes.empty() || bytes.size() != json::u64(lds, "bytes") || bytes.size() < sp.lds_bytes) fail("the LDS blob has the wrong size");
                lds_ = dev_.buffer(bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                sp.lds_address = lds_.address;
            }
            // The sun shadow's blur by tiles (src/host/post_tiles.h): its vertex stage reads its list there.
            if (const json::Value* tiles = cap_.m.find("tiles"); st == 0 && tiles && tiles->type == json::Value::Type::Object) {
                lds_blob_ = json::str(*tiles, "blob");
                const auto& bytes = cap_.blob(lds_blob_);
                if (bytes.size() < 16 || bytes.size() != json::u64(*tiles, "bytes")) fail("the tiles' blob has the wrong size");
                lds_ = dev_.buffer(bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                sp.lds_address = lds_.address;
            }
            if (st == 0) {  // the conversions a vertex shader built with vertex_formats_from_params reads
                const json::Value* vi = cap_.m.find("vertex_input");
                if (vi && vi->type == json::Value::Type::Object) {
                    for (const json::Value& e : json::arr(*vi, "elements")) {
                        const std::uint32_t location = json::u32(e, "location");
                        if (location < 16) sp.vertex_formats[location] = gcn::vertex_format_descriptor(static_cast<std::uint32_t>(json::u64(e, "w3")));
                    }
                }
            }
            std::memcpy(sd.params.map, &sp, sizeof(sp));
            std::memcpy(sd.cb_stride, sp.cb_stride, sizeof(sd.cb_stride));
            if (!present) continue;
            for (const json::Value& b : json::arr(stages[st], "buffers")) {
                const std::string& name = json::str(b, "blob");
                const auto& bytes = cap_.blob(name);
                if (bytes.size() != json::u64(b, "bytes") || bytes.empty()) fail("buffer blob " + name + " has the wrong size");
                Buffer buf = dev_.buffer((bytes.size() + 3) & ~std::size_t{3}, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                sd.buffers.push_back(buf);
                sd.buffer_bytes.push_back(bytes.size());
                sd.buffer_blobs.push_back(name);
                const std::uint32_t max_dw = json::u32(b, "max_dw"), bias = json::u32(b, "bias_dw");
                const VkDeviceSize ub = std::max<VkDeviceSize>(16, (VkDeviceSize{max_dw} * 4 + 15) & ~VkDeviceSize{15});
                sd.ubufs.push_back(dev_.buffer(ub, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
                sd.ubytes.push_back(ub);
                sd.legacy_binding.push_back(json::u32(b, "binding"));
                const json::Value* lb = b.find("layout_binding");
                sd.has_layout_binding.push_back(lb != nullptr);
                sd.layout_binding.push_back(lb ? json::u32(b, "layout_binding") : 0u);
                const json::Value* ucap = b.find("uniform");
                sd.uniform_cap.push_back(ucap && json::flag(b, "uniform"));
                sd.ubias.push_back(bias);
                sd.umax_dw.push_back(max_dw);
                const json::Value* written = b.find("written");  // set only on a buffer the shaders store to
                sd.buffer_written.push_back(written && json::flag(b, "written"));
            }
        }
    }

    void reset_inputs(bool sentinel) {
        const auto& blob = cap_.blob(json::str(json::member(cap_.m, "memory"), "blob"));
        if (!blob.empty()) std::memcpy(pages_.map, blob.data(), blob.size());
        auto* sink = static_cast<std::uint32_t*>(sink_.map);
        for (std::uint64_t k = 0; k < kPage / 4; ++k) sink[k] = sentinel ? sentinel_word(k) : 0u;
        if (lds_.buffer) {
            const auto& lds = cap_.blob(lds_blob_);
            std::memcpy(lds_.map, lds.data(), lds.size());
        }
        for (StageData& sd : stages_) {
            for (std::size_t i = 0; i < sd.buffers.size(); ++i) {
                const auto& bytes = cap_.blob(sd.buffer_blobs[i]);
                std::memcpy(sd.buffers[i].map, bytes.data(), bytes.size());
                // The uniform copy: max_dw dwords from the binding's first byte, 0 past the blob.
                auto* u = static_cast<std::uint8_t*>(sd.ubufs[i].map);
                std::memset(u, 0, sd.ubytes[i]);
                const std::size_t from = static_cast<std::size_t>(sd.ubias[i]) * 4;
                if (from < bytes.size()) std::memcpy(u, bytes.data() + from, std::min<std::size_t>(bytes.size() - from, std::size_t{sd.umax_dw[i]} * 4));
                // --zero-past-range: a buffer bound as a uniform buffer reads 0 at or past its V#'s range (cb_stride);
                // its storage copy is given 0 there too, so a storage-buffer module reads what the uniform one does.
                if (zero_past_range && sd.uniform_cap[i] && i < 16 && sd.cb_stride[i] < sd.umax_dw[i]) {
                    const std::size_t at = from + std::size_t{sd.cb_stride[i]} * 4;
                    if (at < bytes.size()) std::memset(static_cast<std::uint8_t*>(sd.buffers[i].map) + at, 0, bytes.size() - at);
                }
            }
        }
    }

    std::vector<std::string> changed_inputs(bool sentinel) const {
        std::vector<std::string> out;
        const auto& blob = cap_.blob(json::str(json::member(cap_.m, "memory"), "blob"));
        for (std::size_t i = 0; i < page_vas_.size(); ++i) {
            if (std::memcmp(static_cast<const std::uint8_t*>(pages_.map) + i * kPage, blob.data() + i * kPage, kPage) != 0) {
                out.push_back("guest page " + json::hex(page_vas_[i]));
            }
        }
        const auto* sink = static_cast<const std::uint32_t*>(sink_.map);
        for (std::uint64_t k = 0; k < kPage / 4; ++k) {
            if (sink[k] != (sentinel ? sentinel_word(k) : 0u)) {
                out.push_back("sink page (an unmapped guest address)");
                break;
            }
        }
        for (int st = 0; st < 2; ++st) {
            const StageData& sd = stages_[st];
            for (std::size_t i = 0; i < sd.buffers.size(); ++i) {
                if (sd.buffer_written[i]) continue;  // an output: stored_buffers()
                const auto& bytes = cap_.blob(sd.buffer_blobs[i]);
                // --zero-past-range left 0 at and past the V#'s range in this copy (reset_inputs): compared as left.
                std::size_t n = bytes.size();
                if (zero_past_range && sd.uniform_cap[i] && i < 16 && sd.cb_stride[i] < sd.umax_dw[i]) {
                    const std::size_t at = static_cast<std::size_t>(sd.ubias[i]) * 4 + std::size_t{sd.cb_stride[i]} * 4;
                    if (at < n) {
                        const auto* z = static_cast<const std::uint8_t*>(sd.buffers[i].map) + at;
                        if (std::any_of(z, z + (n - at), [](std::uint8_t c) { return c != 0; })) {
                            out.push_back("storage buffer " + sd.buffer_blobs[i] + " (past its range)");
                        }
                        n = at;
                    }
                }
                if (std::memcmp(sd.buffers[i].map, bytes.data(), n) != 0) out.push_back("storage buffer " + sd.buffer_blobs[i]);
            }
        }
        return out;
    }
    std::vector<std::vector<std::uint8_t>> stored_buffers() const {
        std::vector<std::vector<std::uint8_t>> out;
        for (int st = 0; st < 2; ++st) {
            const StageData& sd = stages_[st];
            for (std::size_t i = 0; i < sd.buffers.size(); ++i) {
                if (!sd.buffer_written[i]) continue;
                const auto* p = static_cast<const std::uint8_t*>(sd.buffers[i].map);
                out.emplace_back(p, p + sd.buffer_bytes[i]);
            }
        }
        return out;
    }

    const Capture& cap_;
    Device& dev_;
    std::vector<ColorTarget> colors_;
    bool has_depth_ = false, has_stencil_ = false;
    VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
    std::uint32_t depth_w_ = 0, depth_h_ = 0;
    std::string depth_initial_, depth_live_, stencil_initial_, stencil_live_;
    Buffer pages_, sink_, sink_l2_, l1_, index_;
    Buffer lds_;  // a tessellated draw's LDS ring window, restored before every run (the hull writes it)
    std::string lds_blob_;
    struct NativeStage {
        std::uint32_t params_binding = 0;
        Buffer params;
        std::vector<Buffer> buffers;
        std::vector<std::uint32_t> bindings;
        std::vector<VkDeviceSize> sizes;
    };
    NativeStage native_[2];  // --native: the LS, the hull
    Buffer native_index_;
    bool native_ready_ = false, ls_set4_ready_ = false;
    bool native_capture_ = false;  // a native hull pipeline's capture (tessellation.native)
    bool set4_from_capture_ = false;  // set 4 loaded from such a capture: its buffers' bytes are the capture's, or it fails
    std::map<std::uint64_t, std::size_t> page_index_;  // guest page -> its block in the memory blob
    // Guest memory as the capture holds it; false when a byte lies outside its pages.
    bool guest_read(std::uint64_t va, void* out, std::uint64_t n) const {
        const auto& blob = cap_.blob(json::str(json::member(cap_.m, "memory"), "blob"));
        auto* o = static_cast<std::uint8_t*>(out);
        while (n) {
            const std::uint64_t page = va & ~(kPage - 1), within = va - page, take = std::min<std::uint64_t>(n, kPage - within);
            const auto it = page_index_.find(page);
            if (it == page_index_.end()) return false;
            std::memcpy(o, blob.data() + it->second * kPage + within, static_cast<std::size_t>(take));
            o += take;
            va += take;
            n -= take;
        }
        return true;
    }
    void guest_read_partial(std::uint64_t va, std::uint8_t* out, std::uint64_t n) const {
        for (std::uint64_t k = 0; k < n; k += 4) guest_read(va + k, out + k, std::min<std::uint64_t>(4, n - k));
    }
    std::vector<Buffer> vertex_buffers_;  // a vertex-input draw's bindings, in binding order
    std::vector<VkVertexInputBindingDescription> vertex_bindings_;
    const bool dynamic_stride_ = std::getenv("DRAWREPLAY_DYNAMIC_STRIDE") && std::getenv("DRAWREPLAY_DYNAMIC_STRIDE")[0] == '1';
    std::vector<VkVertexInputAttributeDescription> vertex_attributes_;
    // The LS's elements as vertex input (tessellation.ls_vertex_input), and the
    // pipelines built to take them (an --ls variant).
    std::vector<Buffer> ls_vertex_buffers_;
    std::vector<VkVertexInputBindingDescription> ls_vertex_bindings_;
    std::vector<VkVertexInputAttributeDescription> ls_vertex_attributes_;
    std::set<VkPipeline> ls_input_pipelines_;
    std::map<std::uint32_t, Buffer> l2_;
    std::vector<std::uint64_t> page_vas_;
    std::map<std::string, Image> images_;
    std::map<std::string, VkImageView> views_;
    std::map<std::string, VkSampler> samplers_;
    StageData stages_[2];
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cb_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout tess_set_layout_ = VK_NULL_HANDLE, empty_set_layout_ = VK_NULL_HANDLE;
    // DRAWREPLAY_LIB_PARTIAL (lavapipe only): the libraries' own-set layouts and the linked pipeline's, independent sets.
    VkPipelineLayout pre_layout_ = VK_NULL_HANDLE, frag_layout_ = VK_NULL_HANDLE, indep_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout native_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkShaderModule> modules_;

public:
    bool specialize = false;  // --specialize
    bool zero_past_range = false;  // --zero-past-range: a uniform buffer's storage copy holds 0 at or past its V#'s range

private:
    // A pipeline's constant buffers in set 2 as its modules declare them (cb_decls; a lift's uniform buffers among
    // them), its set 2's layout made from them, and the layouts so made (by the declarations).
    struct PipelineCbs {
        std::vector<CbDecl> decl[2];
        VkDescriptorSetLayout set2 = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;  // the pipeline's own, with set2 as its set 2: what its sets bind through
    };
    std::map<VkPipeline, PipelineCbs> pipeline_cbs_;
    std::map<std::string, std::pair<VkDescriptorSetLayout, VkPipelineLayout>> cb_layouts_;
    std::pair<VkDescriptorSetLayout, VkPipelineLayout> cb_layout_for(const std::vector<CbDecl>& vs, const std::vector<CbDecl>& ps) {
        std::map<std::uint32_t, bool> all;
        for (const std::vector<CbDecl>* d : {&vs, &ps}) {
            for (const CbDecl& c : *d) {
                const auto it = all.find(c.binding);
                if (it != all.end() && it->second != c.uniform) fail("binding " + std::to_string(c.binding) + " declared as a uniform and a storage buffer");
                all[c.binding] = c.uniform;
            }
        }
        std::string key;
        for (const auto& [bnd, u] : all) key += std::to_string(bnd) + (u ? "u," : "s,");
        if (const auto it = cb_layouts_.find(key); it != cb_layouts_.end()) return it->second;
        std::vector<VkDescriptorSetLayoutBinding> cbs;
        for (const auto& [bnd, u] : all)
            cbs.push_back({bnd, u ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        VkDescriptorSetLayoutCreateInfo cci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        cci.bindingCount = static_cast<std::uint32_t>(cbs.size());
        cci.pBindings = cbs.data();
        VkDescriptorSetLayout set2 = VK_NULL_HANDLE;
        check(vkCreateDescriptorSetLayout(dev_.device, &cci, nullptr, &set2), "vkCreateDescriptorSetLayout (constant buffers)");
        VkDescriptorSetLayout three[3] = {set_layout_, set_layout_, set2};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 3;
        plci.pSetLayouts = three;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        check(vkCreatePipelineLayout(dev_.device, &plci, nullptr, &layout), "vkCreatePipelineLayout (constant buffers)");
        return cb_layouts_[key] = {set2, layout};
    }
    // The buffer of stage `st` a module's declared binding is: by the uniform layout's numbering where the module reads
    // uniform buffers (layout_binding), else by the storage layout's (binding).
    std::size_t cb_buffer_of(int st, const std::vector<CbDecl>& decl, const CbDecl& c) const {
        const StageData& sd = stages_[st];
        const bool layout_numbering = std::any_of(decl.begin(), decl.end(), [](const CbDecl& d) { return d.uniform; });
        for (std::size_t i = 0; i < sd.buffers.size(); ++i) {
            if (layout_numbering ? (sd.has_layout_binding[i] && sd.layout_binding[i] == c.binding) : sd.legacy_binding[i] == c.binding) return i;
        }
        fail("the " + std::string(st ? "pixel" : "vertex") + " stage's module declares a constant buffer at binding " + std::to_string(c.binding) +
             " that the capture has no buffer for");
        return 0;
    }

    // The words relink_pipeline specializes with: the vertex stage's 16
    // vertex-format descriptors (gcn::kVertexFormatSpecId), 16 words 3
    // (kCbW3SpecId) and 16 strides (kCbStrideSpecId); the pixel stage's words
    // 3 and strides. A 0 keeps the default, which reads the params.
    std::uint32_t vs_spec_[48] = {}, ps_spec_[32] = {};
    VkSpecializationMapEntry vs_entries_[48] = {}, ps_entries_[32] = {};
    VkSpecializationInfo vs_spec_info_{}, ps_spec_info_{};
    void specialization() {
        const auto& stages = json::arr(cap_.m, "stages");
        for (int st = 0; st < 2; ++st) {
            if (!json::flag(stages[st], "present")) continue;
            const auto& params = cap_.blob(json::str(json::member(stages[st], "params"), "blob"));
            gcn::StageParams sp{};
            std::memcpy(&sp, params.data(), std::min(params.size(), sizeof(sp)));
            std::uint32_t* words = st ? ps_spec_ : vs_spec_ + 16;
            for (int i = 0; i < 16; ++i) {  // render.cpp queue_library_relink: the indexed loads' (word 3 and stride set)
                if (!(sp.cb_w3[i] | sp.cb_stride[i])) continue;
                words[i] = sp.cb_w3[i];
                words[16 + i] = sp.cb_stride[i];
            }
        }
        const json::Value* fp = json::member(cap_.m, "translate").find("vertex_formats_from_params");
        const json::Value* vi = cap_.m.find("vertex_input");
        if (fp && fp->type == json::Value::Type::Bool && fp->boolean && vi && vi->type == json::Value::Type::Object) {
            for (const json::Value& e : json::arr(*vi, "elements")) {
                const std::uint32_t location = json::u32(e, "location");
                if (location < 16) vs_spec_[location] = gcn::vertex_format_descriptor(static_cast<std::uint32_t>(json::u64(e, "w3")));
            }
        }
        for (std::uint32_t k = 0; k < 16; ++k) {
            vs_entries_[k] = {gcn::kVertexFormatSpecId + k, k * 4, 4};
            vs_entries_[16 + k] = {gcn::kCbW3SpecId + k, (16 + k) * 4, 4};
            vs_entries_[32 + k] = {gcn::kCbStrideSpecId + k, (32 + k) * 4, 4};
            ps_entries_[k] = {gcn::kCbW3SpecId + k, k * 4, 4};
            ps_entries_[16 + k] = {gcn::kCbStrideSpecId + k, (16 + k) * 4, 4};
        }
        vs_spec_info_ = {48, vs_entries_, sizeof(vs_spec_), vs_spec_};
        ps_spec_info_ = {32, ps_entries_, sizeof(ps_spec_), ps_spec_};
    }
    std::vector<VkPipeline> pipelines_;
};

// ---- comparison and report ---------------------------------------------------------

struct Verdict {
    bool match = true;        // within tolerance everywhere
    bool identical = true;    // byte for byte
    std::uint64_t texels_failed = 0, texels_different = 0;
    json::Value json = json::Value::make_object();
};

Verdict compare_runs(const std::vector<Output>& a, const std::vector<Output>& b, const replay::Tolerance& tol, const fs::path& out,
                     const std::string& label, bool heatmap_always) {
    Verdict v;
    if (a.size() != b.size()) fail(label + ": runs have different target lists");
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].target != b[i].target || a[i].format != b[i].format || a[i].aspect != b[i].aspect) fail(label + ": targets differ");
        std::string error;
        replay::Plane pa, pb;
        if (!replay::decode_plane(a[i].format, a[i].aspect, a[i].bytes.data(), a[i].bytes.size(), a[i].width, a[i].height, pa, error) ||
            !replay::decode_plane(b[i].format, b[i].aspect, b[i].bytes.data(), b[i].bytes.size(), b[i].width, b[i].height, pb, error)) {
            fail(label + " " + a[i].target + ": " + error);
        }
        const replay::Comparison c = replay::compare_planes(pa, pb, tol);
        json::Value tj = replay::to_json(c);
        const bool identical = a[i].bytes == b[i].bytes;
        tj.set("bytes_identical", identical);
        if (!identical || heatmap_always) {
            const std::string name = "heatmap-" + label + "-" + a[i].target + ".ppm";
            if (replay::write_heatmap((out / name).string(), c)) tj.set("heatmap", name);
        }
        v.match = v.match && c.match();
        v.identical = v.identical && identical;
        v.texels_failed += c.texels_failed;
        v.texels_different += c.texels_different;
        v.json.set(a[i].target, tj);
    }
    return v;
}

json::Value verdict_json(const Verdict& v, bool pass, const char* rule) {
    json::Value j = json::Value::make_object();
    j.set("pass", pass);
    j.set("rule", rule);
    j.set("within_tolerance", v.match);
    j.set("bytes_identical", v.identical);
    j.set("texels_failed", v.texels_failed);
    j.set("texels_different", v.texels_different);
    j.set("targets", v.json);
    return j;
}

void save_outputs(const RunResult& r, const fs::path& out) {
    for (const Output& o : r.outputs) write_file(out / (r.name + "-" + o.target + ".bin"), o.bytes.data(), o.bytes.size());
}

// The written buffers of two runs, byte for byte: "" when equal, else where they first part.
std::string stored_difference(const RunResult& x, const RunResult& y) {
    if (x.stored.size() != y.stored.size()) return "a different number of written buffers";
    for (std::size_t i = 0; i < x.stored.size(); ++i) {
        if (x.stored[i].size() != y.stored[i].size()) return "written buffer " + std::to_string(i) + " has another size";
        for (std::size_t k = 0; k < x.stored[i].size(); ++k) {
            if (x.stored[i][k] != y.stored[i][k]) return "written buffer " + std::to_string(i) + " differs at byte " + std::to_string(k);
        }
    }
    return "";
}
std::size_t stored_bytes(const RunResult& r) {
    std::size_t n = 0;
    for (const auto& b : r.stored) n += b.size();
    return n;
}

json::Value writes_json(const RunResult& r) {
    json::Value a = json::Value::make_array();
    for (const std::string& w : r.writes) a.push(w);
    return a;
}

struct Options {
    fs::path capture;
    fs::path out;
    replay::Tolerance tol;
    fs::path ps;
    fs::path vs;   // the vertex stage, or a tessellated draw's evaluation stage (--ds)
    fs::path ls;   // a tessellated draw's vertex stage
    fs::path hs;   // a tessellated draw's control stage
    fs::path native;  // gcnlift --native's folder: a game-hull draw's three stages on stage I/O
    fs::path cs;      // a dispatch capture's variant compute module
    fs::path cs_base;     // a dispatch capture's module for A and B in place of the captured one
    fs::path cs_buffers;  // gcnlift --lean's lean-buffers.json: the variant binds these storage buffers
    fs::path ls_set4;  // gcnlift --ls's ls-set4.json: the --ls variant binds its constant buffers in set 4
    bool live = true;
    bool validate = false;
    bool zero_past_range = false;  // a uniform buffer's storage copy 0 at or past its V#'s range (Replayer::zero_past_range)
    std::uint32_t bench = 0;  // draws per timed batch
    bool library = false;     // the variant is linked from pipeline libraries (BBHOST_PIPELINE_LIBRARY)
    bool specialize = false;  // every run with the optimized relink's specialization constants
    // A dispatch capture's memory placement, for timing where its memory lives
    // (the game's guest memory is host memory imported into the device, as the
    // replay's pages are by default): --counters-local counts each GDS counter
    // in a device-local word of its own, copied in from the pages before each
    // dispatch and back after it; --pages-local puts all the pages in
    // device-local memory, filled and read back by copies.
    bool counters_local = false;
    bool pages_local = false;
};

[[noreturn]] void usage() {
    std::fprintf(stderr, "usage: drawreplay <capture-dir> [--out DIR] [--atol X] [--rtol Y] [--ps FILE.spv] [--vs FILE.spv] [--ds FILE.spv] [--ls FILE.spv] "
                         "[--hs FILE.spv] [--ls-set4 FILE.json] [--native DIR] [--cs FILE.spv] [--cs-base FILE.spv] [--cs-buffers FILE.json] [--library] "
                         "[--specialize] [--no-live] [--validate] "
                         "[--bench N] [--counters-local] [--pages-local]\n");
    std::exit(2);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (a == "--out") o.out = value();
        else if (a == "--atol") o.tol.atol = std::strtod(value().c_str(), nullptr);
        else if (a == "--rtol") o.tol.rtol = std::strtod(value().c_str(), nullptr);
        else if (a == "--ps") o.ps = value();
        else if (a == "--cs") o.cs = value();
        else if (a == "--cs-base") o.cs_base = value();
        else if (a == "--cs-buffers") o.cs_buffers = value();
        else if (a == "--vs" || a == "--ds") o.vs = value();
        else if (a == "--ls") o.ls = value();
        else if (a == "--native") o.native = value();
        else if (a == "--ls-set4") o.ls_set4 = value();
        else if (a == "--hs") o.hs = value();
        else if (a == "--library") o.library = true;
        else if (a == "--specialize") o.specialize = true;
        else if (a == "--no-live") o.live = false;
        else if (a == "--validate") o.validate = true;
        else if (a == "--zero-past-range") o.zero_past_range = true;
        else if (a == "--bench") o.bench = static_cast<std::uint32_t>(std::strtoul(value().c_str(), nullptr, 10));
        else if (a == "--counters-local") o.counters_local = true;
        else if (a == "--pages-local") o.pages_local = true;
        else if (!a.empty() && a[0] == '-') usage();
        else if (o.capture.empty()) o.capture = a;
        else usage();
    }
    if (o.capture.empty() || !(o.tol.atol >= 0) || !(o.tol.rtol >= 0)) usage();
    return o;
}

// ---- dispatch mode (BBHOST_CAPTURE_DISPATCH) -------------------------------------

class DispatchReplayer {
public:
    struct Written {
        std::string path;
        std::uint64_t va = 0, bytes = 0;
        std::uint32_t stride = 0;
    };
    struct Difference {
        bool same = true;
        std::string what;             // why not, and what was reordered
        std::uint64_t reordered = 0;  // written ranges equal only as record multisets
    };

    // A storage image the dispatch writes: reset to its captured contents
    // before each run and read back after it, the run's output with the pages.
    struct Storage {
        std::string id;
        Image img;
        VkImageAspectFlags aspect = 0;
        std::vector<Subresource> subs;
        std::string before, after;  // blob names
    };
    // One run's output: the guest pages and each storage image's contents.
    struct Output {
        std::vector<std::uint8_t> pages;
        std::vector<std::vector<std::uint8_t>> images;
    };

    DispatchReplayer(const Capture& cap, Device& dev, bool pages_local = false) : cap_(cap), dev_(dev), pages_local_(pages_local) {
        const json::Value& d = json::member(cap_.m, "dispatch");
        const auto& g = json::arr(d, "groups");
        if (g.size() != 3) fail("dispatch groups must have three members");
        for (std::size_t k = 0; k < 3; ++k) groups_[k] = u32_of(g[k], "groups");
        for (const json::Value& c : json::arr(d, "gds_counters")) counters_.push_back(json::as_u64(c, "gds_counters"));
        for (const json::Value& w : json::arr(d, "written")) {
            Written x;
            x.path = json::str(w, "path");
            x.va = json::as_u64(json::member(w, "guest_va"), "guest_va");
            x.stride = json::u32(w, "stride");
            x.bytes = json::u64(w, "bytes");
            written_.push_back(x);
        }
        build_memory();
        build_layout();
        build_images();
        build_pipeline();
        // A capture made since the GDS counters went by device address says
        // so; its own module then takes them as such.
        const json::Value* by_address = json::member(cap_.m, "translate").find("gds_by_address");
        if (by_address && by_address->type == json::Value::Type::Bool && by_address->boolean) counters_to_device();
    }
    // StageParams::gds_counter names each counter word by its device address
    // (a module translated or lifted since 2026-10-17: gcn's gds_counter); the
    // capture holds the guest words, put here on this replay's own pages. A
    // module rebuilt by today's tools (--cs-base, --cs) takes them so too.
    void counters_to_device() {
        if (counters_device_ || counters_.empty()) return;
        counters_device_ = true;
        for (std::uint64_t& w : params_host_.gds_counter) {
            if (!w) continue;
            const std::uint64_t page = w & ~(kPage - 1);
            const auto it = std::lower_bound(page_vas_.begin(), page_vas_.end(), page);
            w = it != page_vas_.end() && *it == page ? pages_.address + static_cast<std::uint64_t>(it - page_vas_.begin()) * kPage + (w & (kPage - 1))
                                                     : 0;
        }
        std::memcpy(params_.map, &params_host_, sizeof(params_host_));
    }
    ~DispatchReplayer() {
        if (variant_pipeline_) vkDestroyPipeline(dev_.device, variant_pipeline_, nullptr);
        if (variant_module_) vkDestroyShaderModule(dev_.device, variant_module_, nullptr);
        dev_.destroy(variant_params_);
        if (pipeline_) vkDestroyPipeline(dev_.device, pipeline_, nullptr);
        if (module_) vkDestroyShaderModule(dev_.device, module_, nullptr);
        for (auto& [id, v] : views_) vkDestroyImageView(dev_.device, v, nullptr);
        for (auto& [id, img] : images_) dev_.destroy(img);
        for (Storage& st : storage_) dev_.destroy(st.img);
        if (pool_) vkDestroyDescriptorPool(dev_.device, pool_, nullptr);
        if (layout_) vkDestroyPipelineLayout(dev_.device, layout_, nullptr);
        if (set_layout_) vkDestroyDescriptorSetLayout(dev_.device, set_layout_, nullptr);
        dev_.destroy(params_);
        dev_.destroy(pages_);
        dev_.destroy(staging_);
        dev_.destroy(ctr_words_);
        dev_.destroy(sink_);
        dev_.destroy(sink_l2_);
        dev_.destroy(l1_);
        for (auto& [i, t] : l2_) dev_.destroy(t);
    }

    // --cs-base: A's (and B's, the sentinel run's) module in place of the captured one.
    void base(const std::vector<std::uint32_t>& words) {
        counters_to_device();
        if (pipeline_) vkDestroyPipeline(dev_.device, pipeline_, nullptr);
        if (module_) vkDestroyShaderModule(dev_.device, module_, nullptr);
        pipeline_ = VK_NULL_HANDLE;
        module_ = VK_NULL_HANDLE;
        make_pipeline(words, module_, pipeline_, "base");
    }

    // --cs-buffers: the variant's storage buffers, bound as the renderer's
    // resolve_stage_buffers binds a lean dispatch's (gpu.cpp
    // resolve_dispatch_buffers): the V# (or pointer) from its path over the
    // captured user data and pages; a null one to the sink page; the range
    // the shader may read - max_dw dwords, a V# read by index its records
    // (count x stride, the stride in cb_stride), one read at a run-time
    // offset its range (in cb_stride) - over the captured pages, which must
    // hold it whole and in order; the bias of the base inside the device's
    // offset alignment in cb_bias_dw. Empty, or why a binding cannot be made
    // (the renderer would run the walking pipeline then).
    std::string variant_buffers(const json::Value& lean) {
        gcn::StageParams sp = params_host_;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev_.phys, &props);
        const VkDeviceSize align = std::max<VkDeviceSize>(4, props.limits.minStorageBufferOffsetAlignment);
        struct Bound {
            std::uint32_t binding;
            VkDescriptorBufferInfo info;
        };
        std::vector<Bound> bound;
        const auto& list = json::arr(lean, "buffers");
        if (list.size() > 16) return "more than 16 buffers";
        for (std::size_t i = 0; i < list.size(); ++i) {
            const json::Value& b = list[i];
            const bool pointer = json::flag(b, "pointer"), indexed = json::flag(b, "indexed"), ranged = json::flag(b, "ranged");
            const std::string what = "buffer " + std::to_string(i) + " (" + json::str(json::member(b, "path"), "text") + ")";
            std::uint32_t words[4] = {};
            if (!resolve(json::member(b, "path"), pointer ? 2 : indexed || ranged ? 4 : 2, words)) return what + ": not in the captured user data or pages";
            VkDeviceSize bytes = static_cast<VkDeviceSize>(json::u32(b, "max_dw")) * 4;
            if (indexed) {
                const std::uint32_t stride = (words[1] >> 16) & 0x3fff;
                const json::Value* by = b.find("bytes");
                const bool byte_table = by && by->type == json::Value::Type::Bool && by->boolean;  // BufferBinding::bytes
                if (!stride || (stride % 4 && !byte_table)) return what + ": a stride the binding cannot index";
                bytes = std::max<VkDeviceSize>(bytes, static_cast<VkDeviceSize>(words[2]) * stride);
                sp.cb_stride[i] = stride;
                sp.cb_w3[i] = words[3];
            }
            if (ranged) {
                const std::uint64_t range_dw = gcn::vsharp_range_dwords(words[1], words[2]);
                bytes = std::max<VkDeviceSize>(bytes, range_dw * 4);
                sp.cb_stride[i] = static_cast<std::uint32_t>(std::min<std::uint64_t>(range_dw, 0xffffffffu));
            }
            bytes = std::max<VkDeviceSize>(bytes, 4);
            const std::uint64_t hi = pointer ? words[1] : (words[1] & 0xff);
            const std::uint64_t va = static_cast<std::uint64_t>(words[0]) | (hi << 32);
            VkDescriptorBufferInfo info{};
            if (!va) {
                if (bytes > kPage) return what + ": a null V# longer than the sink page";
                info = {sink_.buffer, 0, bytes};
                sp.cb_bias_dw[i] = 0;
            } else {
                if (va & 3) return what + ": a base not on a dword";
                const std::uint64_t first = va & ~(kPage - 1), last = (va + bytes - 1) & ~(kPage - 1);
                const auto it = std::lower_bound(page_vas_.begin(), page_vas_.end(), first);
                if (it == page_vas_.end() || *it != first) return what + ": the capture lacks its first page";
                const std::size_t idx = static_cast<std::size_t>(it - page_vas_.begin());
                std::size_t k = 0;
                for (std::uint64_t pg = first; pg <= last; pg += kPage, ++k) {
                    if (idx + k >= page_vas_.size() || page_vas_[idx + k] != pg) return what + ": the capture lacks a page it covers";
                }
                const VkDeviceSize off = static_cast<VkDeviceSize>(idx) * kPage + (va - first);
                const VkDeviceSize start = off & ~(align - 1);
                info = {pages_.buffer, start, off - start + bytes};
                sp.cb_bias_dw[i] = static_cast<std::uint32_t>((off - start) / 4);
            }
            sp.cb_valid |= 1u << i;
            bound.push_back({json::u32(b, "binding"), info});
        }
        variant_params_ = dev_.buffer((sizeof(gcn::StageParams) + 255) & ~std::size_t{255}, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        std::memcpy(variant_params_.map, &sp, sizeof(sp));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &set_layout_;
        check(vkAllocateDescriptorSets(dev_.device, &dai, &variant_set_), "vkAllocateDescriptorSets (variant)");
        write_set(variant_set_, variant_params_);
        std::vector<VkWriteDescriptorSet> writes;
        for (const Bound& x : bound) {
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = variant_set_;
            w.dstBinding = x.binding;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &x.info;
            writes.push_back(w);
        }
        if (!writes.empty()) vkUpdateDescriptorSets(dev_.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
        variant_bound_ = bound.size();
        return {};
    }
    std::size_t variant_bound() const { return variant_bound_; }
    bool counters_on_device() const { return counters_device_; }
    bool has_counters() const { return !counters_.empty(); }

    // A second pipeline from another compute module (--cs), on the same layout.
    void variant(const std::vector<std::uint32_t>& words) {
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = words.size() * 4;
        mci.pCode = words.data();
        check(vkCreateShaderModule(dev_.device, &mci, nullptr, &variant_module_), "vkCreateShaderModule (variant)");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout_;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = variant_module_;
        ci.stage.pName = "main";
        check(vkCreateComputePipelines(dev_.device, VK_NULL_HANDLE, 1, &ci, nullptr, &variant_pipeline_), "vkCreateComputePipelines (variant)");
    }
    // --counters-local: each GDS counter counts in a device-local word of its
    // own (256 bytes apart), its start copied in from the pages before every
    // dispatch and its count copied back after it - as a renderer would count
    // in a device-local slot over a guest word that lives in host memory. A and
    // the variant both (a variant's own params block copies A's).
    void counters_local() {
        if (!counters_device_) fail("--counters-local: this capture's module walks for its GDS counters (give --cs-base)");
        std::map<std::uint64_t, VkDeviceSize> slot_of;  // a word's offset in the pages -> its slot
        for (const std::uint64_t w : params_host_.gds_counter) {
            if (w) slot_of.emplace(w - pages_.address, static_cast<VkDeviceSize>(slot_of.size()) * 256);
        }
        if (slot_of.empty()) fail("--counters-local: the dispatch counts in no word the capture holds");
        ctr_words_ = dev_.device_buffer(slot_of.size() * 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        for (std::uint64_t& w : params_host_.gds_counter) {
            if (w) w = ctr_words_.address + slot_of.at(w - pages_.address);
        }
        for (const auto& [off, slot] : slot_of) {
            ctr_in_.push_back({off, slot, 4});
            ctr_out_.push_back({slot, off, 4});
        }
        std::memcpy(params_.map, &params_host_, sizeof(params_host_));
    }
    std::size_t local_counters() const { return ctr_in_.size(); }

    // The pages as the host writes and reads them: mapped, or (--pages-local)
    // the staging buffer copied to and from the device-local pages.
    void* pages_map() const { return pages_local_ ? staging_.map : pages_.map; }
    void pages_in(VkCommandBuffer cmd) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        if (!pages_local_) return;
        const VkBufferCopy all{0, 0, static_cast<VkDeviceSize>(page_vas_.size()) * kPage};
        vkCmdCopyBuffer(cmd, staging_.buffer, pages_.buffer, 1, &all);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    void pages_out(VkCommandBuffer cmd) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        if (pages_local_) {
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            const VkBufferCopy all{0, 0, static_cast<VkDeviceSize>(page_vas_.size()) * kPage};
            vkCmdCopyBuffer(cmd, pages_.buffer, staging_.buffer, 1, &all);
        }
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
    }
    // One dispatch, with --counters-local's copies around it.
    void dispatch_once(VkCommandBuffer cmd) const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        if (!ctr_in_.empty()) {
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            vkCmdCopyBuffer(cmd, pages_.buffer, ctr_words_.buffer, static_cast<std::uint32_t>(ctr_in_.size()), ctr_in_.data());
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdDispatch(cmd, groups_[0], groups_[1], groups_[2]);
        if (!ctr_out_.empty()) {
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            vkCmdCopyBuffer(cmd, ctr_words_.buffer, pages_.buffer, static_cast<std::uint32_t>(ctr_out_.size()), ctr_out_.data());
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
        }
    }

    // The guest pages and storage images after one run from the captured inputs.
    Output run(bool sentinel, bool with_variant = false) {
        const auto& start = before();
        if (!start.empty()) std::memcpy(pages_map(), start.data(), start.size());
        for (Storage& st : storage_) upload(dev_, st.img, st.aspect, cap_.blob(st.before), st.subs, VK_IMAGE_LAYOUT_GENERAL);
        auto* sink = static_cast<std::uint32_t*>(sink_.map);
        for (std::uint64_t k = 0; k < kPage / 4; ++k) sink[k] = sentinel ? sentinel_word(k) : 0u;
        dev_.submit([&](VkCommandBuffer cmd) {
            pages_in(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, with_variant ? variant_pipeline_ : pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, with_variant && variant_set_ ? &variant_set_ : &set_, 0,
                                    nullptr);
            dispatch_once(cmd);
            pages_out(cmd);
        });
        const auto* p = static_cast<const std::uint8_t*>(pages_map());
        Output out;
        out.pages.assign(p, p + page_vas_.size() * kPage);
        for (Storage& st : storage_) out.images.push_back(download(dev_, st.img, st.aspect, st.subs));
        return out;
    }

    // --bench: the dispatch from the captured inputs, `repeat` times in one
    // submission (each repeat from the pages as the last left them: the
    // counters and append buffers keep moving, as a run of frames would),
    // with GPU timestamps around the dispatches only (and --counters-local's
    // copies around each); milliseconds a dispatch.
    double time_dispatches(bool with_variant, std::uint32_t repeat) {
        if (!dev_.timestamp_period_ns) fail("timing needs timestamp queries, which this queue lacks");
        const auto& start = before();
        if (!start.empty()) std::memcpy(pages_map(), start.data(), start.size());
        for (Storage& st : storage_) upload(dev_, st.img, st.aspect, cap_.blob(st.before), st.subs, VK_IMAGE_LAYOUT_GENERAL);
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = 2;
        VkQueryPool qpool = VK_NULL_HANDLE;
        check(vkCreateQueryPool(dev_.device, &qci, nullptr, &qpool), "vkCreateQueryPool");
        dev_.submit([&](VkCommandBuffer cmd) {
            vkCmdResetQueryPool(cmd, qpool, 0, 2);
            pages_in(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, with_variant ? variant_pipeline_ : pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, with_variant && variant_set_ ? &variant_set_ : &set_, 0,
                                    nullptr);
            // After the pages' copy (--pages-local) has finished, not while it runs.
            vkCmdWriteTimestamp(cmd, pages_local_ ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            for (std::uint32_t k = 0; k < repeat; ++k) {
                dispatch_once(cmd);
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        });
        std::uint64_t ts[2] = {};
        check(vkGetQueryPoolResults(dev_.device, qpool, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        vkDestroyQueryPool(dev_.device, qpool, nullptr);
        return ts[1] > ts[0] ? static_cast<double>(ts[1] - ts[0]) * dev_.timestamp_period_ns / 1e6 / repeat : 0.0;
    }

    Output live() const {
        Output out;
        out.pages = cap_.blob(json::str(json::member(cap_.m, "memory"), "after"));
        for (const Storage& st : storage_) out.images.push_back(cap_.blob(st.after));
        return out;
    }
    std::size_t storage_images() const { return storage_.size(); }
    const std::vector<std::uint8_t>& before() const { return cap_.blob(json::str(json::member(cap_.m, "memory"), "blob")); }

    // `bytes` of guest memory at `va` out of a pages image; false where a page was not captured.
    bool read(const std::vector<std::uint8_t>& image, std::uint64_t va, std::uint64_t bytes, std::vector<std::uint8_t>& out) const {
        out.clear();
        for (std::uint64_t at = va; at < va + bytes;) {
            const std::uint64_t page = at & ~(kPage - 1);
            const auto it = std::lower_bound(page_vas_.begin(), page_vas_.end(), page);
            if (it == page_vas_.end() || *it != page) return false;
            const std::uint64_t n = std::min(va + bytes, page + kPage) - at;
            const std::size_t off = static_cast<std::size_t>(it - page_vas_.begin()) * kPage + static_cast<std::size_t>(at - page);
            out.insert(out.end(), image.begin() + static_cast<std::ptrdiff_t>(off), image.begin() + static_cast<std::ptrdiff_t>(off + n));
            at += n;
        }
        return true;
    }
    std::uint32_t word(const std::vector<std::uint8_t>& image, std::uint64_t va) const {
        std::vector<std::uint8_t> b;
        std::uint32_t w = 0;
        if (read(image, va, 4, b)) std::memcpy(&w, b.data(), 4);
        return w;
    }

    // x against y: storage images exactly, then the pages.
    Difference compare(const Output& x, const Output& y) const {
        Difference d = compare(x.pages, y.pages);
        for (std::size_t k = 0; k < storage_.size(); ++k) {
            if (k >= x.images.size() || k >= y.images.size() || x.images[k] != y.images[k]) {
                std::size_t diff = 0;
                if (k < x.images.size() && k < y.images.size() && x.images[k].size() == y.images[k].size()) {
                    for (std::size_t i = 0; i < x.images[k].size(); ++i) diff += x.images[k][i] != y.images[k][i];
                }
                d.same = false;
                d.what += "storage image " + storage_[k].id + ": " + std::to_string(diff) + " bytes differ; ";
            }
        }
        return d;
    }
    // x against y: counters exactly, written ranges as record multisets (a
    // counter word inside one compared on its own), every other byte exactly.
    Difference compare(const std::vector<std::uint8_t>& x, const std::vector<std::uint8_t>& y) const {
        Difference d;
        if (x.size() != y.size()) {
            d.same = false;
            d.what = "page images differ in size";
            return d;
        }
        std::vector<bool> covered(x.size(), false);
        for (std::uint64_t c : counters_) {
            const std::uint32_t a = word(x, c), b = word(y, c);
            if (a != b) {
                d.same = false;
                d.what += "counter 0x" + hex(c) + " " + std::to_string(a) + " against " + std::to_string(b) + "; ";
            }
            mark(covered, c, 4);
        }
        for (const Written& w : written_) {
            std::vector<std::uint8_t> a, b;
            if (!w.bytes || !read(x, w.va, w.bytes, a) || !read(y, w.va, w.bytes, b)) continue;
            for (std::uint64_t c : counters_) {
                if (c >= w.va && c + 4 <= w.va + w.bytes) {
                    for (std::uint64_t k = 0; k < 4; ++k) a[c - w.va + k] = b[c - w.va + k] = 0;
                }
            }
            mark(covered, w.va, w.bytes);
            if (a == b) continue;
            if (!w.stride || w.bytes % w.stride) {
                d.same = false;
                d.what += w.path + " differs and has no record stride to compare it by; ";
                continue;
            }
            std::vector<std::string> ra, rb;
            for (std::uint64_t at = 0; at < w.bytes; at += w.stride) {
                ra.emplace_back(reinterpret_cast<const char*>(a.data() + at), w.stride);
                rb.emplace_back(reinterpret_cast<const char*>(b.data() + at), w.stride);
            }
            std::sort(ra.begin(), ra.end());
            std::sort(rb.begin(), rb.end());
            if (ra != rb) {
                std::size_t diff = 0;
                for (std::size_t k = 0; k < ra.size(); ++k) diff += ra[k] != rb[k] ? 1 : 0;
                d.same = false;
                d.what += w.path + ": " + std::to_string(diff) + " of " + std::to_string(ra.size()) + " records differ in any order; ";
            } else {
                ++d.reordered;
            }
        }
        std::size_t stray = 0;
        std::uint64_t first = 0;
        for (std::size_t k = 0; k < x.size(); ++k) {
            if (!covered[k] && x[k] != y[k]) {
                if (!stray) first = page_vas_[k / kPage] + (k % kPage);
                ++stray;
            }
        }
        if (stray) {
            d.same = false;
            d.what += std::to_string(stray) + " bytes outside the written ranges differ, the first at 0x" + hex(first) + "; ";
        }
        if (d.reordered) d.what += std::to_string(d.reordered) + " written range(s) the same records in another order; ";
        return d;
    }

    const std::vector<std::uint64_t>& counters() const { return counters_; }
    const std::uint32_t* groups() const { return groups_; }

private:
    static std::string hex(std::uint64_t v) {
        char b[24];
        std::snprintf(b, sizeof(b), "%llx", static_cast<unsigned long long>(v));
        return b;
    }
    void mark(std::vector<bool>& covered, std::uint64_t va, std::uint64_t bytes) const {
        for (std::uint64_t at = va; at < va + bytes; ++at) {
            const std::uint64_t page = at & ~(kPage - 1);
            const auto it = std::lower_bound(page_vas_.begin(), page_vas_.end(), page);
            if (it == page_vas_.end() || *it != page) continue;
            covered[static_cast<std::size_t>(it - page_vas_.begin()) * kPage + static_cast<std::size_t>(at - page)] = true;
        }
    }

    void build_memory() {
        const json::Value& memory = json::member(cap_.m, "memory");
        if (json::u64(memory, "page_bytes") != kPage) fail("capture page size differs from the translator's");
        const auto& blob = before();
        for (const json::Value& p : json::arr(memory, "pages")) {
            const std::uint64_t va = json::as_u64(p, "pages");
            if (va & (kPage - 1) || (va >> 32) >= gcn::kL1Entries) fail("guest page address out of range");
            page_vas_.push_back(va);
        }
        if (!std::is_sorted(page_vas_.begin(), page_vas_.end())) fail("the capture's pages are not in order");
        if (blob.size() != page_vas_.size() * kPage || cap_.blob(json::str(json::member(cap_.m, "memory"), "after")).size() != blob.size()) {
            fail("memory blobs do not hold one 64 KiB block per page");
        }
        if (pages_local_) {
            pages_ = dev_.device_buffer(std::max<std::uint64_t>(blob.size(), kPage), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            staging_ = dev_.buffer(std::max<std::uint64_t>(blob.size(), kPage), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        } else {
            pages_ = dev_.buffer(std::max<std::uint64_t>(blob.size(), kPage), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }
        sink_ = dev_.buffer(kPage, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        sink_l2_ = dev_.buffer(gcn::kL2Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        l1_ = dev_.buffer(gcn::kL1Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        const auto fill_l2 = [&](Buffer& t) {
            auto* e = static_cast<std::uint64_t*>(t.map);
            for (std::uint32_t k = 0; k < gcn::kL2Entries; ++k) e[k] = sink_.address;
        };
        fill_l2(sink_l2_);
        for (std::uint32_t k = 0; k < gcn::kL1Entries; ++k) static_cast<std::uint64_t*>(l1_.map)[k] = sink_l2_.address;
        for (std::size_t i = 0; i < page_vas_.size(); ++i) {
            const std::uint32_t i1 = static_cast<std::uint32_t>(page_vas_[i] >> 32);
            auto it = l2_.find(i1);
            if (it == l2_.end()) {
                Buffer t = dev_.buffer(gcn::kL2Entries * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                fill_l2(t);
                static_cast<std::uint64_t*>(l1_.map)[i1] = t.address;
                it = l2_.emplace(i1, t).first;
            }
            static_cast<std::uint64_t*>(it->second.map)[(page_vas_[i] >> gcn::kPageShift) & (gcn::kL2Entries - 1)] = pages_.address + i * kPage;
        }
    }

    void build_layout() {
        // bbhost's set layout (src/host/gpu.cpp): the module was translated against it.
        std::vector<VkDescriptorSetLayoutBinding> binds;
        binds.push_back({gcn::kBindingParams, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        for (std::uint32_t k = 0; k < 32; ++k) {
            binds.push_back({gcn::kBindingImage0 + k, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_ALL, nullptr});
            binds.push_back({gcn::kBindingSampler0 + k, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, nullptr});
            binds.push_back({gcn::kBindingStorageImage0 + k, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        for (std::uint32_t k = 0; k < gcn::kMaxBuffers; ++k) {
            binds.push_back({gcn::kBindingStorageBuffer0 + k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
        }
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = static_cast<std::uint32_t>(binds.size());
        lci.pBindings = binds.data();
        check(vkCreateDescriptorSetLayout(dev_.device, &lci, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &set_layout_;
        check(vkCreatePipelineLayout(dev_.device, &plci, nullptr, &layout_), "vkCreatePipelineLayout");
        // Two sets: A's, and the variant's when it binds storage buffers (--cs-buffers).
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                              {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 64},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gcn::kMaxBuffers}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 2;
        dpci.poolSizeCount = 4;
        dpci.pPoolSizes = sizes;
        check(vkCreateDescriptorPool(dev_.device, &dpci, nullptr, &pool_), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = pool_;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &set_layout_;
        check(vkAllocateDescriptorSets(dev_.device, &dai, &set_), "vkAllocateDescriptorSets");
    }

    void build_images() {
        for (const auto& [id, res] : json::member(cap_.m, "images").object) {
            VkImageCreateInfo ici = image_info_from(json::member(res, "image"));
            const json::Value* st = res.find("storage");
            const bool storage = st && st->type == json::Value::Type::Bool && st->boolean;
            if (storage) {
                // The game's storage view may name another format of the
                // image (an sRGB texture written as UNORM): extended usage.
                ici.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
                if (ici.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ici.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            }
            Image img = dev_.image(ici);
            const json::Value& view = json::member(res, "view");
            upload(dev_, img, json::u32(view, "aspect"), cap_.blob(json::str(res, "blob")), subresources_from(json::member(res, "subresources")),
                   VK_IMAGE_LAYOUT_UNDEFINED);
            if (storage) {
                Storage s;
                s.id = id;
                s.img = img;
                s.aspect = json::u32(view, "aspect");
                s.subs = subresources_from(json::member(res, "subresources"));
                s.before = json::str(res, "blob");
                s.after = json::str(res, "after");
                storage_.push_back(s);
                storage_ids_.insert(id);
            } else {
                images_[id] = img;
            }
            VkImageViewCreateInfo vci = view_info_from(view, img.image);
            VkImageView v = VK_NULL_HANDLE;
            check(vkCreateImageView(dev_.device, &vci, nullptr, &v), ("vkCreateImageView " + id).c_str());
            views_[id] = v;
        }
    }

    void build_pipeline() {
        const json::Value& stage = json::member(cap_.m, "stage");
        const auto& params = cap_.blob(json::str(json::member(stage, "params"), "blob"));
        if (params.size() != sizeof(gcn::StageParams)) fail("dispatch params blob has the wrong size");
        gcn::StageParams sp{};
        std::memcpy(&sp, params.data(), params.size());
        sp.l1_table = l1_.address;
        params_host_ = sp;
        params_ = dev_.buffer((sizeof(gcn::StageParams) + 255) & ~std::size_t{255}, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        std::memcpy(params_.map, &sp, sizeof(sp));
        write_set(set_, params_);
        make_pipeline(words_of(cap_.blob(json::str(stage, "spirv")), "the compute module"), module_, pipeline_, "");
    }

    // A set's params block and the captured images, as A's set has them.
    void write_set(VkDescriptorSet set, const Buffer& params) {
        const json::Value& stage = json::member(cap_.m, "stage");
        std::vector<VkWriteDescriptorSet> writes;
        VkDescriptorBufferInfo ubi{params.buffer, 0, sizeof(gcn::StageParams)};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = gcn::kBindingParams;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &ubi;
        writes.push_back(w);
        const auto& bindings = json::arr(stage, "images");
        std::vector<VkDescriptorImageInfo> infos;
        infos.reserve(bindings.size());
        for (const json::Value& b : bindings) {
            const auto it = views_.find(json::str(b, "image"));
            if (it == views_.end()) fail("an image binding names an image the capture lacks");
            infos.push_back({VK_NULL_HANDLE, it->second, VK_IMAGE_LAYOUT_GENERAL});
            VkWriteDescriptorSet iw{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            iw.dstSet = set;
            iw.dstBinding = json::u32(b, "binding");
            iw.descriptorCount = 1;
            iw.descriptorType = storage_ids_.count(json::str(b, "image")) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            iw.pImageInfo = &infos.back();
            writes.push_back(iw);
        }
        vkUpdateDescriptorSets(dev_.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    void make_pipeline(const std::vector<std::uint32_t>& words, VkShaderModule& module, VkPipeline& pipeline, const std::string& what) {
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = words.size() * 4;
        mci.pCode = words.data();
        check(vkCreateShaderModule(dev_.device, &mci, nullptr, &module), ("vkCreateShaderModule" + (what.empty() ? "" : " (" + what + ")")).c_str());
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout_;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        check(vkCreateComputePipelines(dev_.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
              ("vkCreateComputePipelines" + (what.empty() ? "" : " (" + what + ")")).c_str());
    }

    // `ndw` dwords at a guest address from the captured pages (before the dispatch).
    bool read_guest(std::uint64_t va, int ndw, std::uint32_t* out) const {
        const auto& blob = before();
        for (int k = 0; k < ndw; ++k) {
            const std::uint64_t a = va + static_cast<std::uint64_t>(k) * 4;
            const auto it = std::lower_bound(page_vas_.begin(), page_vas_.end(), a & ~(kPage - 1));
            if (it == page_vas_.end() || *it != (a & ~(kPage - 1))) return false;
            std::memcpy(&out[k], blob.data() + static_cast<std::size_t>(it - page_vas_.begin()) * kPage + (a & (kPage - 1)), 4);
        }
        return true;
    }
    // A resource path (gcnlift --lean's lean-buffers.json) over the captured
    // user data and pages, as the renderer's resolve_resource_impl walks it.
    bool resolve(const json::Value& path, int ndw, std::uint32_t* out) const {
        const int us = static_cast<int>(json::num(path, "user_sgpr"));
        if (us < 0 || us + 1 >= 16) return false;
        const std::uint32_t* user = params_host_.user_sgpr;
        if (json::flag(path, "immediate")) {
            if (us + ndw > 16) return false;
            std::memcpy(out, user + us, static_cast<std::size_t>(ndw) * 4);
            return true;
        }
        const auto base_of = [](const std::uint32_t* w, bool vsharp) {
            return vsharp ? (static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32))
                          : (static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1]) << 32));
        };
        std::uint32_t cur[4] = {user[us], user[us + 1], us + 2 < 16 ? user[us + 2] : 0u, us + 3 < 16 ? user[us + 3] : 0u};
        for (const json::Value& st : json::arr(path, "loads")) {
            const std::uint64_t addr = base_of(cur, json::flag(st, "vsharp")) + static_cast<std::uint64_t>(json::u32(st, "offset_dw")) * 4;
            if (!read_guest(addr, 4, cur)) return false;
        }
        const std::uint64_t addr = base_of(cur, json::flag(path, "final_vsharp")) +
                                   static_cast<std::uint64_t>(static_cast<std::int64_t>(json::num(path, "final_offset_dw"))) * 4;
        return read_guest(addr, ndw, out);
    }

    const Capture& cap_;
    Device& dev_;
    bool pages_local_ = false;  // --pages-local: pages_ is device-local, filled and read through staging_
    std::vector<std::uint64_t> page_vas_;
    Buffer pages_, sink_, sink_l2_, l1_, params_;
    Buffer staging_;   // --pages-local: the pages as the host writes and reads them
    Buffer ctr_words_;  // --counters-local: the GDS counters' device-local words
    std::vector<VkBufferCopy> ctr_in_, ctr_out_;  // pages_ -> ctr_words_ and back, a word each
    std::map<std::uint32_t, Buffer> l2_;
    std::map<std::string, Image> images_;
    std::map<std::string, VkImageView> views_;
    std::set<std::string> storage_ids_;
    std::vector<Storage> storage_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    VkShaderModule module_ = VK_NULL_HANDLE, variant_module_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE, variant_pipeline_ = VK_NULL_HANDLE;
    gcn::StageParams params_host_{};                // A's params block as the replay gives it
    VkDescriptorSet variant_set_ = VK_NULL_HANDLE;  // --cs-buffers: the variant's set
    Buffer variant_params_;
    std::size_t variant_bound_ = 0;
    std::uint32_t groups_[3] = {1, 1, 1};
    std::vector<std::uint64_t> counters_;
    bool counters_device_ = false;  // params_host_.gds_counter holds device addresses (counters_to_device)
    std::vector<Written> written_;
};

int dispatch_replay_main(const Options& o, const Capture& cap, const fs::path& out) {
    const json::Value& identity = json::member(cap.m, "identity");
    Device dev;
    dev.init(json::str(identity, "device"), o.validate);
    std::printf("drawreplay: dispatch %s (%s, flip %llu) on %s\n", o.capture.string().c_str(), json::str(identity, "pipeline").c_str(),
                static_cast<unsigned long long>(json::u64(identity, "flip")), dev.name.c_str());
    DispatchReplayer r(cap, dev, o.pages_local);
    if (!o.cs_base.empty()) r.base(words_of(read_file(o.cs_base), "the base compute module"));
    if (o.counters_local) r.counters_local();
    if (o.pages_local || o.counters_local) {
        std::printf("  placement: pages in %s memory, GDS counters %s\n", o.pages_local ? "device-local" : "host-visible",
                    o.counters_local ? ("in " + std::to_string(r.local_counters()) + " device-local word(s) of their own, copied in and out around each dispatch").c_str()
                                     : "in their words on the pages");
    }
    if (!o.cs.empty()) {
        // A module built by today's tools takes the counters by device
        // address; the captured one of an older capture walks for them, so
        // the two cannot share the params block - A must be rebuilt too.
        if (!r.counters_on_device() && r.has_counters()) fail("this capture's own module walks for its GDS counters: give --cs-base, rebuilt as the variant was");
        r.variant(words_of(read_file(o.cs), "the variant compute module"));
    }
    if (!o.cs_buffers.empty()) {
        const std::vector<std::uint8_t> text = read_file(o.cs_buffers);
        json::Value lean;
        std::string error;
        if (!json::parse(std::string(text.begin(), text.end()), lean, error)) fail(o.cs_buffers.string() + ": " + error);
        const std::string why = r.variant_buffers(lean);
        if (!why.empty()) {
            std::printf("  the variant's buffers cannot be bound: %s\n", why.c_str());
            return 3;
        }
        std::printf("  the variant binds %zu storage buffers\n", r.variant_bound());
    }
    const auto a = r.run(false);
    const auto b = r.run(false);
    const auto sentinel = r.run(true);
    const auto ab = r.compare(a, b);
    const auto live = r.compare(a, r.live());
    const auto sv = r.compare(a, sentinel);
    DispatchReplayer::Difference av;
    DispatchReplayer::Output v;
    if (!o.cs.empty()) {
        v = r.run(false, true);
        av = r.compare(a, v);
    }
    json::Value report = json::Value::make_object();
    report.set("schema", "bbhost-dispatch-replay");
    report.set("version", 1);
    report.set("capture", o.capture.string());
    report.set("capture_identity", identity);
    report.set("replay_device", dev.name);
    const std::uint32_t* g = r.groups();
    json::Value groups = json::Value::make_array();
    for (int k = 0; k < 3; ++k) groups.push(g[k]);
    report.set("groups", groups);
    json::Value placement = json::Value::make_object();
    placement.set("pages", o.pages_local ? "device-local" : "host-visible");
    placement.set("counters", o.counters_local ? "device-local words of their own" : "on the pages");
    report.set("placement", placement);
    json::Value counters = json::Value::make_array();
    for (std::uint64_t c : r.counters()) {
        char va[24];
        std::snprintf(va, sizeof(va), "0x%llx", static_cast<unsigned long long>(c));
        json::Value cj = json::Value::make_object();
        cj.set("word", va);
        cj.set("before", r.word(r.before(), c));
        cj.set("replay", r.word(a.pages, c));
        cj.set("live", r.word(r.live().pages, c));
        counters.push(cj);
        std::printf("  counter %s: %u before, %u after the replay, %u after the game's dispatch\n", va, r.word(r.before(), c), r.word(a.pages, c),
                    r.word(r.live().pages, c));
    }
    report.set("counters", counters);
    const auto verdict = [](const DispatchReplayer::Difference& d, const char* rule) {
        json::Value v = json::Value::make_object();
        v.set("pass", d.same);
        v.set("rule", rule);
        v.set("detail", d.what);
        v.set("reordered_ranges", d.reordered);
        return v;
    };
    json::Value comparisons = json::Value::make_object();
    comparisons.set("A_vs_B", verdict(ab, "the captured module twice from the captured inputs"));
    comparisons.set("A_vs_live", verdict(live, "the replay against the pages the game's own dispatch left"));
    comparisons.set("A_vs_sentinel",
                    verdict(sv, "the sink page full of sentinel words must change nothing: the program reads no page the capture lacks"));
    if (!o.cs.empty()) {
        json::Value vj = verdict(av, "the variant module from the captured inputs against A: counters exactly, written ranges as record multisets, "
                                     "every other byte exactly");
        vj.set("bytes_identical", a.pages == v.pages && a.images == v.images);
        vj.set("module", o.cs.string());
        comparisons.set("A_vs_variant", vj);
    }
    report.set("comparisons", comparisons);
    if (o.bench) {
        // The captured module and the variant in alternating batches of
        // o.bench dispatches; warm-up batches discarded; medians.
        constexpr int kWarmup = 3, kBatches = 16;
        std::vector<double> captured_ms, variant_ms;
        for (int k = 0; k < kWarmup + kBatches; ++k) {
            double tc = 0.0, tv = 0.0;
            if (!o.cs.empty() && k % 2) {
                tv = r.time_dispatches(true, o.bench);
                tc = r.time_dispatches(false, o.bench);
            } else {
                tc = r.time_dispatches(false, o.bench);
                if (!o.cs.empty()) tv = r.time_dispatches(true, o.bench);
            }
            if (k < kWarmup) continue;
            captured_ms.push_back(tc);
            if (!o.cs.empty()) variant_ms.push_back(tv);
        }
        const auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        json::Value bench = json::Value::make_object();
        bench.set("dispatches_per_batch", o.bench);
        bench.set("captured_median_ms", median(captured_ms));
        std::printf("  bench: captured module %.4f ms a dispatch (median of %zu batches of %u)\n", median(captured_ms), captured_ms.size(), o.bench);
        if (!variant_ms.empty()) {
            bench.set("variant_median_ms", median(variant_ms));
            std::printf("  bench: variant %.4f ms a dispatch\n", median(variant_ms));
        }
        report.set("bench", bench);
    }
    const auto say = [](const char* what, const DispatchReplayer::Difference& d) {
        std::printf("  %s: %s%s%s\n", what, d.same ? "same" : "DIFFERENT", d.what.empty() ? "" : " - ", d.what.c_str());
    };
    std::printf("  %ux%ux%u workgroups\n", g[0], g[1], g[2]);
    say("A vs B", ab);
    say("A vs live", live);
    say("A vs sentinel sink", sv);
    if (!o.cs.empty()) {
        say("A vs variant", av);
        if (av.same) {
            std::printf("  A vs variant: %s\n", a.pages == v.pages && a.images == v.images ? "byte-identical" : "the same records, some in another order");
        }
        for (std::uint64_t c : r.counters()) std::printf("  counter 0x%llx: %u in the variant\n", static_cast<unsigned long long>(c), r.word(v.pages, c));
    }
    // --no-live (tools/lift_verify.py): the game's own output is reported but
    // not required - another device rounds its floating point its own way,
    // and an append buffer's records follow the order its counter steps
    // landed on the GPU, which a records-as-multiset compare cannot undo when
    // a record depends on its slot.
    const bool pass = ab.same && (live.same || !o.live) && sv.same;
    json::Value overall = json::Value::make_object();
    overall.set("replay_deterministic", ab.same);
    overall.set("matches_live", o.live ? json::Value(live.same) : json::Value("not checked"));
    overall.set("sentinel_sink_left_output_unchanged", sv.same);
    overall.set("pass", pass);
    report.set("verdict", overall);
    report.set("pass", pass);
    const std::string text = json::dump(report);
    write_file(out / "report.json", reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    // The runs' outputs, for a closer look at a difference: the guest pages in
    // the capture's page order (as its memory-after blob) and each storage image.
    const auto dump = [&](const char* run, const DispatchReplayer::Output& x) {
        write_file(out / (std::string(run) + "-memory.bin"), x.pages.data(), x.pages.size());
        for (std::size_t k = 0; k < x.images.size(); ++k) {
            write_file(out / (std::string(run) + "-image" + std::to_string(k) + ".bin"), x.images[k].data(), x.images[k].size());
        }
    };
    dump("A", a);
    if (!o.cs.empty()) dump("variant", v);
    std::printf("%s: %s\n", (out / "report.json").string().c_str(), pass ? "pass" : "FAIL");
    return pass ? 0 : 1;
}

int replay_main(const Options& o) {
    const Capture cap = load_capture(o.capture);
    fs::path out = o.out;
    if (out.empty()) {
        for (int n = 1;; ++n) {
            out = o.capture / ("replay-" + std::to_string(n));
            if (!fs::exists(out)) break;
        }
    }
    if (fs::exists(out)) fail(out.string() + " already exists; replay results are never overwritten");
    fs::create_directories(out);
    if (json::str(cap.m, "schema") == "bbhost-dispatch-capture") return dispatch_replay_main(o, cap, out);

    const json::Value& identity = json::member(cap.m, "identity");
    Device dev;
    dev.init(json::str(identity, "device"), o.validate);
    std::printf("drawreplay: %s (%s, flip %llu) on %s\n", o.capture.string().c_str(), json::str(identity, "pipeline").c_str(),
                static_cast<unsigned long long>(json::u64(identity, "flip")), dev.name.c_str());
    Replayer r(cap, dev);
    r.specialize = o.specialize;
    r.zero_past_range = o.zero_past_range;
    if (r.native_capture()) {
        if (!o.native.empty()) fail("--native: the capture is of the native hull pipeline, which every run replays already");
        std::printf("  a native hull pipeline's draw: the LS and hull lifted, their set and the game's draw, as drawn\n");
    }
    const VkPipeline captured = r.pipeline(nullptr);

    json::Value report = json::Value::make_object();
    report.set("schema", "bbhost-draw-replay");
    report.set("version", 1);
    report.set("capture", o.capture.string());
    report.set("capture_identity", identity);
    report.set("replay_device", dev.name);
    json::Value tol = json::Value::make_object();
    tol.set("atol", o.tol.atol);
    tol.set("rtol", o.tol.rtol);
    report.set("tolerance", tol);
    report.set("specialized", o.specialize);
    report.set("native_hull", r.native_capture());
    json::Value comparisons = json::Value::make_object();
    json::Value runs = json::Value::make_object();
    const replay::Tolerance exact;

    RunOptions ro;
    ro.pipeline = captured;
    ro.name = "A";
    const RunResult a = r.run(ro);
    ro.name = "B";
    const RunResult b = r.run(ro);
    save_outputs(a, out);
    save_outputs(b, out);
    const Verdict ab = compare_runs(a.outputs, b.outputs, o.tol, out, "A-vs-B", false);
    const std::string ab_stores = stored_difference(a, b);
    const bool deterministic = ab.match && a.writes.empty() && b.writes.empty() && ab_stores.empty();
    {
        json::Value abj = verdict_json(ab, deterministic, "the captured modules twice from identical captured inputs");
        if (!a.stored.empty()) {
            abj.set("written_buffers", static_cast<std::uint64_t>(a.stored.size()));
            abj.set("written_bytes", static_cast<std::uint64_t>(stored_bytes(a)));
            abj.set("stores", ab_stores.empty() ? std::string("identical") : ab_stores);
        }
        comparisons.set("A_vs_B", abj);
    }
    runs.set("A", writes_json(a));
    runs.set("B", writes_json(b));

    bool live_ok = true;
    if (o.live) {
        const Verdict lv = compare_runs(a.outputs, r.live(), o.tol, out, "A-vs-live", true);
        live_ok = lv.match;
        comparisons.set("A_vs_live", verdict_json(lv, live_ok, "replay against the game's own output of the draw (capture fidelity)"));
    }

    ro.name = "sentinel";
    ro.sentinel = true;
    const RunResult sentinel = r.run(ro);
    ro.sentinel = false;
    const Verdict sv = compare_runs(a.outputs, sentinel.outputs, exact, out, "A-vs-sentinel", false);
    const bool tracked = sv.identical && sentinel.writes.empty();
    json::Value sj = verdict_json(sv, tracked,
                                  "sink page filled with varied values must not change any output; supplementary to A_vs_live, "
                                  "since a read that does not reach the output (clipped geometry) is not detected");
    sj.set("sink_fill", "varied floats in [-1, 1], one per dword (sentinel_word)");
    comparisons.set("A_vs_sentinel", sj);
    runs.set("sentinel", writes_json(sentinel));

    // Self-tests: perturb one texel of A's output, and of the first colour
    // target's initial contents, at the middle of the scissored area.
    bool self_ok = true;
    json::Value self = json::Value::make_object();
    if (!r.colors().empty() && !a.outputs.empty()) {
        const json::Value& dyn = json::member(cap.m, "dynamic");
        const auto& sc = json::arr(dyn, "scissor");
        const ColorTarget& t0 = r.colors().front();
        const std::int64_t sx = std::max<std::int64_t>(0, integer(sc[0], "scissor")), sy = std::max<std::int64_t>(0, integer(sc[1], "scissor"));
        const std::uint32_t px = static_cast<std::uint32_t>(std::min<std::int64_t>(t0.width - 1, sx + integer(sc[2], "scissor") / 2));
        const std::uint32_t py = static_cast<std::uint32_t>(std::min<std::int64_t>(t0.height - 1, sy + integer(sc[3], "scissor") / 2));
        const auto detected_at = [&](const Verdict& v, const std::string& target) {
            if (v.texels_different != 1 || v.texels_failed != 1) return false;
            const json::Value& fails = json::member(json::member(v.json, target.c_str()), "first_failures");
            return fails.array.size() >= 1 && json::u32(fails.array[0], "x") == px && json::u32(fails.array[0], "y") == py;
        };
        std::vector<Output> perturbed = a.outputs;
        Replayer::perturb_texel(perturbed[0].bytes, perturbed[0].format, perturbed[0].aspect, perturbed[0].width, px, py);
        const Verdict ov = compare_runs(a.outputs, perturbed, exact, out, "self-output", false);
        const bool out_ok = detected_at(ov, a.outputs[0].target);
        json::Value oj = verdict_json(ov, out_ok, "one flipped bit in A's first colour output must fail exactly that texel");
        self.set("output_perturbation", oj);

        const json::Value& att = json::arr(json::member(cap.m, "pipeline"), "attachments").front();
        const bool dst_kept = json::u32(att, "write_mask") == 0 ||
                              (json::flag(att, "blend_enable") && (json::u32(att, "dst_color") != VK_BLEND_FACTOR_ZERO ||
                                                                  json::u32(att, "dst_alpha") != VK_BLEND_FACTOR_ZERO));
        json::Value ij;
        bool in_ok = true;
        if (dst_kept) {
            ro.name = "perturbed";
            ro.perturb_initial = true;
            ro.px = px;
            ro.py = py;
            const RunResult c = r.run(ro);
            ro.perturb_initial = false;
            const Verdict iv = compare_runs(a.outputs, c.outputs, exact, out, "self-input", false);
            in_ok = detected_at(iv, a.outputs[0].target) && c.writes.empty();
            ij = verdict_json(iv, in_ok, "one flipped bit in the first colour target's initial contents must change exactly that output texel");
        } else {
            ij = json::Value::make_object();
            ij.set("pass", true);
            ij.set("skipped", "the first attachment's blend discards the destination where shaded");
        }
        self.set("input_perturbation", ij);
        json::Value at = json::Value::make_array();
        at.push(px);
        at.push(py);
        self.set("texel", at);
        self_ok = out_ok && in_ok;
    }
    comparisons.set("self_tests", self);

    VkPipeline variant_pipeline = VK_NULL_HANDLE;
    if (!o.ps.empty() || !o.vs.empty() || !o.ls.empty() || !o.hs.empty() || o.library) {
        if ((!o.ls.empty() || !o.hs.empty()) && !r.tessellation()) fail("--ls / --hs need a tessellated draw");
        const auto spv = [](const fs::path& f) { return f.empty() ? std::vector<std::uint32_t>() : words_of(read_file(f), f.string()); };
        const std::vector<std::uint32_t> ps = spv(o.ps), vs = spv(o.vs), ls = spv(o.ls), hs = spv(o.hs);
        ro.name = "variant";
        if (!o.ls_set4.empty()) {
            if (o.ls.empty()) fail("--ls-set4 goes with --ls");
            const std::vector<std::uint8_t> text = read_file(o.ls_set4);
            json::Value j;
            std::string error;
            if (!json::parse(std::string(text.begin(), text.end()), j, error)) fail(o.ls_set4.string() + ": " + error);
            r.load_ls_set4(j);
        }
        ro.pipeline = variant_pipeline = r.pipeline(o.ps.empty() ? nullptr : &ps, o.vs.empty() ? nullptr : &vs, o.library,
                                                    o.ls.empty() ? nullptr : &ls, o.hs.empty() ? nullptr : &hs, false, !o.ls_set4.empty());
        ro.library = o.library;
        ro.ls_set4 = !o.ls_set4.empty();
        const RunResult v = r.run(ro);
        ro.library = false;
        ro.ls_set4 = false;
        save_outputs(v, out);
        const Verdict vv = compare_runs(a.outputs, v.outputs, o.tol, out, "A-vs-variant", true);
        const std::string av_stores = stored_difference(a, v);
        json::Value vj = verdict_json(vv, vv.match && v.writes.empty() && av_stores.empty(),
                                      "shader variant against the captured modules (reported, not part of the exit status)");
        if (!a.stored.empty()) {
            vj.set("written_buffers", static_cast<std::uint64_t>(a.stored.size()));
            vj.set("written_bytes", static_cast<std::uint64_t>(stored_bytes(a)));
            vj.set("stores", av_stores.empty() ? std::string("identical") : av_stores);
        }
        if (!a.stored.empty()) std::printf("  A vs variant stores: %s (%zu bytes in %zu written buffers)\n", av_stores.empty() ? "identical" : av_stores.c_str(),
                                           stored_bytes(a), a.stored.size());
        // The variant again with the sentinel sink: a variant that reads guest
        // memory the capture lacks (its own page-table walks) changes output.
        {
            ro.name = "variant-sentinel";
            ro.sentinel = true;
            const RunResult vs = r.run(ro);
            ro.sentinel = false;
            const Verdict svv = compare_runs(v.outputs, vs.outputs, exact, out, "variant-vs-variant-sentinel", false);
            json::Value vsj = verdict_json(svv, svv.identical, "the variant with the sink page filled: a change means it reads guest memory the capture lacks");
            comparisons.set("variant_vs_variant_sentinel", vsj);
            std::printf("  variant with the sentinel sink: %s\n", svv.identical ? "output unchanged" : "OUTPUT CHANGED (the variant reads memory the capture lacks)");
        }
        if (!o.ps.empty()) vj.set("ps", o.ps.string());
        if (!o.vs.empty()) vj.set(r.tessellation() ? "ds" : "vs", o.vs.string());
        if (!o.ls.empty()) vj.set("ls", o.ls.string());
        if (!o.hs.empty()) vj.set("hs", o.hs.string());
        if (o.library) vj.set("library", true);
        comparisons.set("A_vs_variant", vj);
        runs.set("variant", writes_json(v));
    }

    VkPipeline native_pipeline = VK_NULL_HANDLE;  // --native's, which --bench times when there is no variant
    if (!o.native.empty()) {
        // A game-hull draw's three stages lifted onto stage I/O (gcnlift
        // --native), without the LDS ring: the game's own draw, against the
        // captured translation and its ring.
        const std::vector<std::uint8_t> text = read_file(o.native / "native.json");
        json::Value nj;
        std::string error;
        if (!json::parse(std::string(text.begin(), text.end()), nj, error)) fail("native.json: " + error);
        r.load_native(nj);
        const std::vector<std::uint32_t> ls = words_of(read_file(o.native / "ls.spv"), "ls.spv");
        const std::vector<std::uint32_t> hs = words_of(read_file(o.native / "hs.spv"), "hs.spv");
        const std::vector<std::uint32_t> ds = words_of(read_file(o.native / "ds.spv"), "ds.spv");
        RunOptions no;
        no.name = "native";
        no.native = true;
        no.pipeline = native_pipeline = r.pipeline(nullptr, &ds, false, &ls, &hs, true);
        const RunResult nv = r.run(no);
        save_outputs(nv, out);
        const Verdict nvv = compare_runs(a.outputs, nv.outputs, o.tol, out, "A-vs-native", true);
        json::Value nj2 = verdict_json(nvv, nvv.match && nv.writes.empty(),
                                       "the three stages lifted onto stage I/O, drawn as the game drew them (no LDS ring), against the captured "
                                       "translation (reported, not part of the exit status)");
        nj2.set("native", o.native.string());
        json::Value notes = json::Value::make_array();
        for (const std::string& n : r.native_notes) notes.push(n);
        nj2.set("notes", notes);
        comparisons.set("A_vs_native", nj2);
        runs.set("native", writes_json(nv));
        std::printf("  A vs native: %s (%llu texels different)\n", nvv.identical ? "identical" : nvv.match ? "within tolerance" : "DIFFER",
                    static_cast<unsigned long long>(nvv.texels_different));
    }

    if (o.bench) {
        // Alternating batches of the same draw from the same inputs: the only
        // difference between the two series is the variant's shaders (or, with
        // --native and no variant, the native pipeline and its draw).
        json::Value bench = json::Value::make_object();
        bench.set("draws_per_batch", o.bench);
        bench.set("note", "one submission per batch, GPU timestamps around the draws only; targets accumulate across the batch "
                          "and are not compared; capture/replay builds are not the game's timing runs");
        // Warm-up batches are discarded (pipeline finalisation, caches), and the
        // order alternates so drift over the run favours neither pipeline.
        constexpr int kWarmup = 3, kBatches = 16;
        std::vector<double> translated, variant;
        for (int k = 0; k < kWarmup + kBatches; ++k) {
            RunOptions b;
            b.name = "bench";
            b.timed = true;
            b.repeat = o.bench;
            const auto time = [&](VkPipeline p, bool native, bool set4) {
                b.pipeline = p;
                b.native = native;
                b.ls_set4 = set4;
                return r.run(b).gpu_ms / o.bench;
            };
            const VkPipeline other = variant_pipeline ? variant_pipeline : native_pipeline;
            const bool other_native = !variant_pipeline && native_pipeline;
            const bool other_set4 = variant_pipeline && !o.ls_set4.empty();
            double tc = 0.0, tv = 0.0;
            if (other && k % 2) {
                tv = time(other, other_native, other_set4);
                tc = time(captured, false, false);
            } else {
                tc = time(captured, false, false);
                if (other) tv = time(other, other_native, other_set4);
            }
            if (k < kWarmup) continue;
            translated.push_back(tc);
            if (other) variant.push_back(tv);
        }
        bench.set("warmup_batches_discarded", kWarmup);
        const auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        const auto series = [](const std::vector<double>& v) {
            json::Value a = json::Value::make_array();
            for (double x : v) a.push(x);
            return a;
        };
        bench.set("captured_ms_per_draw", series(translated));
        bench.set("captured_median_ms", median(translated));
        std::printf("  bench: captured modules %.4f ms per draw (median of %zu batches of %u)\n", median(translated), translated.size(), o.bench);
        if (!variant.empty()) {
            bench.set("variant_ms_per_draw", series(variant));
            bench.set("variant_median_ms", median(variant));
            if (!variant_pipeline) bench.set("variant_is_native", true);
            std::printf("  bench: %s %.4f ms per draw\n", variant_pipeline ? "variant" : "native pipeline", median(variant));
        }
        report.set("bench", bench);
    }

    json::Value spirv = json::Value::make_object();
    bool spirv_ok = true;
    for (const auto& [stage, result] : r.spirv_checks) {
        spirv.set(stage, result);
        spirv_ok = spirv_ok && result.rfind("invalid", 0) != 0 && result.rfind("word ", 0) != 0;
    }
    report.set("spirv_validation", spirv);
    report.set("run_input_writes", runs);
    report.set("comparisons", comparisons);
    json::Value val = json::Value::make_array();
    for (const std::string& msg : dev.validation) val.push(msg);
    report.set("validation_messages", val);

    const bool no_writes = a.writes.empty() && b.writes.empty() && sentinel.writes.empty();
    const bool pass = deterministic && tracked && self_ok && live_ok && no_writes && spirv_ok && dev.validation.empty();
    json::Value verdict = json::Value::make_object();
    verdict.set("replay_deterministic", deterministic);
    verdict.set("matches_live", o.live ? json::Value(live_ok) : json::Value("not checked"));
    verdict.set("sentinel_sink_left_output_unchanged", tracked);
    verdict.set("no_input_writes", no_writes);
    verdict.set("self_tests_detect_perturbations", self_ok);
    verdict.set("spirv_valid", spirv_ok);
    verdict.set("no_validation_messages", dev.validation.empty());
    verdict.set("pass", pass);
    report.set("verdict", verdict);
    const std::string text = json::dump(report);
    write_file(out / "report.json", reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    std::printf("  A vs B: %s (%llu texels different)\n", deterministic ? "match" : "DIFFER", static_cast<unsigned long long>(ab.texels_different));
    if (o.live) std::printf("  A vs live: %s\n", live_ok ? "match" : "DIFFER");
    std::printf("  sentinel sink: %s\n", tracked ? "output unchanged" : "OUTPUT CHANGED (untracked reads) OR INPUTS WRITTEN");
    std::printf("  self-tests: %s\n", self_ok ? "perturbations detected" : "FAILED");
    std::printf("%s: %s\n", (out / "report.json").string().c_str(), pass ? "pass" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const Options o = parse_args(argc, argv);
    try {
        return replay_main(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "drawreplay: %s\n", e.what());
        return 2;
    }
}
