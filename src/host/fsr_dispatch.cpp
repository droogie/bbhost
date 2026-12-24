#include "host/fsr_dispatch.h"

#include "host/shaders/fsr_damp.spv.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace fsr_dispatch {
namespace {

PFN_vkGetDeviceProcAddr g_next = nullptr;
PFN_vkCmdDispatch g_dispatch = nullptr;
PFN_vkCmdDispatchIndirect g_indirect = nullptr;
PFN_vkCmdBindPipeline g_bind = nullptr;
PFN_vkCmdPushConstants g_push = nullptr;
Damp g_damp;
VkPipeline g_pipeline = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
// The evaluation's own, one thread at a time recording (the renderer's lock).
VkPipeline g_bound = VK_NULL_HANDLE;  // FSR's own, bound last
std::uint32_t g_number = 0;
bool g_on = true;
std::atomic<std::uint64_t> g_damped{0};

struct Push {
    std::uint64_t sink = 0;  // never written (fsr_damp.comp)
    std::uint32_t turns = 0, pad = 0;
};

bool make_pipeline(VkDevice device) {
    const auto module_of = reinterpret_cast<PFN_vkCreateShaderModule>(g_next(device, "vkCreateShaderModule"));
    const auto drop = reinterpret_cast<PFN_vkDestroyShaderModule>(g_next(device, "vkDestroyShaderModule"));
    const auto layout_of = reinterpret_cast<PFN_vkCreatePipelineLayout>(g_next(device, "vkCreatePipelineLayout"));
    const auto create = reinterpret_cast<PFN_vkCreateComputePipelines>(g_next(device, "vkCreateComputePipelines"));
    if (!module_of || !drop || !layout_of || !create) return false;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (layout_of(device, &pli, nullptr, &g_layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = sizeof(k_fsr_damp_spv);
    smi.pCode = k_fsr_damp_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (module_of(device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = g_layout;
    const bool ok = create(device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_pipeline) == VK_SUCCESS;
    drop(device, module, nullptr);
    if (!ok) g_pipeline = VK_NULL_HANDLE;
    return ok;
}

VKAPI_ATTR void VKAPI_CALL cmd_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) g_bound = pipeline;
    g_bind(cmd, point, pipeline);
}

VKAPI_ATTR void VKAPI_CALL cmd_dispatch(VkCommandBuffer cmd, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    ++g_number;
    const bool picked = !g_damp.only || (g_number <= 64 && (g_damp.only >> (g_number - 1) & 1));
    if (g_on && picked && g_bound && std::uint64_t{x} * y * z >= g_damp.from) {
        // The light one, and FSR's pipeline bound again: a pipeline leaves the
        // descriptor sets as they are, and AMD's backend pushes no constants.
        Push push;
        push.turns = g_damp.turns;
        g_bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
        g_push(cmd, g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        g_dispatch(cmd, g_damp.groups, 1, 1);
        g_bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_bound);
        if (g_damped.fetch_add(1, std::memory_order_relaxed) == 0)
            host_log("fsr: dispatch %u (%u x %u x %u groups) is the first with light arithmetic beside it", g_number, x, y, z);
    }
    g_dispatch(cmd, x, y, z);
}

VKAPI_ATTR void VKAPI_CALL cmd_dispatch_indirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
    ++g_number;
    g_indirect(cmd, buffer, offset);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL get_device_proc_addr(VkDevice device, const char* name) {
    const PFN_vkVoidFunction real = g_next(device, name);
    if (!real || !name) return real;
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&get_device_proc_addr);
    if (!std::strcmp(name, "vkCmdDispatch")) return reinterpret_cast<PFN_vkVoidFunction>(&cmd_dispatch);
    if (!std::strcmp(name, "vkCmdDispatchIndirect")) return reinterpret_cast<PFN_vkVoidFunction>(&cmd_dispatch_indirect);
    if (!std::strcmp(name, "vkCmdBindPipeline")) return reinterpret_cast<PFN_vkVoidFunction>(&cmd_bind_pipeline);
    return real;
}

}  // namespace

PFN_vkGetDeviceProcAddr hook(VkDevice device, PFN_vkGetDeviceProcAddr next, const Damp& damp) {
    if (!damp.groups) return next;
    g_next = next;
    g_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(next(device, "vkCmdDispatch"));
    g_indirect = reinterpret_cast<PFN_vkCmdDispatchIndirect>(next(device, "vkCmdDispatchIndirect"));
    g_bind = reinterpret_cast<PFN_vkCmdBindPipeline>(next(device, "vkCmdBindPipeline"));
    g_push = reinterpret_cast<PFN_vkCmdPushConstants>(next(device, "vkCmdPushConstants"));
    g_damp = damp;
    if (!g_dispatch || !g_indirect || !g_bind || !g_push || !make_pipeline(device)) {
        host_log("fsr: no light arithmetic beside its dispatches: its pipeline could not be made");
        return next;
    }
    host_log("fsr: %s given %u groups of light arithmetic, %u turns, beside them (BBHOST_FSR_DAMP=0: none)",
             damp.only ? "some dispatches of each evaluation are" : "its large dispatches are", damp.groups, damp.turns);
    return &get_device_proc_addr;
}

Damp damp_of(const char* e) {
    Damp d;
    if (!e || !*e) return d;
    char* end = nullptr;
    const long n = std::strtol(e, &end, 10);
    const long t = *end == ':' ? std::strtol(end + 1, nullptr, 10) : 0;
    if (n <= 0) return d;
    d.groups = static_cast<std::uint32_t>(std::min(n, 4096l));
    if (t > 0) d.turns = static_cast<std::uint32_t>(std::min(t, 10000l));
    for (const char* at = std::strchr(e, '@'); at; at = std::strchr(at + 1, ',')) {
        const long k = std::strtol(at + 1, nullptr, 10);
        if (k >= 1 && k <= 64) d.only |= std::uint64_t{1} << (k - 1);
    }
    return d;
}

Damp damp_asked(bool by_default) {
    const char* e = std::getenv("BBHOST_FSR_DAMP");
    return damp_of(e && *e ? e : by_default ? kDampDefault : nullptr);
}

std::uint64_t damped() { return g_damped.load(std::memory_order_relaxed); }

void begin(bool fsr4) {
    g_bound = VK_NULL_HANDLE;
    g_number = 0;
    g_on = fsr4;
}

}  // namespace fsr_dispatch
