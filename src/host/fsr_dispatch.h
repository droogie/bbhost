// AMD's FSR on its way to the GPU. FSR gets its Vulkan functions from the host
// (its API's vkGetDeviceProcAddr), so the host can stand between: the calls
// are Vulkan's own, and nothing of AMD's is changed.
//
// BBHOST_FSR_DAMP=<groups>[:<turns>][@<dispatch>[,<dispatch>...]]: a light piece
// of arithmetic (host/shaders/fsr_damp.comp) is dispatched just ahead of these
// dispatches of each evaluation (none named: every one of kDampFrom groups or
// more), with nothing between the two: its waves hold a few of each unit's
// slots while FSR's run, so that FSR's densest arithmetic fills less of the
// card at once. An RX 9070 XT undervolted by 150 mV, which holds in other
// games, lost the device in that step, FSR 4's twentieth dispatch of 28
// (15 x 135 groups at 1080p), both times a marker on each dispatch was there to
// tell. It goes into the same command buffer: no queue, submission or thread of
// its own. By default 256:200@20 with a discrete AMD card and FSR 4; =0 off.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace fsr_dispatch {

constexpr std::uint32_t kDampFrom = 1000;
struct Damp {
    std::uint64_t only = 0;          // these dispatches of an evaluation (bit n - 1: number n, up to 64), 0: by their size
    std::uint32_t from = kDampFrom;  // ahead of dispatches of this many groups (the tests: fewer)
    std::uint32_t groups = 0, turns = 200;
};
constexpr const char* kDampDefault = "256:200@20";
Damp damp_of(const char* e);
Damp damp_asked(bool by_default);  // BBHOST_FSR_DAMP; unset: kDampDefault or none

// What FSR is to be given for `next`: `next` itself with nothing asked for.
PFN_vkGetDeviceProcAddr hook(VkDevice device, PFN_vkGetDeviceProcAddr next, const Damp& damp);
// An evaluation begins: its dispatches are counted from 1. `fsr4`: the default is for FSR 4's dispatches, not FSR 3's.
void begin(bool fsr4 = true);
std::uint64_t damped();  // the dispatches with the light one ahead so far

}  // namespace fsr_dispatch
