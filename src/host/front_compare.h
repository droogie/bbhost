#pragma once

// BBHOST_DEPTH_FIRST=compare: the main geometry pass drawn both ways (host/depth_first.h), and the two compared.
//
// The recording is cut ahead of the pass, for the depth of its walls to come between (stream::Cut). To compare, one command
// buffer more goes ahead of that one: into it every draw of the pass is replayed as well, as it comes, without anything in
// front of it, into images of its own, which begin with what the real ones hold or are cleared to. Behind the real pass a
// compute shader (shaders/frontcompare.comp) compares the two: each colour target, the depth and the stencil, bit by bit.
#include <vulkan/vulkan_core.h>

#include <string>

namespace gpu {
struct RtImage;

namespace front_compare {

// A pass to be drawn a second time.
struct Job;

// Ahead of the cut, under g.mu: the pass `ri` begins, into `colour` (null where it has none) and `depth`. Null where it cannot
// be compared.
Job* job_locked(RtImage* const colour[8], const RtImage& depth, const VkRenderingInfo& ri);

// Whoever replays the stream: the second pass begun in `cmd`, a command buffer that runs before the first; and the two
// compared in `cmd`, behind both.
void begin(VkCommandBuffer cmd, const Job& job, const VkRenderingInfo& ri);
void compare(VkCommandBuffer cmd, const Job& job);

// Under g.mu: how many were compared so far, and how many differed.
std::string report_locked();

}  // namespace front_compare
}  // namespace gpu
