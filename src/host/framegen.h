#pragma once

// Frame generation: AMD FidelityFX frame generation (SDK 2.4.0) behind the
// presenter. Its swapchain stands in for the presenter's own - acquire,
// present and the images through its replacements - and, between two real
// frames, presents one it generated from the 3D alone: the game's HUD and the
// menus are taken out (the back buffer against the frame before the HUD's
// first draw) and put back over every frame shown, real or generated.
//
// The runtime is AMD's: amd_fidelityfx_loader_vk.dll and
// amd_fidelityfx_framegeneration_vk.dll beside bbhost.exe. Without them, the
// device's three spare queues (host/gpu.h fg_queues) or the setting, the
// presenter keeps a swapchain of its own and nothing here runs.
//
// Each flip it generates for needs three things, all of that flip: the 3D's
// depth, the motion the upscaler made and the camera, for AMD's prepare; the
// HUD-less picture, the display buffer copied before the HUD's first draw; and
// that picture brought to the swapchain's size as the presenter brings the
// frame. A flip missing one - no upscaler, no HUD-less copy, a flip skipped -
// is presented as it is, generation switched off for it in AMD's swapchain; it
// is switched on again only after 30 flips in a row with all three
// (BBHOST_FG_DEBOUNCE; host/framegen.cpp framegen_present).
//
// AMD's prepare and its generation are the presenter's, both, one after the
// other for each frame it presents. AMD's context is made to be used so. It
// keeps the image views of its last calls in a ring of four and destroys those
// of the call three before at the end of each, whatever the GPU has done of
// it, and a generation takes the depth and the motion of the last prepare,
// whichever frame that was of. Until 2026-12-21 the renderer recorded the
// prepare in the game's command buffer, after the upscale, and could be a
// frame or two ahead of the presenter: the generated frame was then made with
// the next frame's depth and motion, and that next prepare's views went while
// the GPU was still to run it. (An RTX 3070 Ti Laptop GPU was lost twice just
// after a switch on, which holds the presenter some 10 to 50 ms and so puts
// the renderer ahead.) Now the renderer keeps each frame's inputs for the
// presenter instead (host/framegen_inputs.h).

#include "host/framegen_inputs.h"

#include <vulkan/vulkan.h>

#include <cstdint>

// The setting asks for it (read once, as the presenter starts) and the runtime
// loaded. False keeps the presenter's own swapchain.
bool framegen_wanted();
// AMD's swapchain from `sci` (its oldSwapchain ignored: a swapchain there is
// first destroyed with framegen_destroy_swapchain), presenting on `game_queue`
// - the presenter's own - with `fg_queues` (present, image acquire, async
// compute) for its own work, and the frame generation context for it. False:
// nothing made, the presenter makes its own.
bool framegen_create_swapchain(VkPhysicalDevice phys, VkDevice device, const VkSwapchainCreateInfoKHR& sci, VkQueue game_queue,
                               std::uint32_t family, std::uint32_t async_family, void* const fg_queues[3], VkSwapchainKHR* out);
// Its swapchain is the presenter's now.
bool framegen_active();
// The frames presented into AMD's swapchain since it was made (0 without one).
// The presenter does not end one before it has presented a few: twice its end
// within a frame or two of its making never came back (AMD's destroy waiting
// inside the driver; Kyo, 2026-12-18, V-Sync and frame generation toggled).
std::uint64_t framegen_presents();
// The replacements, for its swapchain.
VkResult framegen_get_images(VkDevice device, VkSwapchainKHR swapchain, std::uint32_t* count, VkImage* images);
VkResult framegen_acquire(VkDevice device, VkSwapchainKHR swapchain, std::uint64_t timeout, VkSemaphore sem, VkFence fence,
                          std::uint32_t* index);
// The frame's settings first (frameID counting each presented game frame by
// one), then AMD's present.
VkResult framegen_present(VkQueue queue, const VkPresentInfoKHR* info);
// VK_EXT_hdr_metadata for its swapchain (Native+ HDR, host/nativeplus_present.h):
// AMD's replacement of vkSetHdrMetadataEXT, which gives the metadata to the
// swapchain AMD made on the surface and keeps its luminances for the
// generation. The handle the presenter holds is AMD's own object, not a
// swapchain of the driver's, and only the replacements may be handed it: the
// driver's vkSetHdrMetadataEXT read that object as its swapchain - the crash
// with HDR output and frame generation both on (v0.2.39 and before).
void framegen_set_hdr_metadata(VkDevice device, VkSwapchainKHR swapchain, const VkHdrMetadataEXT* metadata);
// Frames shown for each of the game's, measured over the last 60 presents:
// about 2 while generating, 1 otherwise (the FPS counter's factor).
float framegen_shown_per_frame();
// The call into AMD's swapchain the presenting thread is in ("presenting",
// "configuring frame generation", "ending its swapchain") and for how long, or
// null when it is in none: the watchdog's lines (host/sampler.h).
const char* framegen_in_call(double& seconds);
// The contexts and AMD's swapchain gone; the presenter makes a swapchain anew.
void framegen_destroy_swapchain(VkDevice device);

// The game's side, under the renderer's lock: what AMD's prepare of a frame
// reads, once the commands that write it are recorded. Depth and motion at the
// render size, the frame's own until the presenter has recorded that prepare;
// motion in render pixels, the way the upscaler takes it.
struct FramegenInputs {
    VkImage depth = VK_NULL_HANDLE;   // R32_SFLOAT, GENERAL: 0 near, 1 far
    VkImage motion = VK_NULL_HANDLE;  // R16G16_SFLOAT, GENERAL
    std::uint32_t render_w = 0, render_h = 0;
    float jitter_x = 0.0f, jitter_y = 0.0f, motion_scale = 1.0f;
    float frame_ms = 16.7f, near_m = 0.1f, far_m = 10000.0f, fov_y = 1.0f;
};
// Frames are numbered by the game's side, one a frame noted: `id`. False: not
// taken (no generation for this frame).
bool framegen_note_inputs(std::uint64_t id, const FramegenInputs& in);
// The images `motion` was noted with are about to be written for another frame
// (VK_NULL_HANDLE: every frame's, the images gone): the frame that had them is
// not one to generate after any more. Before the first command that writes
// them, under the renderer's lock - which the presenter holds as it records a
// prepare, and hands its commands to the game's queue under it, so what it
// reads is written again only by commands behind its own.
void framegen_inputs_rewritten(VkImage motion);
// The HUD-less picture of frame `id` (GENERAL, the display buffer's size and
// format), copied from the display buffer at `display_va`, which the
// presenter finds again by that buffer when it presents it.
// `display_w` x `display_h` is the display buffer's size, which the copy -
// the HUD's target, the output size - covers whole (render scale's back
// buffer can be smaller than the display buffers).
void framegen_note_hudless(std::uint64_t display_va, std::uint64_t id, VkImage image, VkFormat format, std::uint32_t w,
                           std::uint32_t h, std::uint32_t display_w, std::uint32_t display_h);
// The presenter's side, in its command buffer after the frame's blit, under
// the renderer's lock: the HUD-less picture of the frame in `display_va`
// brought to the swapchain's size over the same rectangles, for AMD to take
// the UI out of the frame with, and AMD's prepare of that frame after it.
// `fsr`: the frame was upscaled by FSR 1 (a picture smaller than its
// rectangle: Upscaling Off or TAA at a Resolution below the window's), and the
// HUD-less picture is too - stretched by a blit, it differs from the frame
// wherever FSR 1 made an edge or sharpened, and AMD takes all of that for UI.
void framegen_frame(VkCommandBuffer cmd, std::uint64_t display_va, VkOffset2D dst, VkExtent2D dst_size, std::int32_t src_x,
                    std::int32_t src_y, std::uint32_t src_w, std::uint32_t src_h, bool fsr);

// The same for a frame Native+ HDR's pass showed (an HDR10 or scRGB swapchain):
// a blit of the HUD-less copy - the 16-bit chain's values, the game's white at
// 1 - into an image of the swapchain's would not be the frame's picture, which
// that pass tone maps and encodes as PQ or scRGB. So the presenter draws it,
// with the pass that drew the frame (nativeplus::present_hudless), between
// these two: `begin` finds the copy of the frame in `display_va` and gives its
// region for the frame's rectangle (the display buffer's `src_*`) and AMD's
// image to draw into, in COLOR_ATTACHMENT_OPTIMAL; `end`, after that
// rendering, hands the image to AMD and records its prepare. False from
// `begin`: no picture for this frame (nothing to draw, no `end`), presented as
// it is.
struct FramegenHudless {
    VkImage copy = VK_NULL_HANDLE;  // the HUD-less copy, in GENERAL
    VkFormat copy_format = VK_FORMAT_UNDEFINED;
    std::uint32_t copy_w = 0, copy_h = 0;      // its size
    std::uint32_t x = 0, y = 0, w = 0, h = 0;  // its region shown in the frame's rectangle
    VkImage target = VK_NULL_HANDLE;           // AMD's HUD-less picture: the swapchain's format and size
    VkImageView target_view = VK_NULL_HANDLE;
    VkExtent2D extent{};
};
bool framegen_frame_begin(VkCommandBuffer cmd, std::uint64_t display_va, std::uint32_t src_x, std::uint32_t src_y, std::uint32_t src_w,
                          std::uint32_t src_h, FramegenHudless& out);
void framegen_frame_end(VkCommandBuffer cmd);
