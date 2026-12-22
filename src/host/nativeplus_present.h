// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ HDR's presenting pass (host/nativeplus.h, shaders/nativeplus/np_output.frag): with an
// HDR swapchain the presenter's one pass (host/present_pass.h) is this instead. The host's overlay
// and the F9/F10 menus are drawn first into a layer of their own (8-bit, premultiplied, the
// swapchain's size); then one triangle over the whole swapchain image shows the game's display
// image - the 16-bit chain's frame - in its rectangle, the HUD's share of its light (the display
// buffer's own image, host/nativeplus.h) at HUD Brightness, puts the layer over everything at Game
// Brightness and encodes HDR10
// (PQ, BT.2020) or scRGB. The picture is filtered linearly where it is magnified (FSR 1 is the
// SDR path's).
#pragma once

#include "host/nativeplus.h"
#include "host/present_pass.h"

#include <vulkan/vulkan.h>

struct SDL_Window;

namespace nativeplus {

// The swapchain format and colour space to ask for, from what the surface offers and the
// settings (hdr_output: HDR10, else scRGB): false when it offers neither (Native+ is then off).
bool pick_surface_format(const VkSurfaceFormatKHR* formats, std::uint32_t n, VkSurfaceFormatKHR& out);

// The layer's format: the overlay's and the menus' pipelines are made for it in HDR.
inline constexpr VkFormat kLayerFormat = VK_FORMAT_R8G8B8A8_UNORM;

// Presenter-owned, for the swapchain (its format, colour space and size); safe to call again.
bool present_init(VkDevice device, VkPhysicalDevice phys, VkFormat swap_format, VkColorSpaceKHR space, VkExtent2D extent);
void present_shutdown(VkDevice device);
bool present_ready();

// Begins a rendering over the layer (cleared): the overlay and the menus are drawn into it with
// the calls the SDR pass makes (host_overlay_record, ingame_menu_record_in_pass).
void present_layer_begin(VkCommandBuffer cmd);
void present_layer_end(VkCommandBuffer cmd);

// The frame: `dst` (a swapchain image, from UNDEFINED) is cleared to black and drawn whole, the
// picture in `shown` from `src` (null: no picture), its HUD at HUD Brightness by `share` (the
// display buffer's, hud_share_for_display; null: the frame as it is), the layer over it when
// `layer` (it has something). Leaves `dst` in PRESENT_SRC_KHR. Call after the presenter's fence
// (the last frame's descriptors are reused).
void present_frame(VkCommandBuffer cmd, VkImage dst, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource* src,
                   const HudShare* share, bool layer);

// Frame generation's HUD-less picture of the frame present_frame just drew (host/framegen.h
// framegen_frame_begin): `src` - the frame's copy from before its HUD, the region of it the frame
// showed - drawn over `dst_view` (an image of the swapchain's format and size, in
// COLOR_ATTACHMENT_OPTIMAL, left there) as present_frame draws the picture, tone mapped and
// encoded alike, black around it, with no HUD looked for and no layer: what differs from the frame
// is then the HUD, the menus and the overlay, which AMD keeps out of its generated frames. In a
// rendering of its own, after the frame's has ended. False: nothing drawn.
bool present_hudless(VkCommandBuffer cmd, VkImageView dst_view, VkExtent2D extent, VkRect2D shown, const PresentSource& src);

// HDR10 metadata for the swapchain (VK_EXT_hdr_metadata, when the device has it): the peak, Game
// Brightness. Called with each new swapchain. AMD's frame generation swapchain takes it through
// AMD's replacement of the call (framegen_set_hdr_metadata).
void present_metadata(VkDevice device, VkSwapchainKHR swapchain);
// Every present: the metadata again once the peak or Game Brightness has moved and then rested
// for half a second - not on each frame of a slider's drag, where a television runs its own tone
// mapping again each time (brightness jumps that look like flicker). The picture itself follows
// the sliders at once.
void present_metadata_follow(VkDevice device, VkSwapchainKHR swapchain);
// Every present, for the log's line each ten seconds: whether the frame had a picture, the HUD
// share it drew with (null: none) and the display copy its flip named (PresentFlip::display_copy,
// 0: not known).
void present_note(bool picture, const HudShare* share, std::uint64_t flip_display_copy);

// The display the window is on: its peak in nits as Windows reports it (DXGI: the Windows HDR
// Calibration app's value once it has run, else the display's EDID) into settings().
void update_display_peak(SDL_Window* window);

}  // namespace nativeplus
