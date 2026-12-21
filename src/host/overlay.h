#pragma once

// The host overlay: a 2D layer drawn over the frame the game presented, by the
// code that already owns presentation. It is how the PC port adds what the PS4
// build has no room for - the pointer, the text box that stands in for the
// system on-screen keyboard, and the options screen - without touching a menu
// asset or the dump.
//
// Coordinates are the game's display-buffer pixels, the same space
// host_mouse_state() reports its position in, so a hit test and a drawn
// highlight agree without either knowing the window size.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

// Colours are 0xRRGGBBAA. The window's pump builds a frame's overlay from
// host_overlay_reset() and hands it to the presenter whole with
// host_overlay_commit(); presents in between keep drawing the last one.
void host_overlay_reset();
void host_overlay_commit();
void host_overlay_rect(float x, float y, float w, float h, std::uint32_t rgba);
void host_overlay_tri(float x0, float y0, float x1, float y1, float x2, float y2, std::uint32_t rgba);
// A pointer with its tip at (x, y): a filled arrow with a dark outline, so it
// reads against both a bright menu and a dark one.
void host_overlay_cursor(float x, float y);
// One RGBA picture (straight alpha) the overlay can draw parts of beside its
// text and shapes: the trophies' (core/trophy_art.h). The next present uploads
// it (host_overlay_prepare).
void host_overlay_set_picture(int width, int height, std::vector<std::uint8_t> rgba);
// The part (u0, v0)-(u1, v1) of it over a rectangle, its colours times `rgba`.
// False, and nothing drawn, until it has been uploaded.
bool host_overlay_picture(float x, float y, float w, float h, float u0, float v0, float u1, float v1, std::uint32_t rgba);
// Nothing committed to draw: one atomic load, no lock.
bool host_overlay_empty();

// Presenter side. `init` is safe to call repeatedly; `draw` records into a
// command buffer that is already in dynamic rendering's expected layout and
// leaves the frame beneath it untouched (it loads rather than clears).
// Draws `text` with its top-left at (x, y); `scale` multiplies the atlas cell,
// so 1.0 is 12x24 display pixels a character. Returns the width drawn.
float host_overlay_text(float x, float y, float scale, std::uint32_t rgba, const char* text);
float host_overlay_text_width(float scale, const char* text);

// `queue` and `family` are needed once, to upload the font atlas. `hdr` (Native+ HDR): the
// swapchain is HDR10 (1) or scRGB (2), the overlay drawn encoded for it (shaders/overlay_hdr.frag)
// at host_overlay_set_hdr_white's nits.
bool host_overlay_init(VkDevice device, VkPhysicalDevice phys, VkFormat colour_format, VkQueue queue,
                       std::uint32_t family, int hdr = 0);
void host_overlay_set_hdr_white(float nits);
// Once a present, in its command buffer before any rendering begins: records
// the picture's upload when there is a new one. The frame carries it, so there
// is no submission of its own and no wait for the queue.
void host_overlay_prepare(VkCommandBuffer cmd);
void host_overlay_shutdown(VkDevice device);
// `area`: where the game's picture is in the image (the overlay's display
// coordinates map onto it, as the picture's pixels do). Its own rendering
// over `view` (in COLOR_ATTACHMENT_OPTIMAL), loading what is there.
bool host_overlay_draw(VkDevice device, VkCommandBuffer cmd, VkImage image, VkImageView view, VkExtent2D extent, VkRect2D area,
                       float display_w, float display_h);
// The same draws into a rendering the caller has begun (the presenter's one
// pass over the swapchain image, host/present_pass.h): the vertices drawn, 0
// for none. It sets its own pipeline, viewport and scissor.
std::uint32_t host_overlay_record(VkCommandBuffer cmd, VkRect2D area, float display_w, float display_h);
// Geometry built by the presenter at each present, after the frame it shows
// was taken, drawn over the pump's: `build` calls the primitives above (on the
// presenter's thread they write its own list), while `want` says so. What
// moves with the game's frames (the frame graphs, host/perf_graphs.h) is then
// in step with them: the pump rebuilds every 4 ms, out of step with the
// frames, and a graph built there scrolled by none, one or two samples a
// present.
void host_overlay_set_late(bool (*want)(), void (*build)(float display_w, float display_h));
