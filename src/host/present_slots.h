#pragma once

// The pictures' copies on their way to the screen (host/window.cpp).
//
// The presenting thread copies each frame the game flips into a swapchain
// image and presents that. Where the copy goes into the renderer's stream
// (NVIDIA: present_own_queue_on) it runs behind everything the game has queued
// by then, and with the graphics card behind that is a frame or two away. With
// one copy at a time the next frame was taken only once the last copy had run:
// at 4K on an RTX 3070 Ti Laptop 56 pictures a second reached the screen of the
// 70 the card made, and in a light room 121 of 180 (2026-12-23). So a few
// copies can be under way, each queued right behind its own frame.
//
// What a copy's commands read and the next one's recording rewrites - its
// command buffer and fence, the overlay's vertices, a descriptor set, the view
// of the display image, its timestamps - is kept once per slot. Images written
// and read within one copy (FSR's targets, the HDR menus' layer) are shared by
// all: the copies run in order on one queue, and the first barrier on such an
// image waits for the last copy's use of it.

namespace present_slots {

// The most copies under way, and so the slots each of those objects has.
inline constexpr unsigned kMost = 4;

// The slot of the copy being recorded, and until when: the presenting thread's
// alone, which waits for the slot's last copy before it records the next one.
inline unsigned current = 0;

// Waits until no copy is under way (host/window.cpp): before an image all the
// slots share is destroyed - FSR's targets at another size. Null without a
// window.
inline void (*wait_all)() = nullptr;

// How many copies to have under way: `asked` (BBHOST_PRESENT_COPIES; 0: not
// asked) or as many as there are swapchain images, which is what the display
// lets go of at most, within [1, kMost]. One where the copy waits for its own
// frame alone and not for the game's queue - the presenter's own queue - or
// where what it hands on is one frame's: frame generation's swapchain, an
// acquire waited for on the GPU by the one semaphore there is.
inline constexpr unsigned count(unsigned images, int asked, bool one) {
    if (one) return 1;
    unsigned n = asked > 0 ? static_cast<unsigned>(asked) : images;
    // The menus' vertex buffers are the swapchain images' in number (host/ingame_menu.cpp), two at the least.
    const unsigned most = images < 2 ? 2 : images;
    if (n > most) n = most;
    if (n > kMost) n = kMost;
    return n < 1 ? 1 : n;
}

}  // namespace present_slots
