#include "host/window.h"
#include "host/pace_trace.h"
#include "host/plugin_panel.h"
#include "core/host_clock.h"
#include "core/portable.h"

#include "core/config.h"

#include "engine/frame_rate.h"
#include "engine/loading.h"
#include "host/display_lock.h"
#include "host/display_watch.h"
#include "host/present_target.h"
#include "engine/graphics_patch.h"
#include "engine/menu_pointer.h"
#include "engine/mouse_camera_step.h"
#include "engine/option_menu.h"
#include "hle/modules.h"
#include "host/bindings.h"
#include "host/framegen.h"
#include "host/gpu_search.h"
#include "host/options.h"
#include "host/settings.h"
#include "host/overlay.h"
#include "host/plugins.h"
#include "host/perf_graphs.h"
#include "host/perf_meter.h"
#include "host/present_pass.h"
#include "host/present_slots.h"
#include "host/present_turns.h"
#include "host/stage_bars.h"
#include "host/nativeplus.h"
#include "host/nativeplus_present.h"
#include "host/ingame_menu.h"
#include "host/audio.h"
#include "host/foreign_hooks.h"
#include "core/trophies.h"
#include "host/gpu.h"
#include "host/slow_calls.h"
#include "log.h"
#if !defined(_WIN32)
#include <pthread.h>
#include <signal.h>
#include <cerrno>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(BBHOST_HAVE_SDL3)
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>
#if defined(_WIN32)
// VK_EXT_full_screen_exclusive's structure and query (exclusive_policy) are
// Windows' own, in the header that takes <windows.h>'s types.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif
#endif

// The swapchain's extent (width << 32 | height) for host_window_pixels; 0 before one.
static std::atomic<std::uint64_t> g_window_pixels{0};
// Told the window's pixel size when it changes (host_window_on_pixels).
static std::atomic<void (*)(int, int)> g_on_pixels{nullptr};
void note_window_display();  // the window's display's size, for any thread (host_window_display_now)

float sdl_mode_refresh_hz();  // the display mode's rate as SDL reports it (host/display_lock.h: the display lock checks the compositor's cycle against it)

namespace {

std::atomic<bool> g_active{false};
std::mutex g_pad_mu;
PadState g_pad;

// Where the game's picture (dw x dh) goes in a w x h surface: centred, as big
// as fits with its aspect kept - black bars at the sides of a wider display
// (21:9, 32:9) or above and below a taller one. It was stretched over the
// whole window, which on an ultrawide made everything a third wider. The same
// rectangle serves the swapchain (pixels) and the pointer (window units).
struct FitRect {
    float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
};
FitRect fit_picture(float w, float h, float dw, float dh) {
    if (w <= 0.0f || h <= 0.0f || dw <= 0.0f || dh <= 0.0f) return {0.0f, 0.0f, w, h};
    const float s = std::min(w / dw, h / dh);
    const float fw = dw * s, fh = dh * s;
    return {(w - fw) * 0.5f, (h - fh) * 0.5f, fw, fh};
}

// The pointer. Positions arrive in window coordinates and are kept in the
// game's display-buffer pixels, through the picture's rectangle (fit_picture);
// over the bars it is outside the game. The size comes from whatever was last
// presented; before the first present there is nothing to scale by and the
// pointer reads as outside the window.
std::mutex g_mouse_mu;
MouseState g_mouse;
unsigned g_display_w = 0, g_display_h = 0;
std::atomic<bool> g_mouse_visible{true};
std::atomic<bool> g_mouse_relative{false};
std::atomic<bool> g_mouse_relative_applied{false};

// A plugin with controls of its own (plugin API 13, host/plugins.cpp): the
// keys, mouse buttons, wheel and motion it takes from the game while the
// mouse turns the camera, and its own reads of them - the keys as the last pad
// update saw them, and the motion, wheel and presses since it last read.
// Each plugin's take is its own (host_plugin_input_take's owner, "" for the
// plugins that do not name themselves) and the game loses what any of them
// takes: g_take_key and the atomics below are the takes added up.
struct TakeSlot {
    std::vector<std::uint16_t> keys;
    std::uint32_t mouse = 0;
    bool wheel = false, motion = false;
    std::uint32_t pad = 0, axes = 0;  // plugin API 29's pad_take
    bool empty() const { return keys.empty() && !mouse && !wheel && !motion && !pad && !axes; }
};
std::mutex g_take_mu;
std::map<std::string, TakeSlot> g_take_slots;  // under g_take_mu: by owner
bool g_take_key[512] = {};                     // under g_take_mu
// Keys a take left out while it goes on taking others (under g_take_mu): given
// back at once, held or not - Quake's movement keys on a ladder. A key held as
// a take ends altogether stays taken until let go instead.
bool g_take_give_key[512] = {};
std::uint8_t g_plugin_keys[512] = {};          // under g_take_mu
std::atomic<bool> g_take_any_key{false};
std::atomic<std::uint32_t> g_take_buttons{0};
std::atomic<bool> g_take_wheel{false}, g_take_motion{false};
// Plugin API 29: the controller as a plugin reads it (host_plugin_pad), a test's
// taps beside it, the presses latched for the reader, and what it takes.
std::mutex g_ppad_mu;
PluginPad g_ppad;                   // under g_ppad_mu: the controller at the last pad update
PluginPad g_ppad_test;              // under g_ppad_mu: a test's taps at the last pad read
std::uint32_t g_ppad_prev = 0;      // under g_ppad_mu: what was held, for the presses
std::uint32_t g_ppad_pressed = 0;   // under g_ppad_mu: went down since the frame began
std::uint32_t g_ppad_frame = 0;     // under g_ppad_mu: the frame's presses (host_plugin_pad_frame)
std::atomic<std::uint32_t> g_ppad_take_buttons{0}, g_ppad_take_axes{0};  // the owners' takes added up
// Buttons a take left out while it goes on taking others: given back at once
// (g_take_give_key's for the controller), at the next pad update.
std::atomic<std::uint32_t> g_ppad_give{0};
static void ppad_latch_locked() {
    const std::uint32_t held = g_ppad.buttons | g_ppad_test.buttons;
    g_ppad_pressed |= held & ~g_ppad_prev;
    g_ppad_prev = held;
}
// The plugins' reads of the mouse (plugin API 13's input, 29's input_as): each
// reader's presses, motion and wheel since its own last read - "" input's, the
// plugins that do not name themselves - so one reading never takes them from
// another (photo mode's every frame from the Quake plugin's mouse look).
struct PluginReads {
    float dx = 0.0f, dy = 0.0f, wheel = 0.0f;
    std::uint32_t pressed = 0;
};
std::map<std::string, PluginReads> g_plugin_reads = {{"", PluginReads{}}};  // under g_mouse_mu
// BBHOST_IME_TEST: opens the text box once at startup and again on F11.
std::atomic<bool> g_ime_test_reopen{true};

// The options screen's display settings (host/options.h). All can be set
// before the presenter exists, so they are wishes the swapchain reads, not
// calls into it.
// Window mode (host_window_set_mode): 0 windowed, 1 borderless, 2 fullscreen,
// and the size Fullscreen's display mode is to be nearest.
std::atomic<int> g_want_mode{0};
std::atomic<int> g_mode_w{0}, g_mode_h{0};
// Stay borderless: Borderless never made exclusive (exclusive_policy).
std::atomic<bool> g_want_stay_borderless{false};
std::atomic<bool> g_want_vsync{true};
// When a rebuild was last asked for by a setting - V-Sync, frame generation
// (host_window_recreate_swapchain) - (host_clock_monotonic_ns): it waits until
// the settings have stood kRebuildSettleNs, so clicking through Off, On and
// Variable rebuilds once. Each rebuild with frame generation on ends AMD's
// swapchain and makes another, 150-190 ms of no frames; one made 16 frames
// after the last failed, our own after it too, and the presenter went on to
// acquire from no swapchain - a crash in the driver, then the GPU lost (Kyo,
// 2026-12-18, flipping V-Sync to make it crash). And AMD's swapchain is not
// ended before it has presented kFgMinPresents frames (framegen_presents), up
// to kFgMinPresentsNs after the ask: ended a frame or two after its making,
// twice, AMD's destroy never came back.
std::atomic<std::uint64_t> g_rebuild_asked_ns{0};
constexpr std::uint64_t kRebuildSettleNs = 400'000'000ull, kFgMinPresentsNs = 2'000'000'000ull;
constexpr std::uint64_t kFgMinPresents = 10;
// When the presenting thread last finished a present, and how many it has
// finished: with V-Sync on that instant is a display vblank, which is the
// phase the flip clock steers towards.
std::atomic<std::uint64_t> g_present_last_ns{0}, g_present_serial{0};
std::atomic<bool> g_swap_dirty{false};
// The presenting thread's id (host_thread_id), for the focus lines to ask the
// slow-call registry what it is in (presenter_in_call); 0 before it runs.
std::atomic<std::uint32_t> g_present_tid{0};

// Text entry state (host_text_entry_*). SDL text input is toggled from the
// pump (main thread) when `want` changes.
std::mutex g_text_mu;
// Plugin banners (host_message_show): the text and when it stops showing.
std::mutex g_banner_mu;
std::string g_banner_text;                                  // under g_banner_mu
std::chrono::steady_clock::time_point g_banner_until;       // under g_banner_mu
// A plugin's placed line (host_text_show), under g_banner_mu.
struct PlacedText {
    std::string text;
    std::chrono::steady_clock::time_point until;
    float x = 0.0f, y = 0.0f, scale = 1.0f;
    std::uint32_t align = 0;
} g_placed;
bool g_text_want = false, g_text_on = false, g_text_hidden = false;
int g_text_result = 0;
// The key that ended the text entry (Return or Escape), kept from the pad
// until it is let go: still held when the entry closed, it read as the menu's
// confirm (or Options) and the game opened the name entry again at once.
std::atomic<int> g_text_end_key{-1};
// The same for a controller's button (an SDL_GamepadButton), when one ended it.
std::atomic<int> g_text_end_button{-1};
TextEntry g_entry;  // the text and what the box takes (host/text_entry.h)
std::string g_text_label = "Enter name";  // what the box over the game asks for


#if defined(BBHOST_HAVE_SDL3)

SDL_Window* g_window = nullptr;

// When the pointer last moved or clicked. DS3's CSMouseMan hides the cursor
// after five seconds without either (its +0x08, 5.0f), so a player who has
// gone back to the pad does not have an arrow parked over the menu.
std::chrono::steady_clock::time_point g_mouse_last_motion = std::chrono::steady_clock::now();

// The swapchain's size (pixels), set when it is made. The picture's rectangle
// is fitted in it, and the window shows it scaled to the window's own size -
// which is what a driver does with a swapchain the window has outgrown before
// it is rebuilt - so the pointer goes window -> swapchain -> picture, and lands
// where the picture is drawn even in the frames before a rebuild.
std::atomic<std::uint32_t> g_swap_w{0}, g_swap_h{0};
float g_mouse_win_x = 0.0f, g_mouse_win_y = 0.0f;  // under g_mouse_mu: the last position in window units
int g_mouse_win_w = 0, g_mouse_win_h = 0;          // and the window's size then

void mouse_moved_locked(float win_x, float win_y) {
    int ww = 0, wh = 0;
    SDL_GetWindowSize(g_window, &ww, &wh);
    g_mouse_win_x = win_x;
    g_mouse_win_y = win_y;
    g_mouse_win_w = ww;
    g_mouse_win_h = wh;
    if (ww <= 0 || wh <= 0 || !g_display_w || !g_display_h) {
        g_mouse.in_window = false;
        return;
    }
    const std::uint32_t sw = g_swap_w.load(std::memory_order_relaxed), sh = g_swap_h.load(std::memory_order_relaxed);
    const float fw = sw ? static_cast<float>(sw) : static_cast<float>(ww), fh = sh ? static_cast<float>(sh) : static_cast<float>(wh);
    const float px = win_x * fw / static_cast<float>(ww), py = win_y * fh / static_cast<float>(wh);
    const FitRect r = fit_picture(fw, fh, static_cast<float>(g_display_w), static_cast<float>(g_display_h));
    g_mouse.x = (px - r.x) * static_cast<float>(g_display_w) / r.w;
    g_mouse.y = (py - r.y) * static_cast<float>(g_display_h) / r.h;
    g_mouse.in_window = g_mouse.x >= 0.0f && g_mouse.y >= 0.0f && g_mouse.x < static_cast<float>(g_display_w) &&
                        g_mouse.y < static_cast<float>(g_display_h);
    g_mouse.moved = true;
    g_mouse_last_motion = std::chrono::steady_clock::now();
}

std::uint32_t mouse_bit(std::uint8_t sdl_button) {
    switch (sdl_button) {
        case SDL_BUTTON_LEFT: return 1u;
        case SDL_BUTTON_RIGHT: return 2u;
        case SDL_BUTTON_MIDDLE: return 4u;
        case SDL_BUTTON_X1: return 8u;
        case SDL_BUTTON_X2: return 16u;
        default: return 0u;
    }
}

// Every controller plugged in, at start or later, read together - as DS3
// reads any pad - so the one in the player's hands works whichever it is and
// unplugging one leaves the rest. Opened and read on the pump thread; the
// mutex is for rumble, which the game's pad thread asks for.
std::vector<SDL_Gamepad*> g_pads;
std::mutex g_pads_mu;
bool pads_ignored() {
    static const bool no_pad = [] {
        const char* e = std::getenv("BBHOST_NO_GAMEPAD");
        return e && e[0] == '1';
    }();
    return no_pad;
}
// BBHOST_GAMEPAD_MATCH=vvvv:pppp (USB vendor:product, hex): only that pad is
// opened - a scripted run's virtual pad, not the controller on the desk.
bool pad_matches(SDL_JoystickID id) {
    static const char* want = std::getenv("BBHOST_GAMEPAD_MATCH");
    if (!want || !*want) return true;
    char have[16];
    std::snprintf(have, sizeof(have), "%04x:%04x", SDL_GetGamepadVendorForID(id), SDL_GetGamepadProductForID(id));
    return std::strcmp(have, want) == 0;
}
// The Deck's own controls, opened raw while bbhost was not started by Steam:
// Steam's desktop layout is then live as well and turns the same buttons into
// Return, Escape and Space (A, B, Y), the arrow keys and mouse clicks, so a
// press does two things - menus open and close under the player (the first
// Deck run's "inputs flood"). Started from Steam, the game gets Steam's own
// layout and SDL is handed Steam's virtual pad alone (Steam sets
// SDL_GAMECONTROLLER_IGNORE_DEVICES), so none of this happens.
bool g_deck_outside_steam = false;
std::chrono::steady_clock::time_point g_last_pad_press;
bool steam_running() {
#if defined(__linux__)
    const char* home = std::getenv("HOME");
    if (!home) return false;
    FILE* f = std::fopen((std::string(home) + "/.steam/steam.pid").c_str(), "r");
    if (!f) return false;
    long pid = 0;
    const bool read = std::fscanf(f, "%ld", &pid) == 1;
    std::fclose(f);
    return read && pid > 0 && (kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM);
#else
    return false;
#endif
}
void note_deck_outside_steam(SDL_Gamepad* g) {
    const char* launched = std::getenv("SteamGameId");
    if (SDL_GetGamepadVendor(g) != 0x28de || SDL_GetGamepadProduct(g) != 0x1205 || (launched && *launched) || !steam_running()) return;
    g_deck_outside_steam = true;
    host_log("input: the Deck's controls outside Steam - Steam's desktop layout also sends keys and clicks for them, so each "
             "press does two things; start bbhost from Steam (Add a Non-Steam Game), in Game Mode or Desktop Mode");
}
// A key or click right behind a pad press on such a Deck is the desktop
// layout's twin of it: say so on screen, at most every half minute.
void warn_deck_double_input() {
    if (!g_deck_outside_steam) return;
    static std::chrono::steady_clock::time_point said;
    const auto now = std::chrono::steady_clock::now();
    if (now - g_last_pad_press > std::chrono::milliseconds(200) || (said.time_since_epoch().count() && now - said < std::chrono::seconds(30))) return;
    said = now;
    host_message_show("Start bbhost from Steam: outside it, Deck buttons also send keys", 8.0f);
}

void pad_open(SDL_JoystickID id) {
    if (pads_ignored() || !pad_matches(id)) return;
    std::lock_guard<std::mutex> lock(g_pads_mu);
    for (SDL_Gamepad* g : g_pads) {
        if (SDL_GetGamepadID(g) == id) return;
    }
    if (SDL_Gamepad* g = SDL_OpenGamepad(id)) {
        g_pads.push_back(g);
        const char* path = SDL_GetGamepadPath(g);
        host_log("gamepad: %s connected (id %u, %s; %zu in all)", SDL_GetGamepadName(g), static_cast<unsigned>(id),
                 path ? path : "no path", g_pads.size());
        note_deck_outside_steam(g);
    }
}
void pad_close(SDL_JoystickID id) {
    std::lock_guard<std::mutex> lock(g_pads_mu);
    for (auto it = g_pads.begin(); it != g_pads.end(); ++it) {
        if (SDL_GetGamepadID(*it) == id) {
            host_log("gamepad: %s disconnected (id %u)", SDL_GetGamepadName(*it), static_cast<unsigned>(id));
            SDL_CloseGamepad(*it);
            g_pads.erase(it);
            return;
        }
    }
}

// Which device the player last used, the way DS3 switches its prompts and
// pointer: the latest real input decides - a key, a click, the wheel or the
// mouse moving for the keyboard and mouse; a button, or a stick or trigger
// pushed past its dead zone, for a controller. A pad that is merely plugged in
// changes nothing.
std::atomic<int> g_input_device{0};  // InputDevice
std::atomic<std::uint64_t> g_input_serial{0};
std::int64_t input_ms() {  // since the start
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
}
std::atomic<std::int64_t> g_pad_used_ms{kPadNeverUsed};  // input_ms at the pad's last input (pad_in_hand)
void note_input(InputDevice d) {
    if (d == InputDevice::Pad) g_pad_used_ms.store(input_ms(), std::memory_order_relaxed);
    if (g_input_device.exchange(static_cast<int>(d), std::memory_order_relaxed) != static_cast<int>(d)) {
        g_input_serial.fetch_add(1, std::memory_order_relaxed);
        host_log("input: %s", d == InputDevice::Pad ? "controller" : "keyboard and mouse");
    }
}

// ---- Vulkan presenter ------------------------------------------------------
struct Presenter {
    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;          // the renderer's: under host_gpu_lock
    VkQueue present_queue = VK_NULL_HANDLE;  // this thread's own, when the device has one
    void* fg_queues[3] = {};                 // frame generation's three (host/gpu.h), null without them
    std::uint32_t family = 0;
    std::uint32_t fg_async_family = 0;  // fg_queues[2]'s (host/gpu.h)
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    // Native+ HDR (host/nativeplus.h): an HDR10 or scRGB swapchain, presented by its own pass
    // (host/nativeplus_present.h); the overlay and the menus draw into its layer.
    VkColorSpaceKHR space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    bool hdr = false;
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;  // for the overlay's dynamic rendering, and FSR's RCAS when `storage`
    bool storage = false;            // the swapchain images take storage writes (host/fsr.cpp writes them directly)
    VkCommandPool pool = VK_NULL_HANDLE;
    // A command buffer and a fence for each picture whose copy can be under
    // way (host/present_slots.h); `cmd` and `fence` are the ones of the slot
    // being recorded.
    VkCommandBuffer cmds[present_slots::kMost] = {};
    VkFence fences[present_slots::kMost] = {};
    unsigned under_way[present_slots::kMost] = {}, n_under_way = 0;  // the slots handed in and not seen done, oldest first
    unsigned last_slot = 0;                                          // the last one handed in
    bool copy_own = false;                                           // this picture's copy goes on the presenter's own queue (present_slot_begin)
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    VkSemaphore render_sem = VK_NULL_HANDLE;
    // One "rendered" semaphore per swapchain image: a present holds its
    // semaphore past the submit that signalled it, until that image is
    // acquired again, so one shared semaphore was signalled while a present
    // might still hold it (the validation layer said so every frame).
    std::vector<VkSemaphore> render_sems;
    VkFence fence = VK_NULL_HANDLE;
    // Signalled by the acquire instead of acquire_sem (BBHOST_PRESENT_ACQUIRE_FENCE):
    // one a slot, `acquire_fence` the one of the slot being recorded.
    VkFence acquire_fences[present_slots::kMost] = {};
    VkFence acquire_fence = VK_NULL_HANDLE;
    std::vector<VkFence> left_fences;  // the display's still, for images it was not waited for any longer
    // An image acquired and not copied into: the display had not let go of it
    // when it was asked for between two presents (present_copy, try_only).
    bool in_hand = false;
    std::uint32_t in_hand_idx = 0;
    unsigned in_hand_slot = 0;
    bool card_wait = false;           // the card can wait for a late image (present_card_may_wait)
    std::uint32_t least_images = 2;   // the surface's least, as the swapchain was made
    std::uint64_t last_ticket = 0;    // the last copy's, in the renderer's stream (host_gpu_submit_presenter)
    std::uint64_t kept_ticket = 0;    // the last one's that was handed in while the display had its image
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    bool latest_ready = false;  // the device has FIFO_LATEST_READY enabled (gpu.cpp)
    // VK_GOOGLE_display_timing on (gpu.cpp: gamescope's WSI layer offers it): the display lock's refresh cycle and the
    // times the compositor showed our presents (host/display_lock.h).
    bool display_timing = false;
    PFN_vkGetRefreshCycleDurationGOOGLE refresh_cycle = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE past_timing = nullptr;
    // The device has VK_EXT_full_screen_exclusive on (gpu.cpp, Windows): the
    // swapchain can say whether the driver may make the window exclusive
    // fullscreen (exclusive_policy).
    bool full_screen_exclusive = false;
#if defined(_WIN32)
    PFN_vkGetPhysicalDeviceSurfacePresentModes2EXT present_modes2 = nullptr;  // that extension's mode query
#endif
    bool gpu_wait = false;      // sleep on the frame's fence before presenting (present_gpu_wait_default)
    std::uint64_t present_value = 0;  // the last own-queue copy's value on host_gpu_present_timeline()
    std::mutex mu;
    bool ok = false;
    std::uint64_t frames = 0;
};
Presenter g_vk;

// ---- The display lock (host/display_lock.h) ---------------------------------
// The flip clock on the screen's own refreshes where the compositor reports
// them (VK_GOOGLE_display_timing), and, where the frame cap is the refresh
// rate over 2, 3 or 4, each frame presented with the time of its slot.
// BBHOST_DISPLAY_LOCK=0: off (today's path everywhere).
const bool g_dlock_wanted = [] {
    const char* e = std::getenv("BBHOST_DISPLAY_LOCK");
    return !(e && e[0] == '0');
}();
struct DisplayLockState {
    display_lock::PeriodFit fit;
    display_lock::LeadSteer steer;
    present_target::Chooser chooser;
    struct Sent {
        std::uint32_t id;
        std::int64_t slot;
        bool full_lead = false;  // presented with the steer's target lead or more (a late one then counts toward the margin)
    };
    std::deque<Sent> sent;          // presents with a slot, waiting for the time they were shown
    std::uint32_t next_id = 1;      // the presents' ids (VkPresentTimeGOOGLE)
    std::int64_t cycle = 0;         // the compositor's refresh cycle as last asked (ns), 0 none
    bool backed = false;            // that cycle is the display's (display_lock::cycle_backed)
    std::uint64_t asked_at = 0;     // presents when the cycle was last asked
    int n = 0;                      // refreshes a frame while frames go to slots, 0 while not
    std::uint64_t on_slot = 0, late = 0, moved = 0, slotted = 0, timed = 0;
    std::uint64_t late_presents = 0;  // presented too late for their slots (the slots went on from them)
    bool loading = false;             // a loading screen was up at the last read of the shown times
    std::chrono::steady_clock::time_point logged{};
    std::string state;              // what the last line said (a change is said at once)
};
DisplayLockState g_dl;                            // the presenting thread's
std::atomic<std::int64_t> g_dl_period_ns{0};      // the flip clock's period while the lock has one (host_window_refresh_hz)
std::atomic<std::int64_t> g_dl_steer_ns{0};       // the steer's ask, the flip clock takes it a tick at a time
std::atomic<int> g_dl_refreshes{0};               // n while frames go to slots (the frame cap's grid stands aside)

std::int64_t dl_now_ns() {
    return static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// A swapchain was made: the slots start again, and the cycle is asked again.
void display_lock_swapchain() {
    g_dl.sent.clear();
    g_dl.chooser.restart();
    g_dl.asked_at = 0;
    g_dl.cycle = 0;
    g_dl.backed = false;
    g_dl_refreshes.store(0, std::memory_order_relaxed);
}

// The compositor's refresh cycle, asked every 120 presents (gamescope's layer
// answers its own 16.67 ms until the compositor has said one).
void display_lock_ask_cycle() {
    if (!g_vk.display_timing || !g_dlock_wanted) return;
    if (g_dl.asked_at && g_vk.frames - g_dl.asked_at < 120) return;
    g_dl.asked_at = g_vk.frames ? g_vk.frames : 1;
    VkRefreshCycleDurationGOOGLE rc{};
    if (g_vk.refresh_cycle(g_vk.device, g_vk.swapchain, &rc) != VK_SUCCESS) return;
    const auto cycle = static_cast<std::int64_t>(rc.refreshDuration);
    const bool backed = display_lock::cycle_backed(cycle, sdl_mode_refresh_hz());
    if (cycle != g_dl.cycle) {
        g_dl.cycle = cycle;
        g_dl.fit.reset(cycle);
        g_dl.steer.reset();
        g_dl.chooser.restart();
        g_dl.sent.clear();
    }
    g_dl.backed = backed;
    if (!backed) g_dl_period_ns.store(0, std::memory_order_relaxed);
}

// The refreshes a frame takes where this present goes to a slot; 0: as today.
int display_lock_refreshes() {
    if (!g_vk.display_timing || !g_dlock_wanted || !g_dl.backed) return 0;
    if (!(g_vk.mode == VK_PRESENT_MODE_FIFO_KHR || g_vk.mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR) || framegen_active()) return 0;
    const int pace = hle_video_game_pace();
    if (pace <= 0 || pace > 60) return 0;
    return display_lock::frame_refreshes(g_dl.fit.period(), pace);
}

// The times the compositor showed our presents: the period's fit, the slots'
// grid, each slotted frame on its slot or late.
void display_lock_read_times() {
    if (!g_vk.display_timing || !g_dlock_wanted || !g_dl.cycle) return;
    // A loading screen's late frames are the load's: the margin starts again in play.
    const bool loading = loading_screen_up();
    if (g_dl.loading && !loading) g_dl.steer.clear_margin();
    g_dl.loading = loading;
    std::uint32_t count = 0;
    if (g_vk.past_timing(g_vk.device, g_vk.swapchain, &count, nullptr) != VK_SUCCESS || !count) return;
    VkPastPresentationTimingGOOGLE t[32];
    count = std::min<std::uint32_t>(count, 32);
    if (g_vk.past_timing(g_vk.device, g_vk.swapchain, &count, t) < 0) return;
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto actual = static_cast<std::int64_t>(t[i].actualPresentTime);
        if (actual <= 0) continue;
        ++g_dl.timed;
        g_dl.fit.add(actual);
        g_dl.chooser.grid(actual, g_dl.fit.period());
        while (!g_dl.sent.empty() && g_dl.sent.front().id < t[i].presentID) g_dl.sent.pop_front();  // never shown (replaced)
        if (!g_dl.sent.empty() && g_dl.sent.front().id == t[i].presentID) {
            switch (g_dl.chooser.shown(t[i].presentID, g_dl.sent.front().slot, actual)) {
                case present_target::Shown::kOnSlot: ++g_dl.on_slot; break;
                // Only a frame that had the target's lead, out of a loading screen, counts toward the margin: one
                // presented late (behind a held-up present) came late for that, and a load's frames for the load.
                case present_target::Shown::kLate: ++g_dl.late, g_dl.steer.late(g_dl.sent.front().full_lead && !loading ? 1 : 0); break;
                case present_target::Shown::kMoved:
                    ++g_dl.late, ++g_dl.moved, g_dl.steer.late(g_dl.sent.front().full_lead && !loading ? 1 : 0);
                    break;
            }
            g_dl.sent.pop_front();
        }
    }
    if (g_dl.backed) g_dl_period_ns.store(g_dl.fit.period(), std::memory_order_relaxed);
}

// Once every 10 s, and at once when the state changes: what the lock does.
void display_lock_report(int n) {
    std::string st;
    if (!g_dlock_wanted) {
        st = "off (BBHOST_DISPLAY_LOCK=0)";
    } else if (!g_vk.display_timing) {
        st = "off: the compositor gives no presentation times (no VK_GOOGLE_display_timing)";
    } else if (!g_dl.backed) {
        st = "off: the compositor's refresh cycle is not the display mode's";
    } else if (!n) {
        st = "the flip clock at the screen's rate; frames as they come (the frame cap is no whole number of refreshes, or uncapped)";
    } else {
        st = "the flip clock at the screen's rate and phase, " + std::to_string(n) + " refreshes a frame on slots";
    }
    const auto now = std::chrono::steady_clock::now();
    if (st == g_dl.state && now - g_dl.logged < std::chrono::seconds(10)) return;
    const bool changed = st != g_dl.state;
    g_dl.state = st;
    g_dl.logged = now;
    if (changed) {
        host_log("display lock: %s (cycle %lld ns, display mode %.3f Hz)", st.c_str(), static_cast<long long>(g_dl.cycle),
                 static_cast<double>(sdl_mode_refresh_hz()));
    } else if (g_dl.backed) {
        host_log("display lock: period %lld ns (fitted on %s), %llu frames on slots: %llu on their slot, %llu late, %llu presented too "
                 "late for theirs, the slots moved %llu times; the frames' lead %.2f ms (low) against %.2f (the late frames' margin %.2f), "
                 "the flip clock steered %+.3f ms to go",
                 static_cast<long long>(g_dl.fit.period()), g_dl.fit.valid() ? "the shown times" : "nothing yet: the compositor's cycle",
                 static_cast<unsigned long long>(g_dl.slotted), static_cast<unsigned long long>(g_dl.on_slot),
                 static_cast<unsigned long long>(g_dl.late), static_cast<unsigned long long>(g_dl.late_presents),
                 static_cast<unsigned long long>(g_dl.moved), static_cast<double>(g_dl.steer.low()) / 1e6,
                 static_cast<double>(g_dl.steer.target()) / 1e6, static_cast<double>(g_dl.steer.margin()) / 1e6,
                 static_cast<double>(g_dl_steer_ns.load(std::memory_order_relaxed)) / 1e6);
    }
}

// ---- How a frame reaches the display, and the switches back ----------------
// BBHOST_PRESENT_LEGACY=1 puts every one of these back as it was before them,
// for an A/B run with one variable - showing frames on arrival too
// (BBHOST_PRESENT_ON_ARRIVAL, hle/video.cpp). A switch set on its own wins.
bool present_legacy() {
    static const bool legacy = [] {
        const char* e = std::getenv("BBHOST_PRESENT_LEGACY");
        return e && e[0] == '1';
    }();
    return legacy;
}
// A switch that is on unless set to 0 (or BBHOST_PRESENT_LEGACY=1).
bool present_env_off(const char* name) {
    const char* e = std::getenv(name);
    return e ? e[0] == '0' : present_legacy();
}
// BBHOST_PRESENT_PASS=0: the frame is blitted (vkCmdBlitImage, after a clear
// of the whole image when it has bars) and anything over it - the FPS counter,
// the pointer, F10's screen, the F9 menu - goes in a second rendering that
// loads the image back. By default it is one rendering: the picture drawn by a
// sampling triangle, the overlay and the menu in the same pass, the bars the
// pass's clear (host/present_pass.h). A magnified picture keeps FSR's passes.
const bool g_present_pass = !present_env_off("BBHOST_PRESENT_PASS");
// BBHOST_PRESENT_ACQUIRE_FENCE=0: the acquire signals a semaphore that the
// blit's submission waits on, on the renderer's queue. A wait on a queue holds
// everything queued behind it - the game's next submissions included - until
// the display gives the image back, which on a FIFO swapchain with frames
// queued is the next vblank. By default the acquire signals a fence the
// presenting thread waits for, so only this thread waits for the display - and
// the queue where an image is later than that (BBHOST_PRESENT_CARD_WAIT, below).
const bool g_acquire_fence = !present_env_off("BBHOST_PRESENT_ACQUIRE_FENCE");
// BBHOST_PRESENT_OWN_QUEUE=0: the presenter's copy of a frame goes into the
// renderer's stream, behind everything the game has queued by then. By
// default (a second queue, the timeline, the acquire's fence) it goes on the
// presenter's own queue and waits there only for its frame's submissions.
// Behind the game's next frames, a present in the world slept ~4.6 ms for
// them and then spent a refresh in the driver's present: two refreshes of a
// 180 Hz display a present, ~94 frames shown a second of the ~187 the game
// made (Kyo's log, 2026-10-14).
const bool g_present_own_queue = !present_env_off("BBHOST_PRESENT_OWN_QUEUE");
// On NVIDIA too, since the copy waits for its frame's submissions to be in the
// driver's queue (host_gpu_wait_work_submitted) before it is submitted and
// presented. A friend's RTX 5080 (Windows driver 617.14) had hung at the title
// in five runs of five with it: the presenter in the driver's present - which
// waits for the frame there - holding the driver's own lock, the submission
// thread queued on that lock with the very submission the copy waited for on
// the GPU, and every other thread, the window's included, behind them
// (2026-10-14). Carried in the renderer's stream instead, the copy waited
// behind the game's next frames: an RTX 2060 at ~58 fps in the world (V-Sync,
// MAILBOX) slept ~25 ms for each acquired image and showed ~23 frames a second,
// 558 dropped in a minute ("stuttering like crazy", 2026-10-14).
// BBHOST_PRESENT_OWN_QUEUE=0: in the renderer's stream.
//
// Except on NVIDIA, where the renderer's stream keeps carrying it unless
// BBHOST_PRESENT_OWN_QUEUE=1: work on a second queue costs the game some of
// its frames there - on an RTX 3070 Ti Laptop (Windows) 29% at the title
// (591-603 flips/s against 873-875 in the stream) and 4% in the world on
// 2026-10-17, 1-2% in the world on 2026-12-23. That was judged by the frames
// made, and the stream's way lost some of them again on the way to the screen:
// with one copy under way at a time the RTX 2060's stutter was still there
// (host/present_slots.h: a fifth of the frames at 4K on that laptop, a third
// in a light room). So in the stream several copies are under way
// (present_copies). Known once the device is made; 0 (not yet) is not
// remembered.
bool present_own_queue_on() {
    static int on = -1;
    if (on >= 0) return on != 0;
    if (!g_present_own_queue) return false;
    const std::uint32_t vendor = host_gpu_vendor_id();
    if (!vendor) return true;
    const char* e = std::getenv("BBHOST_PRESENT_OWN_QUEUE");
    on = (e && e[0] == '1') || vendor != 0x10de ? 1 : 0;
    return on != 0;
}
// BBHOST_PRESENT_SUBMIT=1: before its blit the presenter submits whatever the
// renderer is recording, as it did on every frame. The frame it shows is
// normally submitted already (the command processor submits each job before
// it queues the flip), and what it cut short was the next frame's recording:
// its render pass closed, and one more submission a frame. By default it
// submits only when the flip's frame is still in the recording.
const bool g_present_submit_always = [] {
    const char* e = std::getenv("BBHOST_PRESENT_SUBMIT");
    return e ? e[0] == '1' : present_legacy();
}();
// BBHOST_PRESENT_GPU_WAIT=1 or 0: whether the presenting thread sleeps on the
// blit's fence before vkQueuePresentKHR. AMD's Windows driver polls inside the
// present until the frame's GPU work is done (Kyo's trace of his fork: the
// present thread at 97% of a core, mostly that poll - on an APU, power the GPU
// could have had), and showing frames as they arrive (video.cpp) makes that
// the whole of the frame's GPU time; asleep first, the driver's wait finds the
// frame done, and the present waits on the same frame either way. So it is on
// for AMD's own driver (vk_start). Elsewhere the present does not poll, and a
// wait there would only queue the next frame's copy later.
bool present_gpu_wait_default(VkDriverId driver) {
    const char* e = std::getenv("BBHOST_PRESENT_GPU_WAIT");
    if (e) return e[0] == '1';
    return !present_legacy() && driver == VK_DRIVER_ID_AMD_PROPRIETARY;
}

// Whether the picture is the game's 16:9 stage alone, black around it, on a display of another
// shape (host/stage_bars.h): no scene drawn, nor a menu's layer that reaches the screen's edges.
bool stage_only_now() {
    static StageBars bars;
    static int logged = 0;
    const bool was = bars.black;
    const std::uint64_t now = hle_video_flip_count();
    const bool black = bars.update(now, engine_scene_view_flip(), hle_menu_cover_flip());
    if (black != was && logged < 40) {
        ++logged;
        host_log("present: flip %llu: %s", static_cast<unsigned long long>(now),
                 black ? "neither a scene nor a menu reaches the edges: the 16:9 stage alone, black around it" : "the whole picture");
    }
    return black;
}

// Whether an overlay that draws inside the present (host_foreign_hooks_present_overlay) is in
// the process. Asked every two seconds: RivaTuner injects late (its injection delay, 15 s on
// the #181 report's machine), after the swapchain is made. BBHOST_PRESENT_OVERLAY_WAIT=0: never.
bool present_overlay_hooked() {
    static const bool off = present_env_off("BBHOST_PRESENT_OVERLAY_WAIT");
    if (off) return false;
    static std::chrono::steady_clock::time_point next{};
    static bool hooked = false;
    const auto now = std::chrono::steady_clock::now();
    if (now < next) return hooked;
    next = now + std::chrono::seconds(2);
    const std::string which = host_foreign_hooks_present_overlay();
    if (!which.empty() != hooked) {
        hooked = !which.empty();
        host_log("present: %s", hooked ? ("an overlay draws inside the present (" + which + "): the frame's copy is kept ahead of its draw").c_str()
                                        : "no overlay draws inside the present now");
    }
    return hooked;
}

// BBHOST_PRESENT_GAME_QUEUE=1: the present goes on the renderer's queue, behind
// the copy in its stream, as on a device with one queue - the way most Vulkan
// games present. One queue less for the driver to switch to, and an overlay's
// draw inside the present comes behind the copy by itself; but the present can
// block, and it holds the queue's lock from the game's next submissions while
// it does. Not with frame generation's swapchain, which has its queues.
bool present_on_game_queue() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_PRESENT_GAME_QUEUE");
        return e && e[0] == '1';
    }();
    return on && !framegen_active();
}

// Whether a frame's copy goes on the presenter's own queue: where the device
// has a second one (NVIDIA's Windows and Linux drivers offer 16, AMD's Windows
// driver 8 on a Radeon 8060S but one on the RX 500 cards, Mesa's drivers one)
// by default (present_own_queue_on).
bool present_copy_on_own_queue() {
    if (!g_vk.present_queue || !host_gpu_timeline() || !host_gpu_present_timeline() || present_on_game_queue()) return false;
    return present_own_queue_on();
}

// Whether an overlay's draw inside the present could pass a copy in the
// renderer's stream: it is submitted on the present's queue, and GPU-bound the
// copy landed after it and covered it - RivaTuner's counters flickered or were
// gone in the world on NVIDIA (issue #181). Such a picture is presented once
// its copy has run: held until then (host/present_turns.h), and where pictures
// are not held the presenting thread sleeps on the copy, one frame at a time -
// frames were lost to that with the card full.
bool present_overlay_could_pass() {
    return g_vk.present_queue && !present_on_game_queue() && present_overlay_hooked();
}

// How many frames' copies may be under way (host/present_slots.h):
// BBHOST_PRESENT_COPIES=<n> (1: one at a time, as before 2026-12-23), else as
// many as the swapchain has images where the copy goes into the renderer's
// stream, and one where it waits for its own frame alone.
unsigned present_copies(bool own_queue) {
    static const int asked = [] {
        const char* e = std::getenv("BBHOST_PRESENT_COPIES");
        return e ? std::atoi(e) : present_legacy() ? 1 : 0;
    }();
    const bool by_fence = g_acquire_fence && g_vk.acquire_fence;
    return present_slots::count(static_cast<unsigned>(g_vk.images.size()), asked,
                                framegen_active() || !by_fence || own_queue);
}

// The newest frame the game has flipped and the presenting thread has not taken.
struct PendingPresent {
    bool has = false;
    int buffer = 0;
    std::uint64_t va = 0;
    unsigned w = 0, h = 0;
    PresentFlip flip;
};
std::mutex g_present_mu;
std::condition_variable g_present_cv;  // the presenting thread's: a frame flipped, a held picture's copy run, the end
PendingPresent g_present_next;
std::atomic<bool> g_present_quit{false};  // written under g_present_mu

// Which step of a present this thread is on, for the hang watchdog: a present
// that never comes back stops the flips, and everything behind them.
std::atomic<const char*> g_present_step{"idle"};
std::atomic<std::uint64_t> g_present_step_ns{0};
void present_step(const char* what) {
    g_present_step_ns.store(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()),
                            std::memory_order_relaxed);
    g_present_step.store(what, std::memory_order_relaxed);
}

// ---- A picture's copy now and its present later (host/present_turns.h) -------
//
// BBHOST_PRESENT_LATER=0: every picture presented right after its copy is
// handed in, and a frame above 60 a second handed over once the GPU has run it,
// as before 2026-12-23; =2 (tests): every picture held until its copy has run.
const int g_present_later = [] {
    const char* e = std::getenv("BBHOST_PRESENT_LATER");
    return e ? std::atoi(e) : present_legacy() ? 0 : 1;
}();

// A picture on its way: what its present needs of its copy.
struct Picture {
    std::uint32_t idx = 0;  // the swapchain image
    unsigned slot = 0;      // the copy's (host/present_slots.h)
    VkSemaphore rendered = VK_NULL_HANDLE;  // what the copy signals and the present waits for
    std::uint64_t ticket = 0;  // the copy's in the renderer's stream; 0: it went another way
    bool own_queue = false;    // the copy went on the presenter's own queue
    bool fresh = false;        // a frame not shown before
    bool later = false;        // held until its copy has run
    PresentFlip flip;
    std::chrono::steady_clock::time_point t_enter, t_acquired, t_flushed, t_locked, t_recorded, t_submitted;
};

// The pictures held, oldest first. The presenting thread's.
struct HeldPictures {
    Picture p[present_slots::kMost];
    unsigned n = 0;
    unsigned most = 1;     // (present_turns::most_held)
    bool on = false;       // pictures can be held: the copies go into the renderer's stream, more than one at a time
    bool copying = false;  // a copy is being made: no other from inside it
    bool showing = false;  // one more, taken out of `p`, is at its present: the pacer may keep it a moment (present_rest_until)
};
HeldPictures g_held;
// The same for the thread that queues the flips (host_present_behind_frames).
std::atomic<bool> g_copies_ahead{false};

// Who waits for the display, this program or the graphics card (host/display_watch.h). Under g_present_mu.
display_watch::Watch g_watch;

// BBHOST_TEST_PRESENT_STARVE=1 (tests): a display that hands an image back only
// once the renderer's queue has run dry while it was waited for - the
// standstill acted out. The picture then stands for as long as this program
// waits and the card is full, and comes 2 ms after the card has come to a copy
// that waits for it. =3: 600 ms after, longer than the card waits.
const int g_test_starve = [] {
    const char* e = std::getenv("BBHOST_TEST_PRESENT_STARVE");
    return e ? std::atoi(e) : 0;
}();

// bb-copy-wait: sleeps on the held pictures' copies, oldest first, and wakes the
// presenting thread as each has run. A slot's fence is its to wait for until it
// has said so: armed again under the wait, the fence would keep it.
struct CopyWait {
    struct Item {
        unsigned slot = 0;
        std::uint64_t ticket = 0;
    };
    Item items[present_slots::kMost];
    unsigned n = 0;
    bool has[present_slots::kMost] = {};   // the slot's copy is a held picture's
    bool ran[present_slots::kMost] = {};   // and has run
    bool left[present_slots::kMost] = {};  // the slot's acquire fence is the display's still: another in its place
    std::condition_variable cv;
    std::thread thread;
};
CopyWait g_copy_wait;  // under g_present_mu
// The submission thread, as it comes to the copy in `slot` that was handed in
// while the display had its image (host_gpu_submit_presenter's `hold`): until
// the image is back - or the card has stood idle for it as long as it may, and
// the copy then goes into an image that is the display's still.
void copy_image_wait(std::uint64_t slot) {
    const VkFence fence = g_vk.acquire_fences[slot];
    display_watch::Hold h;
    std::uint64_t now = h.from = host_clock_monotonic_ns();
    bool back = false;
    for (;; now = host_clock_monotonic_ns()) {
        if (!h.dry && host_gpu_queue_dry()) h.dry = now;
        back = vkGetFenceStatus(g_vk.device, fence) != VK_NOT_READY;  // (or a lost device)
        if (g_test_starve) back = back && h.dry && h.stood(now) >= (g_test_starve == 3 ? 600'000'000ull : 2'000'000ull);
        if (back || g_present_quit) break;
        std::uint64_t most = 0;
        {
            std::lock_guard<std::mutex> lk(g_present_mu);
            most = display_watch::card_most(g_watch, now);
        }
        const std::uint64_t t = display_watch::left(h, now, most);
        if (!t) break;
        if (g_test_starve) {
            host_sleep_us(500);
        } else {
            vkWaitForFences(g_vk.device, 1, &fence, VK_TRUE, t);
        }
    }
    double rest_s = 0.0;
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        if (back) {
            display_watch::came_to_card(g_watch, now, h.stood(now));
        } else {
            g_copy_wait.left[slot] = true;
            const std::uint64_t before = g_watch.away;
            display_watch::gave_up(g_watch, now);
            if (g_watch.away != before) rest_s = static_cast<double>(g_watch.rest) / 1e9;
        }
    }
    static int told = 0;
    if (rest_s > 0.0 && !g_present_quit && told++ < 20)
        host_log("present: a picture's image was not back %.0f ms after the graphics card had come to its copy (nobody shows the window?): "
                 "the game goes on, and for %.1f s the program waits for the display again",
                 static_cast<double>(h.stood(now)) / 1e6, rest_s);
}
void copy_wait_main() {
    host_thread_set_name("bb-copy-wait");
    host_thread_set_class(HostThreadClass::GpuFeed, "bb-copy-wait");  // core/host_clock.h
    host_thread_place(HostThreadRole::GpuFeed, "bb-copy-wait");
    CopyWait& w = g_copy_wait;
    std::unique_lock<std::mutex> lk(g_present_mu);
    for (;;) {
        w.cv.wait(lk, [] { return g_present_quit || g_copy_wait.n; });
        if (g_present_quit) return;
        const CopyWait::Item it = w.items[0];
        lk.unlock();
        host_gpu_wait_submitted(it.ticket);
        {
            static constexpr slow_calls::Site kHeldCopySite{slow_calls::kWaitFences, "a held picture's copy"};
            // In pieces: a program that ends does not wait for the card.
            constexpr std::uint64_t kPiece = 100'000'000;
            slow_calls::Scope timed(kHeldCopySite, kPiece);
            while (vkWaitForFences(g_vk.device, 1, &g_vk.fences[it.slot], VK_TRUE, kPiece) == VK_TIMEOUT && !g_present_quit) {}
        }
        lk.lock();
        --w.n;
        for (unsigned i = 0; i < w.n; ++i) w.items[i] = w.items[i + 1];
        w.ran[it.slot] = true;
        g_present_cv.notify_all();
    }
}
// Whether a held picture's copy has run, or (`wait`) until it has. True at the program's end.
bool copy_wait_ran(unsigned slot, bool wait) {
    std::unique_lock<std::mutex> lk(g_present_mu);
    if (wait) g_present_cv.wait(lk, [slot] { return g_copy_wait.ran[slot] || g_present_quit; });
    return g_copy_wait.ran[slot] || g_present_quit;
}
void present_hold(const Picture& pic) {
    g_held.p[g_held.n++] = pic;
    std::lock_guard<std::mutex> lk(g_present_mu);
    CopyWait& w = g_copy_wait;
    if (!w.thread.joinable()) w.thread = std::thread(copy_wait_main);
    w.has[pic.slot] = true;
    w.ran[pic.slot] = false;
    w.items[w.n++] = {pic.slot, pic.ticket};
    w.cv.notify_one();
}

// Another acquire fence for `slot`: the one it has is the display's until the
// display hands the image back. Those it has handed back since are destroyed.
void acquire_fence_anew(unsigned slot) {
    std::erase_if(g_vk.left_fences, [](VkFence f) {
        if (vkGetFenceStatus(g_vk.device, f) == VK_NOT_READY) return false;
        vkDestroyFence(g_vk.device, f, nullptr);
        return true;
    });
    g_vk.left_fences.push_back(g_vk.acquire_fences[slot]);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(g_vk.device, &fci, nullptr, &g_vk.acquire_fences[slot]) != VK_SUCCESS) g_vk.acquire_fences[slot] = VK_NULL_HANDLE;
}

// The second half of a present, and the first from inside another picture's
// pacing; below.
void present_show(Picture& pic);
bool present_try_copy();
void present_show_oldest() {
    Picture pic = g_held.p[0];
    --g_held.n;
    for (unsigned i = 0; i < g_held.n; ++i) g_held.p[i] = g_held.p[i + 1];
    present_show(pic);
}
// Those whose copies have run.
void present_show_run() {
    while (g_held.n && copy_wait_ran(g_held.p[0].slot, false) && !g_present_quit) present_show_oldest();
}
// Before the swapchain is made again: every held picture presented - a present
// is what takes back the semaphore its copy signals - and an image in hand
// given up with the swapchain, once the display's signal for it is in. The ask
// for a new swapchain is answered with the one made next: one these presents
// make again (out of date) is the same.
void present_settle() {
    while (g_held.n) {
        copy_wait_ran(g_held.p[0].slot, true);
        if (g_present_quit) return;
        present_show_oldest();
    }
    g_swap_dirty.store(false);
    if (!g_vk.in_hand) return;
    g_vk.in_hand = false;
    // Where the display never says, the fence is left to it.
    if (vkWaitForFences(g_vk.device, 1, &g_vk.acquire_fences[g_vk.in_hand_slot], VK_TRUE, 1'000'000'000) == VK_TIMEOUT)
        acquire_fence_anew(g_vk.in_hand_slot);
}

// The oldest copy under way: once it has run - waited for, or not - its two
// timestamps go to the busy meter and its slot is free. False: still to run.
bool present_copy_finish(bool wait) {
    const unsigned slot = g_vk.under_way[0];
    bool held = false;
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        held = g_copy_wait.has[slot];
    }
    if (held) {
        if (!copy_wait_ran(slot, wait)) return false;
    } else if (wait) {
        static constexpr slow_calls::Site kLastCopySite{slow_calls::kWaitFences, "the last copy"};
        slow_calls::Scope timed(kLastCopySite);
        vkWaitForFences(g_vk.device, 1, &g_vk.fences[slot], VK_TRUE, UINT64_MAX);
    } else if (vkGetFenceStatus(g_vk.device, g_vk.fences[slot]) == VK_NOT_READY) {
        return false;
    }
    host_gpu_busy_present_done(slot);
    for (unsigned i = 1; i < g_vk.n_under_way; ++i) g_vk.under_way[i - 1] = g_vk.under_way[i];
    --g_vk.n_under_way;
    return true;
}
void present_copies_wait() {
    while (g_vk.n_under_way) present_copy_finish(true);
}

// A slot for the next copy: the finished ones freed, the oldest waited for
// where as many as may be are under way. `cmd` and `fence` are its from here.
// `try_only`: false instead of a wait.
bool present_slot_begin(bool try_only) {
    // Its queue, decided here once for this picture. From one queue to the
    // other there is no order between two copies, and FSR's targets are
    // written by both.
    const bool own = present_copy_on_own_queue();
    if (own != g_vk.copy_own) {
        if (try_only) return false;
        present_copies_wait();
    }
    g_vk.copy_own = own;
    const unsigned most = present_copies(own);
    g_held.most = std::min(most, present_turns::most_held(static_cast<unsigned>(g_vk.images.size()), g_vk.least_images));
    g_held.on = g_present_later > 0 && !own && g_held.most > 1;
    g_copies_ahead.store(g_held.on, std::memory_order_relaxed);
    while (g_vk.n_under_way && present_copy_finish(!try_only && g_vk.n_under_way >= most)) {}
    if (g_vk.n_under_way >= most || g_present_quit) return false;
    unsigned slot = g_vk.last_slot;
    for (unsigned i = 0; i < present_slots::kMost; ++i) {
        slot = (slot + 1) % present_slots::kMost;
        bool used = false;
        for (unsigned u = 0; u < g_vk.n_under_way; ++u) used = used || g_vk.under_way[u] == slot;
        if (!used) break;
    }
    if (g_vk.in_hand) slot = g_vk.in_hand_slot;  // (whose fence the display has)
    present_slots::current = slot;
    bool left = false;
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        g_copy_wait.has[slot] = false;
        left = std::exchange(g_copy_wait.left[slot], false);
    }
    if (left) acquire_fence_anew(slot);
    g_vk.cmd = g_vk.cmds[slot];
    g_vk.fence = g_vk.fences[slot];
    g_vk.acquire_fence = g_vk.acquire_fences[slot];
    return true;
}
// The slot's copy has been handed in; or was not (`in` false: a failed
// submission), and nothing will signal its fence.
void present_slot_handed_in(bool in) {
    const unsigned slot = present_slots::current;
    g_vk.last_slot = slot;
    if (in) {
        g_vk.under_way[g_vk.n_under_way++] = slot;
    } else {
        host_gpu_busy_present_done(slot);
    }
}

// BBHOST_PRESENT_CARD_WAIT: 1, a picture whose image the display keeps longer
// than its refresh rate can explain waits for it on the graphics card
// (host/display_watch.h) - by default under NVIDIA's Windows driver, where the
// display was seen standing still behind a full card, while the game's window
// is the one in front (another one's display may keep an image for good) and
// no loading screen is up (a load goes by the frames, and those by the
// display then); 0, every image is waited for by the program, however long it
// takes; 2 (tests), the card waits for every one that is not back at once.
std::atomic<bool> g_window_front{false};  // the window has the keyboard's focus
int present_card_wait() {
    static int way = -1;
    if (way >= 0) return way;
#if defined(_WIN32)
    const bool wanted = host_gpu_vendor_id() == 0x10de && !present_legacy();
#else
    const bool wanted = false;
#endif
    const char* e = std::getenv("BBHOST_PRESENT_CARD_WAIT");
    way = e && *e ? std::clamp(std::atoi(e), 0, 2) : wanted ? 1 : 0;
    if (way > 1) {
        std::lock_guard<std::mutex> lk(g_present_mu);
        g_watch.always = true;
    }
    return way;
}
// Whether the card may wait for the image of the copy being made, the
// submission thread keeping it back (copy_image_wait). Its picture is then held
// until it has run - its present would wait for it, and so would the next one's,
// which is what brings the image - and presented on the presenter's own queue.
bool present_card_may_wait() {
    static const bool asked = [] {
        const char* e = std::getenv("BBHOST_PRESENT_CARD_WAIT");
        return e && *e;
    }();
    const int way = present_card_wait();
    return way > 0 && (way > 1 || !loading_screen_up()) && (asked || g_window_front.load(std::memory_order_relaxed)) && g_held.on &&
           g_vk.card_wait && g_vk.present_queue && !present_on_game_queue() && host_gpu_submits_apart();
}
// Whether the card is to wait for the images as things are now.
bool present_card_waits_now() {
    if (!present_card_may_wait()) return false;
    std::lock_guard<std::mutex> lk(g_present_mu);
    return !display_watch::begin(g_watch, 0.0f, host_clock_monotonic_ns()).patience_ns;
}

// The wait for a swapchain image, from asking for one (the acquire) until the
// display has handed it back (the acquire's fence) or the card is to wait for it.
constexpr std::uint64_t kAcquireMost = 100'000'000;
struct ImageWait {
    bool card = false;  // the card may do the waiting
    // The last copy handed in: with it every other has run (one queue, in order). Its fence is looked at once the
    // submission thread has given it to the driver: before, it is that thread's.
    VkFence last = VK_NULL_HANDLE;
    std::uint64_t last_ticket = 0;
    bool last_in = false, copies_done = false, dry = false;
    std::uint64_t shown_ns = 0;  // spent on the held pictures' presents: not the display's time

    ImageWait() { begin(); }
    void begin() {
        card = present_card_may_wait();
        last = g_vk.n_under_way ? g_vk.fences[g_vk.under_way[g_vk.n_under_way - 1]] : VK_NULL_HANDLE;
        last_ticket = g_vk.last_ticket;
        last_in = copies_done = !last;
        dry = !g_test_starve;
    }

    // The image is still missing. How long until the next look.
    std::uint64_t look() {
        // Held pictures first, each as its copy has run: the display may be
        // waiting for the next of them, and is not late until it has them all.
        if (g_held.n) {
            const std::uint64_t from = host_clock_monotonic_ns();
            const char* const step = g_present_step.load(std::memory_order_relaxed);
            present_show_run();
            present_step(step);
            shown_ns += host_clock_monotonic_ns() - from;
            if (g_held.n) return 500'000;
        }
        if (!last_in) last_in = host_gpu_submitted(last_ticket);
        if (!copies_done && last_in) copies_done = vkGetFenceStatus(g_vk.device, last) != VK_NOT_READY;  // (or a lost device)
        if (!dry) dry = host_gpu_queue_dry();
        if (!last_in) return 1'000'000;
        return g_test_starve ? 500'000 : 200'000'000;
    }

    // vkAcquireNextImageKHR, kAcquireMost in all.
    VkResult acquire(std::uint32_t* idx) {
        if (!g_held.n) return ask(kAcquireMost, idx);
        // One there at once is taken at once: the copy's place is right behind its frame.
        VkResult r = ask(0, idx);
        const std::uint64_t from = host_clock_monotonic_ns();
        while ((r == VK_TIMEOUT || r == VK_NOT_READY) && !g_present_quit) {
            const std::uint64_t t = look(), spent = host_clock_monotonic_ns() - from;
            if (spent >= kAcquireMost) return VK_TIMEOUT;
            r = ask(std::min(t, kAcquireMost - spent), idx);
        }
        return r;
    }
    static VkResult ask(std::uint64_t ns, std::uint32_t* idx) {
        return vkAcquireNextImageKHR(g_vk.device, g_vk.swapchain, ns, VK_NULL_HANDLE, g_vk.acquire_fence, idx);
    }

    // It was the presenter's as soon as it was asked for.
    void on_time() const {
        if (!card) return;
        std::lock_guard<std::mutex> lk(g_present_mu);
        display_watch::came(g_watch, {}, host_clock_monotonic_ns());
    }

    // Whether it is the presenter's already.
    static bool back() { return !g_test_starve && vkGetFenceStatus(g_vk.device, g_vk.acquire_fence) != VK_NOT_READY; }
    // Until the acquired image is the presenter's: the acquire's fence (or the program ends). False: it is not, and the
    // card is to wait for it.
    bool wait() {
        if (!present_card_wait() && !g_test_starve && !g_held.n) {
            // In pieces: a program that ends does not wait for the display.
            while (vkWaitForFences(g_vk.device, 1, &g_vk.acquire_fence, VK_TRUE, kAcquireMost) == VK_TIMEOUT && !g_present_quit) {}
            return true;
        }
        display_watch::Wait a;
        bool begun = false;  // (`a`)
        for (;;) {
            const bool here = vkGetFenceStatus(g_vk.device, g_vk.acquire_fence) != VK_NOT_READY;  // (or a lost device)
            const std::uint64_t now = host_clock_monotonic_ns();
            if (here && dry) {
                if (!card) return true;
                std::lock_guard<std::mutex> lk(g_present_mu);
                display_watch::came(g_watch, a, now);
                return true;
            }
            // Whether the card may do the waiting changes under a long wait too: the loading screen gone, the window in front.
            card = present_card_may_wait();
            if (card && !begun) {
                const float hz = host_display_refresh_hz();
                std::lock_guard<std::mutex> lk(g_present_mu);
                a = display_watch::begin(g_watch, hz, now);
            }
            begun = card;
            if (card && !display_watch::left(a, now, copies_done)) {
                if (a.patience_ns) late(now, now - a.copies_done_at);
                return false;
            }
            std::uint64_t t = look();
            if (g_present_quit) return true;
            if (card) t = std::min(t, display_watch::left(a, host_clock_monotonic_ns(), copies_done));
            if (here) {  // (the acted-out display keeps it)
                if (!dry) host_sleep_us(t / 1000);
                continue;
            }
            const VkFence fences[2] = {g_vk.acquire_fence, last};
            if (t) vkWaitForFences(g_vk.device, copies_done || !last_in ? 1 : 2, fences, VK_FALSE, t);
        }
    }
    static void late(std::uint64_t now, std::uint64_t after) {
        double card_s = 0.0;
        {
            std::lock_guard<std::mutex> lk(g_present_mu);
            display_watch::late(g_watch, now);
            card_s = static_cast<double>(g_watch.card_for) / 1e9;
        }
        static int told = 0;
        if (told++ < 40)
            host_log("present: the display has not handed a picture's image back %.0f ms after the last copy had run: for %.0f s the "
                     "graphics card waits for the images, so that the display gets its turn on it (BBHOST_PRESENT_CARD_WAIT=0: never)",
                     static_cast<double>(after) / 1e6, card_s);
    }
};

const char* present_mode_name(VkPresentModeKHR m) {
    switch (m) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "IMMEDIATE";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "MAILBOX";
        case VK_PRESENT_MODE_FIFO_KHR: return "FIFO";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
#if defined(VK_KHR_present_mode_fifo_latest_ready)
        case VK_PRESENT_MODE_FIFO_LATEST_READY_KHR: return "FIFO_LATEST_READY";
#endif
        default: return "other";
    }
}

// Whether the driver may take the window as exclusive fullscreen, said as the
// swapchain is made (Windows, VK_EXT_full_screen_exclusive). Borderless (the
// window mode) is a window at the desktop's size (SDL's fullscreen with no
// display mode of its own), and a swapchain that says nothing gets the
// driver's DEFAULT, which on Windows lets NVIDIA's and AMD's drivers take a
// window that covers the screen as exclusive fullscreen - with the switches
// into and out of it that come with that. Stay borderless (the setting)
// says DISALLOWED there: the window stays a window. Everything else says
// nothing, as before the setting - Fullscreen, which sets the display's own
// mode, among it. Off Windows there is no such extension and nothing to say.
// On NVIDIA's driver (610.60, an RTX 3070 Ti laptop over Remote Desktop,
// 2026-11-07) the first swapchain that disallows it loads d3d12.dll inside
// vkCreateSwapchainKHR - the driver presents through DXGI from then on (the
// `present: Windows' graphics modules` line) - where a start with the default
// kept the driver's own path: presents returned in 0.3 ms against 5.5 ms.
struct ExclusivePolicy {
#if defined(_WIN32)
    VkSurfaceFullScreenExclusiveInfoEXT info{VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT};
#endif
    bool chained = false;   // `info` goes on the swapchain and on its present modes' query
    const char* text = "";  // for the `present: mode` line
};
ExclusivePolicy exclusive_policy() {
    ExclusivePolicy p;
#if defined(_WIN32)
    const bool stay = g_want_mode.load() == 1 && g_want_stay_borderless.load();
    if (stay && g_vk.full_screen_exclusive) {
        p.info.fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
        p.chained = true;
        p.text = ", exclusive fullscreen disallowed (Stay borderless)";
    } else if (g_vk.full_screen_exclusive) {
        p.text = ", the driver decides on exclusive fullscreen";
    } else {
        p.text = stay ? ", the driver decides on exclusive fullscreen (no VK_EXT_full_screen_exclusive: Stay borderless "
                        "cannot disallow it)"
                      : ", the driver decides on exclusive fullscreen (no VK_EXT_full_screen_exclusive)";
    }
#endif
    return p;
}

// The present modes the surface offers a swapchain with `policy`: with it
// chained, VK_EXT_full_screen_exclusive's own query, since a driver may offer
// other modes to a window it may not make exclusive; else the plain one.
std::vector<VkPresentModeKHR> surface_present_modes(const ExclusivePolicy& policy) {
    std::vector<VkPresentModeKHR> modes;
    std::uint32_t n = 0;
#if defined(_WIN32)
    if (policy.chained && g_vk.present_modes2) {
        VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        si.pNext = &policy.info;
        si.surface = g_vk.surface;
        VkResult r = g_vk.present_modes2(g_vk.phys, &si, &n, nullptr);
        if (r == VK_SUCCESS && n) {
            modes.resize(n);
            r = g_vk.present_modes2(g_vk.phys, &si, &n, modes.data());
            if (r == VK_SUCCESS || r == VK_INCOMPLETE) {
                modes.resize(n);
                return modes;
            }
        }
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 4)
            host_log("present: vkGetPhysicalDeviceSurfacePresentModes2EXT gave %d (%u modes); the surface's modes are asked without the policy",
                     static_cast<int>(r), n);
        modes.clear();
        n = 0;
    }
#else
    (void)policy;
#endif
    vkGetPhysicalDeviceSurfacePresentModesKHR(g_vk.phys, g_vk.surface, &n, nullptr);
    modes.resize(n);
    if (n) vkGetPhysicalDeviceSurfacePresentModesKHR(g_vk.phys, g_vk.surface, &n, modes.data());
    modes.resize(n);
    return modes;
}

// The present mode for the V-Sync setting, from what the surface offers.
// V-Sync on: FIFO - every frame waits its turn at the display's refresh
// (see below for why not MAILBOX). V-Sync off: IMMEDIATE (shown at once, tearing), else MAILBOX.
// FIFO is the only mode a surface must support, so it is what is left.
// BBHOST_PRESENT_MODE=fifo|mailbox|latest|immediate|relaxed asks for one
// (FIFO when the surface lacks it); =old is the choice before this one (FIFO
// with V-Sync; MAILBOX, else IMMEDIATE, without). `modes` are the surface's
// (surface_present_modes).
VkPresentModeKHR choose_present_mode(bool vsync, const std::vector<VkPresentModeKHR>& modes, std::string& why) {
    const auto offered = [&](VkPresentModeKHR m) {
#if defined(VK_KHR_present_mode_fifo_latest_ready)
        if (m == VK_PRESENT_MODE_FIFO_LATEST_READY_KHR && !g_vk.latest_ready) return false;  // the device's extension is off
#endif
        return std::find(modes.begin(), modes.end(), m) != modes.end();
    };
    why = "the surface offers";
    for (VkPresentModeKHR m : modes) why += std::string(" ") + present_mode_name(m);
    std::vector<VkPresentModeKHR> want;
    const char* forced = std::getenv("BBHOST_PRESENT_MODE");
    const std::string f = forced ? forced : present_legacy() ? "old" : "";
    if (f == "old") {
        if (!vsync) want = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR};
        why += "; the old choice";
    } else if (!f.empty()) {
        if (f == "mailbox") want = {VK_PRESENT_MODE_MAILBOX_KHR};
        if (f == "immediate") want = {VK_PRESENT_MODE_IMMEDIATE_KHR};
        if (f == "relaxed") want = {VK_PRESENT_MODE_FIFO_RELAXED_KHR};
#if defined(VK_KHR_present_mode_fifo_latest_ready)
        if (f == "latest") want = {VK_PRESENT_MODE_FIFO_LATEST_READY_KHR};
#endif
        why += "; BBHOST_PRESENT_MODE=" + f;
    } else if (vsync) {
        // FIFO (returned below): every frame is shown for whole refreshes, in
        // order, and the presenter waits for the display - an even cadence at
        // a frame rate the display divides, and what VRR (G-Sync, FreeSync)
        // follows. MAILBOX, the choice from 2026-10 to v0.2.35, put up the
        // newest frame at whichever refresh came next and dropped the rest:
        // frames from a cadence of their own (the command processor's)
        // landed on the display's unevenly - the jagged frame-time graph
        // with V-Sync on - and NVIDIA's driver treats a mailbox swapchain as
        // its Fast Sync, outside VRR. BBHOST_PRESENT_MODE=mailbox for it.
        why += "; V-Sync: FIFO";
    } else {
        want = {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR};
    }
    for (VkPresentModeKHR m : want) {
        if (offered(m)) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

// Whether the surface's size differs from the swapchain's: what makes a
// SUBOPTIMAL result worth a rebuild.
bool surface_size_changed() {
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g_vk.phys, g_vk.surface, &caps) != VK_SUCCESS) return false;
    VkExtent2D now = caps.currentExtent;
    if (now.width == 0xFFFFFFFFu) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        now = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
    }
    const bool changed = now.width != g_vk.extent.width || now.height != g_vk.extent.height;
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8) {
        host_log("present: the swapchain is suboptimal (%ux%u, the surface %ux%u)%s", g_vk.extent.width, g_vk.extent.height, now.width,
                 now.height, changed ? "; rebuilt for the new size" : "; kept");
    }
    return changed;
}

// Whether the surface has nothing to show: a minimized window's is 0x0 on
// Windows, until the window is back.
bool surface_empty() {
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g_vk.phys, g_vk.surface, &caps) != VK_SUCCESS) return false;
    return caps.currentExtent.width == 0 || caps.currentExtent.height == 0;
}

// AMD's frame generation swapchain ended before a whole-device wait of ours:
// its threads submitting to its queues meanwhile would break vkDeviceWaitIdle's
// rule (every queue kept from other threads) as bb-submit's submissions broke
// AMD's. Its own drain runs under the submission thread's queue lock
// (framegen_destroy_swapchain); the swapchain is made again after. Under the
// renderer's lock, like its other callers.
void framegen_end_for_idle() {
    if (!framegen_active()) return;
    framegen_destroy_swapchain(g_vk.device);
    g_vk.swapchain = VK_NULL_HANDLE;
}

// Native+'s HDR pass failed to build once: the rest of the run presents in SDR.
bool g_hdr_refused = false;

// What the driver said to the last swapchain asked of it.
VkResult g_swapchain_said = VK_SUCCESS;

bool vk_create_swapchain() {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(g_vk.phys, g_vk.surface, &caps);
    std::uint32_t nfmt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(g_vk.phys, g_vk.surface, &nfmt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nfmt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(g_vk.phys, g_vk.surface, &nfmt, fmts.data());
    // B8G8R8A8 where the surface lists it. BBHOST_SWAPCHAIN_FORMAT=rgba8:
    // R8G8B8A8 instead, as shadPS4 makes its swapchain - with the other
    // swapchain switches below, an A/B for the path the driver takes to the
    // screen (host/gpu_busy.cpp). The blit converts,
    // and the overlay's and FSR's targets follow the format.
    static const VkFormat wanted = [] {
        const char* e = std::getenv("BBHOST_SWAPCHAIN_FORMAT");
        const std::string v = e ? e : "";
        if (v == "rgba8") return VK_FORMAT_R8G8B8A8_UNORM;
        if (!v.empty() && v != "bgra8") host_log("present: BBHOST_SWAPCHAIN_FORMAT=%s is not rgba8 or bgra8; ignored", v.c_str());
        return VK_FORMAT_B8G8R8A8_UNORM;
    }();
    g_vk.format = fmts.empty() ? VK_FORMAT_B8G8R8A8_UNORM : fmts[0].format;
    g_vk.space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    for (const auto& f : fmts) {
        if (f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            g_vk.format = f.format;
        }
    }
    // Native+ HDR: HDR10 (or scRGB) where the surface offers it - Windows HDR on for the display.
    // Whether Native+ runs is decided with the first swapchain, before the first frame.
    g_vk.hdr = false;
    if (nativeplus::wanted() && !g_hdr_refused) {
        VkSurfaceFormatKHR hdr{};
        if (nativeplus::pick_surface_format(fmts.data(), static_cast<std::uint32_t>(fmts.size()), hdr)) {
            g_vk.format = hdr.format;
            g_vk.space = hdr.colorSpace;
            g_vk.hdr = true;
        }
        nativeplus::update_display_peak(g_window);
    }
    nativeplus::set_output(g_vk.hdr);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == 0xFFFFFFFFu) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        extent = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
    }
    // A minimized window's surface is 0x0 on Windows, and no swapchain can be
    // made for it. The one there keeps its size, which is what the present
    // draws into: taking the 0x0 had every later frame drawn into nothing, and
    // the restored window - back at that swapchain's size, so the acquire said
    // nothing and nothing rebuilt it - showed the picture from before the
    // minimize for good (Kyo, 2026-10-28).
    g_swapchain_said = VK_SUCCESS;
    if (extent.width == 0 || extent.height == 0) {
        return false;
    }
    g_vk.extent = extent;
    {
        const std::uint64_t px = static_cast<std::uint64_t>(g_vk.extent.width) << 32 | g_vk.extent.height;
        if (g_window_pixels.exchange(px, std::memory_order_relaxed) != px) {
            if (void (*fn)(int, int) = g_on_pixels.load(std::memory_order_acquire)) fn(static_cast<int>(g_vk.extent.width), static_cast<int>(g_vk.extent.height));
        }
    }
    VkSwapchainKHR old = g_vk.swapchain;
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = g_vk.surface;
    // One more than the least the surface takes: with FIFO that lets one frame
    // wait for the display while the next is drawn, and MAILBOX and
    // FIFO_LATEST_READY need a third - one shown, one waiting, one drawn - to
    // replace the waiting one rather than block. More only adds frames the
    // display can fall behind by. BBHOST_SWAPCHAIN_IMAGES=<n> asks for n.
    std::uint32_t images = caps.minImageCount + 1;
    if (const char* e = std::getenv("BBHOST_SWAPCHAIN_IMAGES"); e && std::atoi(e) > 0) images = static_cast<std::uint32_t>(std::atoi(e));
    images = std::max(images, caps.minImageCount);
    if (caps.maxImageCount) images = std::min(images, caps.maxImageCount);
    sci.minImageCount = images;
    sci.imageFormat = g_vk.format;
    sci.imageColorSpace = g_vk.space;
    sci.imageExtent = g_vk.extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    // Storage too where the surface and the format allow it: FSR's last pass
    // then writes the swapchain image itself instead of a copy blitted into it.
    // BBHOST_FSR_DIRECT=0: always the blit.
    {
        static const bool direct = [] {
            const char* e = std::getenv("BBHOST_FSR_DIRECT");
            return !(e && e[0] == '0');
        }();
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g_vk.phys, g_vk.format, &fp);
        g_vk.storage = direct && (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT) &&
                       (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        if (g_vk.storage) sci.imageUsage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    std::string why;
    const bool vsync = g_want_vsync.load();
    // Stay borderless's say on exclusive fullscreen, and the modes the
    // surface offers with it.
    const ExclusivePolicy policy = exclusive_policy();
    const std::vector<VkPresentModeKHR> modes = surface_present_modes(policy);
    sci.presentMode = choose_present_mode(vsync, modes, why);
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = old;
#if defined(_WIN32)
    if (policy.chained) sci.pNext = &policy.info;
#endif
    // Windows' graphics modules before and after: a driver that presents
    // through DXGI (a D3D12 queue of its own copying our images into a DXGI
    // swapchain) loads d3d12.dll inside vkCreateSwapchainKHR, as happened in
    // shadPS4 on the Radeon 8060S (ReShade's log there, 2026-10-07).
    [[maybe_unused]] const std::string modules_before = host_graphics_modules();
    // Frame generation: AMD's swapchain in place of ours (host/framegen.h),
    // made afresh each time - the one before it gone first - and presenting on
    // this thread's queue, the one vkQueuePresentKHR is called on below.
    if (framegen_active()) {
        framegen_destroy_swapchain(g_vk.device);
        old = VK_NULL_HANDLE;
        sci.oldSwapchain = VK_NULL_HANDLE;
    } else if (old && framegen_wanted()) {
        // Frame generation switched on: AMD's swapchain takes no old one, and
        // the surface holds one at a time - ours goes first, its last present done.
        {
            static constexpr slow_calls::Site kFgSwitchIdleSite{slow_calls::kQueueIdle, "our swapchain going for frame generation's"};
            // The presenter's own queue is this thread's alone; the renderer's
            // (a device with one queue) is the submission thread's too.
            const VkQueue q = g_vk.present_queue ? g_vk.present_queue : g_vk.queue;
            const bool shared = q == g_vk.queue;
            if (shared) host_gpu_queue_lock();
            slow_calls::Scope timed(kFgSwitchIdleSite);
            vkQueueWaitIdle(q);
            if (shared) host_gpu_queue_unlock();
        }
        vkDestroySwapchainKHR(g_vk.device, old, nullptr);
        old = VK_NULL_HANDLE;
        sci.oldSwapchain = VK_NULL_HANDLE;
    }
    // AMD's swapchain is made from this create info too: framegen_create_swapchain
    // copies it whole into AMD's ffxCreateContextDescFrameGenerationSwapChainVK
    // (its createInfo), pNext and all, so Stay borderless's word on
    // exclusive fullscreen (chained above) goes to the swapchain AMD makes.
    // BBHOST_TEST_SWAPCHAIN_FAIL=N (a test switch): the Nth creation fails as
    // one did after a V-Sync change, the frame generation swapchain ended
    // first - the presenter must make one again, not present from none.
    static const int fail_at = [] {
        const char* e = std::getenv("BBHOST_TEST_SWAPCHAIN_FAIL");
        return e ? std::atoi(e) : 0;
    }();
    static int creations = 0;
    if (fail_at > 0 && ++creations == fail_at) {
        g_vk.swapchain = VK_NULL_HANDLE;
        g_swapchain_said = VK_ERROR_INITIALIZATION_FAILED;
        host_log("vulkan: swapchain creation %d failed on purpose (BBHOST_TEST_SWAPCHAIN_FAIL)", creations);
        return false;
    }
    const bool fg = framegen_wanted() &&
                    framegen_create_swapchain(g_vk.phys, g_vk.device, sci, g_vk.present_queue ? g_vk.present_queue : g_vk.queue,
                                              g_vk.family, g_vk.fg_async_family, g_vk.fg_queues, &g_vk.swapchain);
    if (!fg) {
        if (const VkResult made = vkCreateSwapchainKHR(g_vk.device, &sci, nullptr, &g_vk.swapchain); made != VK_SUCCESS) {
            g_vk.swapchain = VK_NULL_HANDLE;
            g_swapchain_said = made;
            static int told = 0;
            if (told++ < 8) host_log("vulkan: swapchain creation failed (VkResult %d)%s; tried again at the next frame", static_cast<int>(made), policy.text);
            return false;
        }
    }
    [[maybe_unused]] const std::string modules_after = host_graphics_modules();
    g_vk.mode = sci.presentMode;
    g_vk.least_images = caps.minImageCount;
    display_lock_swapchain();
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        display_watch::another_display(g_watch);
    }
    if (old) {
        vkDestroySwapchainKHR(g_vk.device, old, nullptr);
        host_log("present: swapchain %ux%u", g_vk.extent.width, g_vk.extent.height);
    }
    {
        // Which way the frames go to the screen, each time it is made.
        const auto mode_name = [](VkPresentModeKHR m) -> const char* {
            switch (m) {
                case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
                case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
                case VK_PRESENT_MODE_FIFO_KHR: return "fifo";
                case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "fifo-relaxed";
#if defined(VK_KHR_present_mode_fifo_latest_ready)
                case VK_PRESENT_MODE_FIFO_LATEST_READY_KHR: return "fifo-latest-ready";
#endif
                default: return "other";
            }
        };
        std::string have;
        for (VkPresentModeKHR m : modes) have += std::string(have.empty() ? "" : " ") + mode_name(m);
        const std::string chosen = why.empty() ? std::string() : " (" + why + ")";
        host_log("present: mode %s%s (the surface has: %s), %s%s%s, %s, %u images, usage 0x%x%s", mode_name(sci.presentMode),
                 chosen.c_str(), have.c_str(),
                 g_want_mode.load() == 2 ? "fullscreen" : g_want_mode.load() == 1 ? "borderless" : "windowed", policy.text,
                 fg && policy.chained ? " - in AMD's frame generation swapchain's create info" : "",
                 sci.imageFormat == VK_FORMAT_R8G8B8A8_UNORM   ? "R8G8B8A8"
                 : sci.imageFormat == VK_FORMAT_B8G8R8A8_UNORM ? "B8G8R8A8"
                 : g_vk.hdr && g_vk.space == VK_COLOR_SPACE_HDR10_ST2084_EXT ? "HDR10 (PQ, BT.2020)"
                 : g_vk.hdr                                    ? "scRGB (FP16)"
                                                               : "another format",
                 sci.minImageCount, static_cast<unsigned>(sci.imageUsage),
                 g_vk.storage ? " (storage: FSR writes the images; BBHOST_FSR_DIRECT=0 not)" : "");
#if defined(_WIN32)
        const bool via_dxgi = modules_after.find("d3d12.dll") != std::string::npos && modules_before.find("d3d12.dll") == std::string::npos;
        host_log("present: Windows' graphics modules: %s before the swapchain, %s after%s",
                 modules_before.empty() ? "none" : modules_before.c_str(), modules_after.empty() ? "none" : modules_after.c_str(),
                 via_dxgi ? " - the driver presents through DXGI" : "");
#endif
    }
    g_swap_w.store(g_vk.extent.width, std::memory_order_relaxed);
    g_swap_h.store(g_vk.extent.height, std::memory_order_relaxed);
    std::uint32_t n = 0;
    const auto get_images = framegen_active() ? framegen_get_images : vkGetSwapchainImagesKHR;
    get_images(g_vk.device, g_vk.swapchain, &n, nullptr);
    g_vk.images.resize(n);
    get_images(g_vk.device, g_vk.swapchain, &n, g_vk.images.data());
    for (VkImageView v : g_vk.views) {
        if (v) vkDestroyImageView(g_vk.device, v, nullptr);
    }
    g_vk.views.assign(n, VK_NULL_HANDLE);
    for (std::uint32_t i = 0; i < n; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = g_vk.images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = g_vk.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(g_vk.device, &ivci, nullptr, &g_vk.views[i]);
    }
    // Fresh ones for the new images; the old swapchain's are left alive (a
    // few semaphores a resize), since a present of its images may hold them.
    g_vk.render_sems.clear();
    for (std::uint32_t i = 0; i < n; ++i) {
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem = VK_NULL_HANDLE;
        if (vkCreateSemaphore(g_vk.device, &sci, nullptr, &sem) != VK_SUCCESS) sem = VK_NULL_HANDLE;
        g_vk.render_sems.push_back(sem);
    }
    // In HDR the menus draw into Native+'s layer, in its format; the overlay into the swapchain
    // image after the picture, encoded for it (as the SDR pass draws it: BBsuite, a vulkan-1.dll
    // mod, does not know bbhost's frame when the overlay draws in a pass of its own).
    const VkFormat overlay_format = g_vk.hdr ? nativeplus::kLayerFormat : g_vk.format;
    const int overlay_hdr = !g_vk.hdr ? 0 : g_vk.space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ? 2 : 1;
    host_overlay_init(g_vk.device, g_vk.phys, g_vk.format, g_vk.queue, g_vk.family, overlay_hdr);
    // The graphs, each where it was put, drawn at each present in step with
    // its frame (host/perf_graphs.h); with F9 open the menu draws them
    // instead, as windows that move and size.
    host_overlay_set_late(
        [] {
            const HostSettings& h = host_settings_ref();
            return (h.frame_time_graph || h.cpu_busy_graph || h.gpu_busy_graph) && !ingame_menu_open();
        },
        [](float dw, float dh) { perf_graphs_overlay(dw, dh); });
    ingame_menu_init(g_vk.instance, g_vk.phys, g_vk.device, g_vk.family, g_vk.queue, overlay_format, n);
    if (g_vk.hdr && !nativeplus::present_init(g_vk.device, g_vk.phys, g_vk.format, g_vk.space, g_vk.extent)) {
        // Without its pass an HDR swapchain would be handed the SDR pass's values, read as PQ or
        // scRGB: the run goes on in SDR, the swapchain made again at the next present.
        host_log("Native+: the HDR presenting pass could not be made: SDR for this run");
        g_hdr_refused = true;
        g_swap_dirty.store(true);
    } else if (g_vk.hdr) {
        nativeplus::present_metadata(g_vk.device, g_vk.swapchain);
    }
    const bool pass = g_present_pass && present_pass_init(g_vk.device, g_vk.phys, g_vk.format);
    host_log("present: %s, V-Sync %s (%s); %u images (%u asked, the surface's least %u); %s", present_mode_name(g_vk.mode), vsync ? "on" : "off",
             why.c_str(), n, images, caps.minImageCount,
             pass ? "the picture, the overlay and the menu in one pass" : "the picture blitted, the overlay in a pass of its own");
    return true;
}

// Why the window has no picture, for the player (host_window_failure): `what`
// the driver or SDL would not do.
std::string g_no_picture;
bool no_picture(const std::string& what) {
    host_log("vulkan: %s", what.c_str());
    g_no_picture = gpu_search::told({gpu_search::Step::kWindow, gpu_search::kOk, {}, what, {}});
    return false;
}

bool vk_start() {
    std::uint32_t next = 0;
    const char* const* ext = SDL_Vulkan_GetInstanceExtensions(&next);
    if (!ext) return no_picture(std::string("SDL has no instance extensions: ") + SDL_GetError());
    if (!host_gpu_init(ext, next, true)) {
        host_log("vulkan: shared GPU device unavailable");
        g_no_picture = host_gpu_failure();
        return false;
    }
    const GpuHandles h = host_gpu_handles();
    g_vk.instance = static_cast<VkInstance>(h.instance);
    g_vk.phys = static_cast<VkPhysicalDevice>(h.physical);
    g_vk.device = static_cast<VkDevice>(h.device);
    g_vk.queue = static_cast<VkQueue>(h.queue);
    g_vk.present_queue = static_cast<VkQueue>(h.present_queue);
    for (int i = 0; i < 3; ++i) g_vk.fg_queues[i] = h.fg_queues[i];
    g_vk.family = h.family;
    g_vk.fg_async_family = h.fg_async_family;
    g_vk.latest_ready = h.fifo_latest_ready;
    g_vk.display_timing = h.display_timing;
    if (g_vk.display_timing) {
        g_vk.refresh_cycle = reinterpret_cast<PFN_vkGetRefreshCycleDurationGOOGLE>(vkGetDeviceProcAddr(g_vk.device, "vkGetRefreshCycleDurationGOOGLE"));
        g_vk.past_timing = reinterpret_cast<PFN_vkGetPastPresentationTimingGOOGLE>(vkGetDeviceProcAddr(g_vk.device, "vkGetPastPresentationTimingGOOGLE"));
        if (!g_vk.refresh_cycle || !g_vk.past_timing) g_vk.display_timing = false;
    }
    g_vk.full_screen_exclusive = h.full_screen_exclusive;
#if defined(_WIN32)
    if (g_vk.full_screen_exclusive) {
        g_vk.present_modes2 = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModes2EXT>(
            vkGetInstanceProcAddr(g_vk.instance, "vkGetPhysicalDeviceSurfacePresentModes2EXT"));
    }
#endif
    if (!SDL_Vulkan_CreateSurface(g_window, g_vk.instance, nullptr, &g_vk.surface))
        return no_picture(std::string("surface creation failed: ") + SDL_GetError());
    VkBool32 present = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(g_vk.phys, g_vk.family, g_vk.surface, &present);
    if (!present) return no_picture("the GPU queue family cannot present to this surface");
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &drv;
    vkGetPhysicalDeviceProperties2(g_vk.phys, &props2);
    const VkPhysicalDeviceProperties& props = props2.properties;
    g_vk.gpu_wait = present_gpu_wait_default(drv.driverID);
    // The first swapchain. A minimized window has nothing to make one for (its
    // surface is 0x0 under Windows): the presenting thread makes it once the
    // window is back, as after any other time it was minimized; until
    // 2026-12-27 such a start stayed black for good. One the driver could not
    // make is asked for again for a while (host/gpu_search.h).
    gpu_search::Search search;
    while (!vk_create_swapchain()) {
        if (surface_empty()) {
            host_log("vulkan: the window shows nothing (minimized); its swapchain is made once it is back");
            g_swap_dirty.store(true);
            break;
        }
        if (!search.again(static_cast<double>(host_clock_monotonic_ns()) * 1e-9, gpu_search::kOk))
            return no_picture("no swapchain: " + gpu_search::name(g_swapchain_said));
        SDL_PumpEvents();  // the window answers meanwhile
        host_sleep_us(static_cast<std::uint64_t>(gpu_search::kPause * 1e6));
    }
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = g_vk.family;
    vkCreateCommandPool(g_vk.device, &pci, nullptr, &g_vk.pool);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = g_vk.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = present_slots::kMost;
    vkAllocateCommandBuffers(g_vk.device, &cai, g_vk.cmds);
    g_vk.cmd = g_vk.cmds[0];
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    vkCreateSemaphore(g_vk.device, &sci, nullptr, &g_vk.acquire_sem);
    vkCreateSemaphore(g_vk.device, &sci, nullptr, &g_vk.render_sem);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (VkFence& f : g_vk.fences) vkCreateFence(g_vk.device, &fci, nullptr, &f);
    g_vk.fence = g_vk.fences[0];
    present_slots::wait_all = present_copies_wait;
    VkFenceCreateInfo afci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (VkFence& f : g_vk.acquire_fences)
        if (vkCreateFence(g_vk.device, &afci, nullptr, &f) != VK_SUCCESS) f = VK_NULL_HANDLE;
    g_vk.acquire_fence = g_vk.acquire_fences[0];
    g_vk.card_wait = present_card_wait() && host_gpu_timeline();  // (which says when the card has run dry)
    g_vk.ok = true;
    host_log("vulkan: %s, swapchain %ux%u, %zu images", props.deviceName, g_vk.extent.width, g_vk.extent.height,
             g_vk.images.size());
    host_log("present: the acquire %s; the renderer's recording submitted %s; the copy %s; the present %s",
             g_acquire_fence && g_vk.acquire_fence ? "waited for on this thread (a fence)" : "waited for on the GPU queue (a semaphore)",
             g_present_submit_always ? "before every blit" : "only when the flip's frame is still in it",
             present_copy_on_own_queue()
                 ? "on the presenter's own queue after its frame alone, once the frame's submissions are in the driver "
                   "(BBHOST_PRESENT_OWN_QUEUE=0: behind the game's queued work)"
             : g_present_own_queue && host_gpu_vendor_id() == 0x10de
                 ? "behind the game's queued work (NVIDIA: BBHOST_PRESENT_OWN_QUEUE=1 for its own queue)"
                 : "behind the game's queued work",
             g_vk.gpu_wait ? "after the frame is done on the GPU (a sleeping wait)" : "at once (the driver waits for the frame)");
    const bool own_copies = present_copy_on_own_queue();
    host_log("present: up to %u frames' copies under way (BBHOST_PRESENT_COPIES), %s; the present on %s; %s", present_copies(own_copies),
             g_present_later <= 0 || own_copies || present_copies(own_copies) < 2 ? "each presented as it is handed in"
             : g_vk.gpu_wait || g_present_later > 1                              ? "each presented once it has run (BBHOST_PRESENT_LATER=0: slept for one at a time)"
                                                    : "above 60 frames a second each presented once it has run (BBHOST_PRESENT_LATER=0: as it is handed in)",
             present_on_game_queue() || !g_vk.present_queue ? "the game's queue" : "the presenter's own queue",
             !g_vk.card_wait          ? "a late image is waited for by the program"
             : present_card_wait() > 1 ? "the graphics card waits for every image that is not back"
                                       : "the graphics card waits for a late image (BBHOST_PRESENT_CARD_WAIT=0: the program)");
    return true;
}

std::atomic<std::uint64_t> g_present_dropped{0};

// The FPS counter (host setting fps_counter), as Kyo's Agnosis counts its
// own: the game's frames, each from its start to the next one's on the
// performance counter (host_fps_frame_start), 1/period averaged over time -
// an EMA with a 2 s time constant, alpha = 1 - e^(-period / 2 s), so each
// frame weighs by its length and the average is frames over seconds - and
// the number shown three times a second. It used to count presents over the
// last second: the presenter shows the newest frame, and the count was the
// screen's (86 a second while the game made 152, until 2026-10-14) and
// nothing like the title screen's thousands.
// A change of more than 2x that holds for half a second (a loading screen's
// thousands of frames a second, then the world's 150) starts the average over
// from that half second's frames: at a 2 s time constant it would take 15 s
// to come down from 3000 to within a frame of 150.
constexpr double kFpsTau = 2.0;
constexpr std::uint64_t kFpsJumpNs = 500'000'000;
std::atomic<bool> g_fps_on{false};               // the setting, as the overlay last saw it
std::atomic<std::uint64_t> g_fps_last_ns{0};     // the last frame's start (0: none since the counter came on)
std::atomic<float> g_fps_avg{0.0f};              // frames a second (0: no period yet)
std::uint64_t g_fps_jump_ns = 0;                 // when the rate left [avg / 2, 2 avg] (the main loop's thread)
std::uint32_t g_fps_jump_frames = 0;

}  // namespace

void host_fps_frame_start() {
    if (!g_fps_on.load(std::memory_order_relaxed)) {
        if (g_fps_last_ns.load(std::memory_order_relaxed)) g_fps_last_ns.store(0, std::memory_order_relaxed);
        return;
    }
    const std::uint64_t now = host_clock_monotonic_ns();
    const std::uint64_t last = g_fps_last_ns.exchange(now, std::memory_order_relaxed);
    if (!last || now <= last) {  // the first frame since the counter came on: no period yet
        g_fps_avg.store(0.0f, std::memory_order_relaxed);
        g_fps_jump_ns = 0;
        return;
    }
    const double dt = static_cast<double>(now - last) * 1e-9;
    const double inst = 1.0 / dt;
    double avg = g_fps_avg.load(std::memory_order_relaxed);
    if (avg <= 0.0) {
        avg = inst;
    } else {
        avg += (1.0 - std::exp(-dt / kFpsTau)) * (inst - avg);
        if (inst > 2.0 * avg || inst < 0.5 * avg) {
            if (!g_fps_jump_ns) {
                g_fps_jump_ns = last;
                g_fps_jump_frames = 0;
            }
            ++g_fps_jump_frames;
            if (now - g_fps_jump_ns >= kFpsJumpNs) {
                avg = static_cast<double>(g_fps_jump_frames) / (static_cast<double>(now - g_fps_jump_ns) * 1e-9);
                g_fps_jump_ns = 0;
            }
        } else {
            g_fps_jump_ns = 0;
        }
    }
    g_fps_avg.store(static_cast<float>(avg), std::memory_order_relaxed);
}

namespace {

// The presenter's driver calls, for the slow-call registry (host/slow_calls.h).
constexpr slow_calls::Site kRebuildIdleSite{slow_calls::kDeviceIdle, "a swapchain rebuild"};
constexpr slow_calls::Site kAcquireSite{slow_calls::kAcquireImage, "the presenter"};
constexpr slow_calls::Site kAcquireAgainSite{slow_calls::kAcquireImage, "after a rebuild"};
constexpr slow_calls::Site kAcquiredSite{slow_calls::kWaitFences, "the acquired image"};
constexpr slow_calls::Site kOwnCopySite{slow_calls::kQueueSubmit, "the copy, on the presenter's queue"};
constexpr slow_calls::Site kCopySite{slow_calls::kQueueSubmit, "the copy"};
constexpr slow_calls::Site kCopyGpuSite{slow_calls::kWaitFences, "the copy on the GPU"};
constexpr slow_calls::Site kPresentSite{slow_calls::kQueuePresent, "present"};

// What the presenting thread is in, for the window's focus lines: " (the
// presenter 2.71 s into vkWaitForFences, the acquired image)" once it has been
// in one timed call for 100 ms or more, else nothing. A display that stops
// handing the swapchain's images back keeps the presenter seconds in its wait
// for one; whether a focus change came while it waited - and may have ended
// the wait - or after it was over is then in the log.
std::string presenter_in_call() {
    slow_calls::ThreadCall c;
    if (!slow_calls::thread_in_call(g_present_tid.load(std::memory_order_relaxed), 100'000'000ull, &c)) return {};
    char buf[192];
    if (c.ns >= 1'000'000'000ull) {
        std::snprintf(buf, sizeof(buf), " (the presenter %.2f s into %s, %s)", static_cast<double>(c.ns) / 1e9,
                      slow_calls::call_name(c.call), c.where);
    } else {
        std::snprintf(buf, sizeof(buf), " (the presenter %.0f ms into %s, %s)", static_cast<double>(c.ns) / 1e6,
                      slow_calls::call_name(c.call), c.where);
    }
    return buf;
}

// The presents' own pace (BBHOST_PRESENT_PACE=0: off). The limiter starts
// each frame on a fixed grid (engine/frame_rate.cpp), but a frame is presented
// once the GPU has it done, and how long that takes varies frame to frame:
// the presents - what PresentMon, CapFrameX and RTSS time, and what V-Sync
// puts on a refresh - wobbled by a millisecond and more around the grid (60
// at 180 Hz: presents 15-18.5 ms apart, and 3% of the pictures held one
// refresh long or short). So the presents get a grid of their own at the
// limiter's interval: a present that comes early waits for its slot (a
// high-resolution sleep, then a spin for the last millisecond); one a little
// late goes at once and keeps
// the grid; one later than half an interval (a hitch) starts it again. Every
// 60 presents the grid moves: later when 3 or more of them came late (by the
// latest lateness, so the wobble lands before the slot), earlier when none
// did and every one waited 1.5 ms or more (half of what they waited past
// 1 ms: the wait is latency). Off when the limiter does not wait (uncapped,
// a loading screen).
const bool g_present_pace = !present_env_off("BBHOST_PRESENT_PACE");

// The display's own refreshes (Windows), for the pacer's lock with V-Sync: a
// thread waits on each vertical blank of the window's monitor
// (D3DKMTWaitForVerticalBlankEvent, from gdi32 at run time) and keeps when
// the last one came and the period between them. Without it (Linux, a failed
// open) the grid is not locked.
std::atomic<std::int64_t> g_vblank_us{0};      // steady clock
std::atomic<std::int64_t> g_vblank_period_ns{0};  // averaged; 0 until measured
// The blanks seen coming further apart than the display's rate says (8% or
// more, averaged): a FreeSync, G-Sync or VRR display waiting for frames.
// Once seen it stays, for the run: V-Sync's On then acts as its Variable -
// no lock to a refresh that does not come on time, and no frame generation
// rate held to one that divides the refresh rate (host_display_vrr_seen).
std::atomic<bool> g_vrr_seen{false};
std::atomic<bool> g_vblank_started{false};
void* g_vblank_hwnd = nullptr;
#if defined(_WIN32)
struct KmtOpenFromHdc {
    HDC hdc;
    UINT adapter;
    LUID luid;
    UINT source;
};
struct KmtWaitVblank {
    UINT adapter;
    UINT device;
    UINT source;
};
struct KmtClose {
    UINT adapter;
};
void vblank_watch() {
    HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
    if (!gdi) gdi = LoadLibraryW(L"gdi32.dll");
    using OpenFn = LONG(APIENTRY*)(KmtOpenFromHdc*);
    using WaitFn = LONG(APIENTRY*)(const KmtWaitVblank*);
    using CloseFn = LONG(APIENTRY*)(const KmtClose*);
    const auto open = gdi ? reinterpret_cast<OpenFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromHdc"))) : nullptr;
    const auto wait = gdi ? reinterpret_cast<WaitFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTWaitForVerticalBlankEvent"))) : nullptr;
    const auto close = gdi ? reinterpret_cast<CloseFn>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTCloseAdapter"))) : nullptr;
    if (!open || !wait || !close) {
        host_log("present: no D3DKMT vertical-blank wait; the pacer is not locked to the display");
        return;
    }
    HMONITOR mon = nullptr;
    KmtOpenFromHdc o{};
    bool opened = false;
    std::int64_t last_ns = 0;
    double period = 0.0;
    std::uint32_t n = 0, fails = 0;
    for (;;) {
        // The window's monitor, looked at again every 256 refreshes (moved).
        if (!opened || (n & 255) == 0) {
            HMONITOR now_mon = MonitorFromWindow(static_cast<HWND>(g_vblank_hwnd), MONITOR_DEFAULTTOPRIMARY);
            if (!opened || now_mon != mon) {
                if (opened) close(reinterpret_cast<const KmtClose*>(&o.adapter));
                opened = false;
                MONITORINFOEXW mi{};
                mi.cbSize = sizeof(mi);
                HDC dc = GetMonitorInfoW(now_mon, &mi) ? CreateDCW(mi.szDevice, nullptr, nullptr, nullptr) : nullptr;
                o = KmtOpenFromHdc{};
                o.hdc = dc;
                opened = dc && open(&o) == 0;
                if (dc) DeleteDC(dc);
                mon = now_mon;
                period = 0.0;
                last_ns = 0;
                if (!opened) {
                    host_log("present: the monitor's adapter did not open for its vertical blanks; the pacer is not locked to the display");
                    g_vblank_period_ns.store(0);
                    return;
                }
            }
        }
        KmtWaitVblank w{o.adapter, 0, o.source};
        if (wait(&w) != 0) {
            if (++fails > 100) {
                host_log("present: the vertical-blank wait keeps failing; the pacer is not locked to the display");
                g_vblank_period_ns.store(0);
                return;
            }
            Sleep(5);
            continue;
        }
        const std::int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (last_ns) {
            const double d = static_cast<double>(t - last_ns);
            // A missed blank (twice the period or more) is not a period.
            if (period == 0.0) period = d;
            else if (d < period * 1.5) period += (d - period) * 0.02;
            if (++n > 60) g_vblank_period_ns.store(static_cast<std::int64_t>(period), std::memory_order_relaxed);
            if (n > 120 && (n & 31) == 0 && !g_vrr_seen.load(std::memory_order_relaxed)) {
                const float hz = host_display_refresh_hz();
                if (hz >= 30.0f && period > 1e9 / static_cast<double>(hz) * 1.08) {
                    g_vrr_seen.store(true, std::memory_order_relaxed);
                    host_log("present: the display's refreshes come %.3f ms apart on average, not every %.3f ms (%.0f Hz): it "
                             "refreshes when frames arrive (FreeSync, G-Sync or VRR); V-Sync's On acts as Variable from now on",
                             period / 1e6, 1e3 / static_cast<double>(hz), static_cast<double>(hz));
                }
            }
        }
        last_ns = t;
        g_vblank_us.store(t / 1000, std::memory_order_relaxed);
    }
}
#endif
void vblank_watch_start(void* hwnd) {
#if defined(_WIN32)
    if (!hwnd || g_vblank_started.exchange(true)) return;
    g_vblank_hwnd = hwnd;
    std::thread([] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        vblank_watch();
    }).detach();
#else
    (void)hwnd;
#endif
}

// The pacer's wait for a present's slot, up to `until_us` (the steady clock). Where the picture was held until its
// copy had run, the next one's copy goes in meanwhile if its flip comes: it is to run right behind its own frame
// (host/present_turns.h). Not in the last millisecond: recording it, behind the renderer's lock, can take that long.
void present_rest_until(std::int64_t until_us) {
    for (;;) {
        const std::int64_t left = until_us - std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now().time_since_epoch()).count();
        if (left <= 0) return;
        if (!g_held.showing || g_held.copying || left < 1000) {
            host_sleep_us(static_cast<std::uint64_t>(left));
            return;
        }
        if (!present_try_copy()) host_sleep_us(static_cast<std::uint64_t>(std::min<std::int64_t>(left, 250)));
    }
}

struct PresentPacer {
    std::int64_t interval_us = 0;
    std::int64_t slot_us = 0;  // the last present's slot, steady clock; 0: no grid
    std::uint32_t n = 0, late = 0;
    std::int64_t late_max_us = 0, early_min_us = 0;
    // For the log line, since the last one.
    std::uint64_t held = 0, late_total = 0, regrid = 0, later = 0, earlier = 0, waited_us = 0;

    static std::int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void window_reset() {
        n = late = 0;
        late_max_us = 0;
        early_min_us = INT64_MAX;
    }
    std::uint64_t locked = 0;  // presents put on the display's refresh phase (V-Sync)

    // `vsync`: FIFO, the picture shown at a refresh; `framegen`: AMD's
    // swapchain presents, and paces its own frames without V-Sync.
    void pace(bool vsync, bool framegen) {
        const std::int64_t want = g_present_pace && (vsync || !framegen) ? frame_rate_present_interval_us() : 0;
        if (want <= 0) {
            slot_us = 0;
            return;
        }
        std::int64_t now = now_us();
        if (!slot_us || std::llabs(want - interval_us) > interval_us / 50) {
            interval_us = want;
            slot_us = now;
            window_reset();
            return;
        }
        // A small change keeps the grid and takes the new interval: the steady pace (engine/steady_pace.h) moves a
        // percent at a time, and a grid left at the old interval ran off the frames' by that much every present.
        interval_us = want;
        std::int64_t next = slot_us + interval_us;
        // With V-Sync, at an interval of whole refreshes: the slot nearest
        // the grid's that is a fifth of a refresh after a blank, so every
        // present is in well before the refresh that shows it and the
        // wobble never carries one across a blank (60 at 180 Hz had 3% of
        // its pictures one refresh long or short).
        // Not under frame generation (BBHOST_PRESENT_LOCK_FG=1 to try): AMD's
        // swapchain presents the generated picture on its own timing after
        // ours, and locking ours put a third of them a refresh off at 90
        // shown at 180 Hz, where unlocked it was 7%.
        static const bool lock_fg = [] {
            const char* e = std::getenv("BBHOST_PRESENT_LOCK_FG");
            return e && e[0] == '1';
        }();
        if (vsync && !host_settings_ref().vrr && !g_vrr_seen.load(std::memory_order_relaxed) && (lock_fg || !framegen)) {
            const std::int64_t r_ns = g_vblank_period_ns.load(std::memory_order_relaxed);
            const std::int64_t vb = g_vblank_us.load(std::memory_order_relaxed);
            if (r_ns > 0 && vb && now - vb < 100000) {
                const double r = static_cast<double>(r_ns) / 1000.0;
                const double k = std::round(static_cast<double>(interval_us) / r);
                if (k >= 1.0 && std::fabs(static_cast<double>(interval_us) - k * r) < r * 0.02 * k) {
                    static const double frac = [] {
                        const char* e = std::getenv("BBHOST_VBLANK_PHASE");
                        return e && *e ? std::clamp(std::atof(e) / 100.0, 0.0, 0.99) : 0.2;
                    }();
                    const double phase0 = static_cast<double>(vb) + r * frac;
                    const double m = std::round((static_cast<double>(next) - phase0) / r);
                    next = static_cast<std::int64_t>(phase0 + m * r);
                    ++locked;
                }
            }
        }
        if (now > next + interval_us / 2) {
            slot_us = now;
            ++regrid;
            window_reset();
            return;
        }
        if (now >= next) {
            ++late;
            ++late_total;
            late_max_us = std::max(late_max_us, now - next);
        } else {
            const std::int64_t early = next - now;
            early_min_us = std::min(early_min_us, early);
            if (early > 1500) present_rest_until(next - 1000);
            while ((now = now_us()) < next) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            ++held;
            waited_us += static_cast<std::uint64_t>(early);
        }
        slot_us = next;
        if (++n < 60) return;
        if (late >= 3) {
            slot_us += std::min(late_max_us, interval_us / 4);
            ++later;
        } else if (late == 0 && early_min_us != INT64_MAX && early_min_us > 1500) {
            slot_us -= (early_min_us - 1000) / 2;
            ++earlier;
        }
        window_reset();
    }
};
PresentPacer g_pacer;

// What the presenting thread did over the last 300 presents, for the second
// `present:` line. Only that thread touches it.
struct PresentStats {
    std::uint64_t cpu_ns = 0;  // bb-present's own CPU time in vk_present
    std::uint64_t latency_ns = 0, latency_max_ns = 0, latency_n = 0;  // flip queued -> its present returned
    std::uint64_t on_arrival = 0;                                     // frames shown before their vblank (video.cpp)
    std::uint64_t submits_forced = 0, submits_left = 0;               // the renderer's recording, submitted here or not
    std::uint64_t one_pass = 0, blits = 0, clears = 0, overlay_passes = 0;
    std::uint64_t overlay_frames = 0, menu_frames = 0;
    std::uint64_t gpu_wait_us = 0, acquire_wait_us = 0;
    std::uint64_t own_queue = 0;  // copies on the presenter's own queue (present_copy_on_own_queue)
    std::uint64_t behind = 0;     // copies handed in while an earlier one was still to run
    unsigned most_under_way = 0;  // and the most under way at once
    std::uint64_t later = 0, later_us = 0;  // pictures held until their copy had run, and how long after it was handed in
};
PresentStats g_pstats;

// The newest frame the game has flipped, for vk_present to copy: false when
// none is waiting (the presenting thread's slot, below).
bool present_take(int& buffer, std::uint64_t& va, unsigned& w, unsigned& h, PresentFlip& flip);

// The first half of a present: a swapchain image acquired, the newest frame the
// game has flipped copied into it - the overlay and the menus over it - and the
// copy handed to the GPU. kNo: it gave up before it took a frame. `try_only`
// (from inside another picture's pacing): kNotYet where it would have to wait
// for the display. Under g_vk.mu.
enum class Copied { kNo, kNotYet, kYes };
Copied present_copy(Picture& pic, bool try_only) {
    pic.t_enter = std::chrono::steady_clock::now();
    if (!g_vk.ok) {
        return Copied::kNo;
    }
    // BBHOST_PRESENT_DELAY_US: pretend the display blocks us for this long, so
    // a run on a virtual display (Xvfb never blocks in acquire) can be checked
    // against what a real vsync does to the game's frame rate.
    static const long fake_wait_us = [] {
        const char* e = std::getenv("BBHOST_PRESENT_DELAY_US");
        return e ? std::strtol(e, nullptr, 10) : 0L;
    }();
    if (fake_wait_us > 0 && !try_only) host_sleep_us(static_cast<std::uint64_t>(fake_wait_us));
    // Wait for the previous present and acquire the next image *without* the
    // renderer lock: on a FIFO swapchain the acquire blocks until the display's
    // next vblank, and holding the GPU lock across that stalls the command
    // processor - the game's own thread - for most of a frame.
    present_step("waiting for the last present");
    // A command buffer, a fence and the rest for this copy; others may be under way.
    if (!present_slot_begin(try_only)) return Copied::kNotYet;
    // While the window is minimized nothing is acquired or presented (the
    // game's flips do not wait for this thread), and once it is back the
    // swapchain is made again for what the surface is then.
    static bool hidden = false;
    if (try_only && (hidden || g_swap_dirty.load() || !g_vk.swapchain)) return Copied::kNotYet;
    if (!try_only && surface_empty()) {
        if (!hidden) host_log("present: the window shows nothing (minimized); no frames presented until it is back");
        hidden = true;
        return Copied::kNo;
    }
    if (hidden) {
        hidden = false;
        host_log("present: the window is back; the swapchain is made again");
        g_swap_dirty.store(true);
    }
    // A V-Sync change has no surface event behind it, nor has Stay
    // borderless's, so the options screen asks for the rebuild the acquire
    // would otherwise never be told to do. A setting's ask waits until the
    // settings have stood a moment, and AMD's swapchain until it has presented
    // a few frames (g_rebuild_asked_ns); the frames meanwhile go to the
    // swapchain there is.
    const std::uint64_t asked_at = g_rebuild_asked_ns.load(std::memory_order_relaxed);
    const std::uint64_t since = asked_at ? host_clock_monotonic_ns() - asked_at : ~0ull;
    const bool settling = g_vk.swapchain && g_swap_dirty.load() &&
                          (since < kRebuildSettleNs || (framegen_active() && framegen_presents() < kFgMinPresents && since < kFgMinPresentsNs));
    if (!try_only && !settling && g_swap_dirty.load()) {
        present_settle();
        host_gpu_lock();
        framegen_end_for_idle();
        host_gpu_queue_lock();
        {
            slow_calls::Scope timed(kRebuildIdleSite);
            vkDeviceWaitIdle(g_vk.device);
        }
        host_gpu_queue_unlock();
        const bool remade = vk_create_swapchain();
        host_gpu_unlock();
        if (!remade) {
            // No swapchain: this frame is not presented, and the next tries
            // again (the surface can still be held by the one just ended).
            g_swap_dirty.store(true);
            return Copied::kNo;
        }
        // What this swapchain is decides the copy's way anew: its images, its mode, frame generation's or not.
        if (!present_slot_begin(false)) return Copied::kNo;
    }
    if (!g_vk.swapchain) {
        // A rebuild that failed: nothing to acquire from until one is made.
        g_swap_dirty.store(true);
        host_sleep_us(20'000);
        return Copied::kNo;
    }
    present_step("acquiring an image");
    // The image is ours once the acquire's fence signals (or, the old way, once
    // the GPU has waited on its semaphore: BBHOST_PRESENT_ACQUIRE_FENCE=0).
    // AMD's frame generation swapchain is acquired as its sample does, with a
    // semaphore.
    bool by_fence = false;
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    VkFence acquire_fence = VK_NULL_HANDLE;
    const auto acquire_way = [&] {
        by_fence = g_acquire_fence && g_vk.acquire_fence && !framegen_active();
        acquire_sem = by_fence ? VK_NULL_HANDLE : g_vk.acquire_sem;
        acquire_fence = by_fence ? g_vk.acquire_fence : VK_NULL_HANDLE;
    };
    acquire_way();
    const bool in_hand = g_vk.in_hand;  // (by_fence: only then is one kept)
    if (by_fence && !in_hand) vkResetFences(g_vk.device, 1, &g_vk.acquire_fence);
    std::uint32_t idx = g_vk.in_hand_idx;
    // A bounded wait: a window nobody sees gets no frame callbacks on Wayland
    // (a Steam Deck's blanked screen, a minimized window), and an acquire
    // without a timeout then waited for ever - the presenter stuck, the game
    // waiting on its flips (two runs frozen 20 s into the title, "acquiring an
    // image (43.4 s)"). Past 100 ms this frame is not presented; the game goes
    // on and the next frame tries again.
    VkResult r;
    ImageWait image;
    bool on_card = false;  // the image is not the presenter's, and the card waits for it (copy_image_wait)
    if (in_hand) {
        r = VK_SUCCESS;
    } else if (try_only) {
        r = by_fence ? ImageWait::ask(0, &idx) : VK_NOT_READY;
        if (r == VK_ERROR_OUT_OF_DATE_KHR) g_swap_dirty.store(true);  // (made again at the next picture's own turn)
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return Copied::kNotYet;
    } else {
        slow_calls::Scope timed(kAcquireSite);
        r = by_fence ? image.acquire(&idx)
                     : (framegen_active() ? framegen_acquire : vkAcquireNextImageKHR)(g_vk.device, g_vk.swapchain, kAcquireMost, acquire_sem,
                                                                                      acquire_fence, &idx);
    }
    if (r == VK_TIMEOUT || r == VK_NOT_READY) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 4) host_log("present: no swapchain image within 100 ms (the window is not being shown?); frame not presented");
        return Copied::kNo;
    }
    // SUBOPTIMAL is a success: the image is ours and can be presented. Windows
    // can say it every frame (borderless fullscreen after an alt-tab), and a
    // rebuild each time - a whole-device wait and a new swapchain a frame - is
    // a storm (GPU 62% -> 98% on an AMD iGPU). So this frame is presented, and
    // the next one rebuilds only if the surface's size really changed.
    if (r == VK_SUBOPTIMAL_KHR) {
        if (surface_size_changed()) g_swap_dirty.store(true);
        r = VK_SUCCESS;
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        present_settle();
        host_gpu_lock();
        framegen_end_for_idle();
        host_gpu_queue_lock();
        {
            slow_calls::Scope timed(kRebuildIdleSite);
            vkDeviceWaitIdle(g_vk.device);
        }
        host_gpu_queue_unlock();
        const bool remade = vk_create_swapchain();
        host_gpu_unlock();
        if (!remade || !present_slot_begin(false)) {
            return Copied::kNo;
        }
        acquire_way();
        image.begin();
        if (by_fence) vkResetFences(g_vk.device, 1, &g_vk.acquire_fence);
        slow_calls::Scope timed(kAcquireAgainSite);
        // Bounded as the first acquire is (100 ms): unbounded, a swapchain that
        // gave no image held the presenter - and the picture - for good.
        r = (framegen_active() ? framegen_acquire : vkAcquireNextImageKHR)(g_vk.device, g_vk.swapchain, kAcquireMost, acquire_sem,
                                                                               acquire_fence, &idx);
        if (r == VK_SUBOPTIMAL_KHR) r = VK_SUCCESS;  // ours all the same: not presenting it would keep it for ever
        if (r == VK_TIMEOUT || r == VK_NOT_READY) return Copied::kNo;
    }
    if (r != VK_SUCCESS) {
        return Copied::kNo;
    }
    if (by_fence && try_only) {
        // Not the presenter's yet: kept for the next try, or for its own turn.
        g_vk.in_hand = true;
        g_vk.in_hand_idx = idx;
        g_vk.in_hand_slot = present_slots::current;
        on_card = !ImageWait::back();
        if (!on_card) {
            image.on_time();
        } else if (!present_card_waits_now()) {
            return Copied::kNotYet;
        }
    } else if (by_fence) {
        // Until the display lets go of the image. With FIFO and frames queued
        // that is a vblank away; this thread sleeps through it, and the
        // renderer's queue never waits for the display.
        present_step("waiting for the acquired image");
        slow_calls::Scope timed(kAcquiredSite, 0, true);  // its clock reads the figure's too
        const std::uint64_t shown = image.shown_ns;
        on_card = !image.wait();
        const std::uint64_t took = timed.end();
        g_pstats.acquire_wait_us += (took - std::min(took, image.shown_ns - shown)) / 1000;
        if (g_present_quit) return Copied::kNo;
    }
    g_vk.in_hand = false;
    pic.t_enter += std::chrono::nanoseconds(image.shown_ns);  // (held pictures' presents are none of the wait for the display)
    // The frame: the newest the game has flipped, taken now - after the waits
    // above, which last a GPU frame when the GPU is behind - not before them.
    // A frame taken first was copied a frame later, from a display buffer the
    // game may have begun a newer frame in by then (it draws in a buffer again
    // once a later flip has completed), behind that frame's first passes: the
    // frame shown half drawn, the effects - drawn late in a frame - flickering
    // while the GPU was ~100% busy (Kyo, 2026-10-14). The image is acquired, so
    // without a newer frame the last one is shown again.
    static int buffer_index = 0;
    static std::uint64_t display_va = 0;
    static unsigned display_w = 0, display_h = 0;
    static std::uint64_t display_copy = 0;  // the frame's display copy (Native+ HDR's pairing count), kept for a frame shown again
    PresentFlip& flip = pic.flip;
    const bool fresh = pic.fresh = present_take(buffer_index, display_va, display_w, display_h, flip);
    if (fresh) display_copy = flip.display_copy;
    if (!fresh) flip = PresentFlip{};
    perf_graphs_present(fresh);  // the graphs' samples, a bar a frame shown (host/perf_graphs.h)
    pic.t_acquired = std::chrono::steady_clock::now();
    // Queued draws land before the blit: submissions on one queue execute in
    // submission order, so submitting them first is enough. Waiting for them
    // to finish (host_gpu_flush) held the renderer lock through a GPU drain on
    // every presented frame - about 13 ms a frame in the world, all of it the
    // command processor blocked. BBHOST_PRESENT_FLUSH=1 (checks) waits again.
    // And only when the flip's frame is not in a submission yet: by then the
    // recording is usually the next frame's (host_gpu_submit_for_flip).
    static const bool present_flush = [] {
        const char* e = std::getenv("BBHOST_PRESENT_FLUSH");
        return e && e[0] == '1';
    }();
    present_step("submitting the renderer's work");
    if (present_flush) {
        host_gpu_flush();
        ++g_pstats.submits_forced;
    } else if (host_gpu_submit_for_flip(g_present_submit_always ? ~0ull : flip.submit_need)) {
        ++g_pstats.submits_forced;
    } else {
        ++g_pstats.submits_left;
    }
    pic.t_flushed = std::chrono::steady_clock::now();
    // The copy before this one is in the driver before the lock is taken, so that the few waits for the submission thread
    // made under it - FSR's targets made again (host/present_slots.h wait_all), new pictures of the menus - hold nobody up.
    // Not where that thread keeps one back for its image: what brings the image may be a picture this thread still holds.
    // (Such a wait then lasts as long as the card may stand for an image.)
    if (host_gpu_submitted(g_vk.kept_ticket)) host_gpu_wait_submitted(g_vk.last_ticket);
    // Its present waits for its copy where that is the way (host/present_turns.h), and behind the ones that do. (Here:
    // whether an overlay is in the process is looked for under no lock.)
    pic.later = try_only || g_held.n || on_card ||
                (g_held.on && (flip.after_copy || g_vk.gpu_wait || g_present_later > 1 || present_overlay_could_pass()));
    present_step("taking the renderer lock");
    host_gpu_lock();
    bool locked = true;
    struct Unlock {
        bool& locked;
        ~Unlock() {
            if (locked) host_gpu_unlock();
        }
    } unlock{locked};
    pic.t_locked = std::chrono::steady_clock::now();
    vkResetFences(g_vk.device, 1, &g_vk.fence);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(g_vk.cmd, &bi);
    host_gpu_busy_present_begin(g_vk.cmd);  // the busy meter's first timestamp (host/gpu_busy.cpp)
    host_gpu_present_markers(g_vk.cmd, false);  // the device-loss markers, while they are on (host/gpu_markers.h)
    // The picture's rectangle (fit_picture); what it does not cover is black.
    VkRect2D area{{0, 0}, g_vk.extent};
    if (display_w && display_h) {
        const FitRect f = fit_picture(static_cast<float>(g_vk.extent.width), static_cast<float>(g_vk.extent.height),
                                      static_cast<float>(display_w), static_cast<float>(display_h));
        const auto x0 = static_cast<std::int32_t>(std::lround(f.x)), y0 = static_cast<std::int32_t>(std::lround(f.y));
        const auto x1 = static_cast<std::int32_t>(std::lround(f.x + f.w)), y1 = static_cast<std::int32_t>(std::lround(f.y + f.h));
        if (x1 > x0 && y1 > y0) area = {{x0, y0}, {static_cast<std::uint32_t>(x1 - x0), static_cast<std::uint32_t>(y1 - y0)}};
    }
    // Another shape than 16:9: the game's menus, loading screens and movies
    // are the 1920x1080 stage in the middle of the picture (Scaleform's
    // show-all), and with no scene drawn - the title, a load, a movie -
    // nothing around it but the frame's clear, a flat grey. Then only the
    // stage's part of the picture is shown, black beside it on a wider
    // screen or above and below it on a taller one (the Steam Deck's 16:10).
    std::uint32_t src_x = 0, src_y = 0, src_w = display_w, src_h = display_h;
    VkRect2D shown = area;
    const std::uint64_t w9 = static_cast<std::uint64_t>(display_w) * 9, h16 = static_cast<std::uint64_t>(display_h) * 16;
    if (display_w && display_h && (w9 > h16 + 9 || h16 > w9 + 16) && stage_only_now()) {
        if (w9 > h16) {
            src_w = (display_h * 16 + 4) / 9;
            src_x = (display_w - src_w) / 2;
        } else {
            src_h = (display_w * 9 + 8) / 16;
            src_y = (display_h - src_h) / 2;
        }
        const double kx = static_cast<double>(area.extent.width) / static_cast<double>(display_w);
        const double ky = static_cast<double>(area.extent.height) / static_cast<double>(display_h);
        shown.offset.x = area.offset.x + static_cast<std::int32_t>(std::lround(src_x * kx));
        shown.offset.y = area.offset.y + static_cast<std::int32_t>(std::lround(src_y * ky));
        shown.extent.width = static_cast<std::uint32_t>(std::lround(src_w * kx));
        shown.extent.height = static_cast<std::uint32_t>(std::lround(src_h * ky));
    }
    const bool bars = shown.extent.width != g_vk.extent.width || shown.extent.height != g_vk.extent.height;
    const float overlay_w = static_cast<float>(display_w ? display_w : g_vk.extent.width);
    const float overlay_h = static_cast<float>(display_h ? display_h : g_vk.extent.height);
    // The menu draws the graphs where the overlay would (host/perf_graphs.h).
    perf_graphs_set_view(PerfGraphView{static_cast<float>(area.offset.x), static_cast<float>(area.offset.y),
                                       static_cast<float>(area.extent.width), static_cast<float>(area.extent.height), overlay_w, overlay_h});
    // The swapchain image is written from the stage its acquire is waited at.
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    bool recorded = false;
    if (g_vk.hdr && nativeplus::present_ready() && idx < g_vk.views.size() && g_vk.views[idx]) {
        // Native+ HDR (host/nativeplus_present.h): the menus into the layer, then one pass over the
        // swapchain image - the picture (magnified linearly: FSR 1 is the SDR path's), the HUD's
        // share of it at HUD Brightness, the layer, HDR10 or scRGB - and the overlay drawn over it
        // in that pass.
        PresentSource src;
        void* image = nullptr;
        std::uint32_t format = 0, iw = 0, ih = 0;
        const bool have = display_va && host_gpu_display_image(display_va, &image, &format, &iw, &ih);
        if (have) {
            src.image = static_cast<VkImage>(image);
            src.format = static_cast<VkFormat>(format);
            src.guest = static_cast<VkFormat>(host_gpu_display_guest_format(display_va));
            src.width = iw;
            src.height = ih;
            src.x = std::min(src_x, iw);
            src.y = std::min(src_y, ih);
            src.w = src_w && src.x + src_w <= iw ? src_w : iw - src.x;
            src.h = src_h && src.y + src_h <= ih ? src_h : ih - src.y;
        }
        // The HUD's share of the display buffer shown: the image the display copy that drew the
        // picture wrote beside it, so the two are one frame's whatever the game has recorded since.
        nativeplus::HudShare share;
        const bool snap = have && nativeplus::hud_share_for_display(display_va, share);
        nativeplus::present_note(have, snap ? &share : nullptr, display_copy);
        // HDR metadata again once the peak or Game Brightness has moved and rested.
        const float paper = nativeplus::settings().hdr_paper_white.load();
        nativeplus::present_metadata_follow(g_vk.device, g_vk.swapchain);
        nativeplus::present_layer_begin(g_vk.cmd);
        const bool menu = ingame_menu_record_in_pass(g_vk.cmd, g_vk.extent);
        nativeplus::present_layer_end(g_vk.cmd);
        nativeplus::present_frame(g_vk.cmd, g_vk.images[idx], g_vk.views[idx], g_vk.extent, shown, have ? &src : nullptr,
                                  snap ? &share : nullptr, menu);
        // The overlay over the picture in the same pass, at Game Brightness (as the layer showed it).
        host_overlay_set_hdr_white(paper);
        const std::uint32_t verts = host_overlay_record(g_vk.cmd, area, overlay_w, overlay_h);
        present_pass_end(g_vk.cmd, g_vk.images[idx]);
        // Frame generation's HUD-less picture of this frame (host/framegen.h), by the same pass:
        // the frame's copy from before its HUD, tone mapped and encoded as the frame was. Without
        // it no HDR frame was ever one to generate after - the game held to half the refresh rate
        // by Frame generation and nothing generated.
        if (have && framegen_active()) {
            FramegenHudless fh;
            if (framegen_frame_begin(g_vk.cmd, display_va, src.x, src.y, src.w, src.h, fh)) {
                PresentSource copy;
                copy.image = fh.copy;
                copy.format = fh.copy_format;
                copy.guest = src.guest;
                copy.width = fh.copy_w;
                copy.height = fh.copy_h;
                copy.x = fh.x;
                copy.y = fh.y;
                copy.w = fh.w;
                copy.h = fh.h;
                if (nativeplus::present_hudless(g_vk.cmd, fh.target_view, fh.extent, shown, copy)) framegen_frame_end(g_vk.cmd);
            }
        }
        recorded = true;
        wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        ++g_pstats.one_pass;
        g_pstats.overlay_frames += verts != 0;
        g_pstats.menu_frames += menu;
    }
    if (!recorded && g_present_pass && present_pass_ready() && idx < g_vk.views.size() && g_vk.views[idx]) {
        // One rendering (host/present_pass.h): the picture, the overlay and the
        // menu, the bars its clear. Not for a picture smaller than its
        // rectangle: FSR's upscale, on the blit's path below.
        PresentSource src;
        void* image = nullptr;
        std::uint32_t format = 0, iw = 0, ih = 0;
        const bool have = display_va && host_gpu_display_image(display_va, &image, &format, &iw, &ih);
        bool magnified = false;
        if (have) {
            src.image = static_cast<VkImage>(image);
            src.format = static_cast<VkFormat>(format);
            src.width = iw;
            src.height = ih;
            // The region render_blit_display_locked takes: the registered
            // size, inside the target (which may carry tiling padding rows).
            src.x = std::min(src_x, iw);
            src.y = std::min(src_y, ih);
            src.w = src_w && src.x + src_w <= iw ? src_w : iw - src.x;
            src.h = src_h && src.y + src_h <= ih ? src_h : ih - src.y;
            magnified = src.w <= shown.extent.width && src.h <= shown.extent.height &&
                        (src.w < shown.extent.width || src.h < shown.extent.height);
        }
        if (!magnified) {
            // Dark red (cycling with the buffer index) when the renderer has
            // not produced the frame yet, as the blit's path clears.
            const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            const float none[4] = {0.06f + 0.04f * static_cast<float>(buffer_index % 3), 0.0f, 0.02f, 1.0f};
            if (present_pass_begin(g_vk.cmd, g_vk.images[idx], g_vk.views[idx], g_vk.extent, shown, have ? &src : nullptr,
                                   have ? black : none)) {
                const std::uint32_t verts = host_overlay_record(g_vk.cmd, area, overlay_w, overlay_h);
                // The menus (F9, F10) over everything else (host/ingame_menu.h).
                const bool menu = ingame_menu_record_in_pass(g_vk.cmd, g_vk.extent);
                present_pass_end(g_vk.cmd, g_vk.images[idx]);
                if (have && framegen_active())
                    framegen_frame(g_vk.cmd, display_va, shown.offset, shown.extent, static_cast<std::int32_t>(src.x),
                                   static_cast<std::int32_t>(src.y), src.w, src.h, false);
                recorded = true;
                wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                ++g_pstats.one_pass;
                g_pstats.overlay_frames += verts != 0;
                g_pstats.menu_frames += menu;
            }
        }
    }
    if (!recorded) {
        // The renderer's writes to what the blit reads - the frame taken at its
        // flip, or the display buffer - are in earlier submissions on this queue;
        // submission order alone does not make them visible to this read.
        VkMemoryBarrier frame_written{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        frame_written.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        frame_written.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(g_vk.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &frame_written, 0,
                             nullptr, 0, nullptr);
        VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = g_vk.images[idx];
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        // From the stage the submission waits for the acquire at (wait_stage,
        // below): from the top of the pipe, the layout change was not ordered
        // after the acquire, and could rewrite the image while the presentation
        // engine still read it (the validation layer's WRITE_AFTER_READ).
        vkCmdPipelineBarrier(g_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &to_dst);
        if (bars) {
            const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(g_vk.cmd, g_vk.images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            VkMemoryBarrier cleared{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            cleared.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(g_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cleared, 0, nullptr, 0,
                                 nullptr);
            ++g_pstats.clears;
        }
        // Blit the game's display buffer; dark red (cycling with the buffer
        // index) when the renderer has not produced it yet.
        void* const storage_view = g_vk.storage && idx < g_vk.views.size() ? static_cast<void*>(g_vk.views[idx]) : nullptr;
        bool by_fsr = false;  // a picture smaller than its rectangle, upscaled by FSR 1 (host/fsr.cpp)
        if (!display_va || !host_gpu_blit_display(g_vk.cmd, display_va, g_vk.images[idx], shown.offset.x, shown.offset.y,
                                                  shown.extent.width, shown.extent.height, src_w, src_h, src_x, src_y, storage_view,
                                                  &by_fsr)) {
            VkClearColorValue color{{0.06f + 0.04f * (buffer_index % 3), 0.0f, 0.02f, 1.0f}};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(g_vk.cmd, g_vk.images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
            ++g_pstats.clears;
        } else {
            ++g_pstats.blits;
            if (framegen_active())
                framegen_frame(g_vk.cmd, display_va, shown.offset, shown.extent, static_cast<std::int32_t>(src_x),
                               static_cast<std::int32_t>(src_y), src_w, src_h, by_fsr);
        }
        // The host overlay goes over the game's frame: the pointer now, the text
        // box and the options screen later; then the menus, a plugin's in-game
        // menu among them (up while F10 is closed). Drawing needs
        // the image as a colour attachment rather than a transfer destination.
        bool as_colour = false;  // the image was moved to the colour-attachment layout, whether or not the overlay then drew
        if (idx < g_vk.views.size() && g_vk.views[idx] && (!host_overlay_empty() || ingame_menu_open() || plugin_panel_overlay_shown())) {
            VkImageMemoryBarrier to_colour = to_dst;
            to_colour.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_colour.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            to_colour.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_colour.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(g_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &to_colour);
            as_colour = true;
            const bool overlaid = host_overlay_draw(g_vk.device, g_vk.cmd, g_vk.images[idx], g_vk.views[idx], g_vk.extent, area,
                                                    overlay_w, overlay_h);
            g_pstats.overlay_passes += overlaid;
            g_pstats.overlay_frames += overlaid;
            // The menus (F9, F10) over everything else (host/ingame_menu.h).
            g_pstats.overlay_passes += ingame_menu_open();
            g_pstats.menu_frames += ingame_menu_open();
            ingame_menu_record(g_vk.cmd, g_vk.views[idx], g_vk.extent);
        }
        // From the layout the image is in: colour attachment once the overlay's
        // barrier ran, even when it then drew nothing (it said transfer
        // destination then - the validation layer's layout mismatch, and what a
        // driver that keeps colour compressed would read wrongly).
        VkImageMemoryBarrier to_present = to_dst;
        to_present.oldLayout = as_colour ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.srcAccessMask = as_colour ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        to_present.dstAccessMask = 0;
        vkCmdPipelineBarrier(g_vk.cmd,
                             as_colour ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_present);
    }
    host_gpu_present_markers(g_vk.cmd, true);
    host_gpu_busy_present_end(g_vk.cmd, flip.submit_need);  // counted as on its way from here: it is always submitted below
    vkEndCommandBuffer(g_vk.cmd);
    pic.t_recorded = std::chrono::steady_clock::now();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = by_fence ? 0 : 1;
    si.pWaitSemaphores = by_fence ? nullptr : &acquire_sem;
    si.pWaitDstStageMask = by_fence ? nullptr : &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_vk.cmd;
    const VkSemaphore rendered = idx < g_vk.render_sems.size() && g_vk.render_sems[idx] ? g_vk.render_sems[idx] : g_vk.render_sem;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &rendered;
    present_step("submitting the blit");
    // On the presenter's own queue (present_slot_begin): it waits on the GPU
    // for the frame's submissions only, on the game's timeline. Registered on
    // the slot being recorded, under the renderer's lock, so nothing it reads
    // is freed under it (host_gpu_present_reads_locked).
    const VkSemaphore game_tl = static_cast<VkSemaphore>(host_gpu_timeline());
    const VkSemaphore present_tl = static_cast<VkSemaphore>(host_gpu_present_timeline());
    const bool own_queue =
        g_vk.copy_own && by_fence && g_vk.present_queue && game_tl && present_tl && flip.submit_need != ~0ull;
    std::uint64_t& ticket = pic.ticket;
    bool handed_in = true;
    if (own_queue) {
        const std::uint64_t value = ++g_vk.present_value;
        host_gpu_present_reads_locked(value);
        host_gpu_unlock();
        locked = false;
        // The frame's submissions in the driver's queue first: nothing the
        // copy and the present below wait for on the GPU is then still to be
        // handed over by a thread that may need the driver's lock to do it.
        present_step("waiting for the frame's submissions to reach the driver");
        host_gpu_wait_work_submitted(flip.submit_need);
        const VkSemaphore signals[2] = {rendered, present_tl};
        const std::uint64_t signal_values[2] = {0, value};  // the binary semaphore's is ignored
        const std::uint64_t frame_value = flip.submit_need;
        const VkPipelineStageFlags frame_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ti.waitSemaphoreValueCount = 1;
        ti.pWaitSemaphoreValues = &frame_value;
        ti.signalSemaphoreValueCount = 2;
        ti.pSignalSemaphoreValues = signal_values;
        VkSubmitInfo own{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        own.pNext = &ti;
        own.waitSemaphoreCount = 1;
        own.pWaitSemaphores = &game_tl;
        own.pWaitDstStageMask = &frame_stage;
        own.commandBufferCount = 1;
        own.pCommandBuffers = &g_vk.cmd;
        own.signalSemaphoreCount = 2;
        own.pSignalSemaphores = signals;
        VkResult sr;
        {
            slow_calls::Scope timed(kOwnCopySite);
            sr = vkQueueSubmit(g_vk.present_queue, 1, &own, g_vk.fence);
        }
        if (sr != VK_SUCCESS) {
            handed_in = false;
            // Nothing waits for a copy that never went in (present_reads_wait).
            VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
            ssi.semaphore = present_tl;
            ssi.value = value;
            vkSignalSemaphore(g_vk.device, &ssi);
            static std::atomic<int> said{0};
            if (said.fetch_add(1) < 4) host_log("present: the copy's submit on the presenter's queue failed (%d)", static_cast<int>(sr));
        }
        ++g_pstats.own_queue;
    } else if ((ticket = host_gpu_submit_presenter(g_vk.cmd, by_fence ? VK_NULL_HANDLE : acquire_sem, wait_stage, rendered, g_vk.fence,
                                                   on_card ? copy_image_wait : nullptr, present_slots::current))) {
        // Through the submission thread when it runs: queued behind the game's
        // work under the renderer's lock, which then goes at once - the kernel's
        // ~1.3 ms of vkQueueSubmit on a Steam Deck, held under it, cost the
        // command processor ~1.5 ms a frame. Only presenting waits for the
        // submission to have gone in.
        host_gpu_unlock();
        locked = false;
        if (on_card) g_vk.kept_ticket = ticket;
        if (!pic.later) host_gpu_wait_submitted(ticket);  // (bb-copy-wait waits for it)
    } else {
        host_gpu_queue_lock();
        {
            slow_calls::Scope timed(kCopySite);
            vkQueueSubmit(g_vk.queue, 1, &si, g_vk.fence);
        }
        host_gpu_queue_unlock();
        host_gpu_unlock();
        locked = false;
    }
    present_slot_handed_in(handed_in);
    g_pstats.behind += g_vk.n_under_way > 1;
    g_pstats.most_under_way = std::max(g_pstats.most_under_way, g_vk.n_under_way);
    g_vk.last_ticket = ticket;
    pic.idx = idx;
    pic.slot = present_slots::current;
    pic.rendered = rendered;
    pic.own_queue = own_queue;
    pic.later = pic.later && handed_in;  // (nothing would say that a copy which never went in has run)
    pic.t_submitted = std::chrono::steady_clock::now();
    return Copied::kYes;
}

// The next picture's copy from inside another's pacing: true once it is handed
// in, the picture held.
bool present_try_copy() {
    if (!g_held.on || !g_held.showing || g_held.copying) return false;
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        if (g_present_quit || present_turns::next(g_present_next.has, g_held.n + 1, false, g_held.most) != present_turns::Turn::kCopy)
            return false;
    }
    Picture pic;
    g_held.copying = true;
    const Copied c = present_copy(pic, true);
    g_held.copying = false;
    if (c == Copied::kYes) present_hold(pic);
    present_step("pacing");
    return c == Copied::kYes;
}

// The second half: the present, once the copy has run where the driver would
// poll for it or an overlay's draw would pass it, at the pacer's time. Under
// g_vk.mu.
void present_show(Picture& pic) {
    const auto us = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
    };
    // The frame done on the GPU before the present is asked for, on no lock
    // (BBHOST_PRESENT_GPU_WAIT). Bounded: a lost device signals nothing.
    // The same for a copy that an overlay's draw inside the present could pass.
    const VkQueue present_on = g_vk.present_queue && !present_on_game_queue() ? g_vk.present_queue : g_vk.queue;
    if (!pic.later && (g_vk.gpu_wait || (!pic.own_queue && present_overlay_could_pass()))) {
        present_step("waiting for the frame on the GPU");
        slow_calls::Scope timed(kCopyGpuSite);
        vkWaitForFences(g_vk.device, 1, &g_vk.fences[pic.slot], VK_TRUE, 1000000000ull);
    }
    const auto t_gpu_done = std::chrono::steady_clock::now();
    present_step("pacing");
    if (g_present_pace && (g_vk.mode == VK_PRESENT_MODE_FIFO_KHR || g_vk.mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR) && g_window)
        vblank_watch_start(SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    // The display lock (host/display_lock.h): where it holds frames to slots the
    // presents' own pacer stands aside - the compositor shows each at its slot.
    display_lock_ask_cycle();
    const int dl_n = display_lock_refreshes();
    g_dl_refreshes.store(dl_n, std::memory_order_relaxed);
    g_held.showing = pic.later;
    if (!dl_n) g_pacer.pace(g_vk.mode == VK_PRESENT_MODE_FIFO_KHR || g_vk.mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR, framegen_active());
    g_held.showing = false;
    const auto t_paced = std::chrono::steady_clock::now();
    // The present itself goes on this thread's own queue, with no lock: it can
    // block - Xvfb copies the image inside it, ~20 ms a frame, and a full FIFO
    // waits for the display - and under the renderer's lock that held the
    // command processor for 44% of the time. A device with one queue
    // (or BBHOST_PRESENT_GAME_QUEUE=1) presents
    // on the renderer's under its queue lock (the submission thread's blit is
    // in; what the game queued since need not be), and with no submission
    // thread under the renderer's lock too, which is what orders the command
    // processor's own submits there.
    bool queue_held = false, locked = false;
    if (present_on == g_vk.queue) {
        if (!pic.ticket) {
            host_gpu_lock();
            locked = true;
        }
        host_gpu_queue_lock_only();
        queue_held = true;
    }
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &pic.rendered;
    pi.swapchainCount = 1;
    pi.pSwapchains = &g_vk.swapchain;
    pi.pImageIndices = &pic.idx;
    // Under the display lock each present carries an id, so the compositor
    // says when it showed it, and on slots the time of its slot.
    VkPresentTimeGOOGLE dl_time{};
    VkPresentTimesInfoGOOGLE dl_times{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE};
    if (g_vk.display_timing && g_dlock_wanted && g_dl.cycle && !framegen_active()) {
        dl_time.presentID = g_dl.next_id++;
        if (dl_n && g_dl.chooser.has_grid()) {  // (the grid: a shown time is back)
            const std::int64_t now = dl_now_ns();
            const std::int64_t slot = g_dl.chooser.choose(dl_time.presentID, now, dl_n);
            dl_time.desiredPresentTime = static_cast<std::uint64_t>(g_dl.chooser.desired(slot));
            g_dl.sent.push_back({dl_time.presentID, slot, slot - now >= g_dl.steer.target() - 1000000});
            if (g_dl.sent.size() > 64) g_dl.sent.pop_front();
            ++g_dl.slotted;
            if (g_dl.chooser.late_present()) {
                ++g_dl.late_presents;
                g_dl.steer.quick();
            } else if (g_dl.steer.add(slot - now)) {
                g_dl_steer_ns.store(g_dl.steer.ask(), std::memory_order_relaxed);
            }
        } else {
            g_dl.chooser.restart();
            g_dl.steer.reset();
            g_dl_steer_ns.store(0, std::memory_order_relaxed);
        }
        dl_times.swapchainCount = 1;
        dl_times.pTimes = &dl_time;
        dl_times.pNext = pi.pNext;
        pi.pNext = &dl_times;
    }
    present_step("presenting");
    VkResult pr;
    pace_trace::note(pace_trace::kPresent);
    perf_graphs_frame_presented(pic.fresh);  // the Frame time graph's sample, after the pacer's hold
    {
        slow_calls::Scope timed(kPresentSite);
        pr = (framegen_active() ? framegen_present : vkQueuePresentKHR)(present_on, &pi);
    }
    pace_trace::note(pace_trace::kPresented);
    if (queue_held) host_gpu_queue_unlock();
    if (locked) {
        host_gpu_unlock();
        locked = false;
    }
    display_lock_read_times();
    display_lock_report(dl_n);
    // The next frame rebuilds first when the present says the swapchain no
    // longer fits: out of date always, suboptimal only on a new size.
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || (pr == VK_SUBOPTIMAL_KHR && surface_size_changed())) g_swap_dirty.store(true);
    const auto t_presented = std::chrono::steady_clock::now();
    present_step("idle");
    ++g_vk.frames;
    // With V-Sync on the present returned on the display's vblank: the flip
    // clock uses it to stay in phase with the display.
    g_present_last_ns.store(static_cast<std::uint64_t>(t_presented.time_since_epoch().count()), std::memory_order_relaxed);
    g_present_serial.fetch_add(1, std::memory_order_release);
    const PresentFlip& flip = pic.flip;
    // Where a windowed frame goes: waiting for the display (fence + acquire) or
    // doing work (flush, blit, submit). A choppy windowed run with a healthy
    // headless one is decided by these two numbers. The work splits into
    // submitting the renderer's queued work, waiting for the renderer lock,
    // recording the blit, the queue submit and the present; the blit holds
    // the renderer lock, and so does the present when the device has neither
    // a second queue nor the submission thread. The wait for the frame on the
    // GPU before the present is in the second line, not in the work.
    static std::uint64_t wait_us = 0, work_us = 0, presents = 0;
    static std::uint64_t flush_us = 0, lock_us = 0, blit_us = 0, submit_us = 0, queue_present_us = 0;
    static auto last = std::chrono::steady_clock::now();
    wait_us += us(pic.t_enter, pic.t_acquired);
    work_us += us(pic.t_acquired, pic.t_submitted) + us(t_gpu_done, t_presented);
    flush_us += us(pic.t_acquired, pic.t_flushed);
    lock_us += us(pic.t_flushed, pic.t_locked);
    blit_us += us(pic.t_locked, pic.t_recorded);
    submit_us += us(pic.t_recorded, pic.t_submitted);
    queue_present_us += us(t_gpu_done, t_presented);
    PresentStats& ps = g_pstats;
    (pic.later ? ps.later_us : ps.gpu_wait_us) += us(pic.t_submitted, t_gpu_done);
    ps.later += pic.later;
    if (flip.arrived_ns) {
        const auto now_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_presented.time_since_epoch()).count());
        const std::uint64_t lat = now_ns > flip.arrived_ns ? now_ns - flip.arrived_ns : 0;
        ps.latency_ns += lat;
        ps.latency_max_ns = std::max(ps.latency_max_ns, lat);
        ++ps.latency_n;
    }
    // A present well past its interval (with the log on; the first 400): where
    // the time went. The flip's own gap says whether the game handed the frame
    // over late (its frame or the command processor behind it: the game's
    // `hitch:` and the `stall:` lines) or it waited here after it came.
    {
        static std::chrono::steady_clock::time_point prev_presented{};
        static std::uint64_t prev_arrived = 0;
        static int hitches = 0;
        const std::int64_t want = g_pacer.interval_us ? g_pacer.interval_us : frame_rate_present_interval_us();
        const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count()) / 1e3;
        };
        if (host_tooling() && want > 0 && prev_presented.time_since_epoch().count() && hitches < 400) {
            const double gap = ms(prev_presented, t_presented);
            if (gap * 1e3 > static_cast<double>(want + std::max<std::int64_t>(want / 2, 4000)) && gap < 2000.0) {
                ++hitches;
                const auto now_ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_presented.time_since_epoch()).count());
                const double flip_gap = flip.arrived_ns && prev_arrived && flip.arrived_ns > prev_arrived
                                            ? static_cast<double>(flip.arrived_ns - prev_arrived) / 1e6 : -1.0;
                const double held = flip.arrived_ns && now_ns > flip.arrived_ns ? static_cast<double>(now_ns - flip.arrived_ns) / 1e6 : -1.0;
                host_log("hitch: a present %.1f ms after the last (paced %.1f): its flip came %.1f ms after the last flip and went up "
                         "%.1f ms after it came; here: display wait %.1f, queued work %.1f, lock %.1f, blit %.1f, queue submit %.1f, "
                         "GPU %.1f, pacing %.1f, present %.1f ms",
                         gap, static_cast<double>(want) / 1e3, flip_gap, held, ms(pic.t_enter, pic.t_acquired),
                         ms(pic.t_acquired, pic.t_flushed), ms(pic.t_flushed, pic.t_locked), ms(pic.t_locked, pic.t_recorded),
                         ms(pic.t_recorded, pic.t_submitted), ms(pic.t_submitted, t_gpu_done), ms(t_gpu_done, t_paced),
                         ms(t_paced, t_presented));
            }
        }
        prev_presented = t_presented;
        if (flip.arrived_ns) prev_arrived = flip.arrived_ns;
    }
    ps.on_arrival += flip.on_arrival;
    if (++presents % 300 == 0 && host_tooling()) {
        const auto now = std::chrono::steady_clock::now();
        host_log("present: 300 frames in %lld ms (display wait %llu ms, work %llu ms: submit queued work %llu, lock wait %llu, blit %llu, "
                 "queue submit %llu, present %llu), %llu dropped so far",
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count()),
                 static_cast<unsigned long long>(wait_us / 1000), static_cast<unsigned long long>(work_us / 1000),
                 static_cast<unsigned long long>(flush_us / 1000), static_cast<unsigned long long>(lock_us / 1000),
                 static_cast<unsigned long long>(blit_us / 1000), static_cast<unsigned long long>(submit_us / 1000),
                 static_cast<unsigned long long>(queue_present_us / 1000), static_cast<unsigned long long>(g_present_dropped.load()));
        // What each of those frames cost and how old it was when it went up:
        // bb-present's own CPU, the time from the command processor queueing
        // the flip to its present returning, how many were shown as they
        // arrived, who submitted the renderer's recording, what was recorded
        // to put it on screen (one pass, or a blit with a clear for bars and a
        // rendering of its own for the overlay) and how long this thread slept
        // on the GPU's frame and on the display's image.
        const double n = 300.0;
        host_log("present: per frame: bb-present CPU %.3f ms; flip to present %.1f ms (max %.1f), %llu of 300 shown on arrival; "
                 "the renderer's recording submitted here %llu, left to the command processor %llu; one pass %llu, blits %llu, clears %llu, "
                 "overlay renderings %llu; overlay drawn %llu, F9 menu %llu; slept %.2f ms on the frame's GPU work, %.2f ms on the "
                 "acquired image; %llu copied on the presenter's own queue; %s, %zu images; %llu copied with an earlier copy still to run, "
                 "at most %u under way; %llu presented once their copy had run (%.2f ms after it was handed in)",
                 static_cast<double>(ps.cpu_ns) / 1e6 / n, ps.latency_n ? static_cast<double>(ps.latency_ns) / 1e6 / static_cast<double>(ps.latency_n) : 0.0,
                 static_cast<double>(ps.latency_max_ns) / 1e6, static_cast<unsigned long long>(ps.on_arrival),
                 static_cast<unsigned long long>(ps.submits_forced), static_cast<unsigned long long>(ps.submits_left),
                 static_cast<unsigned long long>(ps.one_pass), static_cast<unsigned long long>(ps.blits), static_cast<unsigned long long>(ps.clears),
                 static_cast<unsigned long long>(ps.overlay_passes), static_cast<unsigned long long>(ps.overlay_frames),
                 static_cast<unsigned long long>(ps.menu_frames), static_cast<double>(ps.gpu_wait_us) / 1e3 / n,
                 static_cast<double>(ps.acquire_wait_us) / 1e3 / n, static_cast<unsigned long long>(ps.own_queue),
                 present_mode_name(g_vk.mode), g_vk.images.size(), static_cast<unsigned long long>(ps.behind), ps.most_under_way,
                 static_cast<unsigned long long>(ps.later), ps.later ? static_cast<double>(ps.later_us) / 1e3 / static_cast<double>(ps.later) : 0.0);
        display_watch::Watch watch;
        {
            std::lock_guard<std::mutex> lk(g_present_mu);
            watch = g_watch;
        }
        if (watch.late || watch.on_card || watch.away)
            host_log("present: the display so far: %llu images late with every copy done; the graphics card waited for %llu, %.0f ms in all "
                     "with nothing else to do (the longest %.0f ms), and %llu times for one that did not come; they came back to it %.1f ms apart",
                     static_cast<unsigned long long>(watch.late), static_cast<unsigned long long>(watch.on_card),
                     static_cast<double>(watch.stood_ns) / 1e6, static_cast<double>(watch.longest_ns) / 1e6,
                     static_cast<unsigned long long>(watch.away), static_cast<double>(watch.pace_ns) / 1e6);
        if (g_pacer.interval_us && (g_pacer.held || g_pacer.late_total || g_pacer.regrid))
            host_log("present: paced to %.3f ms: %llu waited for their slot (%.2f ms each), %llu a little late, grid restarted %llu, "
                     "moved later %llu, earlier %llu; %llu on the display's refresh phase (%.3f ms refreshes)",
                     static_cast<double>(g_pacer.interval_us) / 1e3, static_cast<unsigned long long>(g_pacer.held),
                     g_pacer.held ? static_cast<double>(g_pacer.waited_us) / 1e3 / static_cast<double>(g_pacer.held) : 0.0,
                     static_cast<unsigned long long>(g_pacer.late_total), static_cast<unsigned long long>(g_pacer.regrid),
                     static_cast<unsigned long long>(g_pacer.later), static_cast<unsigned long long>(g_pacer.earlier),
                     static_cast<unsigned long long>(g_pacer.locked), static_cast<double>(g_vblank_period_ns.load()) / 1e6);
        g_pacer.locked = 0;
        g_pacer.held = g_pacer.late_total = g_pacer.regrid = g_pacer.later = g_pacer.earlier = g_pacer.waited_us = 0;
        ps = PresentStats{};
        wait_us = work_us = flush_us = lock_us = blit_us = submit_us = queue_present_us = 0;
        last = now;
    }
}

// A copy's turn. False: no frame was taken, and the one waiting is dropped.
bool vk_present() {
    Picture pic;
    g_held.copying = true;
    const Copied c = present_copy(pic, false);
    g_held.copying = false;
    if (c != Copied::kYes) return false;
    if (pic.later) {
        present_hold(pic);
    } else {
        present_show(pic);
    }
    return true;
}

// ---- input -----------------------------------------------------------------
constexpr std::uint32_t kL3 = 0x2, kR3 = 0x4, kOptions = 0x8, kUp = 0x10, kRight = 0x20, kDown = 0x40, kLeft = 0x80,
                        kL2 = 0x100, kR2 = 0x200, kL1 = 0x400, kR1 = 0x800, kTriangle = 0x1000, kCircle = 0x2000,
                        kCross = 0x4000, kSquare = 0x8000, kTouchPad = 0x100000;

std::atomic<bool> g_key_strong{false};

void text_title_locked() {
#if defined(BBHOST_HAVE_SDL3)
    if (!g_window) return;
    if (g_text_want) {
        std::string shown = g_entry.text;
        if (g_text_hidden) shown.assign(g_entry.length(), '*');
        const std::string t = "Bloodborne (bbhost)  |  " + g_text_label + ": " + shown +
                              "_   (Enter = OK, Esc = cancel, Ctrl+V = paste)";
        SDL_SetWindowTitle(g_window, t.c_str());
    } else {
        SDL_SetWindowTitle(g_window, "Bloodborne (bbhost)");
    }
#endif
}

// A box that takes ASCII alone - each of the game's three - has no use for an
// IME: whatever it composed (kana, hanzi) the box would leave out, and the
// console's basic-Latin keyboard has no such thing either. On Windows the
// window's IME is taken off while such a box is up, so the keys type the
// layout's own letters whichever input method is chosen. SDL puts the IME back
// each time text input starts, a focus gain included, which is when this runs.
// Under g_text_mu.
void ime_off_for_ascii_locked() {
#if defined(_WIN32)
    if (!g_window || !text_charset_ascii(g_entry.charset)) return;
    using AssociateContext = void* (*)(void* hwnd, void* himc);  // imm32's ImmAssociateContext
    static const AssociateContext associate = [] {
        SDL_SharedObject* imm = SDL_LoadObject("imm32.dll");  // SDL's own IME support has it loaded already
        return imm ? reinterpret_cast<AssociateContext>(SDL_LoadFunction(imm, "ImmAssociateContext")) : nullptr;
    }();
    void* hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    if (associate && hwnd) associate(hwnd, nullptr);
#endif
}

std::uint8_t axis_to_u8(std::int16_t v) {
    int a = (static_cast<int>(v) + 32768) / 257;
    return static_cast<std::uint8_t>(a < 0 ? 0 : (a > 255 ? 255 : a));
}

// A stick's two axes through its deadzones (Controls: host/settings.h
// stick_inner, stick_outer), radially, so a diagonal keeps its direction:
// inside `inner` of the full travel at rest, from `outer` out all the way,
// the travel between spread over the whole range. 0 and 1 leave it as it is.
void stick_deadzone(std::int16_t ax, std::int16_t ay, float inner, float outer, std::uint8_t* x, std::uint8_t* y) {
    if (inner <= 0.0f && outer >= 1.0f) {
        *x = axis_to_u8(ax);
        *y = axis_to_u8(ay);
        return;
    }
    const float fx = std::max(static_cast<float>(ax) / 32767.0f, -1.0f), fy = std::max(static_cast<float>(ay) / 32767.0f, -1.0f);
    const float m = std::min(std::sqrt(fx * fx + fy * fy), 1.0f);
    float k = 0.0f;
    if (m > inner) k = std::min((m - inner) / std::max(outer - inner, 0.01f), 1.0f) / m;
    const auto back = [](float f) { return static_cast<std::int16_t>(std::clamp(f, -1.0f, 1.0f) * 32767.0f); };
    *x = axis_to_u8(back(fx * k));
    *y = axis_to_u8(back(fy * k));
}

// A test harness's keys (the request "keys FILE", BBHOST_TEST_REQUESTS in
// hle/video.cpp): FILE's lines "<ms> +<key>" and "<ms> -<key>" in SDL's key
// names, played from the request on and read at this thread's pump (every
// 4 ms). The keys they hold are or-ed into SDL's own as typed ones would be,
// with or without the keyboard focus a virtual display's window may never get,
// so they take the whole way a key takes - the bindings, the opposite keys,
// the movement keys' push. Nothing is played without that request.
struct ScriptKey {
    std::int64_t ms;
    int scancode;
    bool down;
};
std::mutex g_script_mu;
std::vector<ScriptKey> g_script;                    // under g_script_mu
std::size_t g_script_next = 0;                      // under g_script_mu
std::chrono::steady_clock::time_point g_script_t0;  // under g_script_mu
bool g_script_fresh = false;                        // under g_script_mu: a new script lets go of the last one's keys
bool g_script_held[SDL_SCANCODE_COUNT] = {};        // the pump thread's

// The script's keys up to now applied to g_script_held: true while it plays
// or holds a key.
bool script_keys_step() {
    std::lock_guard<std::mutex> lock(g_script_mu);
    if (g_script_fresh) {
        g_script_fresh = false;
        std::memset(g_script_held, 0, sizeof(g_script_held));
    }
    if (g_script.empty()) return false;
    const auto now = std::chrono::steady_clock::now();
    const std::int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - g_script_t0).count();
    bool logged = false;
    while (g_script_next < g_script.size() && g_script[g_script_next].ms <= ms) {
        const ScriptKey& k = g_script[g_script_next++];
        g_script_held[k.scancode] = k.down;
        // The clock paddump: and the probes stamp their lines with.
        host_log("test keys: %c%s at %lld ms (%lld late), t=%.4f", k.down ? '+' : '-',
                 SDL_GetScancodeName(static_cast<SDL_Scancode>(k.scancode)), static_cast<long long>(ms),
                 static_cast<long long>(ms - k.ms), std::chrono::duration<double>(now.time_since_epoch()).count());
        logged = true;
    }
    bool held = false;
    for (const bool h : g_script_held) held = held || h;
    if (g_script_next >= g_script.size() && !held) {
        g_script.clear();
        if (logged) host_log("test keys: done");
        return false;
    }
    return true;
}

// The controller's sixteen bindable buttons as SDL names them, in PadInput's
// order; the triggers are axes (INVALID here).
SDL_GamepadButton pad_sdl_button(int input) {
    static constexpr SDL_GamepadButton kButtons[kPadInputs] = {
        SDL_GAMEPAD_BUTTON_SOUTH,       SDL_GAMEPAD_BUTTON_EAST,        SDL_GAMEPAD_BUTTON_WEST,       SDL_GAMEPAD_BUTTON_NORTH,
        SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_INVALID, SDL_GAMEPAD_BUTTON_INVALID,
        SDL_GAMEPAD_BUTTON_LEFT_STICK,  SDL_GAMEPAD_BUTTON_RIGHT_STICK, SDL_GAMEPAD_BUTTON_START,       SDL_GAMEPAD_BUTTON_TOUCHPAD,
        SDL_GAMEPAD_BUTTON_DPAD_UP,     SDL_GAMEPAD_BUTTON_DPAD_DOWN,   SDL_GAMEPAD_BUTTON_DPAD_LEFT,  SDL_GAMEPAD_BUTTON_DPAD_RIGHT};
    return input >= 0 && input < kPadInputs ? kButtons[input] : SDL_GAMEPAD_BUTTON_INVALID;
}
// Personal Effects' own buttons past the sixteen (host/bindings.h PadExtra):
// the touchpad's right side has none of its own (its finger says the side).
SDL_GamepadButton pad_extra_sdl_button(int extra) {
    switch (extra) {
        case kPadExtraShare: return SDL_GAMEPAD_BUTTON_MISC1;
        case kPadExtraPaddle1: return SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1;
        case kPadExtraPaddle2: return SDL_GAMEPAD_BUTTON_LEFT_PADDLE1;
        case kPadExtraPaddle3: return SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2;
        case kPadExtraPaddle4: return SDL_GAMEPAD_BUTTON_LEFT_PADDLE2;
        default: return SDL_GAMEPAD_BUTTON_INVALID;
    }
}

// Select's two menus, by the Input page's settings (host/settings.h
// select_hold, select_swap): Gestures, the touchpad's left side, unless swapped
// - and with the hold on, a tap gives the one and a half-second hold the other.
// A tap's menu is a short press as Select is let go (no press reaches the game
// before it is known to be a tap), a hold's from the half second for as long as
// Select stays down. Returns the side to press now: 0 none, 1 left
// (Gestures), 2 right (Personal Effects).
int select_side(bool held, bool hold_mode, bool swap) {
    using clock = std::chrono::steady_clock;
    static bool was = false, held_fired = false;
    static clock::time_point down_at, pulse_until;
    static int pulse_side = 0;
    const clock::time_point now = clock::now();
    const int tap = swap ? 2 : 1, hold = swap ? 1 : 2;
    int side = 0;
    if (!hold_mode) {
        side = held ? tap : 0;
        held_fired = false;
    } else {
        if (held && !was) {
            down_at = now;
            held_fired = false;
        }
        if (held && !held_fired && now - down_at >= std::chrono::milliseconds(500)) held_fired = true;
        if (!held && was && !held_fired) {
            // A tap: long enough for the game's reads at any frame rate down to 20.
            pulse_side = tap;
            pulse_until = now + std::chrono::milliseconds(100);
        }
        if (held && held_fired) side = hold;
        else if (now < pulse_until) side = pulse_side;
    }
    was = held;
    return side;
}


void update_pad() {
    // Before anything that returns early, so a script keeps its own time.
    const bool scripted = script_keys_step();
    PadState p;
    p.timestamp = SDL_GetTicksNS() / 1000;
    // Once, from 20 s in: no window of ours has the keyboard focus, so the
    // keys and the controller are both ignored until it is given back.
    static bool no_focus_noted = false;
    if (!no_focus_noted && SDL_GetTicks() > 20000 && !SDL_GetKeyboardFocus()) {
        no_focus_noted = true;
        host_log("window: no keyboard focus 20 s in - the keys and the controller are ignored until the window has it");
    }
    // The options screen is modal: while it is open the game sees a connected
    // pad with nothing pressed, so nothing the player does to the screen also
    // happens in the game behind it.
    // So is a key binding being chosen (host/bindings.h): from the moment it
    // starts until the key that ended it is let go, or that key would also do
    // what it is bound to - Escape would close the menu it was pressed in.
    const bool binding = host_bind_capture_blocking();
    if (binding) {
        int n = 0;
        const bool* ks = SDL_GetKeyboardState(&n);
        const SDL_MouseButtonFlags mb = SDL_GetMouseState(nullptr, nullptr);
        int held_sc = -1;
        for (int i = 0; ks && i < n && held_sc < 0; ++i) {
            if (ks[i]) held_sc = i;
        }
        host_bind_capture_note_held(mb != 0 || held_sc >= 0);
        static int logs = 0;
        if (host_bind_capturing() < 0 && (mb != 0 || held_sc >= 0) && logs < 8) {
            ++logs;
            host_log("keys: after the capture, waiting for release (key %d, mouse %x)", held_sc,
                     static_cast<unsigned>(mb));
        }
    }
    // And so is a text box. On the console the keyboard is the system's, and
    // while it is up the game's pad reads nothing pressed (the controller is
    // the system's); here the box takes the keys and a controller's confirm
    // and back, and a Circle or a d-pad press meant for it must not also work
    // the menu behind.
    bool typing;
    {
        std::lock_guard<std::mutex> lock(g_text_mu);
        typing = g_text_want;
    }
    // And so is a plugin's centred menu (host/plugin_panel.h): the game and
    // the plugins read nothing while it is up; what is still held as it
    // closes stays out of both until let go (below).
    const bool menu_modal = plugin_panel_exclusive();
    static bool was_menu_modal = false;
    const bool menu_closed_now = was_menu_modal && !menu_modal;
    was_menu_modal = menu_modal;
    if (host_options_open() || ingame_menu_open() || binding || typing || menu_modal) {
        p.connected = true;
        g_key_strong.store(false, std::memory_order_relaxed);
        {
            // A plugin reads the controller let go while these have it.
            std::lock_guard<std::mutex> lock(g_ppad_mu);
            g_ppad = PluginPad{};
            g_ppad.connected = !g_pads.empty();
            ppad_latch_locked();
        }
        std::lock_guard<std::mutex> lock(g_pad_mu);
        g_pad = p;
        return;
    }
    // The controller button that ended a text entry stays out of the pad
    // until it is let go, as the key does (g_text_end_key).
    int end_button = g_text_end_button.load(std::memory_order_relaxed);
    if (end_button >= 0) {
        bool held = false;
        for (SDL_Gamepad* g : g_pads) held = held || SDL_GetGamepadButton(g, static_cast<SDL_GamepadButton>(end_button));
        if (!held) {
            g_text_end_button.store(-1, std::memory_order_relaxed);
            end_button = -1;
        }
    }
    // Each pad's buttons are or-ed together, and each stick axis and trigger
    // is whichever pad pushes it furthest, so two pads never fight.
    bool touch_done = false, back_held = false, effects_held = false;
    // A plugin's view of the controller, before what it takes from the game
    // (plugin API 29: host_plugin_pad, host_plugin_pad_take).
    PluginPad ctl;
    const std::uint32_t take_buttons = g_ppad_take_buttons.load(std::memory_order_relaxed);
    // A plugin's panel up (host/plugin_panel.h): the buttons and keys it moves
    // by are its own - neither the game nor the plugins' pad and input read them.
    // In the game's own dialog (engine/plugin_dialog.h) they are the game's,
    // and still not the plugins' (L1 turns a page, it does not also slow
    // photo mode's camera); a centred one there leaves the plugins nothing.
    const bool panel = plugin_panel_overlay_shown();
    const bool panel_plugins = plugin_panel_shown();
    const bool native_centred = plugin_panel_native_centred();
    // The buttons the game's dialog moves by reach the game whatever a plugin
    // takes (photo mode takes them all while its camera flies).
    const std::uint32_t dialog_buttons = plugin_panel_dialog_buttons();
    // A button or key the panel had stays its own until let go: the Circle or
    // Escape that closes it must not then press anything (end photo mode,
    // open the game's menu).
    static std::uint32_t panel_held_pad = 0, plugin_held_pad = 0;
    if (menu_closed_now) panel_held_pad = ~0u;  // every button held as a centred menu closes: the menu's until let go
    // The same for a button a plugin takes (pad_take): one held as the take
    // ends - the L3 or Cross that ends a photo mode - stays the plugin's until
    // let go, so the game never sees it go down. One a take leaves out while
    // it goes on taking others is the game's at once (g_ppad_give).
    static std::uint32_t taken_held_pad = 0;
    taken_held_pad &= ~g_ppad_give.exchange(0, std::memory_order_relaxed);
    std::uint32_t held_now = 0;
    const std::uint32_t take_axes = g_ppad_take_axes.load(std::memory_order_relaxed);
    for (SDL_Gamepad* g_gamepad : g_pads) {
        p.connected = true;
        ctl.connected = true;
        // The sixteen buttons, the triggers past a quarter of their travel, each
        // giving in play the press it is bound to (host/bindings.h host_pad_*):
        // a rebound one's play press goes to play_buttons, which a menu takes
        // out again, and its menu press to menu_buttons, which a menu puts in,
        // so in a menu every button is itself - but for the menu's OK and
        // Back, which follow Interact and Dodge (host_pad_menu_bit).
        bool held[kPadInputs] = {};
        for (int i = 0; i < kPadInputs; ++i) {
            const SDL_GamepadButton b = pad_sdl_button(i);
            held[i] = b != SDL_GAMEPAD_BUTTON_INVALID && static_cast<int>(b) != end_button && SDL_GetGamepadButton(g_gamepad, b);
        }
        back_held |= SDL_GetGamepadButton(g_gamepad, SDL_GAMEPAD_BUTTON_BACK);  // below, after the touchpad's own fingers
        if (const SDL_GamepadButton xb = pad_extra_sdl_button(host_pad_effects_extra()); xb != SDL_GAMEPAD_BUTTON_INVALID)
            effects_held |= SDL_GetGamepadButton(g_gamepad, xb);
        const auto further = [](std::uint8_t have, std::uint8_t v) {
            return std::abs(static_cast<int>(v) - kStickRest) > std::abs(static_cast<int>(have) - kStickRest) ? v : have;
        };
        const HostSettings& hs = host_settings_ref();
        std::uint8_t lx = 0, ly = 0, rx = 0, ry = 0;
        stick_deadzone(SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_LEFTX), SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_LEFTY),
                       hs.stick_inner[0], hs.stick_outer[0], &lx, &ly);
        stick_deadzone(SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_RIGHTX), SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_RIGHTY),
                       hs.stick_inner[1], hs.stick_outer[1], &rx, &ry);
        ctl.lx = further(ctl.lx, lx);
        ctl.ly = further(ctl.ly, ly);
        ctl.rx = further(ctl.rx, rx);
        ctl.ry = further(ctl.ry, ry);
        // A stick a plugin takes stays centred for the game.
        if (!(take_axes & kPadTakeLeftStick)) {
            p.lx = further(p.lx, lx);
            p.ly = further(p.ly, ly);
        }
        if (!(take_axes & kPadTakeRightStick)) {
            p.rx = further(p.rx, rx);
            p.ry = further(p.ry, ry);
        }
        std::int16_t lt = SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER);
        std::int16_t rt = SDL_GetGamepadAxis(g_gamepad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER);
        held[kPadL2] = lt > 8000;
        held[kPadR2] = rt > 8000;
        ctl.l2 = std::max(ctl.l2, static_cast<std::uint8_t>(std::max<int>(lt, 0) / 128));
        ctl.r2 = std::max(ctl.r2, static_cast<std::uint8_t>(std::max<int>(rt, 0) / 128));
        if (take_axes & kPadTakeTriggers) lt = rt = 0;
        // The plugin reads every button; one it takes presses nothing in the game.
        for (int i = 0; i < kPadInputs; ++i) {
            if (!held[i]) continue;
            const std::uint32_t bit = host_pad_input_bit(i);
            held_now |= bit;
            if ((panel && (bit & kPanelPadButtons)) || (panel_held_pad & bit)) {
                held[i] = false;
                continue;
            }
            if (!native_centred && !((panel_plugins && (bit & kPanelPadButtons)) || (plugin_held_pad & bit))) {
                ctl.buttons |= bit;
                ctl.play |= host_pad_play_bit(i);
            }
            if ((take_buttons | taken_held_pad) & ~dialog_buttons & bit) held[i] = false;
        }
        for (int i = 0; i < kPadInputs; ++i) {
            if (!held[i]) continue;
            const std::uint32_t play = host_pad_play_bit(i), menu = host_pad_menu_bit(i);
            p.buttons |= play;
            if (play != menu) {
                p.play_buttons |= play;
                p.menu_buttons |= menu;
            }
            // A button bound to L2 or R2 pulls that trigger all the way.
            if (play == kL2 && i != kPadL2) p.l2 = 255;
            if (play == kR2 && i != kPadR2) p.r2 = 255;
        }
        // The triggers' travel, while they are themselves in play.
        if (host_pad_play_bit(kPadL2) == kL2) p.l2 = std::max(p.l2, static_cast<std::uint8_t>(lt / 128));
        if (host_pad_play_bit(kPadR2) == kR2) p.r2 = std::max(p.r2, static_cast<std::uint8_t>(rt / 128));
        // The touchpad, for the DualShock 4 and DualSense that have one. SDL
        // reports fingers normalised; the pad reports them in the surface's
        // own pixels, which is the space scePadGetControllerInformation told
        // the game about. Ids count up as fingers arrive and are held for as
        // long as a finger stays down, so a swipe is one id, not a new one a
        // frame.
        static std::uint8_t next_touch_id = 1;
        static std::uint8_t held_id[2] = {0, 0};
        if (!touch_done && SDL_GetNumGamepadTouchpads(g_gamepad) > 0) {
            touch_done = true;  // the first pad with a touchpad
            const int fingers = SDL_GetNumGamepadTouchpadFingers(g_gamepad, 0);
            for (int f = 0; f < fingers && p.touch_count < 2; ++f) {
                bool down = false;
                float tx = 0.0f, ty = 0.0f, pressure = 0.0f;
                if (!SDL_GetGamepadTouchpadFinger(g_gamepad, 0, f, &down, &tx, &ty, &pressure)) {
                    continue;
                }
                const int slot = f < 2 ? f : 1;
                if (!down) {
                    held_id[slot] = 0;
                    continue;
                }
                if (!held_id[slot]) {
                    held_id[slot] = next_touch_id++;
                    if (!next_touch_id) next_touch_id = 1;  // 0 is "no finger"
                }
                auto clampf = [](float v, float hi) { return v < 0.0f ? 0.0f : (v > hi ? hi : v); };
                PadState::Touch& t = p.touch[p.touch_count++];
                t.x = static_cast<std::uint16_t>(clampf(tx * kPadTouchW, kPadTouchW - 1.0f));
                t.y = static_cast<std::uint16_t>(clampf(ty * kPadTouchH, kPadTouchH - 1.0f));
                t.id = held_id[slot];
                t.down = true;
            }
        }
    }
    // Back / Select / Share is the touchpad's left side - Gestures - on pads
    // without a touchpad and on those with one alike, or by the Input page's
    // Select settings Personal Effects, the right side, on a tap or a hold
    // (select_side); Personal Effects' own button (Share, a paddle) the right
    // side. Each the press, and a finger where the keyboard's Gestures and
    // Personal Effects keys put one (bindings.cpp), since the game reads the
    // side from the finger: its own stable id, so holding it is one touch and
    // it can be held with the key.
    if (back_held || effects_held) {
        ctl.buttons |= kTouchPad;
        ctl.play |= kTouchPad;
    }
    const HostSettings& select_hs = host_settings_ref();
    const int select = select_side(back_held, select_hs.select_hold, select_hs.select_swap);
    const auto press_side = [&](int side, std::uint8_t id) {
        if (!side || (take_buttons & kTouchPad)) return;
        p.buttons |= kTouchPad;
        if (p.touch_count < 2) {
            PadState::Touch& t = p.touch[p.touch_count++];
            t.x = static_cast<std::uint16_t>(side == 2 ? kPadTouchW * 3 / 4 : kPadTouchW / 4);
            t.y = static_cast<std::uint16_t>(kPadTouchH / 2);
            t.id = id;
            t.down = true;
        }
    };
    press_side(select, 201);
    press_side(effects_held ? 2 : 0, 202);
    panel_held_pad = ((panel ? kPanelPadButtons : 0u) | panel_held_pad) & held_now;
    plugin_held_pad = ((panel_plugins ? kPanelPadButtons : 0u) | plugin_held_pad) & held_now;
    if (native_centred) ctl.lx = ctl.ly = ctl.rx = ctl.ry = 128, ctl.l2 = ctl.r2 = 0;
    taken_held_pad = (take_buttons | taken_held_pad) & held_now;
    // The keyboard, DS3-shaped and rebindable (host/bindings.h): each action
    // held sets its pad bit or stick direction.
    //
    // A pad plugged in keeps working: this **ors** into the same PadState the
    // gamepad filled and only touches a stick axis when its key is held, so
    // whichever device the player reaches for wins without a mode anywhere.
    int nkeys = 0;
    const bool* keys = SDL_GetKeyboardState(&nkeys);
    // A test harness's keys, as if typed (script_keys_step).
    bool with_script[SDL_SCANCODE_COUNT];
    if (scripted && keys && nkeys <= SDL_SCANCODE_COUNT) {
        for (int i = 0; i < nkeys; ++i) with_script[i] = keys[i] || g_script_held[i];
        keys = with_script;
    }
    // The key that ended a text entry stays out of the pad until released.
    const int end_key = g_text_end_key.load(std::memory_order_relaxed);
    if (end_key >= 0 && !(keys && end_key < nkeys && keys[end_key])) g_text_end_key.store(-1, std::memory_order_relaxed);
    // The panel's keys while it is up, and any of them still held since.
    static bool panel_held_key[SDL_SCANCODE_COUNT] = {}, plugin_held_key[SDL_SCANCODE_COUNT] = {};
    if (menu_closed_now) {
        for (bool& k : panel_held_key) k = true;  // every key held as a centred menu closes: the menu's until let go
    }
    bool panel_keys = false;
    for (int i = 0; i < SDL_SCANCODE_COUNT; ++i) {
        const bool down_now = keys && i < nkeys && keys[i];
        panel_held_key[i] = down_now && ((panel && plugin_panel_key(i)) || panel_held_key[i]);
        panel_keys = panel_keys || panel_held_key[i];
        // The plugins' read: not the dialog's keys while one is up, nor any key under a centred one in the game's dialog.
        const bool dialog_key = panel ? plugin_panel_key(i) : plugin_panel_native_key(i);
        plugin_held_key[i] = down_now && ((panel_plugins && (dialog_key || native_centred)) || plugin_held_key[i] || panel_held_key[i]);
    }
    if (keys && (SDL_GetKeyboardFocus() == g_window || scripted)) {
        auto down = [&](SDL_Scancode sc) { return sc < nkeys && keys[sc] && static_cast<int>(sc) != g_text_end_key.load(std::memory_order_relaxed); };
        // The panel's keys are the panel's while it is up, and until let go.
        const auto menu_down = [&](SDL_Scancode sc) { return down(sc) && !panel_held_key[sc]; };
        if (menu_down(SDL_SCANCODE_UP)) p.menu_buttons |= kUp;
        if (menu_down(SDL_SCANCODE_DOWN)) p.menu_buttons |= kDown;
        if (menu_down(SDL_SCANCODE_LEFT)) p.menu_buttons |= kLeft;
        if (menu_down(SDL_SCANCODE_RIGHT)) p.menu_buttons |= kRight;
        // OK and Return are whichever buttons the game's region decides and
        // returns with (engine/menu_pointer.h).
        if (menu_down(SDL_SCANCODE_RETURN) || menu_down(SDL_SCANCODE_KP_ENTER)) p.menu_buttons |= menu_confirm_button();
        if (down(SDL_SCANCODE_BACKSPACE)) p.menu_buttons |= menu_back_button();
        // (In a plugin's page in the game's dialog Escape goes back, as Backspace does.)
        if (menu_down(SDL_SCANCODE_ESCAPE)) p.menu_buttons |= dialog_buttons ? menu_back_button() : kOptions;
        if (p.menu_buttons) p.connected = true;
        // A plugin's own read of the keys, and the ones it takes from the game
        // while the mouse turns the camera.
        const bool take = g_take_any_key.load(std::memory_order_relaxed) &&
                          (g_mouse_relative_applied.load(std::memory_order_relaxed) || panel);
        // A key a plugin takes stays its own until let go, even once the take
        // ends (the Escape that ends a photo mode must not open the game's
        // menu) - but for one a take leaves out while it goes on taking
        // others, which is the game's at once (g_take_give_key).
        static bool taken_held_key[SDL_SCANCODE_COUNT] = {};
        bool taken_keys = false;
        {
            std::lock_guard<std::mutex> lock(g_take_mu);
            for (int i = 0; i < SDL_SCANCODE_COUNT; ++i) {
                const bool down_now = i < nkeys && keys[i];
                const bool give = i < 512 && g_take_give_key[i];
                if (i < 512) g_take_give_key[i] = false;
                taken_held_key[i] = down_now && ((take && i < 512 && g_take_key[i]) || (taken_held_key[i] && !give));
                taken_keys = taken_keys || taken_held_key[i];
            }
        }
        {
            std::lock_guard<std::mutex> lock(g_take_mu);
            for (int i = 0; i < 512; ++i) g_plugin_keys[i] = i < nkeys && keys[i] && !(i < SDL_SCANCODE_COUNT && plugin_held_key[i]) ? 1 : 0;
        }
        bool held[kBindCount];
        const int masked_key = g_text_end_key.load(std::memory_order_relaxed);
        if (((masked_key >= 0 && masked_key < nkeys) || taken_keys || panel_keys) && nkeys <= SDL_SCANCODE_COUNT) {
            bool masked[SDL_SCANCODE_COUNT];
            std::memcpy(masked, keys, static_cast<std::size_t>(nkeys) * sizeof(bool));
            if (masked_key >= 0 && masked_key < nkeys) masked[masked_key] = false;
            if (taken_keys) {
                for (int i = 0; i < nkeys; ++i) masked[i] = masked[i] && !taken_held_key[i];
            }
            if (panel_keys) {
                for (int i = 0; i < nkeys; ++i) masked[i] = masked[i] && !panel_held_key[i];
            }
            host_bindings_keys_held(masked, nkeys, held);
        } else {
            host_bindings_keys_held(keys, nkeys, held);
        }
        const bool strong = held[kBindStrongMod];
        host_bindings_apply(held, strong, p, 0);
        g_key_strong.store(strong, std::memory_order_relaxed);
    } else {
        g_key_strong.store(false, std::memory_order_relaxed);
    }
    // BBHOST_TOUCH_TEST=1: the middle mouse button reports a finger on the
    // touchpad at the pointer's position, so the whole path - PadState through
    // ScePadData's touchData - can be exercised without a DualShock 4.
    static const bool touch_test = [] {
        const char* e = std::getenv("BBHOST_TOUCH_TEST");
        return e && e[0] == '1';
    }();
    if (touch_test && p.touch_count == 0) {
        std::lock_guard<std::mutex> lock(g_mouse_mu);
        if ((g_mouse.buttons & 4u) && g_mouse.in_window && g_display_w && g_display_h) {
            PadState::Touch& t = p.touch[p.touch_count++];
            t.x = static_cast<std::uint16_t>(g_mouse.x / g_display_w * kPadTouchW);
            t.y = static_cast<std::uint16_t>(g_mouse.y / g_display_h * kPadTouchH);
            t.id = 1;
            t.down = true;
        }
    }
    if (!g_pads.empty() || g_window) {
        p.connected = true;  // a window means a player is present
    }
    {
        std::lock_guard<std::mutex> lock(g_ppad_mu);
        g_ppad = ctl;
        ppad_latch_locked();
    }
    std::lock_guard<std::mutex> lock(g_pad_mu);
    g_pad = p;
}
#endif

}  // namespace

bool host_test_keys_play(const char* path) {
#if defined(BBHOST_HAVE_SDL3)
    std::FILE* f = path ? std::fopen(path, "r") : nullptr;
    if (!f) return false;
    std::vector<ScriptKey> keys;
    char line[160];
    while (std::fgets(line, sizeof(line), f)) {
        long long ms = 0;
        char sign = 0;
        int used = 0;
        if (line[0] == '#' || std::sscanf(line, "%lld %c%n", &ms, &sign, &used) != 2 || (sign != '+' && sign != '-')) continue;
        std::string name(line + used);
        while (!name.empty() && (name.back() == '\n' || name.back() == '\r' || name.back() == ' ')) name.pop_back();
        const SDL_Scancode sc = SDL_GetScancodeFromName(name.c_str());
        if (sc == SDL_SCANCODE_UNKNOWN || sc >= SDL_SCANCODE_COUNT) {
            host_log("test keys: %s: \"%s\" is not an SDL key name", path, name.c_str());
            continue;
        }
        keys.push_back(ScriptKey{ms, static_cast<int>(sc), sign == '+'});
    }
    std::fclose(f);
    std::stable_sort(keys.begin(), keys.end(), [](const ScriptKey& a, const ScriptKey& b) { return a.ms < b.ms; });
    if (keys.empty()) return false;
    std::lock_guard<std::mutex> lock(g_script_mu);
    g_script = std::move(keys);
    g_script_next = 0;
    g_script_fresh = true;
    g_script_t0 = std::chrono::steady_clock::now();
    return true;
#else
    (void)path;
    return false;
#endif
}


#if defined(BBHOST_HAVE_SDL3)
namespace {
// Borderless is SDL's fullscreen with no display mode of its own: the desktop's,
// unchanged. Fullscreen is exclusive: the display set to the mode nearest the
// resolution, at the desktop's refresh rate - or the desktop's own mode when
// the display has none that large (a resolution above the display's, drawn
// and scaled down).
void apply_window_mode(int mode) {
    if (mode == 2) {
        const SDL_DisplayID d = SDL_GetDisplayForWindow(g_window);
        const SDL_DisplayMode* desk = d ? SDL_GetDesktopDisplayMode(d) : nullptr;
        SDL_DisplayMode m{};
        const int w = g_mode_w.load(), h = g_mode_h.load();
        if (desk && w > 0 && h > 0 && SDL_GetClosestFullscreenDisplayMode(d, w, h, desk->refresh_rate, false, &m)) {
            SDL_SetWindowFullscreenMode(g_window, &m);
            host_log("window: fullscreen, %dx%d at %.2f Hz", m.w, m.h, m.refresh_rate);
        } else {
            SDL_SetWindowFullscreenMode(g_window, desk);
            host_log("window: fullscreen at the desktop's mode (none is %dx%d or larger)", w, h);
        }
    } else {
        SDL_SetWindowFullscreenMode(g_window, nullptr);
        host_log("window: %s", mode == 1 ? "borderless" : "windowed");
    }
    SDL_SetWindowFullscreen(g_window, mode != 0);
}
}  // namespace
#endif


#if defined(BBHOST_HAVE_SDL3)
int host_pad_extra_of_event(const SDL_Event& e) {
    if (e.type != SDL_EVENT_GAMEPAD_BUTTON_DOWN) return -1;
    for (int x = 0; x < kPadExtras; ++x) {
        if (x != kPadExtraTouchpad && pad_extra_sdl_button(x) == e.gbutton.button) return x;
    }
    return -1;
}

int host_pad_input_of_event(const SDL_Event& e) {
    if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
        for (int i = 0; i < kPadInputs; ++i) {
            if (pad_sdl_button(i) == e.gbutton.button) return i;
        }
    } else if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && e.gaxis.value > 8000) {
        if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) return kPadL2;
        if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) return kPadR2;
    }
    return -1;
}
#endif

void host_window_set_mode(int mode, int width, int height) {
#if defined(BBHOST_HAVE_SDL3)
    // Both sizes stored either way: a new resolution moves Fullscreen's mode.
    bool resized = false;
    if (width > 0 && height > 0) {
        resized = g_mode_w.exchange(width) != width;
        resized = (g_mode_h.exchange(height) != height) || resized;
    }
    const int was = g_want_mode.exchange(mode);
    if (was == mode && !(mode == 2 && resized)) {
        return;
    }
    if (g_window) {
        apply_window_mode(mode);
#if defined(_WIN32)
        // With Stay borderless on, the swapchain says something in Borderless alone
        // (exclusive_policy): made again when the mode goes to or from it,
        // whether or not the window's size changes with it.
        if (g_want_stay_borderless.load() && (was == 1) != (mode == 1)) g_swap_dirty.store(true);
#endif
    }
#else
    (void)mode;
    (void)width;
    (void)height;
#endif
}

void host_window_set_stay_borderless(bool on) {
#if defined(BBHOST_HAVE_SDL3)
    if (g_want_stay_borderless.exchange(on) == on) {
        return;
    }
    if (g_window) {
#if defined(_WIN32)
        // Only Borderless's swapchain changes (exclusive_policy).
        const bool borderless = g_want_mode.load() == 1;
        if (borderless) g_swap_dirty.store(true);
        host_log("window: stay borderless %s%s", on ? "on" : "off", borderless ? "; the swapchain is made again" : ", for Borderless");
#else
        host_log("window: stay borderless %s (it applies on Windows; nothing changes here)", on ? "on" : "off");
#endif
    }
#else
    (void)on;
#endif
}

namespace {
// Set as the window shell starts (host_window_start): from then on SDL's
// video is the window thread's, and host_desktop_refresh_hz - which brings
// it up and down - is not asked from any other thread. The primary
// display's desktop rate as the window shell started, which a display that
// does not say its rate falls back to.
std::atomic<bool> g_shell_started{false};
std::atomic<float> g_desktop_hz_at_start{0.0f};
}  // namespace

bool host_display_vrr_seen() { return g_vrr_seen.load(std::memory_order_relaxed); }

float host_display_refresh_hz() {
    if (const float hz = host_window_refresh_hz(); hz > 0.0f) return hz;
    // Before the window shell, on the thread that starts it (the frame rate
    // is chosen as the game's code is patched); after, from any thread - the
    // game's main loop asks when Display-Limited is chosen while it runs, and
    // frame generation's half-refresh limit each frame.
    if (!g_shell_started.load(std::memory_order_acquire)) return host_desktop_refresh_hz();
    return g_desktop_hz_at_start.load(std::memory_order_relaxed);
}

// The flip clock's rate: under the display lock the screen's own (the
// refreshes' fitted period, host/display_lock.h), else the display mode's.
float host_window_refresh_hz() {
    if (const float t = host_test_refresh_hz(); t > 0.0f) return t;  // BBHOST_TEST_REFRESH_HZ (core/portable.h)
    if (const std::int64_t p = g_dl_period_ns.load(std::memory_order_relaxed); p > 0) return static_cast<float>(1e9 / static_cast<double>(p));
    return sdl_mode_refresh_hz();
}

// What the flip clock's next tick moves by for the display lock's phase (ns,
// later positive): at most display_lock::LeadSteer::kSlewNs a tick.
std::int64_t host_window_flip_clock_steer_ns() {
    std::int64_t pending = g_dl_steer_ns.load(std::memory_order_relaxed);
    if (!pending) return 0;
    const std::int64_t take = display_lock::LeadSteer::taken(pending);
    while (!g_dl_steer_ns.compare_exchange_weak(pending, pending - take, std::memory_order_relaxed)) {
        if (!pending) return 0;
    }
    return take;
}

// The refreshes a frame takes while the display lock holds frames to slots, 0 while not.
int host_window_display_lock_refreshes() { return g_dl_refreshes.load(std::memory_order_relaxed); }

float sdl_mode_refresh_hz() {
#if defined(BBHOST_HAVE_SDL3)
    if (!g_active.load() || !g_window) return 0.0f;
    // Cached: the flip clock asks once a second, and this walks SDL's display
    // list. A mode change or a drag to another monitor is picked up then.
    static std::atomic<float> cached{0.0f};
    static std::atomic<std::uint64_t> asked_ns{0};
    const auto now = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::uint64_t last = asked_ns.load(std::memory_order_relaxed);
    if (last && now - last < 1000000000ull) return cached.load(std::memory_order_relaxed);
    asked_ns.store(now, std::memory_order_relaxed);
    float hz = 0.0f;
    if (const SDL_DisplayID id = SDL_GetDisplayForWindow(g_window)) {
        if (const SDL_DisplayMode* m = SDL_GetCurrentDisplayMode(id)) hz = m->refresh_rate;
    }
    cached.store(hz, std::memory_order_relaxed);
    return hz;
#else
    return 0.0f;
#endif
}

std::uint64_t host_present_last_ns(std::uint64_t* serial) {
#if defined(BBHOST_HAVE_SDL3)
    *serial = g_present_serial.load(std::memory_order_acquire);
    return g_present_last_ns.load(std::memory_order_relaxed);
#else
    *serial = 0;
    return 0;
#endif
}

void host_window_recreate_swapchain() {
#if defined(BBHOST_HAVE_SDL3)
    g_rebuild_asked_ns.store(host_clock_monotonic_ns(), std::memory_order_relaxed);
    g_swap_dirty.store(true);
#endif
}

void host_window_set_vsync(bool on) {
#if defined(BBHOST_HAVE_SDL3)
    if (g_want_vsync.exchange(on) == on) {
        return;
    }
    g_rebuild_asked_ns.store(host_clock_monotonic_ns(), std::memory_order_relaxed);
    g_swap_dirty.store(true);
    host_log("present: v-sync %s", on ? "on" : "off");
#else
    (void)on;
#endif
}

#if defined(BBHOST_HAVE_SDL3)
namespace {
// Set once SDL has made the window: what is left (the shared GPU device and
// the presenter) takes as long as the GPU's start does.
std::atomic<bool> g_window_made{false};
bool window_start_impl(int width, int height, const char* title);
}
#endif

// Some window managers never acknowledge the map from a sandboxed client
// and SDL blocks forever in ShowWindow. Create the window on a helper
// thread and give up after a few seconds; the run then continues headless.
// Not on Windows: a window there belongs to the thread that made it - its
// messages go to that thread's queue, and the system destroys it when that
// thread exits. Made on the helper, it showed for a moment and was gone (a
// Windows 11 laptop, every run), while the game ran on without it; the
// caller is the thread that pumps it (run_guest_start).
bool host_window_start(int width, int height, const char* title) {
    g_shell_started.store(true, std::memory_order_release);  // host_display_refresh_hz
#if defined(BBHOST_HAVE_SDL3) && defined(_WIN32)
    return window_start_impl(width, height, title);
#elif defined(BBHOST_HAVE_SDL3)
    // The shared state lives past a return from here (the thread may not
    // have finished), so it is the thread's as much as ours.
    struct Start {
        std::mutex mu;
        std::condition_variable cv;
        bool finished = false, result = false;
    };
    auto st = std::make_shared<Start>();
    std::thread([st, width, height, title = std::string(title)] {
        const bool r = window_start_impl(width, height, title.c_str());
        std::lock_guard<std::mutex> lock(st->mu);
        st->finished = true;
        st->result = r;
        st->cv.notify_all();
    }).detach();
    // Six seconds for SDL to make the window (a display whose window manager
    // never maps it). The rest - the shared GPU device, its pipeline cache
    // (400 MB from a network share took over 8 s), the presenter - is waited
    // for: giving up there ran the game "headless" in a window that appeared
    // anyway, with nothing reading the keyboard or the controller.
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(st->mu);
    const auto made = [&] { return st->finished || g_window_made.load(); };
    while (!made() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(6)) {
        st->cv.wait_for(lk, std::chrono::milliseconds(50));
    }
    if (!made()) {
        host_log("window creation did not complete in 6 s (window manager did not map it); running headless");
        return false;
    }
    st->cv.wait(lk, [&] { return st->finished; });
    const auto s = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count();
    if (s >= 6) host_log("window: ready after %lld s (the GPU's start: device, pipeline cache, presenter)", static_cast<long long>(s));
    return st->result;
#else
    (void)width;
    (void)height;
    (void)title;
    return false;
#endif
}

#if defined(BBHOST_HAVE_SDL3)
namespace {
bool window_start_impl(int width, int height, const char* title) {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        host_log("SDL_Init failed: %s", SDL_GetError());
        return false;
    }
    // What a display that does not say its rate stands for from now on
    // (host_display_refresh_hz): the primary display's, where the window opens.
    if (const SDL_DisplayID id = SDL_GetPrimaryDisplay()) {
        if (const SDL_DisplayMode* m = SDL_GetDesktopDisplayMode(id)) g_desktop_hz_at_start.store(m->refresh_rate, std::memory_order_relaxed);
    }
    // The options are read before the window exists, so a saved Borderless
    // or Fullscreen is only a wish until here (host_window_set_mode). Both
    // start as the desktop's fullscreen; Fullscreen then takes its own mode.
    const int mode = g_want_mode.load();
    g_window = SDL_CreateWindow(title, width, height,
                                SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | (mode != 0 ? SDL_WINDOW_FULLSCREEN : 0));
    if (g_window && mode != 0) apply_window_mode(mode);
    if (!g_window) {
        host_log("SDL_CreateWindow failed: %s", SDL_GetError());
        SDL_Quit();
        return false;
    }
    g_window_made.store(true);
    note_window_display();
    // BBHOST_NO_GAMEPAD=1: ignore controllers, so a test run on a virtual
    // display takes input only from its own script and not from a controller
    // plugged into the machine it runs on (pads_ignored).
    int n = 0;
    if (SDL_JoystickID* ids = pads_ignored() ? nullptr : SDL_GetGamepads(&n)) {
        for (int k = 0; k < n; ++k) pad_open(ids[k]);
        SDL_free(ids);
    }
    // A pad in at the start is what the player is holding until they touch
    // something else - the prompts start as its glyphs, as they always did.
    if (!g_pads.empty()) note_input(InputDevice::Pad);
    if (!vk_start()) {
        host_log("vulkan presenter unavailable; window without presentation");
    }
    g_active = true;
    host_log("window %dx%d", width, height);
    return true;
}
}  // namespace
#endif

MouseState host_mouse_state();

#if defined(BBHOST_HAVE_SDL3) && defined(_WIN32)
// The system's arrow, left over the game while it is meant to be hidden. Coming
// back to the game (Alt+Tab, the taskbar) leaves one in the middle of the
// picture, where relative mode holds the pointer, in two ways:
//
// - Windows still shows it. SDL asks for no cursor while another window can
//   still own the pointer, and asking for the same cursor a second time changes
//   nothing. So what Windows shows is looked at ten times a second.
// - Windows has hidden it (GetCursorInfo) and it stays on the screen: seen when
//   the return changes the display's mode, the desktop's to the game's, as the
//   pointer is hidden. Nothing reports that one. So for a few seconds after
//   every return the pointer is given a picture with nothing in it: two of
//   them in turn, as only a change of cursor is passed on.
std::chrono::steady_clock::time_point g_pointer_back{};  // when the focus came back
int g_pointer_clears = -1;                                // the clears made since; -1: none due

void hide_left_over_pointer() {
    static std::chrono::steady_clock::time_point next{};
    const auto now = std::chrono::steady_clock::now();
    if (now < next) return;
    next = now + std::chrono::milliseconds(100);
    // Over Remote Desktop SDL's hidden cursor is a blank one, not none.
    if (GetSystemMetrics(SM_REMOTESESSION)) return;
    const HWND hwnd = static_cast<HWND>(
        SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    if (!hwnd || GetForegroundWindow() != hwnd) return;
    // Over the picture only: a title bar and a border keep their own.
    CURSORINFO ci{};
    ci.cbSize = sizeof(ci);
    if (!GetCursorInfo(&ci)) return;
    POINT at = ci.ptScreenPos;
    RECT client{};
    if (WindowFromPoint(at) != hwnd || !ScreenToClient(hwnd, &at) || !GetClientRect(hwnd, &client) || !PtInRect(&client, at)) return;
    static const std::array<HCURSOR, 2> blank = [] {
        const int w = GetSystemMetrics(SM_CXCURSOR), h = GetSystemMetrics(SM_CYCURSOR);
        const std::size_t bytes = static_cast<std::size_t>((w + 15) / 16 * 2) * static_cast<std::size_t>(h);
        const std::vector<BYTE> keep(bytes, 0xff), flip(bytes, 0x00);  // every pixel the screen's own
        std::array<HCURSOR, 2> c{};
        for (HCURSOR& one : c) one = CreateCursor(GetModuleHandle(nullptr), 0, 0, w, h, keep.data(), flip.data());
        return c;
    }();
    if ((ci.flags & CURSOR_SHOWING) && ci.hCursor && ci.hCursor != blank[0] && ci.hCursor != blank[1]) {
        const bool asked_none = GetCursor() == nullptr;
        SetCursor(LoadCursor(nullptr, IDC_ARROW));
        SetCursor(nullptr);
        static int logs = 0;
        if (logs < 10) {
            ++logs;
            host_log("window: the system's pointer was left over the game at %ld,%ld%s; hidden again", static_cast<long>(at.x),
                     static_cast<long>(at.y), asked_none ? " (hidden already, as far as this window knew)" : "");
        }
    }
    if (g_pointer_clears < 0 || !blank[0] || !blank[1]) return;
    // The mode's change and the swapchain's making again take a second or so.
    constexpr int kClears = 40;  // four seconds
    if (g_pointer_clears < kClears) {
        SetCursor(blank[static_cast<std::size_t>(g_pointer_clears++ & 1)]);
        return;
    }
    SetCursor(nullptr);
    g_pointer_clears = -1;
    static int logs = 0;
    if (logs < 10) {
        ++logs;
        host_log("window: the pointer's picture cleared after the return, %.1f s",
                 std::chrono::duration<double>(now - g_pointer_back).count());
    }
}
#endif

bool host_window_pump() {
#if defined(BBHOST_HAVE_SDL3)
    if (!g_active) {
        return true;
    }
    g_window_front.store((SDL_GetWindowFlags(g_window) & SDL_WINDOW_INPUT_FOCUS) != 0, std::memory_order_relaxed);
    // Apply the pointer mode where the window lives, not from the pad thread.
    if (const bool want = g_mouse_relative.load(std::memory_order_relaxed);
        want != g_mouse_relative_applied.load(std::memory_order_relaxed)) {
        g_mouse_relative_applied.store(want, std::memory_order_relaxed);
        SDL_SetWindowRelativeMouseMode(g_window, want);
        // Motion from before the switch was the pointer's, not the camera's.
        mouse_camera::g_counts.store(0, std::memory_order_relaxed);
        if (!want) {
            // Leaving camera mode, the absolute position is whatever SDL
            // restored the pointer to; take it now so the first menu frame
            // does not hit-test against a stale one.
            float wx = 0.0f, wy = 0.0f;
            SDL_GetMouseState(&wx, &wy);
            std::lock_guard<std::mutex> lock(g_mouse_mu);
            mouse_moved_locked(wx, wy);
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_text_mu);
        if (g_text_want != g_text_on) {
            g_text_on = g_text_want;
            if (g_text_on) {
                SDL_StartTextInput(g_window);
                ime_off_for_ascii_locked();
            } else {
                SDL_StopTextInput(g_window);
            }
            text_title_locked();
        }
    }
    // The menus over the game (F9, F10) take typing while one is open.
    {
        static bool menu_text = false;
        const bool want = ingame_menu_open();
        std::lock_guard<std::mutex> lock(g_text_mu);
        if (want != menu_text && !g_text_on) {
            if (want) SDL_StartTextInput(g_window); else SDL_StopTextInput(g_window);
        }
        menu_text = want;
    }
    int win_w = 1, win_h = 1, px_w = 1, px_h = 1;
    SDL_GetWindowSize(g_window, &win_w, &win_h);
    SDL_GetWindowSizeInPixels(g_window, &px_w, &px_h);
    const float pixel_ratio = win_w > 0 ? static_cast<float>(px_w) / static_cast<float>(win_w) : 1.0f;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        // F9 and F10 open the menus over the game; while one is open it takes
        // the keys, the mouse and the typing (host/ingame_menu.h).
        if (ingame_menu_event(e, pixel_ratio)) continue;
        switch (e.type) {
            case SDL_EVENT_QUIT:
                return false;
            case SDL_EVENT_TEXT_INPUT: {
                // Not while a menu is up over the game's box: it is modal.
                std::lock_guard<std::mutex> lock(g_text_mu);
                if (g_text_on && e.text.text && !ingame_menu_open()) {
                    g_entry.insert(e.text.text);
                    text_title_locked();
                }
                break;
            }
            case SDL_EVENT_KEY_DOWN: {
                if (!e.key.repeat) note_input(InputDevice::KeyboardMouse);
                if (!e.key.repeat) warn_deck_double_input();
                // A key binding being chosen takes the next key, whatever it
                // is, and the change is saved at once like any other row's.
                if (host_bind_capturing() >= 0) {
                    if (!e.key.repeat && host_bind_capture_key(e.key.scancode)) host_options_save_now();
                    break;
                }
                // Delete outside a capture clears the selected binding, when
                // the Key Bindings screen has one selected to take it.
                if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_DELETE) {
                    host_bind_note_clear_key();
                }
                if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F11) {
                    g_ime_test_reopen.store(true, std::memory_order_relaxed);
                    break;
                }
                if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F12) {
                    host_gpu_request_dump();  // it logs the capture's folder
                    break;
                }
                // BBHOST_DEV_SPEED's keys (engine/frame_rate.h): Ctrl+[ slower, Ctrl+] faster, Ctrl+\ 1x.
                if (!e.key.repeat && (e.key.mod & SDL_KMOD_CTRL) && frame_rate_dev_speed_on() &&
                    (e.key.scancode == SDL_SCANCODE_LEFTBRACKET || e.key.scancode == SDL_SCANCODE_RIGHTBRACKET ||
                     e.key.scancode == SDL_SCANCODE_BACKSLASH)) {
                    const int dir = e.key.scancode == SDL_SCANCODE_LEFTBRACKET ? -1 : e.key.scancode == SDL_SCANCODE_RIGHTBRACKET ? 1 : 0;
                    char text[48];
                    std::snprintf(text, sizeof(text), "Game speed %.2fx", static_cast<double>(frame_rate_dev_speed_step(dir)));
                    host_message_show(text, 1.5f);
                    break;
                }
                // And - / = (held: repeating), 5% slower or faster - outside a text box.
                if (frame_rate_dev_speed_on() && !(e.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT)) &&
                    (e.key.scancode == SDL_SCANCODE_MINUS || e.key.scancode == SDL_SCANCODE_EQUALS || e.key.scancode == SDL_SCANCODE_KP_MINUS ||
                     e.key.scancode == SDL_SCANCODE_KP_PLUS) &&
                    [] {
                        std::lock_guard<std::mutex> lk(g_text_mu);
                        return !g_text_on;
                    }()) {
                    const int dir = e.key.scancode == SDL_SCANCODE_MINUS || e.key.scancode == SDL_SCANCODE_KP_MINUS ? -1 : 1;
                    char text[48];
                    std::snprintf(text, sizeof(text), "Game speed %.2fx", static_cast<double>(frame_rate_dev_speed_nudge(dir)));
                    host_message_show(text, 1.5f);
                    break;
                }
                // Native+ HDR: Compare, HDR or the game's own SDR picture (Lantern's F9, which is
                // bbhost's patch menu).
                if (!e.key.repeat && e.key.scancode == SDL_SCANCODE_F8 && nativeplus::on()) {
                    nativeplus::toggle_compare();
                    break;
                }
                std::lock_guard<std::mutex> lock(g_text_mu);
                if (g_text_on) {
                    const SDL_Keycode k = e.key.key;
                    if (k == SDLK_BACKSPACE) {
                        g_entry.backspace();
                        text_title_locked();
                    } else if (k == SDLK_DELETE) {
                        g_entry.erase_selection();
                        text_title_locked();
                    } else if (k == SDLK_RIGHT || k == SDLK_END) {
                        g_entry.keep();  // to the suggestion's end, to type after it
                    } else if ((k == SDLK_RETURN || k == SDLK_KP_ENTER || k == SDLK_ESCAPE) && !e.key.repeat) {
                        // A fresh press only. The Enter that opened the box is
                        // often still down when it appears, and held into the
                        // key's auto-repeat it accepted the box before a
                        // letter could be typed.
                        g_text_result = k == SDLK_ESCAPE ? 2 : 1;
                        g_text_end_key.store(e.key.scancode, std::memory_order_relaxed);
                    } else if ((k == SDLK_V && (e.key.mod & SDL_KMOD_CTRL)) ||
                               (k == SDLK_INSERT && (e.key.mod & SDL_KMOD_SHIFT))) {
                        // Paste: a chalice glyph copied from a web page or a
                        // chat, its surrounding spaces and line ends dropped.
                        if (char* clip = SDL_GetClipboardText()) {
                            std::string s = clip;
                            SDL_free(clip);
                            const std::size_t b = s.find_first_not_of(" \t\r\n");
                            const std::size_t e2 = s.find_last_not_of(" \t\r\n");
                            s = b == std::string::npos ? std::string() : s.substr(b, e2 - b + 1);
                            g_entry.insert(s.c_str());
                            text_title_locked();
                        }
                    }
                }
                break;
            }
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                // Not every driver reports a resized window as an out-of-date
                // swapchain (NVIDIA on X11 scales the old one into it), so a
                // resize - a tiling window manager's, its fullscreen toggle -
                // rebuilds it here rather than waiting to be told.
                g_swap_dirty.store(true);
                note_window_display();
                break;
            // Moved onto another display, or a display's mode changed: the
            // game's back buffer follows the window's display
            // (engine/live_resolution.cpp, at its next quiet point).
            case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
            case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
            case SDL_EVENT_DISPLAY_DESKTOP_MODE_CHANGED:
                note_window_display();
                break;
            case SDL_EVENT_MOUSE_MOTION: {
                // A mouse that is touched, not one that twitches by a pixel.
                if (std::fabs(e.motion.xrel) + std::fabs(e.motion.yrel) >= 3.0f) note_input(InputDevice::KeyboardMouse);
                std::lock_guard<std::mutex> lock(g_mouse_mu);
                // Relative motion is accumulated whatever the mode: SDL
                // reports it either way, and a consumer that wants deltas
                // should not have to care which mode the window is in.
                g_mouse.dx += e.motion.xrel;
                g_mouse.dy += e.motion.yrel;
                // The camera's own, in raw counts, while the mouse turns it
                // (engine/mouse_camera_step.h): the camera takes them itself -
                // unless a plugin has taken the motion, which then reads it.
                if (g_mouse_relative_applied.load(std::memory_order_relaxed)) {
                    if (!g_take_motion.load(std::memory_order_relaxed)) {
                        mouse_camera::add(mouse_camera::g_counts, e.motion.xrel, e.motion.yrel);
                    }
                    for (auto& [reader, r] : g_plugin_reads) {
                        r.dx += e.motion.xrel;
                        r.dy += e.motion.yrel;
                    }
                }
                if (!g_mouse_relative.load(std::memory_order_relaxed)) {
                    mouse_moved_locked(e.motion.x, e.motion.y);
                } else {
                    g_mouse.moved = g_mouse.moved || e.motion.xrel != 0.0f || e.motion.yrel != 0.0f;
                }
                break;
            }
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP: {
                const std::uint32_t bit = mouse_bit(e.button.button);
                if (!bit) break;
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    note_input(InputDevice::KeyboardMouse);
                    warn_deck_double_input();
                }
                // The same for a mouse button, and the press is the capture's
                // alone: no click reaches the menu behind it.
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && host_bind_capturing() >= 0) {
                    const int n = bit == 1u ? 1 : bit == 2u ? 2 : bit == 4u ? 3 : bit == 8u ? 4 : 5;
                    if (host_bind_capture_mouse(n)) host_options_save_now();
                    break;
                }
                std::lock_guard<std::mutex> lock(g_mouse_mu);
                mouse_moved_locked(e.button.x, e.button.y);
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    g_mouse.buttons |= bit;
                    g_mouse.pressed |= bit;
                    for (auto& [reader, r] : g_plugin_reads) r.pressed |= bit;
                } else {
                    g_mouse.buttons &= ~bit;
                    g_mouse.released |= bit;
                }
                break;
            }
            case SDL_EVENT_MOUSE_WHEEL: {
                note_input(InputDevice::KeyboardMouse);
                // Rebinding: the wheel is bindable too, up and down apart
                // (host/bindings.h), and the notch is the capture's alone.
                if (host_bind_capturing() >= 0 && e.wheel.y != 0.0f) {
                    // The same sign the wheel's presses read (g_mouse.wheel).
                    if (host_bind_capture_mouse(e.wheel.y > 0.0f ? 6 : 7)) host_options_save_now();
                    break;
                }
                std::lock_guard<std::mutex> lock(g_mouse_mu);
                g_mouse.wheel += e.wheel.y;
                for (auto& [reader, r] : g_plugin_reads) r.wheel += e.wheel.y;
                g_mouse_last_motion = std::chrono::steady_clock::now();
                break;
            }
            case SDL_EVENT_WINDOW_MOUSE_LEAVE: {
                std::lock_guard<std::mutex> lock(g_mouse_mu);
                g_mouse.in_window = false;
                break;
            }
            // Keyboard focus decides whether SDL delivers input at all: no
            // keys without it, and the controller's events are dropped too
            // (SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS is off), so a game
            // that ignores every input may be a window that lost focus. And
            // what the presenter is in, when it has been in one call 100 ms
            // or more (presenter_in_call).
            case SDL_EVENT_WINDOW_FOCUS_GAINED:
            case SDL_EVENT_WINDOW_FOCUS_LOST: {
                host_log("window: keyboard focus %s%s", e.type == SDL_EVENT_WINDOW_FOCUS_GAINED ? "gained" : "lost",
                         presenter_in_call().c_str());
#if defined(_WIN32)
                if (e.type == SDL_EVENT_WINDOW_FOCUS_GAINED) {
                    g_pointer_back = std::chrono::steady_clock::now();
                    g_pointer_clears = 0;
                }
#endif
                // SDL restarted text input with the focus, and the IME with it.
                std::lock_guard<std::mutex> lock(g_text_mu);
                if (e.type == SDL_EVENT_WINDOW_FOCUS_GAINED && g_text_on) ime_off_for_ascii_locked();
                break;
            }
            case SDL_EVENT_GAMEPAD_ADDED:
                pad_open(e.gdevice.which);
                break;
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN: {
                note_input(InputDevice::Pad);
                g_last_pad_press = std::chrono::steady_clock::now();
                // A text box takes a controller's confirm as Enter and its
                // back as Escape (Options accepts too), the game's region
                // deciding which button is which: a player with only a
                // controller in hand is never left in a box that only a
                // keyboard can close. A press, so the button that opened the
                // box - still held when it appears - does not close it. The
                // buttons are the menu's, which follow Interact and Dodge
                // (host_pad_menu_bit).
                std::lock_guard<std::mutex> lock(g_text_mu);
                if (!g_text_on || ingame_menu_open()) break;
                const int input = host_pad_input_of_event(e);
                const std::uint32_t bit = input >= 0 ? host_pad_menu_bit(input) : 0u;
                if (e.gbutton.button == SDL_GAMEPAD_BUTTON_START || (bit && bit == menu_confirm_button())) {
                    g_text_result = 1;
                } else if (bit && bit == menu_back_button()) {
                    g_text_result = 2;
                } else {
                    break;
                }
                g_text_end_button.store(e.gbutton.button, std::memory_order_relaxed);
                break;
            }
            case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
                // Past the dead zone: half a stick's throw, a quarter of a
                // trigger's - a resting stick reads a few hundred either way.
                const bool trigger = e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER;
                if (std::abs(static_cast<int>(e.gaxis.value)) > (trigger ? 8000 : 16000)) note_input(InputDevice::Pad);
                break;
            }
            case SDL_EVENT_GAMEPAD_REMOVED:
                pad_close(e.gdevice.which);
                break;
            default:
                break;
        }
    }
    update_pad();
    // BBHOST_IME_TEST=1: open the text box at startup, so the overlay's font
    // and layout can be seen without reaching character creation. It opens as
    // the name box does (hle/dialog.cpp); =glyph and =password open it as the
    // other two of the game's boxes, which are deeper in than a test reaches.
    static const int ime_test = [] {
        const char* e = std::getenv("BBHOST_IME_TEST");
        return !e ? 0 : !std::strcmp(e, "1") ? 1 : !std::strcmp(e, "glyph") ? 2 : !std::strcmp(e, "password") ? 3 : 0;
    }();
    if (ime_test) {
        // It has to close the way a real dialog does. While text entry is
        // open, update_pad() stops the keyboard driving the pad - so a test box
        // that never ends takes the keyboard away for the rest of the run, and
        // the game looks frozen to every key. Enter and Escape end it, and F11
        // brings it back.
        static bool opened = false;
        if (!opened && g_ime_test_reopen.exchange(false)) {
            opened = true;
            if (ime_test == 1) host_text_entry_begin("Hunter", 16, false, "Please Enter Name", TextCharset::BasicLatin, true);
            if (ime_test == 2) host_text_entry_begin("", 8, false, "Enter Chalice Glyph", TextCharset::Glyph);
            if (ime_test == 3) host_text_entry_begin("", 8, false, "Enter password", TextCharset::BasicLatin);
        }
        if (opened) {
            std::string typed;
            if (host_text_entry_poll(typed) != 0) {
                host_text_entry_end();
                opened = false;
                host_log("ime-test: closed with \"%s\"; F11 opens it again", typed.c_str());
            }
        }
    }
    // The host overlay's contents for this frame. Rebuilt from scratch each
    // pump; when nothing draws, the presenter's path is exactly as it was.
    host_overlay_reset();
    // The plugins' 2D (plugin API 30's screen_shapes: Quake's crosshair) under
    // everything else the overlay draws.
    {
        float dw = 1920.0f, dh = 1080.0f;
        {
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            if (g_display_w && g_display_h) {
                dw = static_cast<float>(g_display_w);
                dh = static_cast<float>(g_display_h);
            }
        }
        plugins_draw_screen_shapes(dw, dh);
    }
    // The FPS counter, top right, under everything else the overlay draws: the
    // game's frame rate (host_fps_frame_start's average), refreshed three
    // times a second - every frame, it flickers between neighbours and cannot
    // be read. A game that has made no frame for half a second reads what that
    // wait comes to, not its last rate.
    const bool fps_on = host_settings_ref().fps_counter;
    g_fps_on.store(fps_on, std::memory_order_relaxed);
    if (fps_on) {
        static int shown = 0, shown_total = 0;  // the game's frames; with frame generation's, 0 without it
        // Beside them the game's frame time, the same average's (Kyo,
        // 2026-12-18): the game's frames alone, frame generation's never.
        static double shown_ms = 0.0;
        static std::uint64_t shown_at = 0;
        // Beside it, how busy our work kept the GPU (host/gpu_busy.cpp) over
        // the last three refreshes, about a second. Task Manager's GPU column
        // cannot say it on AMD's driver.
        static int gpu_pct = -1;
        static GpuBusy busy_was[3];
        static std::uint64_t busy_at[3];
        const std::uint64_t now = host_clock_monotonic_ns();
        if (now - shown_at >= 333'000'000) {
            const std::uint64_t last = g_fps_last_ns.load(std::memory_order_relaxed);
            double fps = g_fps_avg.load(std::memory_order_relaxed);
            if (last && now > last + 500'000'000) fps = std::min(fps, 1e9 / static_cast<double>(now - last));
            shown = last ? static_cast<int>(fps + 0.5) : 0;
            shown_ms = last && fps > 0.0 ? 1000.0 / fps : 0.0;
            // With frame generation, beside it in brackets what is on screen:
            // the game's frames and the ones generated between them.
            // (None until AMD's swapchain has been measured: framegen_shown_per_frame 0.)
            shown_total = last && framegen_active() ? static_cast<int>(fps * framegen_shown_per_frame() + 0.5) : 0;
            shown_at = now;
            const GpuBusy b = host_gpu_busy();
            if (b.on && busy_was[0].on) {
                const double secs = static_cast<double>(now - busy_at[0]) * 1e-9;
                const double pct = secs > 0.0 ? static_cast<double>(b.busy_ns - busy_was[0].busy_ns) / 1e7 / secs : 0.0;
                gpu_pct = static_cast<int>(std::lround(std::clamp(pct, 0.0, 100.0)));
            }
            busy_was[0] = busy_was[1];
            busy_at[0] = busy_at[1];
            busy_was[1] = busy_was[2];
            busy_at[1] = busy_at[2];
            busy_was[2] = b;
            busy_at[2] = now;
            for (int k = 0; k < 2; ++k) {
                if (!busy_was[k].on) {  // the first refreshes: the window starts here
                    busy_was[k] = b;
                    busy_at[k] = now;
                }
            }
        }
        float dw = 0.0f;
        {
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
        }
        char rate[40], text[64];
        if (shown_total > 0) {
            std::snprintf(rate, sizeof(rate), "%d (%d) FPS", shown, shown_total);
        } else {
            std::snprintf(rate, sizeof(rate), "%d FPS", shown);
        }
        if (shown_ms > 0.0) {
            const std::size_t at = std::strlen(rate);
            std::snprintf(rate + at, sizeof(rate) - at, "  %.1f ms", shown_ms);
        }
        if (gpu_pct >= 0) {
            std::snprintf(text, sizeof(text), "%s  GPU %d%%", rate, gpu_pct);
        } else {
            std::snprintf(text, sizeof(text), "%s", rate);
        }
        const float scale = 0.8f, w = host_overlay_text_width(scale, text);
        const float x = dw - w - 20.0f, y = 14.0f;
        host_overlay_rect(x - 8.0f, y - 4.0f, w + 16.0f, 24.0f * scale + 8.0f, 0x000000a0u);
        host_overlay_text(x, y, scale, 0xe6e6e6ffu, text);
    }
    // The top right's next line: below the FPS counter when it is on.
    float corner_y = fps_on ? 14.0f + 24.0f * 0.8f + 16.0f : 14.0f;
    if (host_settings_ref().memory_counter) {
        // The memory counter, below the FPS counter: the video memory the
        // driver counts against bbhost and how much of ours is cache (given
        // back when memory runs short), and the host memory the GPU reads -
        // the game's own memory imported, upload staging - which Windows
        // counts as shared GPU memory, so the two read beside Task Manager's
        // dedicated and shared columns (docs/running.md). Read once a second;
        // the cache from the video memory census, run here every 30 s (2-3 ms
        // under the renderer's lock) - when that lock is free: this thread
        // never waits for it, and tries again the next second.
        static char text[96] = "";
        static std::uint64_t read_at = 0, census_at = 0;
        const std::uint64_t now = host_clock_monotonic_ns();
        if (!read_at || now - read_at >= 1'000'000'000ull) {
            read_at = now;
            bool census = !census_at || now - census_at >= 30'000'000'000ull;
            if (census) {
                census = host_gpu_memory_census_refresh();
                if (census) census_at = now;
            }
            GpuMemoryGlance m;
            text[0] = '\0';
            if (host_gpu_memory_glance(m)) {
                const auto gb = [](std::uint64_t b) { return static_cast<double>(b) / static_cast<double>(1ull << 30); };
                if (m.cache_known) {
                    std::snprintf(text, sizeof(text), "VRAM %.1f GB (%.1f cache)  Shared %.1f GB", gb(m.vram), gb(std::min(m.cache, m.vram)),
                                  gb(m.shared));
                } else {
                    std::snprintf(text, sizeof(text), "VRAM %.1f GB  Shared %.1f GB", gb(m.vram), gb(m.shared));
                }
                // In the log too, at each census, in MiB: what the counter showed, beside Task Manager's.
                if (census)
                    host_log("memory counter: video memory %llu MiB (cache %llu MiB%s), shared %llu MiB%s",
                             static_cast<unsigned long long>(m.vram >> 20), static_cast<unsigned long long>(m.cache >> 20),
                             m.cache_known ? "" : ", no census yet", static_cast<unsigned long long>(m.shared >> 20),
                             m.integrated ? " (an integrated GPU: Windows counts both as shared)" : "");
            }
        }
        if (text[0]) {
            float dw = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
            }
            const float scale = 0.8f, w = host_overlay_text_width(scale, text);
            const float x = dw - w - 20.0f, y = corner_y;
            host_overlay_rect(x - 8.0f, y - 4.0f, w + 16.0f, 24.0f * scale + 8.0f, 0x000000a0u);
            host_overlay_text(x, y, scale, 0xe6e6e6ffu, text);
            corner_y += 24.0f * scale + 16.0f;
        }
    }
    if (host_settings_ref().perf_overlay) {
        // The performance meter, below the memory counter: the bottleneck
        // meter's last second (host/perf_meter.h) - what limits the frame
        // rate and what is next, then the main loop's frame split and the
        // command processor's and the GPU's loads. Read four times a second
        // (the meter writes once); on with tooling off, it starts the meter.
        perf_meter_want();
        static char lines[2][96] = {"Performance meter: measuring", ""};
        static std::uint64_t read_at = 0;
        const std::uint64_t now = host_clock_monotonic_ns();
        if (!read_at || now - read_at >= 250'000'000ull) {
            read_at = now;
            perf_meter_glance(lines[0], lines[1]);
        }
        float dw = 0.0f;
        {
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
        }
        for (const char* text : lines) {
            if (!text[0]) continue;
            const float scale = 0.8f, w = host_overlay_text_width(scale, text);
            const float x = dw - w - 20.0f, y = corner_y;
            host_overlay_rect(x - 8.0f, y - 4.0f, w + 16.0f, 24.0f * scale + 8.0f, 0x000000a0u);
            host_overlay_text(x, y, scale, 0xe6e6e6ffu, text);
            corner_y += 24.0f * scale + 8.0f;
        }
        corner_y += 8.0f;
    }
    // The graphs (host/perf_graphs.h) are the presenter's: drawn at each
    // present (host_overlay_set_late, set where the overlay is made).
    {
        // A plugin's banner (host_message_show): centred in the upper third,
        // fading over its last half second.
        std::string text;
        float alpha = 0.0f;
        {
            std::lock_guard<std::mutex> bl(g_banner_mu);
            const auto now = std::chrono::steady_clock::now();
            if (!g_banner_text.empty() && now < g_banner_until) {
                text = g_banner_text;
                const float left = std::chrono::duration<float>(g_banner_until - now).count();
                alpha = left < 0.5f ? left / 0.5f : 1.0f;
            }
        }
        if (!text.empty()) {
            float dw = 0.0f, dh = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
                dh = g_display_h ? static_cast<float>(g_display_h) : 1080.0f;
            }
            // A line wider than the display (a long one at a low resolution,
            // 960x600 on the Steam Deck) is drawn smaller, to fit.
            const float room = dw - 64.0f, full = host_overlay_text_width(1.25f, text.c_str());
            const float scale = full > room && full > 0.0f ? std::max(0.5f, 1.25f * room / full) : 1.25f;
            const float w = host_overlay_text_width(scale, text.c_str());
            const float x = (dw - w) * 0.5f, y = dh * 0.22f;
            const auto a = [&](std::uint32_t rgba) {
                return (rgba & 0xffffff00u) | static_cast<std::uint32_t>(static_cast<float>(rgba & 0xffu) * alpha);
            };
            host_overlay_rect(x - 24.0f, y - 12.0f, w + 48.0f, 24.0f * scale + 24.0f, a(0x000000b0u));
            host_overlay_text(x, y, scale, a(0xe8dcc0ffu), text.c_str());
        }
    }
    {
        // A plugin's placed line (host_text_show): where it asked, in the
        // banner's colours, fading over its last half second.
        PlacedText t;
        float alpha = 0.0f;
        {
            std::lock_guard<std::mutex> bl(g_banner_mu);
            const auto now = std::chrono::steady_clock::now();
            if (!g_placed.text.empty() && now < g_placed.until) {
                t = g_placed;
                const float left = std::chrono::duration<float>(g_placed.until - now).count();
                alpha = left < 0.5f ? left / 0.5f : 1.0f;
            }
        }
        if (!t.text.empty()) {
            float dw = 0.0f, dh = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
                dh = g_display_h ? static_cast<float>(g_display_h) : 1080.0f;
            }
            const float pad_x = 14.0f * t.scale, pad_y = 7.0f * t.scale;
            const float w = host_overlay_text_width(t.scale, t.text.c_str()), h = 24.0f * t.scale;
            const float box_w = w + 2.0f * pad_x, box_h = h + 2.0f * pad_y;
            float bx = t.x * dw, by = t.y * dh;
            const std::uint32_t side = t.align & 3u;
            if (side == 1u) bx -= box_w * 0.5f;
            else if (side == 2u) bx -= box_w;
            if (t.align & 4u) by -= box_h;
            const auto a = [&](std::uint32_t rgba) {
                return (rgba & 0xffffff00u) | static_cast<std::uint32_t>(static_cast<float>(rgba & 0xffu) * alpha);
            };
            host_overlay_rect(bx, by, box_w, box_h, a(0x000000a0u));
            host_overlay_text(bx + pad_x, by + pad_y, t.scale, a(0xe8dcc0ffu), t.text.c_str());
        }
    }
    {
        // A trophy unlocked (core/trophies.h): bbhost's own card, top centre, clear of the HUD's
        // corners. It drops in over a third of a second, stays five, fades over half of one;
        // more than one in a row follow each other.
        static TrophyDef shown{};
        static bool showing = false;
        static std::chrono::steady_clock::time_point since{};
        const auto now = std::chrono::steady_clock::now();
        constexpr float kIn = 0.4f, kHold = 5.0f, kOut = 0.4f;
        float t = showing ? std::chrono::duration<float>(now - since).count() : 0.0f;
        if (showing && t > kIn + kHold + kOut) showing = false;
        if (!showing) {
            std::int64_t when = 0;
            if (trophy_take_popup(shown, when)) {
                showing = true;
                since = now;
                t = 0.0f;
            }
        }
        if (showing) {
            float dw = 0.0f, dh = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
                dh = g_display_h ? static_cast<float>(g_display_h) : 1080.0f;
            }
            // Sized from a 1080p layout, the HUD's own 16:9 height.
            const float u = std::min(dh / 1080.0f, dw / 1920.0f);
            // A toast: slides in from the right edge (eased out), holds, slides
            // back out the way it came (eased in), fading a little on the way.
            const float in = std::min(1.0f, t / kIn), out = std::clamp((t - kIn - kHold) / kOut, 0.0f, 1.0f);
            const float slide = t < kIn ? 1.0f - (1.0f - in) * (1.0f - in) * (1.0f - in) : 1.0f - out * out * out;
            const float alpha = std::min(1.0f, 0.35f + 0.65f * slide);
            const auto a = [&](std::uint32_t rgba) {
                return (rgba & 0xffffff00u) | static_cast<std::uint32_t>(static_cast<float>(rgba & 0xffu) * alpha);
            };
            // The setup window's night (host/launcher_ui.h's palette), turned by
            // Menu hue and Menu vibrance as the launcher and the F9/F10 menus
            // are (launcher_ui::set_colour's matrix; the overlay's colours are
            // 0xRRGGBBAA). The grade's gem keeps its own colour.
            float hue = 0.0f, vib = 0.0f;
            host_opt_menu_colour(&hue, &vib);
            const float ha = hue * 3.14159265f / 180.0f, cs = std::cos(ha), sn = std::sin(ha);
            const float m[9] = {0.2126f + cs * 0.7874f - sn * 0.2126f, 0.7152f - cs * 0.7152f - sn * 0.7152f, 0.0722f - cs * 0.0722f + sn * 0.9278f,
                                0.2126f - cs * 0.2126f + sn * 0.143f,  0.7152f + cs * 0.2848f + sn * 0.140f,  0.0722f - cs * 0.0722f - sn * 0.283f,
                                0.2126f - cs * 0.2126f - sn * 0.7874f, 0.7152f - cs * 0.7152f + sn * 0.7152f, 0.0722f + cs * 0.9278f + sn * 0.0722f};
            vib = std::clamp(vib, -1.0f, 1.0f);
            const auto th = [&](std::uint32_t rgba) {
                if (hue == 0.0f && vib == 0.0f) return a(rgba);
                const float r = static_cast<float>(rgba >> 24), g = static_cast<float>(rgba >> 16 & 0xff), b = static_cast<float>(rgba >> 8 & 0xff);
                float o[3] = {m[0] * r + m[1] * g + m[2] * b, m[3] * r + m[4] * g + m[5] * b, m[6] * r + m[7] * g + m[8] * b};
                if (vib != 0.0f) {
                    const float luma = 0.2126f * o[0] + 0.7152f * o[1] + 0.0722f * o[2];
                    const float hi = std::max({o[0], o[1], o[2]}), lo = std::min({o[0], o[1], o[2]});
                    const float sat = hi > 0.0f ? (hi - lo) / hi : 0.0f;
                    const float k = vib < 0.0f ? 1.0f + vib : 1.0f + vib * (2.0f - sat);
                    for (float& v : o) v = luma + (v - luma) * k;
                }
                const auto ch = [](float v) { return static_cast<std::uint32_t>(std::clamp(v + 0.5f, 0.0f, 255.0f)); };
                return a(ch(o[0]) << 24 | ch(o[1]) << 16 | ch(o[2]) << 8 | (rgba & 0xffu));
            };
            const char* name = shown.name;
            const char* desc = shown.description;
            const float name_s = 1.05f * u, desc_s = 0.72f * u, head_s = 0.62f * u;
            const float text_w = std::max({host_overlay_text_width(name_s, name), host_overlay_text_width(desc_s, desc),
                                           host_overlay_text_width(head_s, "TROPHY UNLOCKED")});
            const float gem = 46.0f * u, pad = 18.0f * u;
            const float margin = 24.0f * u;
            const float box_w = std::min(dw - 2.0f * margin, gem + 4.5f * pad + text_w), box_h = 92.0f * u;
            // Top right, below the game's Blood Echoes and Insight counters
            // (which reach about 165 of 1080) and bbhost's FPS line.
            const float bx = dw - margin - box_w + (1.0f - slide) * (box_w + margin + 8.0f), by = 184.0f * u;
            // The grade's colour: the gem's face, and a lighter edge.
            std::uint32_t face = 0x9a6a3eff, edge = 0xd2a274ff;  // bronze
            if (shown.grade == TrophyGrade::Silver) face = 0x9aa3adff, edge = 0xe0e6ecff;
            else if (shown.grade == TrophyGrade::Gold) face = 0xc8a04aff, edge = 0xf2d98cff;
            else if (shown.grade == TrophyGrade::Platinum) face = 0x8fb2c8ff, edge = 0xe8f4ffff;
            const float e = std::max(1.0f, 1.5f * u);
            host_overlay_rect(bx, by, box_w, box_h, th(0x0d0a1eebu));                         // ink, a card's indigo in it
            host_overlay_rect(bx, by, box_w, box_h * 0.5f, th(0x1e164410u));                  // the card's glass, lighter above
            host_overlay_rect(bx, by, box_w, e, th(0x7c4dffb0u));                             // the violet edge, all round
            host_overlay_rect(bx, by + box_h - e, box_w, e, th(0x7c4dffb0u));
            host_overlay_rect(bx, by, e, box_h, th(0x7c4dffb0u));
            host_overlay_rect(bx + box_w - e, by, e, box_h, th(0x7c4dffb0u));
            host_overlay_rect(bx + e, by + e, 3.0f * u, box_h * 0.5f - e, th(0x3d8bffffu));   // the accent: blue into violet
            host_overlay_rect(bx + e, by + box_h * 0.5f, 3.0f * u, box_h * 0.5f - e, th(0x7c4dffffu));
            const float cx = bx + pad + gem * 0.5f, cy = by + box_h * 0.5f, r = gem * 0.5f;
            host_overlay_tri(cx, cy - r, cx + r * 0.72f, cy, cx, cy + r, a(face));             // the gem: a diamond,
            host_overlay_tri(cx, cy - r, cx - r * 0.72f, cy, cx, cy + r, a(edge));             // lit from the left
            host_overlay_tri(cx, cy - r * 0.45f, cx + r * 0.3f, cy, cx, cy + r * 0.45f, a(0xffffff30u));
            const float tx = bx + 2.0f * pad + gem;
            host_overlay_text(tx, by + 12.0f * u, head_s, th(0xbfd8ffffu), "TROPHY UNLOCKED");  // ice
            host_overlay_text(tx, by + 32.0f * u, name_s, th(0xe8ecffffu), name);              // the launcher's text
            host_overlay_text(tx, by + 62.0f * u, desc_s, th(0x9ca2ceffu), desc);              // ... and its dim text
        }
    }
    {
        // The first start after an update that changed the shader translator
        // (and the first ever) builds every shader again. On a few cores that
        // runs past the title into the first minute of play, which stutters
        // while it lasts (on the Steam Deck the start's 3,000 compiles take its
        // four workers 26 s): say so, top right, below the FPS and memory
        // counters. A backlog gone within two seconds - most PCs' - never
        // shows, and the line does not start over in the short lulls between
        // GX's bursts of creations.
        static std::chrono::steady_clock::time_point busy_from{}, busy_last{}, hold_from{};
        // A loading screen that waits for its area's shaders (engine/loading.cpp)
        // says so once it has waited two seconds, with what it waits for: the
        // builds its load queued.
        const bool holding = host_gpu_load_hold_active();
        const std::size_t left = holding ? host_gpu_load_backlog().own : host_gpu_shader_backlog();
        const auto now = std::chrono::steady_clock::now();
        if (!holding) hold_from = {};
        else if (hold_from == std::chrono::steady_clock::time_point{}) hold_from = now;
        if (left >= 32) {
            if (busy_from == std::chrono::steady_clock::time_point{} || now - busy_last > std::chrono::seconds(3)) busy_from = now;
            busy_last = now;
        }
        const bool show = holding ? left > 0 && now - hold_from >= std::chrono::seconds(2)
                                  : left > 0 && busy_from != std::chrono::steady_clock::time_point{} && now - busy_from >= std::chrono::seconds(2) &&
                                        now - busy_last <= std::chrono::seconds(3);
        if (show) {
            float dw = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
            }
            char text[64];
            std::snprintf(text, sizeof(text), holding ? "Preparing shaders: %zu left" : "Building shaders: %zu left", left);
            const float scale = 0.8f, w = host_overlay_text_width(scale, text);
            const float x = dw - w - 20.0f, y = corner_y;
            host_overlay_rect(x - 8.0f, y - 4.0f, w + 16.0f, 24.0f * scale + 8.0f, 0x000000a0u);
            host_overlay_text(x, y, scale, 0xe8dcc0ffu, text);
        }
    }
    {
        // The text box that stands in for the PS4's on-screen keyboard. The
        // game never owns a text field - sceImeDialog is a system overlay, so
        // the system is the one that has to show what is being typed. The
        // window title used to do it, which was a placeholder.
        std::lock_guard<std::mutex> lock(g_text_mu);
        if (g_text_on) {
            float dw = 0.0f, dh = 0.0f;
            {
                std::lock_guard<std::mutex> ml(g_mouse_mu);
                dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
                dh = g_display_h ? static_cast<float>(g_display_h) : 1080.0f;
            }
            const float bw = dw * 0.5f, bh = 150.0f;
            const float bx = (dw - bw) * 0.5f, by = dh * 0.62f;
            host_overlay_rect(bx - 3.0f, by - 3.0f, bw + 6.0f, bh + 6.0f, 0xc8a05aff);  // the game's gold, as a border
            host_overlay_rect(bx, by, bw, bh, 0x0a0a0aee);
            host_overlay_text(bx + 20.0f, by + 16.0f, 0.8f, 0xc8a05aff, g_text_label.c_str());
            const float tx = bx + 20.0f, ty = by + 58.0f;
            const std::string shown = g_text_hidden ? std::string(g_entry.length(), '*') : g_entry.text;
            // A suggestion is drawn selected, the way a PC text field shows
            // text the first key will type over.
            if (g_entry.selected) {
                host_overlay_rect(tx - 3.0f, ty - 2.0f, host_overlay_text_width(1.4f, shown.c_str()) + 6.0f, 38.0f, 0xc8a05a80u);
            }
            const float w = host_overlay_text(tx, ty, 1.4f, 0xffffffffu, shown.c_str());
            // A caret that blinks, so an empty field still looks like one that
            // is waiting for typing rather than one that is broken.
            static std::uint64_t ticks = 0;
            if ((++ticks / 30) % 2 == 0) host_overlay_rect(tx + w + 2.0f, ty, 2.0f, 34.0f, 0xffffffffu);
            // With a controller in hand, the buttons that close the box; the
            // typing itself is the keyboard's, or Steam's on-screen one.
            const char* help = "Enter accepts    Esc cancels    Backspace deletes    Ctrl+V pastes";
            if (host_input_device() == InputDevice::Pad) {
                help = menu_confirm_button() == kCross ? "Cross / A accepts    Circle / B cancels    Type on a keyboard"
                                                       : "Circle / B accepts    Cross / A cancels    Type on a keyboard";
                // Interact or Dodge moved: the buttons they are on now.
                int ok = -1, back = -1;
                for (int i = 0; i < kPadInputs; ++i) {
                    if (host_pad_menu_bit(i) == menu_confirm_button()) ok = i;
                    if (host_pad_menu_bit(i) == menu_back_button()) back = i;
                }
                if (host_pad_input_bit(ok) != menu_confirm_button() || host_pad_input_bit(back) != menu_back_button()) {
                    static char moved[96];
                    std::snprintf(moved, sizeof moved, "%s accepts    %s cancels    Type on a keyboard",
                                  host_pad_input_name(ok), host_pad_input_name(back));
                    help = moved;
                }
            }
            host_overlay_text(bx + 20.0f, by + bh - 30.0f, 0.62f, 0x9a9a9aff, help);
        }
    }
    // The rows the port adds to the game's own System menu write their bytes
    // as the player moves a cursor; this is where such a change becomes a
    // setting (engine/option_menu.h).
    option_menu_poll();
    // The menus' changes to settings, posted from the presenter (F10's and
    // F9's switches that are settings), and the resolution's keep-or-revert
    // answer (host/options.h).
    {
        float dw = 0.0f, dh = 0.0f;
        {
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            dw = g_display_w ? static_cast<float>(g_display_w) : 1920.0f;
            dh = g_display_h ? static_cast<float>(g_display_h) : 1080.0f;
        }
        host_options_frame(dw, dh);
    }
    ingame_menu_pump();  // BBHOST_MENU_TEST's steps
    // The pointer. The game has no cursor asset and needs none - this is the
    // host's own. It draws only once the pointer has been in the window, so a
    // run nobody touches is exactly as it was.
    {
        // Ours is the only pointer on screen: two of them, one lagging the
        // other by a frame, reads as a bug. The setting can change mid-run, so
        // the window system's follows it back.
        // Not in camera mode: there is nothing to point at, the position has
        // stopped moving, and a pointer frozen mid-screen while the camera
        // turns is the clearest way to look broken.
        //
        // And not once it has been idle: DS3's CSMouseMan (sub_140f135d0)
        // hides the pointer five seconds after the mouse last moved or
        // clicked (its +0x08, 5.0f) and shows it on the next movement, so a
        // player back on the pad has no arrow parked over the menu. The
        // port's own options screen always keeps it.
        std::chrono::steady_clock::time_point last;
        {
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            last = g_mouse_last_motion;
        }
        // Or at once when a controller is the device in use: DS3 hides the
        // arrow the moment the pad moves and brings it back with the mouse.
        const bool idle = !host_options_open() && !ingame_menu_open() && (std::chrono::steady_clock::now() - last > std::chrono::seconds(5) ||
                                                   host_input_device() == InputDevice::Pad);
        // Nor in the game's menus with Mouse in menus off: it does nothing
        // there. What takes the mouse whatever that setting says keeps it.
        const bool unused = !host_settings_ref().mouse_menu && !host_options_open() && !ingame_menu_open() &&
                            !plugin_panel_shown();
        const bool pointer = !host_mouse_relative() && !idle && !unused;
        const bool draw_cursor = host_settings_ref().draw_cursor;
        const bool ours = draw_cursor && pointer && !ingame_menu_open();  // the menu draws its own on top
        // The window system's, when it is the one in use. Relative mode hides
        // it by itself; this keeps the state it returns to right.
        const bool system = !draw_cursor && pointer;
        static int shown = -1;
        if (shown != (system ? 1 : 0)) {
            shown = system ? 1 : 0;
            if (system) SDL_ShowCursor(); else SDL_HideCursor();
        }
#if defined(_WIN32)
        if (!system) hide_left_over_pointer();
#endif
        float mx = 0.0f, my = 0.0f;
        if (ours && host_mouse_position(mx, my)) host_overlay_cursor(mx, my);
    }
    // The frame's overlay, whole, to the presenter: a present never sees one
    // half rebuilt. Nothing on it (no counter, pointer, box or screen) and the
    // presenter's pass draws nothing over the picture.
    host_overlay_commit();
    // BBHOST_MOUSE_LOG=1: the pointer as the host sees it, for bringing it up
    // before there is a consumer. This **consumes** the edges, the wheel and
    // `moved` the way a real reader does - without that the first click stays
    // latched and re-logs on every pump - so it is a bring-up aid, not
    // something to leave on beside a consumer.
    static const bool mouse_log = [] {
        const char* e = std::getenv("BBHOST_MOUSE_LOG");
        return e && e[0] == '1';
    }();
    if (mouse_log) {
        const MouseState m = host_mouse_state();
        static int logged = 0;
        if ((m.moved || m.pressed || m.released || m.wheel != 0.0f) && logged < 40) {
            ++logged;
            host_log("mouse: %.1f,%.1f%s buttons %u pressed %u released %u wheel %+.0f", m.x, m.y,
                     m.in_window ? "" : " (outside)", m.buttons, m.pressed, m.released, m.wheel);
        }
    }
    return true;
#else
    return true;
#endif
}

void host_text_show(const char* text, float seconds, float x, float y, float scale, std::uint32_t align) {
    std::lock_guard<std::mutex> bl(g_banner_mu);
    g_placed.text = text ? text : "";
    g_placed.until = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(static_cast<long long>((seconds > 0.0f ? seconds : 3.0f) * 1000.0f));
    g_placed.x = std::clamp(x, 0.0f, 1.0f);
    g_placed.y = std::clamp(y, 0.0f, 1.0f);
    g_placed.scale = std::clamp(scale, 0.25f, 4.0f);
    g_placed.align = align;
}

void host_message_show(const char* text, float seconds) {
    std::lock_guard<std::mutex> bl(g_banner_mu);
    g_banner_text = text ? text : "";
    g_banner_until = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(static_cast<long long>((seconds > 0.0f ? seconds : 3.0f) * 1000.0f));
}

void host_text_entry_begin(const char* initial_utf8, unsigned max_chars, bool hidden, const char* label, TextCharset charset,
                           bool select_initial) {
    std::lock_guard<std::mutex> lock(g_text_mu);
    g_entry.begin(initial_utf8, max_chars, charset, select_initial);
    g_text_label = label && label[0] ? label : "Enter name";
    g_text_hidden = hidden;
    g_text_result = 0;
    g_text_want = true;
}

int host_text_entry_poll(std::string& text_utf8) {
    std::lock_guard<std::mutex> lock(g_text_mu);
    text_utf8 = g_entry.text;
    if (!g_active) return 2;
    return g_text_result;
}

void host_text_entry_end() {
    std::lock_guard<std::mutex> lock(g_text_mu);
    g_text_want = false;
    g_text_result = 0;
}

bool host_text_entry_open() {
    std::lock_guard<std::mutex> lock(g_text_mu);
    return g_text_want;
}

// Presentation runs on its own thread. vkAcquireNextImageKHR on a FIFO
// swapchain blocks until the display's next vblank, and host_present is called
// from the synthetic 60 Hz vblank thread that paces the game's flips: doing the
// present there stretched every tick that carried one, dragging the whole
// cadence down and making windowed runs - the movie most visibly - choppy while
// a headless run of the same build was a flat 30 fps. The pending slot holds
// only the newest frame; the game triple-buffers, so a dropped frame means the
// display could not keep up anyway.
namespace {
#if defined(BBHOST_HAVE_SDL3)
std::thread g_present_thread;

void present_thread_main() {
    host_thread_set_name("bb-present");
    host_thread_set_class(HostThreadClass::GpuFeed, "bb-present");  // core/host_clock.h
    host_thread_place(HostThreadRole::GpuFeed, "bb-present");
    g_present_tid.store(host_thread_id(), std::memory_order_relaxed);
    for (;;) {
        present_turns::Turn turn = present_turns::Turn::kWait;  // (host/present_turns.h)
        present_step(g_held.n ? "waiting for a held picture's copy to run" : "idle");
        {
            std::unique_lock<std::mutex> lk(g_present_mu);
            g_present_cv.wait(lk, [&turn] {
                turn = present_turns::next(g_present_next.has, g_held.n, g_held.n && g_copy_wait.ran[g_held.p[0].slot], g_held.most);
                return g_present_quit || turn != present_turns::Turn::kWait;
            });
            if (g_present_quit) return;
        }
        const std::uint64_t cpu = host_thread_cpu_ns();
        present_step("taking the present lock");
        std::lock_guard<std::mutex> lock(g_vk.mu);
        if (turn == present_turns::Turn::kShow) {
            present_show_oldest();
        } else if (!vk_present()) {
            // vk_present takes the frame once its waits are over (present_take);
            // one it gave up on before is dropped, as it was when taken first.
            std::lock_guard<std::mutex> lk(g_present_mu);
            g_present_next.has = false;
        }
        g_pstats.cpu_ns += host_thread_cpu_ns() - cpu;
    }
}

bool present_take(int& buffer, std::uint64_t& va, unsigned& w, unsigned& h, PresentFlip& flip) {
    std::lock_guard<std::mutex> lk(g_present_mu);
    if (!g_present_next.has) return false;
    buffer = g_present_next.buffer;
    va = g_present_next.va;
    w = g_present_next.w;
    h = g_present_next.h;
    flip = g_present_next.flip;
    g_present_next.has = false;
    return true;
}
#endif
}  // namespace

// The present step the presenting thread is on and how long it has been there,
// for the hang watchdog (gpu.cpp).
const char* host_present_step(double& seconds) {
    const std::chrono::steady_clock::time_point t0{
        std::chrono::steady_clock::duration(g_present_step_ns.load(std::memory_order_relaxed))};
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return g_present_step.load(std::memory_order_relaxed);
}

std::string host_window_failure() {
#if defined(BBHOST_HAVE_SDL3)
    if (!host_gpu_off()) return g_no_picture;
#endif
    return {};
}

void host_window_error_box(const char* title, const char* text) {
#if defined(BBHOST_HAVE_SDL3)
    if (!SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title, text, nullptr)) host_log("window: the message box failed: %s", SDL_GetError());
#else
    (void)title;
    (void)text;
#endif
}

void host_window_stop() {
#if defined(BBHOST_HAVE_SDL3)
    if (!g_active) {
        return;
    }
    g_active = false;
    {
        std::lock_guard<std::mutex> lk(g_present_mu);
        g_present_quit = true;
        g_present_cv.notify_all();
        g_copy_wait.cv.notify_all();
    }
    if (g_present_thread.joinable()) g_present_thread.join();
    if (g_copy_wait.thread.joinable()) g_copy_wait.thread.join();
    if (g_vk.ok) {
        std::lock_guard<std::mutex> lock(g_vk.mu);
        g_vk.ok = false;
        host_gpu_lock();
        framegen_end_for_idle();
        host_gpu_queue_lock();
        vkDeviceWaitIdle(g_vk.device);
        host_gpu_queue_unlock();
        host_gpu_unlock();
    }
    {
        std::lock_guard<std::mutex> lock(g_pads_mu);
        for (SDL_Gamepad* g : g_pads) SDL_CloseGamepad(g);
        g_pads.clear();
    }
    // The guest's audio threads are still running: SDL_Quit would destroy the
    // streams under their writes.
    host_audio_shutdown();
    SDL_DestroyWindow(g_window);
    SDL_Quit();
#endif
}

bool host_window_active() { return g_active.load(); }

MouseState host_mouse_state() {
    std::lock_guard<std::mutex> lock(g_mouse_mu);
    MouseState m = g_mouse;
    // The edges are the caller's now; holding them a second time would report
    // one click twice.
    g_mouse.pressed = g_mouse.released = 0;
    g_mouse.wheel = 0.0f;
    g_mouse.moved = false;
    g_mouse.dx = g_mouse.dy = 0.0f;
    return m;
}

bool host_plugin_input(const char* reader, PluginInput& out) {
    {
        std::lock_guard<std::mutex> lock(g_take_mu);
        std::memcpy(out.key, g_plugin_keys, sizeof(out.key));
    }
    std::lock_guard<std::mutex> lock(g_mouse_mu);
    // A reader's first read starts its own count of what comes after.
    PluginReads& r = g_plugin_reads[reader ? reader : ""];
    out.buttons = g_mouse.buttons;
    out.pressed = r.pressed;
    out.dx = r.dx;
    out.dy = r.dy;
    out.wheel = r.wheel;
    out.playing = g_mouse_relative_applied.load(std::memory_order_relaxed);
    r = PluginReads{};
#if defined(BBHOST_HAVE_SDL3)
    return g_window != nullptr;
#else
    return false;
#endif
}

namespace {
// The owners' takes added up (under g_take_mu).
void take_sum_locked() {
    std::memset(g_take_key, 0, sizeof(g_take_key));
    bool any = false, wheel = false, motion = false;
    std::uint32_t mouse = 0, pad = 0, axes = 0;
    for (const auto& [owner, s] : g_take_slots) {
        for (const std::uint16_t k : s.keys) {
            if (k >= 512) continue;
            g_take_key[k] = true;
            g_take_give_key[k] = false;  // taken (again): nothing to give back
            any = true;
        }
        mouse |= s.mouse;
        wheel = wheel || s.wheel;
        motion = motion || s.motion;
        pad |= s.pad;
        axes |= s.axes;
    }
    g_take_any_key.store(any, std::memory_order_relaxed);
    g_take_buttons.store(mouse, std::memory_order_relaxed);
    g_take_wheel.store(wheel, std::memory_order_relaxed);
    g_take_motion.store(motion, std::memory_order_relaxed);
    const std::uint32_t was_b = g_ppad_take_buttons.exchange(pad, std::memory_order_relaxed);
    const std::uint32_t was_a = g_ppad_take_axes.exchange(axes, std::memory_order_relaxed);
    if (was_b != pad || was_a != axes)
        host_log("pad: the plugins take buttons %05x and axes %x from the game (was %05x, %x)", pad, axes, was_b, was_a);
}

void take_settle_locked(const std::string& owner) {
    const auto it = g_take_slots.find(owner);
    if (it != g_take_slots.end() && it->second.empty()) g_take_slots.erase(it);
    take_sum_locked();
}
}  // namespace

void host_plugin_input_take(const char* owner, const std::uint16_t* scancodes, std::size_t n, std::uint32_t buttons, bool wheel,
                            bool motion) {
    const std::string who = owner ? owner : "";
    std::lock_guard<std::mutex> lock(g_take_mu);
    TakeSlot& s = g_take_slots[who];
    std::vector<std::uint16_t> keys;
    for (std::size_t i = 0; i < n; ++i) {
        if (scancodes[i] < 512) keys.push_back(scancodes[i]);
    }
    // A key left out of a take that goes on is the game's again at once; one
    // held as the take ends altogether stays taken until let go.
    if (!keys.empty()) {
        for (const std::uint16_t k : s.keys) {
            if (std::find(keys.begin(), keys.end(), k) == keys.end()) g_take_give_key[k] = true;
        }
    }
    const bool changed = s.keys != keys || s.mouse != buttons || s.wheel != wheel || s.motion != motion;
    s.keys = std::move(keys);
    s.mouse = buttons;
    s.wheel = wheel;
    s.motion = motion;
    if (changed) {
        host_log("input: %s takes %zu key(s), mouse buttons %x%s%s", who.empty() ? "a plugin" : who.c_str(), s.keys.size(), buttons,
                 wheel ? ", the wheel" : "", motion ? ", the motion" : "");
    }
    take_settle_locked(who);
}

void host_plugin_pad(PluginPad& out) {
    std::lock_guard<std::mutex> lock(g_ppad_mu);
    const PluginPad& a = g_ppad;
    const PluginPad& t = g_ppad_test;
    // A test's tap holds a stick over for the controller it stands for.
    const auto pick = [](std::uint8_t pad, std::uint8_t tap) { return tap != kStickRest ? tap : pad; };
    out.buttons = a.buttons | t.buttons;
    out.play = a.play | t.buttons;  // a test's taps are the game's buttons already
    out.lx = pick(a.lx, t.lx);
    out.ly = pick(a.ly, t.ly);
    out.rx = pick(a.rx, t.rx);
    out.ry = pick(a.ry, t.ry);
    out.l2 = std::max(a.l2, t.l2);
    out.r2 = std::max(a.r2, t.r2);
    out.connected = a.connected || t.connected;
    out.pressed = g_ppad_frame;
}

void host_plugin_pad_frame() {
    std::lock_guard<std::mutex> lock(g_ppad_mu);
    g_ppad_frame = g_ppad_pressed;
    g_ppad_pressed = 0;
}

void host_plugin_pad_take(const char* owner, std::uint32_t buttons, std::uint32_t axes) {
    const std::string who = owner ? owner : "";
    std::lock_guard<std::mutex> lock(g_take_mu);
    TakeSlot& s = g_take_slots[who];
    // As the keys: left out of a take that goes on, given back at once.
    if (buttons) g_ppad_give.fetch_or(s.pad & ~buttons, std::memory_order_relaxed);
    s.pad = buttons;
    s.axes = axes;
    take_settle_locked(who);
}

void host_plugin_take_drop(const char* owner) {
    const std::string who = owner ? owner : "";
    std::lock_guard<std::mutex> lock(g_take_mu);
    if (g_take_slots.erase(who)) take_sum_locked();
}

std::uint32_t host_plugin_pad_taken_buttons() { return g_ppad_take_buttons.load(std::memory_order_relaxed); }
std::uint32_t host_plugin_pad_taken_axes() { return g_ppad_take_axes.load(std::memory_order_relaxed); }

void host_plugin_pad_test(std::uint32_t buttons, std::uint8_t lx, std::uint8_t ly, std::uint8_t rx, std::uint8_t ry) {
    std::lock_guard<std::mutex> lock(g_ppad_mu);
    g_ppad_test.buttons = buttons;
    g_ppad_test.lx = lx;
    g_ppad_test.ly = ly;
    g_ppad_test.rx = rx;
    g_ppad_test.ry = ry;
    if (buttons || lx != kStickRest || ly != kStickRest || rx != kStickRest || ry != kStickRest) g_ppad_test.connected = true;
    ppad_latch_locked();
}

std::uint32_t host_plugin_taken_buttons() { return g_take_buttons.load(std::memory_order_relaxed); }
bool host_plugin_taken_wheel() { return g_take_wheel.load(std::memory_order_relaxed); }
bool host_plugin_taken_motion() { return g_take_motion.load(std::memory_order_relaxed); }

bool host_mouse_position(float& x, float& y) {
    std::lock_guard<std::mutex> lock(g_mouse_mu);
    x = g_mouse.x;
    y = g_mouse.y;
    return g_mouse.in_window;
}

void host_mouse_describe(char* out, std::size_t n) {
#if defined(BBHOST_HAVE_SDL3)
    std::lock_guard<std::mutex> lock(g_mouse_mu);
    std::snprintf(out, n, "window %.0f,%.0f of %dx%d, display %.0f,%.0f of %ux%u%s", g_mouse_win_x, g_mouse_win_y, g_mouse_win_w,
                  g_mouse_win_h, g_mouse.x, g_mouse.y, g_display_w, g_display_h, g_mouse.in_window ? "" : " (outside)");
#else
    std::snprintf(out, n, "no window");
#endif
}

bool host_mouse_stage_position(float& x, float& y) {
#if defined(BBHOST_HAVE_SDL3)
    float px = 0.0f, py = 0.0f;
    if (!host_mouse_position(px, py)) {
        return false;
    }
    unsigned bw = 0, bh = 0;
    {
        std::lock_guard<std::mutex> lock(g_mouse_mu);
        bw = g_display_w;
        bh = g_display_h;
    }
    if (!bw || !bh) {
        return false;
    }
    // The menu movies are authored on a 1920x1080 stage. host_mouse_position
    // already reports display-buffer pixels rather than window pixels, so
    // window size and fullscreen need no handling here; only the buffer's own
    // size does. Scaleform shows the stage whole and centred (show-all): in a
    // buffer wider than 16:9 - the 21:9 and 32:9 entries - it is the middle
    // 16:9 of the picture, the sides outside it, and in a taller one (16:10)
    // the band between the top and the bottom (engine/live_resolution.cpp).
    const float s = std::min(static_cast<float>(bw) / 1920.0f, static_cast<float>(bh) / 1080.0f);
    x = (px - (static_cast<float>(bw) - 1920.0f * s) * 0.5f) / s;
    y = (py - (static_cast<float>(bh) - 1080.0f * s) * 0.5f) / s;
    return true;
#else
    (void)x;
    (void)y;
    return false;
#endif
}

// Whether the strong-attack modifier (Shift by default) is held. DS3 PC uses
// it the same way: the mouse buttons are the light attacks and the modifier
// makes them the heavy ones, which is one key instead of four bindings.
bool host_key_strong() { return g_key_strong.load(std::memory_order_relaxed); }

void host_mouse_set_relative(bool on) { g_mouse_relative.store(on, std::memory_order_relaxed); }
bool host_mouse_relative() { return g_mouse_relative.load(std::memory_order_relaxed); }

void host_mouse_set_visible(bool visible) {
#if defined(BBHOST_HAVE_SDL3)
    g_mouse_visible.store(visible, std::memory_order_relaxed);
    // Hide the window system's pointer when we draw our own, so there are not
    // two of them.
    if (visible) SDL_HideCursor(); else SDL_ShowCursor();
#else
    (void)visible;
#endif
}

PadState host_pad_state() {
    std::lock_guard<std::mutex> lock(g_pad_mu);
    return g_pad;
}

InputDevice host_input_device() {
#if defined(BBHOST_HAVE_SDL3)
    return static_cast<InputDevice>(g_input_device.load(std::memory_order_relaxed));
#else
    return InputDevice::KeyboardMouse;
#endif
}
std::uint64_t host_input_serial() {
#if defined(BBHOST_HAVE_SDL3)
    return g_input_serial.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

bool host_pad_present() {
#if defined(BBHOST_HAVE_SDL3)
    std::lock_guard<std::mutex> lock(g_pads_mu);
    return !g_pads.empty();
#else
    return false;
#endif
}

void host_pad_rumble(const PadMotors& motors) {
#if defined(BBHOST_HAVE_SDL3)
    const bool in_hand = pad_in_hand(host_input_device() == InputDevice::Pad, input_ms(), g_pad_used_ms.load(std::memory_order_relaxed));
    const PadMotors m = in_hand ? motors : PadMotors{};
    std::lock_guard<std::mutex> lock(g_pads_mu);
    for (SDL_Gamepad* g : g_pads) SDL_RumbleGamepad(g, m.low, m.high, 100);
#else
    (void)motors;
#endif
}

void host_present(int buffer_index, std::uint64_t display_va, unsigned display_w, unsigned display_h, const PresentFlip& flip) {
#if defined(BBHOST_HAVE_SDL3)
    if (g_active) {
        std::lock_guard<std::mutex> lk(g_present_mu);
        if (!g_present_thread.joinable()) g_present_thread = std::thread(present_thread_main);
        // Two threads hand frames over (hle/video.cpp): the command processor
        // as a flip is queued and the flip waiter as its frame has run. One
        // that comes after a newer one's is not shown.
        static std::uint64_t newest = 0;  // (under g_present_mu)
        if (flip.serial && flip.serial < newest) {
            g_present_dropped.fetch_add(1);
            return;
        }
        newest = std::max(newest, flip.serial);
        if (g_present_next.has && g_present_dropped.fetch_add(1) % 300 == 0 && host_tooling()) {
            host_log("present: display behind the game; dropped %llu frames so far",
                     static_cast<unsigned long long>(g_present_dropped.load()));
        }
        g_present_next = PendingPresent{true, buffer_index, display_va, display_w, display_h, flip};
        g_present_cv.notify_one();
        {
            // What the pointer's window position scales by.
            std::lock_guard<std::mutex> ml(g_mouse_mu);
            g_display_w = display_w;
            g_display_h = display_h;
        }
    }
#else
    (void)buffer_index;
    (void)display_va;
    (void)display_w;
    (void)display_h;
    (void)flip;
#endif
}

bool host_present_behind_frames() {
#if defined(BBHOST_HAVE_SDL3)
    return g_active && g_copies_ahead.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void host_window_on_pixels(void (*fn)(int, int)) {
    g_on_pixels.store(fn, std::memory_order_release);
    int w = 0, h = 0;
    if (fn && host_window_pixels(&w, &h)) fn(w, h);
}

// The size of the display the window is on, as the window's thread last saw
// it (note_window_display): w << 32 | h, 0 before the window is made. Read
// from any thread (host_window_display_now) - the game's frame end polls it
// for the display buffers (engine/live_resolution.cpp).
std::atomic<std::uint64_t> g_window_display{0};
void note_window_display() {
    int w = 0, h = 0;
    if (!host_window_desktop_size(&w, &h)) return;
    const std::uint64_t v = static_cast<std::uint64_t>(w) << 32 | static_cast<std::uint32_t>(h);
    const std::uint64_t was = g_window_display.exchange(v, std::memory_order_relaxed);
    if (was != v && was) host_log("window: on a %dx%d display now (was %llux%llu)", w, h, static_cast<unsigned long long>(was >> 32),
                                  static_cast<unsigned long long>(was & 0xffffffffu));
}

bool host_window_display_now(int* w, int* h) {
    const std::uint64_t v = g_window_display.load(std::memory_order_relaxed);
    if (!v) return false;
    *w = static_cast<int>(v >> 32);
    *h = static_cast<int>(v & 0xffffffffu);
    return true;
}

bool host_window_desktop_size(int* w, int* h) {
#if defined(BBHOST_HAVE_SDL3)
    if (!g_window_made.load() || !g_window) return false;
    const SDL_DisplayID d = SDL_GetDisplayForWindow(g_window);
    const SDL_DisplayMode* m = d ? SDL_GetDesktopDisplayMode(d) : nullptr;
    if (!m || m->w <= 0 || m->h <= 0) return false;
    const float k = m->pixel_density > 0.0f ? m->pixel_density : 1.0f;
    *w = static_cast<int>(static_cast<float>(m->w) * k + 0.5f);
    *h = static_cast<int>(static_cast<float>(m->h) * k + 0.5f);
    return true;
#else
    (void)w;
    (void)h;
    return false;
#endif
}

bool host_window_pixels(int* w, int* h) {
    const std::uint64_t v = g_window_pixels.load(std::memory_order_relaxed);
    if (!v) return false;
    *w = static_cast<int>(v >> 32);
    *h = static_cast<int>(v & 0xffffffffu);
    return true;
}

void host_window_request_quit() {
#if defined(BBHOST_HAVE_SDL3)
    // The event closing the window sends: the pump returns false and the
    // run ends the way it does then.
    SDL_Event e{};
    e.type = SDL_EVENT_QUIT;
    SDL_PushEvent(&e);
#endif
}
