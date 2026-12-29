/* bbhost plugin API, version 33.
 *
 * A plugin is a shared library (.so on Linux, .dll on Windows) in
 * <exe dir>/plugins or <data>/plugins. The host loads every one at start and
 * calls, in this order:
 *
 *   int bb_plugin_init(const BbHostApi* api);    before the eboot is loaded:
 *                                                log, config, register_hle
 *   int bb_plugin_image(const BbHostApi* api);   after the eboot is loaded and
 *                                                patched: read, write, patch,
 *                                                hook, guest_addr (optional)
 *
 * and reads `bb_plugin_info` (a BbPluginInfo, optional) before either. C++
 * plugins get the engine's layouts, symbols and typed params from
 * include/bbhost/ (bbhost/sdk.hpp is the entry point).
 *
 * Both return 0 to stay loaded. With anything else the plugin is out, with a
 * log line, and the game goes on as without it: what it has registered,
 * replaced or changed in the image until then goes with it. Only what a call
 * sets without the plugin's name stays (draw_style, scene_filter,
 * set_time_scale and their like): make those calls when the start can no
 * longer fail. Everything is plain C with the platform's default calling
 * convention, except a function handed to register_hle: the game calls it
 * with the PS4's SysV ABI, so it must carry BB_GUEST_ABI (Clang and GCC on
 * Windows; MSVC cannot express it, so register_hle is not for MSVC-built
 * plugins). Hook callbacks are ordinary C functions; the host adapts.
 *
 * Addresses are Binary Ninja's for the 1.09 eboot (the image at its preferred
 * base 0x400000). guest_addr() turns one into the runtime address; the read,
 * write, patch and hook calls take Binary Ninja addresses themselves. read()
 * also takes the runtime address of any guest memory outside the image - the
 * pointers a plugin reads out of the game's heaps. Under Windows the image
 * may be slid (to 0x300000000), and the heaps lie below it as well as above.
 */
#ifndef BBHOST_PLUGIN_H
#define BBHOST_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BB_PLUGIN_API_VERSION 33

#if defined(_WIN32)
#define BB_PLUGIN_EXPORT __declspec(dllexport)
#if defined(__clang__) || defined(__GNUC__)
#define BB_GUEST_ABI __attribute__((sysv_abi))
#else
#define BB_GUEST_ABI /* not expressible: do not use register_hle from MSVC */
#endif
#else
#define BB_PLUGIN_EXPORT __attribute__((visibility("default")))
#define BB_GUEST_ABI
#endif

/* The guest's argument registers as a hooked function was entered. */
typedef struct BbHookFrame {
    uint64_t rdi, rsi, rdx, rcx, r8, r9;
} BbHookFrame;

/* Returns nonzero to skip the hooked function (its caller sees 0), zero to
 * run it. */
typedef int (*BbHookFn)(const BbHookFrame* frame, void* user);

/* Version 8: a hook that sees and rewrites everything a call carries. */
typedef struct BbHookCtx {
    uint64_t arg[6];  /* rdi rsi rdx rcx r8 r9: the integer arguments, writable */
    uint64_t xmm[8];  /* the low 64 bits of xmm0-7 (a float in the low 32), writable */
    uint64_t ret;     /* what the caller gets when the hook skips the function (0 to start) */
} BbHookCtx;
/* Returns nonzero to skip the function (its caller gets ctx->ret), zero to
 * run it with the arguments as ctx leaves them. */
typedef int (*BbHookFn2)(BbHookCtx* ctx, void* user);

/* A call into the game: the integer and float argument registers, four
 * stack arguments (the 7th integer argument on), and what came back. */
typedef struct BbCallRegs {
    uint64_t arg[6];    /* rdi rsi rdx rcx r8 r9 */
    uint64_t xmm[8];    /* low 64 bits of xmm0-7; bb_f32() / bb_f64() fill one */
    uint64_t stack[4];  /* [rsp+8].. at the callee's entry */
    uint64_t ret;       /* rax */
    uint64_t ret_xmm0;  /* xmm0's low 64 bits: a float result */
} BbCallRegs;

static inline uint64_t bb_f32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}
static inline uint64_t bb_f64(double d) {
    union { double d; uint64_t u; } v;
    v.d = d;
    return v.u;
}

/* One character the world holds (chr_list). */
typedef struct BbChr {
    void* ins;           /* the game's ChrIns (bbhost/engine/sprj/chr_ins.hpp) */
    uint32_t handle;     /* its ChrHandle: what the game's own lookups take */
    int32_t npc_param;   /* NpcParam row; -1 for a player */
    int32_t chr_type;    /* the multiplayer class (0 = the local player's kind) */
    int32_t team_type;   /* combat relationship */
    int32_t hp, max_hp;
    float pos[3];        /* in its block's frame, y up */
    uint32_t model;      /* the model number: 2560 for c2560 */
    int32_t is_player;   /* 1 for the main player */
} BbChr;

/* What a plugin says about itself: export
 *   BB_PLUGIN_EXPORT const BbPluginInfo bb_plugin_info = {...};
 * The host shows it in the log and the setup window, and honours flags. */
#define BB_PLUGIN_OPT_IN 1u       /* loaded only when the player enables it ([plugins] enable) */
#define BB_PLUGIN_GAMEPLAY 2u     /* changes the game (items, enemies, rules): flagged on the play log */
#define BB_PLUGIN_ADOPTS_RULES 4u /* can play by a host's rules when joining that host's world
                                     (on_world_rules): loaded even when off, as a visitor (visitor()), so a
                                     vanilla player can be summoned into a world this plugin made; the
                                     server lets players advertising it (X-BBHost-Adopt) meet across
                                     this plugin's rules */
#define BB_PLUGIN_LIVE_SWITCH 8u  /* version 21: turned on and off while the game runs. With BB_PLUGIN_OPT_IN it
                                     is loaded even when off - bb_plugin_init and bb_plugin_image run, and
                                     config("plugins.<name>") says whether it is on ("true") - and asks for
                                     nothing until it is; the player's switch then comes to on_option as
                                     the key "" ("true" or "false"), on the main thread, and the plugin
                                     applies or takes back what it does. Not for BB_PLUGIN_GAMEPLAY
                                     plugins (their rules are the session's): the host ignores it there. */
#define BB_PLUGIN_AA_LEAVE 16u    /* version 27: starts with aa_claim's BB_AA_LEAVE ... */
#define BB_PLUGIN_AA_TAKE 32u     /* ... or BB_AA_TAKE (both: TAKE) - the setup window reads it before the plugin runs */
typedef struct BbPluginInfo {
    uint32_t api_version;    /* BB_PLUGIN_API_VERSION it was built against */
    uint32_t flags;          /* BB_PLUGIN_* */
    const char* name;        /* "randomizer" - the [plugins] enable name and its config section */
    const char* title;       /* "Randomizer" */
    const char* version;     /* "1.0.0" */
    const char* author;
    const char* description; /* one or two sentences */
} BbPluginInfo;

/* Version 9: what a plugin's settings are, so the host can draw them - in
 * the plugin manager at launch (read without starting the plugin) and in
 * the in-game plugin menu. Export a table ended by a zero entry:
 *   BB_PLUGIN_EXPORT const BbOption bb_plugin_options[] = {
 *       {BB_OPT_TEXT, "seed", "Seed", "Empty: a new one", ""},
 *       {BB_OPT_BOOL, "shops", "Shuffle shops", 0, "true"},
 *       {BB_OPT_FLOAT, "speed", "Game speed", 0, "1.0", 0.25, 2.0},
 *       {BB_OPT_CHOICE, "order", "Order", 0, "story", 0, 0, "story|random"},
 *       {BB_OPT_ACTION, "start", "Start the boss rush"},
 *       {0}};
 * Values live in the per-user bbhost.toml under [<plugin name>] and come
 * back through config("<plugin name>.<key>"). An action is a button in the
 * in-game menu; pressing it calls the on_action callback. */
#define BB_OPT_END 0
#define BB_OPT_BOOL 1      /* def "true"/"false" */
#define BB_OPT_INT 2       /* min..max */
#define BB_OPT_FLOAT 3     /* min..max */
#define BB_OPT_CHOICE 4    /* one of choices, "a|b|c" */
#define BB_OPT_TEXT 5
#define BB_OPT_ACTION 6    /* a button (in game only) */
#define BB_OPT_HEADING 7   /* a section title: label (and help) only */
#define BB_OPT_INFO 8      /* version 29: a label and a value the player cannot change (`def`, or what panel_value
                              sets) - on an in-game menu's page only; never in the config */
#define BB_OPT_LIVE 0x100u /* or-ed into type: takes effect at once in game
                              (on_option); without it, at the next start */
#define BB_OPT_WHEN 0x200u /* version 21, or-ed into the type of any option but a
                              CHOICE: its `choices` is "key=value" ("key=a|b" for any
                              of them), and the menus grey the row out unless the
                              plugin's option `key` holds that value (older hosts
                              show it as always). On a HEADING it covers the rows
                              under it, up to the next heading. */
#define BB_OPT_PANEL 0x400u /* version 29, or-ed into a HEADING's type: it and the rows
                              under it, up to the next heading, are a page of the
                              plugin's panel (panel_show) - drawn over the game while
                              the plugin shows it - and not in the menus */
#define BB_OPT_MENU 0x800u /* version 29, or-ed into a PANEL heading's type: its page starts an in-game menu named
                              by its `def` (its label when NULL) - the overlay's "Open <name>" button for it. The
                              PANEL pages after it, up to the next MENU heading, are that menu's, in L1/R1 order.
                              A plugin with no MENU heading has one unnamed menu of all its pages (no button). */
#define BB_OPT_SUBPAGE 0x1000u /* version 29, or-ed into a PANEL heading's type: its page is out of its menu's
                                  L1/R1 order, opened from a row (BB_OPT_OPEN) or panel_open; Circle there goes back */
#define BB_OPT_OPEN 0x2000u /* version 29, or-ed into an ACTION's type: pressing it opens the page named by its
                               `def` on top of the one shown (Circle there comes back) and calls on_action, which can
                               fill that page (panel_rows) */
#define BB_OPT_CONFIRM 0x4000u /* version 29, or-ed into an ACTION's type: the host asks first, in the game's yes/no
                                  dialog ("<label>?" with the row's help under it, No lit): on_action only on Yes */
typedef struct BbOption {
    uint32_t type;        /* BB_OPT_*, maybe | BB_OPT_LIVE */
    const char* key;      /* the config key; an action's id */
    const char* label;
    const char* help;     /* a line under it (may be NULL); an in-game menu's line help shows its first sentence */
    const char* def;      /* the default, as text */
    double min, max;      /* INT / FLOAT range */
    const char* choices;  /* CHOICE: "a|b|c" */
} BbOption;

/* Version 11: a string of the game's and what to show in its place
 * (replace_text). */
typedef struct BbText {
    uint64_t bn_addr;      /* the game's UTF-16 string, by its Binary Ninja address */
    const uint16_t* text;  /* UTF-16, ended by a 0 */
} BbText;

/* Version 13: the keyboard and mouse as a plugin with controls of its own
 * reads them (input). */
typedef struct BbInput {
    uint8_t key[512];  /* by SDL scancode, which is the USB HID usage (4 = A, 26 = W,
                          44 = Space, 224 = Left Ctrl): 1 while held */
    uint32_t buttons;  /* the mouse's buttons held: bit 0 left, 1 right, 2 middle, 3 back, 4 forward */
    uint32_t pressed;  /* the buttons that went down since the last read - latched, so a
                          click shorter than a frame is still seen */
    float dx, dy;      /* the mouse's motion since the last read while playing, in its own
                          counts (right and down positive) */
    float wheel;       /* the wheel's notches since the last read, up positive */
    int32_t playing;   /* 1 while the mouse turns the camera: in the world with no menu or
                          text box up, the window focused */
} BbInput;

/* Version 13: the player's camera (on_camera) - its basis and where it is, in
 * the world (y up): x to the right, y up and z the way it looks, each w 0; the
 * position's w 1. */
typedef struct BbCamera {
    float right[4], up[4], forward[4], position[4];
    float fov_y;           /* vertical field of view, radians */
    float aspect;          /* width over height */
    float near_z, far_z;   /* the clip planes' distances */
} BbCamera;

/* Version 23: view_cutaway2's numbers. */
typedef struct BbCutaway {
    float distance;      /* metres from the camera to the point it looks at */
    float pitch;         /* radians the view looks down below the horizon */
    float radius;        /* metres about the view's axis at that point (0: off) */
    float widen;         /* metres wider for each metre nearer the camera */
    float height;        /* metres above the point looked at where the cut starts */
    float margin;        /* metres in front of the point looked at where the cut starts */
    float feather;       /* metres over which it fades in */
} BbCutaway;

/* Version 27: the frame as bbhost draws it, for effects of a plugin's own
 * recorded into it (frame_info, on_render), and who does the anti-aliasing
 * (aa_claim).
 *
 * The conventions. A matrix is 16 floats in column-major order (m[column * 4
 * + row]: GLSL's mat4 and GLM's layout, HLSL's column_major) applied to
 * column vectors: clip = proj * view * (x, y, z, 1). The world is the game's,
 * in metres, y up (player_position's, BbCamera's). The view: x right, y up, z
 * the way the camera looks, in metres. Clip space is Vulkan's over the 3D's
 * images: divided by w (the view's z), x runs from -1 at their left edge to +1
 * at their right, y from -1 at their top to +1 at their bottom, and z is the
 * value the G-buffer's depth holds - 0 at the near plane and 1 at the far one
 * as the game draws (the other way round with BB_FRAME_DEPTH_REVERSED). A
 * pixel (px, py) of a w x h image is centred at ((px + 0.5) / w * 2 - 1,
 * (py + 0.5) / h * 2 - 1); the picture at the output size covers the same
 * view. Angles are radians, sizes pixels, times seconds. */

/* A camera as the frame drew it - an on_view plugin's change included -
 * without the jitter. */
typedef struct BbFrameCamera {
    BbCamera camera;          /* its basis (right, up, forward) and eye in the world - the four in a row are its
                                 view-to-world matrix, column by column - fov_y, aspect, and near_z and far_z: the
                                 view distances the depth's 0 and 1 stand for (1e6 at most: an infinite far plane) */
    float view[16];           /* world to view */
    float proj[16];           /* view to clip. The frame's camera draws were moved by the jitter: their projection is
                                 this one with m[8] = 2 * jitter_x / render_width and m[9] = 2 * jitter_y / render_height */
    float view_proj[16];      /* proj * view: world to clip */
    float inv_view_proj[16];  /* clip to world: a pixel's (x, y, depth, 1) to a world point times w */
} BbFrameCamera;

#define BB_FRAME_CAMERA 1u          /* `now` is this frame's: its camera draws were seen (else the last known; reset) */
#define BB_FRAME_PREV 2u            /* `prev` is the last frame's (else this frame's again) */
#define BB_FRAME_CUT 4u             /* the camera jumped since the last frame - moved more than 4 m, turned more than 75
                                       degrees or its field of view by more than 10: a cut (reset) */
#define BB_FRAME_DEPTH_REVERSED 8u  /* the depth holds 1 at the near plane and 0 at the far one */
#define BB_FRAME_AA_PLUGIN 16u      /* a plugin does the anti-aliasing (aa_claim's BB_AA_TAKE): bbhost's is off */

#define BB_UPSCALE_NONE 0u  /* BbFrameInfo.method: the 3D is the picture as drawn - Upscaling Off, an upscaler this
                               machine cannot run, or a plugin's anti-aliasing */
#define BB_UPSCALE_DLSS 1u
#define BB_UPSCALE_FSR 2u   /* FSR 3 or FSR 4 */
#define BB_UPSCALE_TAA 3u   /* bbhost's own */

#define BB_QUALITY_NATIVE 0u      /* the 3D at the picture's size: DLAA, FSR's native AA, TAA */
#define BB_QUALITY_QUALITY 1u     /* two thirds each way - also a Resolution below the window's, whatever its share */
#define BB_QUALITY_BALANCED 2u    /* about 59% */
#define BB_QUALITY_PERFORMANCE 3u /* half */

/* What a 3D frame is (frame_info, BbRenderCall.frame). Size first: a newer
 * host appends fields after `prev`. */
typedef struct BbFrameInfo {
    uint32_t size;            /* the bytes filled */
    uint32_t flags;           /* BB_FRAME_* */
    uint64_t frame;           /* 1 for the first 3D frame described, one more for each after it (a frame without the
                                 3D - a loading screen - is none) */
    uint64_t flip;            /* the host's flips so far as it was recorded: its log's flip numbers */
    uint32_t render_width, render_height;  /* the 3D's: the scene's, the depth's, the motion's and the glow's size */
    uint32_t output_width, output_height;  /* the picture's: the upscaler's output, the 3D's size without one */
    uint32_t method;          /* BB_UPSCALE_*: what takes the 3D to the picture this frame */
    uint32_t quality;         /* BB_QUALITY_*, as the upscaler is told it (the sizes are exact) */
    float jitter_x, jitter_y; /* render pixels this frame's camera draws were moved by, +x right, +y down: what the
                                 upscaler is told; 0 when none runs */
    float frame_seconds;      /* real time since the last frame described */
    uint32_t reset;           /* 1: nothing to blend with - the first frame, a new render or output size or method,
                                 no camera this frame or the last, a cut, or more than a quarter of a second since the
                                 last frame */
    BbFrameCamera now;        /* this frame's camera */
    BbFrameCamera prev;       /* the last frame's */
} BbFrameInfo;

/* on_render's points, and what a hook may ask for. */
#define BB_RENDER_BEFORE_UPSCALE 1u /* the 3D drawn - lit, its transparency on it - before the upscaler, TAA, the
                                       embers, the sharpening and frame generation read it; with none running too */
#define BB_RENDER_AFTER_UPSCALE 2u  /* the final picture, after all of them, before the post-processing copies it */
#define BB_RENDER_MOTION 0x100u     /* or-ed in: the frame's motion made for the hooks (BbRenderCall.motion) whether
                                       or not an upscaler or frame generation runs */

#define BB_IMAGE_WRITE 1u  /* BbRenderImage.flags: the hook may write it */

/* An image of the frame as Vulkan has it (cast to the Vulkan types). */
typedef struct BbRenderImage {
    uint64_t image;       /* VkImage; 0: not in this call */
    uint64_t view;        /* VkImageView: 2D, its one level and layer, its format (a depth image's depth aspect) */
    uint64_t generation;  /* a new number whenever the host makes the image or its view again (a Resolution change):
                             while it stays the same, the handles are the same image and view in every call */
    uint32_t format;      /* VkFormat */
    uint32_t layout;      /* VkImageLayout it is in - and must be in again when the hook returns */
    uint32_t usage;       /* VkImageUsageFlags it was made with: what the hook can do with it */
    uint32_t width, height;
    uint32_t flags;       /* BB_IMAGE_* */
} BbRenderImage;

typedef void (*BbVkVoidFunction)(void);

/* The Vulkan device bbhost draws with: one for the run. */
typedef struct BbRenderDevice {
    uint32_t size;              /* sizeof(BbRenderDevice) as the host fills it */
    uint32_t api_version;       /* the Vulkan version it is used at (1.3), with synchronization2, buffer device
                                   address and storage images read and written without a format */
    void* instance;             /* VkInstance */
    void* physical_device;      /* VkPhysicalDevice */
    void* device;               /* VkDevice */
    BbVkVoidFunction (*get_instance_proc_addr)(void* instance, const char* name); /* vkGetInstanceProcAddr */
    BbVkVoidFunction (*get_device_proc_addr)(void* device, const char* name);     /* vkGetDeviceProcAddr */
    uint32_t queue_family;      /* the family of the queue the frames go to: graphics, compute and transfer */
    uint32_t frames_in_flight;  /* what a hook records may still be read by the GPU this many frames later: a
                                   resource its commands used is destroyed (or written again) no sooner */
} BbRenderDevice;

/* One call of a render hook. Size first: a newer host appends fields after
 * `picture`. */
typedef struct BbRenderCall {
    uint32_t size;                 /* sizeof(BbRenderCall) as the host fills it */
    uint32_t point;                /* BB_RENDER_BEFORE_UPSCALE or BB_RENDER_AFTER_UPSCALE */
    void* command_buffer;          /* VkCommandBuffer: the frame's, recording, outside any render pass (this call only) */
    const BbFrameInfo* frame;      /* this frame's (this call only) */
    const BbRenderDevice* device;  /* the run's (valid for the whole run) */
    BbRenderImage scene;           /* the lit 3D at the render size in linear light, before the post-processing:
                                      RGBA16F, or B10G11R11 with Colour precision at Reduced (the default on
                                      integrated graphics) and up to v0.3.1. Written before the upscale
                                      (BB_IMAGE_WRITE), read after it. A render target: sampled and transfer, never
                                      storage - a hook copies or blits its result in */
    BbRenderImage depth;           /* the G-buffer's depth at the render size, jittered as the scene (read) */
    BbRenderImage motion;          /* with BB_RENDER_MOTION: R16G16_SFLOAT at the render size, the render pixels from
                                      each pixel to where its surface was in the last frame, x right, y down, without
                                      the jitter (read) */
    BbRenderImage glow;            /* the scene's second target - the effects' glow, which the bloom reads - at the
                                      render size, when the frame has one (read) */
    BbRenderImage picture;         /* after the upscale: the final picture at the output size - what the
                                      post-processing reads (written); the scene itself when no upscaler runs; 0
                                      before the upscale */
} BbRenderCall;
typedef void (*BbRenderFn)(const BbRenderCall* call, void* user);

/* aa_claim's claims. */
#define BB_AA_NONE 0   /* no claim (the default) */
#define BB_AA_LEAVE 1  /* the plugin does none and moves no draws: bbhost's runs as the settings say - also beside a
                          Vulkan layer that would otherwise keep its TAA off */
#define BB_AA_TAKE 2   /* the plugin does it: while it is on, bbhost moves no draws (no jitter) and runs no TAA, FSR or
                          DLSS nor the game's own anti-aliasing pass, and draws the 3D at the Resolution, as with
                          Upscaling Off; the menus name the plugin */

/* Version 29: the controller as a plugin with controls of its own reads it
 * (pad) - its own buttons, sticks and triggers, whatever the player's bindings
 * make of them in the game - and what it takes from the game (pad_take). */
#define BB_PAD_L3 0x0002u
#define BB_PAD_R3 0x0004u
#define BB_PAD_OPTIONS 0x0008u
#define BB_PAD_UP 0x0010u
#define BB_PAD_RIGHT 0x0020u
#define BB_PAD_DOWN 0x0040u
#define BB_PAD_LEFT 0x0080u
#define BB_PAD_L2 0x0100u        /* the trigger past a quarter of its travel */
#define BB_PAD_R2 0x0200u
#define BB_PAD_L1 0x0400u
#define BB_PAD_R1 0x0800u
#define BB_PAD_TRIANGLE 0x1000u
#define BB_PAD_CIRCLE 0x2000u
#define BB_PAD_CROSS 0x4000u
#define BB_PAD_SQUARE 0x8000u
#define BB_PAD_TOUCHPAD 0x100000u /* the touchpad's press, or a controller's Back (Select, Share) */
#define BB_PAD_LEFT_STICK 1u     /* pad_take's axes */
#define BB_PAD_RIGHT_STICK 2u
#define BB_PAD_TRIGGERS 4u       /* L2's and R2's travel (their presses are BB_PAD_L2 and BB_PAD_R2) */

typedef struct BbPad {
    uint32_t size;        /* set to sizeof(BbPad) before the call: the host fills as much as both know */
    uint32_t buttons;     /* BB_PAD_* held */
    uint32_t pressed;     /* BB_PAD_* that went down since the last frame - latched, so a press shorter than a
                             frame is still seen, and the same for every plugin reading in that frame */
    int32_t connected;    /* 1 while a controller is there */
    float lx, ly, rx, ry; /* the sticks, -1..1, right and down positive, the player's dead zones applied */
    float l2, r2;         /* the triggers' travel, 0..1 */
    uint32_t play;        /* BB_PAD_* the held buttons press in play under the player's bindings (Key Bindings'
                             controller column): a plugin whose controls follow the game's own reads these */
} BbPad;

/* Version 29: what the world is doing and who else is in it (world_state). */
#define BB_WORLD_IN 1u         /* a world is loaded and running - or held by world_pause */
#define BB_WORLD_LOADING 2u    /* a loading screen is up */
#define BB_WORLD_CUTSCENE 4u   /* a cutscene plays, or one is queued */
#define BB_WORLD_MENU 8u       /* one of the game's menus or dialogs has the controls (its debug menu too) */
#define BB_WORLD_PAUSED 16u    /* world_pause holds the world (any plugin's) */
#define BB_WORLD_VISITING 32u  /* the player is in another player's world, or on the way there */
#define BB_WORLD_OPEN 64u      /* the world's own session is up: players matched to it, or in it */
#define BB_WORLD_VIEW 128u     /* another camera has the picture - a plugin's on_view moved the view this frame or
                                  the last (a plugin's free camera). A plugin that moves the view itself sees its
                                  own. */

/* BbWorldState.session: the game's own session role. */
#define BB_SESSION_NONE 0
#define BB_SESSION_HOSTING 1       /* the world's session being made for players matched to it - before they join */
#define BB_SESSION_HOST_FAILED 2
#define BB_SESSION_HOST 3          /* the world's own session, others in it or matched to come */
#define BB_SESSION_JOINING 4       /* on the way into another player's world */
#define BB_SESSION_JOIN_FAILED 5
#define BB_SESSION_GUEST 6         /* in another player's world */
#define BB_SESSION_LEAVING 7

/* Version 29: the picture's look over the area's own (post_look): each group
 * applies while its bit is in `set`, every view, on the numbers the area gives
 * the post-processing and the fog that view; the rest stay the area's. */
#define BB_LOOK_TONE 1u          /* exposure, gamma, saturation, brightness and contrast: times the area's */
#define BB_LOOK_VIGNETTE 2u      /* the vignette's power (0 is none) */
#define BB_LOOK_DOF 4u           /* depth of field: off, or on with the focus, the aperture and the blur levels */
#define BB_LOOK_ABERRATION 8u    /* chromatic aberration: off, or on with its four dispersions */
#define BB_LOOK_MOTION_BLUR 16u  /* motion blur: off, or on with its two times, the camera blur's scale and samples */
#define BB_LOOK_FOG 32u          /* the fog: its distance, density and contrast times the area's, its offsets added */
#define BB_LOOK_DOF_RANGE 64u    /* with BB_LOOK_DOF on: the blur placed by distance - sharp between two distances,
                                    blurred nearer and further - instead of the lens's */

typedef struct BbLook {
    uint32_t size;          /* sizeof(BbLook) as the plugin knows it */
    uint32_t set;           /* BB_LOOK_* */
    float exposure, gamma, saturation, brightness, contrast;  /* BB_LOOK_TONE: 1 is the area's own; the exposure is
                                                                the eye adaptation's target while it adapts; the
                                                                contrast is steep (1.1 crushes Central Yharnam's
                                                                shadows to black) */
    float vignette;         /* BB_LOOK_VIGNETTE */
    int32_t dof;            /* BB_LOOK_DOF: 0 off, 1 on with the four below */
    float dof_focus;        /* the distance in focus (Central Yharnam's 1) */
    float dof_aperture;     /* an f-number: the smaller, the more blurred away from the focus (Central Yharnam's 5.6) */
    int32_t dof_near_levels, dof_far_levels;  /* the blur's levels in front of and behind the focus, 0-7 */
    int32_t aberration;     /* BB_LOOK_ABERRATION: 0 off, 1 on with the four below */
    float lateral[2], uniform[2];  /* its dispersions, -1..1 (Central Yharnam's lateral[0] is 0.006) */
    int32_t motion_blur;    /* BB_LOOK_MOTION_BLUR: 0 off, 1 on with the four below */
    float blur_time, blur_length;  /* the blur's two times (0.06-0.095 and 0.1-0.2 in Central Yharnam's views) */
    float blur_scale;       /* times blur_length, the camera blur's amount (0-4 there) */
    int32_t blur_samples;   /* 2-8 (3 or 4 there), 7 at most where the area interleaves its samples */
    float fog_distance, fog_density, fog_contrast;   /* BB_LOOK_FOG: times the area's */
    float fog_distance_offset, fog_height_offset;    /* metres added */
    /* BB_LOOK_DOF_RANGE: the game's own blur by distance (the areas' "CustomDof", its debug menu's DofNear and DofFar
     * depths): sharp from dof_near_end to dof_far_start metres; nearer, the front blur, full from dof_near_fade metres
     * nearer than dof_near_end; further, the back blur, full from dof_far_fade metres past dof_far_start; each as strong
     * as dof_near_levels and dof_far_levels say (0 none, 7 the most). The focus and the aperture are not used. */
    float dof_near_end, dof_far_start;
    float dof_near_fade, dof_far_fade;
} BbLook;

/* Version 29: a plugin's panel (panel_show, panel_state) - an in-game menu. */
#define BB_PANEL_DEFAULTS 1u  /* each page ends with a Defaults row: its rows back to their defaults */
#define BB_PANEL_CORNER 2u    /* the game's dialog smaller at the bottom right, the world in view (photo mode's);
                                 without it the dialog at its place, the screen dimmed behind it */
typedef struct BbPanel {
    uint32_t size;           /* sizeof(BbPanel) as the plugin knows it */
    uint32_t flags;          /* BB_PANEL_* */
    const char* page;        /* the page to show: its heading's key; NULL or "" for the one shown last */
    const char* guide;       /* a hint after the row's help on the help line while the controller is in use,
                                kept short ("L1 R1: page    R3: show"); NULL: the page keys, for a menu of pages */
    const char* guide_keys;  /* the same while the keyboard and mouse are (may be NULL) */
    const char* const* pages;  /* the menu's pages, in L1/R1 order (`page` among them); NULL: the table's
                                  menu that holds `page` (BB_OPT_MENU), or all its pages without one */
    uint32_t page_count;
} BbPanel;
/* Version 30: a triangle of a plugin's 2D over the picture (screen_shapes):
 * its corners in the game's picture, 0 to 1 across (x, from the left) and
 * down (y, from the top), whatever the window's or the picture's size; its
 * colour 0xRRGGBBAA, blended over what is beneath by its alpha. */
typedef struct BbScreenTri {
    float x[3], y[3];
    uint32_t rgba;
} BbScreenTri;

typedef struct BbPanelState {
    uint32_t size;      /* set to sizeof(BbPanelState) before the call: the host fills as much as both know */
    int32_t shown;      /* 1 while the panel is up */
    int32_t closed;     /* 1 when it closed since the last call: the player closed it (Circle, Escape), or the
                           game did - a centred menu at a loading screen, a cutscene or the character's death */
    char page[32];      /* the page shown or shown last: its heading's key */
} BbPanelState;

/* Version 31: one of the game's draws as it is recorded (on_draw). */
#define BB_DRAW_FROM_GX 0         /* GX's draw methods: the scene's render queue (tagged) and the engine's own draws */
#define BB_DRAW_FROM_YEBIS 1      /* the post-processing library's */
#define BB_DRAW_FROM_SCALEFORM 2  /* the menus' and the HUD's */
#define BB_DRAW_FROM_WRAPPER 3    /* the graphics wrapper's own: the gamma pass, the flip's */
#define BB_DRAWCALL_DRAW 0
#define BB_DRAWCALL_INDEXED 1
#define BB_DRAWCALL_INSTANCED 2
#define BB_DRAWCALL_INDEXED_INSTANCED 3
#define BB_DRAWCALL_INDIRECT 4          /* its counts in a buffer the GPU reads */
#define BB_DRAWCALL_INDEXED_INDIRECT 5
#define BB_STAGE_VS 0
#define BB_STAGE_HS 1
#define BB_STAGE_DS 2
#define BB_STAGE_GS 3
#define BB_STAGE_PS 4
#define BB_DRAW_VIEWS 32   /* the texture views a BbDraw lists */
#define BB_DRAW_TARGETS 8
/* A texture view the draw binds. `view` is the view's object as a handle - for
 * draw_texture_name, never a pointer to read - and `id` its id, one view's for
 * as long as it lives and never another's (0: not known). */
typedef struct BbDrawView {
    uint64_t view;
    uint32_t id;
    uint8_t stage;  /* BB_STAGE_* */
    uint8_t slot;   /* the stage's texture slot (t0 is 0) */
    uint16_t pad;
} BbDrawView;
/* A colour or depth target: its view as BbDrawView's, and the size of the
 * texture it views at its mip (0 when not known). view 0: none. */
typedef struct BbDrawTarget {
    uint64_t view;
    uint32_t id;
    uint16_t width, height;
} BbDrawTarget;
typedef struct BbDraw {
    uint32_t size;     /* sizeof(BbDraw) as the host filled it */
    uint32_t from;     /* BB_DRAW_FROM_* */
    uint32_t tagged;   /* 1 when recorded from one of a render queue's items: key and item say which */
    uint32_t key;      /* the item's sort key: its pass's category in bits 22-27 and sub-category in 16-21 */
    uint32_t item;     /* the item's index in its queue */
    uint8_t category;  /* (key >> 22) & 0x3f, 0xff when not tagged: on_scene_category's pass is category << 6 | sub */
    uint8_t sub;       /* (key >> 16) & 0x3f, 0xff when not tagged */
    uint8_t kind;      /* BB_DRAWCALL_* */
    uint8_t pad;
    uint32_t count;      /* vertices, or indices, an instance; 0 for an indirect draw */
    uint32_t instances;  /* 1 for a draw that is not instanced; 0 for an indirect draw */
    uint32_t frame;      /* the frames the game had shown when it was recorded: a frame's draws share it */
    uint32_t blend, depth_stencil, raster;  /* its state descriptions' ids (draw_state reads one); 0: not known */
    /* By BB_STAGE_*: the shader's name as the HLSL dump and shader_override name
     * it, "GXForwardShader_Cha.ppo@4f1a2b3c.ps"; NULL for a stage the draw does
     * not have, or a name not known (a middleware draw's, this version). */
    const char* shader[5];
    uint32_t n_views;    /* view[]'s, stage by stage and slot by slot */
    uint32_t n_targets;  /* target[]'s, up to the last slot bound */
    BbDrawView view[BB_DRAW_VIEWS];
    BbDrawTarget target[BB_DRAW_TARGETS];
    BbDrawTarget depth;
} BbDraw;
/* Another texture for a slot of the draw (BbDrawEdit::swap): `view` and `id`
 * as a BbDrawView of this frame's draws carries them, put in `stage`'s
 * texture slot `slot` in place of the view bound there. */
typedef struct BbDrawSwap {
    uint8_t stage, slot;
    uint16_t pad;
    uint32_t id;
    uint64_t view;
} BbDrawSwap;
#define BB_DRAW_SWAPS 4
/* What an on_draw fn asks for the draw. The host zeroes it before each call
 * and reads it after; size is the host's. */
typedef struct BbDrawEdit {
    uint32_t size;   /* sizeof(BbDrawEdit) as the host knows it: write nothing past it */
    uint32_t drop;   /* 1: the draw is not drawn (the engine's bookkeeping around it still is) */
    uint32_t style;  /* draw_style's BB_DRAW_LINES, _BLACK, _SUBTRACT, _DEPTH_ONLY, _DEPTH_EQUAL, or-ed: the
                        draw restyled as a plugin's own draws are (not BB_DRAW_GBUFFER) */
    uint32_t blend, depth_stencil, raster;  /* 0: the draw's own; else a description's id of that kind - one a
                                               BbDraw carried, or draw_state_make's */
    uint32_t variant;  /* 1-65535: the plugin's shader variant for this draw - its overrides named
                          "<shader>#<variant>" (shader_override, shader_folder) take the place of the shader's
                          own source in this draw alone; 0: none. GX's draws only, this version. More than
                          eight variants of one shader in a frame work, but cost frame time: the host keeps
                          eight a shader at hand */
    uint32_t n_swaps;  /* swap[]'s: other textures for some of its slots (GX's draws only, this version). A
                          slot with no view bound, a view no longer its id's, or one of another kind of texture
                          (a cube for a 2D texture, an array for one that is not) keeps its own. The view must be
                          one the game keeps while the frame is drawn: one a draw of this frame binds */
    BbDrawSwap swap[BB_DRAW_SWAPS];
} BbDrawEdit;
typedef void (*BbDrawFn)(const BbDraw* draw, BbDrawEdit* edit, void* user);
/* Version 32: a point of the game's frame, as an on_task callback sees it.
 * The host appends fields: check `size` for one newer than your build. */
#define BB_TASK_BEFORE 0u /* before the group's first task */
#define BB_TASK_AFTER 1u  /* after its last one */
typedef struct BbTask {
    uint32_t size;     /* the bytes filled */
    uint32_t when;     /* BB_TASK_* */
    const char* group; /* the group, by the game's name for it */
    float step;        /* the seconds this frame moves the game by: what the game hands each of its tasks */
    uint32_t reserved;
} BbTask;
typedef void (*BbTaskFn)(const BbTask* task, void* user);
/* Version 32: a line of an event script (EMEVD) that a plugin carries out or
 * answers: event_instruction, event_condition. The host appends fields: check
 * `size` for one newer than your build. */
#define BB_EVENT_NEXT 0u    /* on to the event's next line */
#define BB_EVENT_AGAIN 1u   /* the event waits here: this line again in the next frame */
#define BB_EVENT_END 2u     /* the event ends */
#define BB_EVENT_RESTART 3u /* the event starts over from its first line, in the next frame */
typedef struct BbEventCall {
    uint32_t size;      /* the bytes filled */
    int32_t bank, id;   /* the instruction, bank[id] as the script writes it */
    uint32_t map;       /* the script's: a byte each for the four numbers of a map's name, m24_01_00_00 being
                           0x18010000. A byte of 0xff stands for them all: 0x18ffffff is an area's script
                           (m24.emevd), 0xffffffff common.emevd */
    int32_t event;      /* the event the line is in, */
    int32_t slot;       /* which of its copies this is (-1 in events 0 and 50, which the game starts itself), */
    int32_t line;       /* and the line's place in it, from 0 */
    uint32_t args_size;
    const void* args;   /* the line's arguments, args_size bytes, as the script lays them out: bb_event_i32() and
                           its like read them. NULL without any. Gone after the call */
    uint32_t calls;     /* how often it was called before while the event waited at it: 0 the first time */
    float waited;       /* the game's seconds since that first time */
    float step;         /* the seconds this frame moves the game by (0 as a condition is made) */
    uint32_t then;      /* an instruction's answer, BB_EVENT_*: NEXT unless it says otherwise */
    uint32_t skip;      /* with BB_EVENT_NEXT: how many lines to leave out */
    uint32_t reserved;
} BbEventCall;
typedef void (*BbEventInstructionFn)(BbEventCall* call, void* user);
typedef int (*BbEventConditionFn)(const BbEventCall* call, void* user); /* non-zero: it holds */

/* An argument of a script's line, `at` bytes in; 0 where the line has none. */
static inline uint32_t bb_event_bits(const BbEventCall* call, uint32_t at, uint32_t bytes) {
    uint32_t v = 0, i;
    if (at > call->args_size || bytes > call->args_size - at) return 0;
    for (i = 0; i < bytes; ++i) v |= (uint32_t)((const uint8_t*)call->args)[at + i] << (8 * i);
    return v;
}
static inline uint8_t bb_event_u8(const BbEventCall* call, uint32_t at) { return (uint8_t)bb_event_bits(call, at, 1); }
static inline int8_t bb_event_i8(const BbEventCall* call, uint32_t at) { return (int8_t)bb_event_bits(call, at, 1); }
static inline int16_t bb_event_i16(const BbEventCall* call, uint32_t at) { return (int16_t)bb_event_bits(call, at, 2); }
static inline int32_t bb_event_i32(const BbEventCall* call, uint32_t at) { return (int32_t)bb_event_bits(call, at, 4); }
static inline float bb_event_f32(const BbEventCall* call, uint32_t at) {
    union { uint32_t u; float f; } v;
    v.u = bb_event_bits(call, at, 4);
    return v.f;
}

/* Version 32: a function or a command of a talk script (ESD) that a plugin
 * answers: talk_function, talk_command. */
#define BB_TALK_FLOAT 1u
#define BB_TALK_INT 2u
#define BB_TALK_TEXT 3u
typedef struct BbTalkValue {
    uint32_t type;        /* BB_TALK_* */
    int32_t i;            /* a number as a whole one, */
    float f;              /* and with its fraction: both are filled for either type */
    uint32_t reserved;
    const uint16_t* text; /* BB_TALK_TEXT: UTF-16, ended by 0; NULL for a number */
} BbTalkValue;
typedef struct BbTalkCall {
    uint32_t size;
    int32_t id;          /* the function or the command, as the script writes it */
    int32_t entity;      /* the entity id of the character who talks */
    uint32_t count;      /* the arguments */
    const BbTalkValue* args; /* gone after the call */
    BbTalkValue result;  /* a function's answer, a number: BB_TALK_INT 0 unless it says otherwise. Not looked at
                            after a command */
} BbTalkCall;
typedef void (*BbTalkFn)(BbTalkCall* call, void* user);
/* Version 33: one character's frame, as an on_chr_update callback sees it and
 * changes it. The host appends fields: check `size` for one newer than your
 * build. */
typedef struct BbChrUpdate {
    uint32_t size;    /* the bytes filled */
    uint32_t reserved;
    const BbChr* chr; /* who: gone after the call */
    float step;       /* the seconds this frame is long for the character, the plugin's to change: half of them and it
                         goes at half its speed, 0 and it stands still. With several plugins, as the one before left it */
    float game_step;  /* what the game gave it: the frame's step, or that of several frames for a character it does
                         not update in every one */
} BbChrUpdate;
typedef void (*BbChrUpdateFn)(BbChrUpdate* update, void* user);
/* Version 31: the state descriptions draw_state reads and draw_state_make
 * takes - the engine's own, in Direct3D 11's terms, 0-based. Blend factors:
 * ZERO 0, ONE 1, SRC_COLOR 2, INV_SRC_COLOR 3, SRC_ALPHA 4, INV_SRC_ALPHA 5,
 * DEST_ALPHA 6, INV_DEST_ALPHA 7, DEST_COLOR 8, INV_DEST_COLOR 9,
 * SRC_ALPHA_SAT 10, BLEND_FACTOR 11, INV_BLEND_FACTOR 12, SRC1_COLOR 13,
 * INV_SRC1_COLOR 14, SRC1_ALPHA 15, INV_SRC1_ALPHA 16, the blend constant's
 * alpha 17 and one less it 18. Blend ops: ADD 0, SUBTRACT 1, REV_SUBTRACT 2,
 * MIN 3, MAX 4. Compare functions: NEVER 0, LESS 1, EQUAL 2, LESS_EQUAL 3,
 * GREATER 4, NOT_EQUAL 5, GREATER_EQUAL 6, ALWAYS 7. Stencil ops: KEEP 0,
 * ZERO 1, REPLACE 2, INCR_SAT 3, DECR_SAT 4, INVERT 5, INCR 6, DECR 7. Fill:
 * solid 0, wireframe 1. Cull: none 0, front 1, back 2, both 3. */
#define BB_STATE_BLEND 1u
#define BB_STATE_DEPTH_STENCIL 2u
#define BB_STATE_RASTER 3u
typedef struct BbBlendTarget {
    uint8_t enable, mask;  /* blending on; the colour channels written, red 1 green 2 blue 4 alpha 8 */
    uint8_t src, dst, op, src_alpha, dst_alpha, op_alpha;
} BbBlendTarget;
typedef struct BbBlendState {  /* 66 bytes */
    uint8_t alpha_to_coverage, independent;
    BbBlendTarget target[8];
} BbBlendState;
typedef struct BbStencilFace {
    uint8_t fail, depth_fail, pass, func;
} BbStencilFace;
typedef struct BbDepthStencilState {  /* 16 bytes */
    uint8_t depth_enable, depth_write, depth_func, bounds;
    uint8_t stencil_enable, read_mask, write_mask, pad;
    BbStencilFace front, back;
} BbDepthStencilState;
typedef struct BbRasterState {  /* 20 bytes */
    uint8_t fill, cull, front_ccw, depth_clip, scissor, multisample;
    uint8_t gl_clip_space;  /* z from -w to w (the menus' and the wrapper's draws); 0 for Direct3D's 0 to w */
    uint8_t pad;
    int32_t depth_bias;
    float bias_clamp, slope_bias;
} BbRasterState;

typedef struct BbWorldState {
    uint32_t size;      /* set to sizeof(BbWorldState) before the call: the host fills as much as both know */
    uint32_t flags;     /* BB_WORLD_* */
    uint32_t others;    /* other players' characters in this world now: co-operators, invaders, the host one visits */
    uint32_t arriving;  /* players on their way in: members of the world's session or of its matchmaking room
                           who are not in the world yet (from the server's word that one joined the room) */
    int32_t session;    /* BB_SESSION_* */
} BbWorldState;

typedef struct BbHostApi {
    uint32_t version; /* BB_PLUGIN_API_VERSION */
    uint32_t size;    /* sizeof(BbHostApi): a newer host may append fields */

    /* Text to the host log, printf-style, one line. */
    void (*log)(const char* fmt, ...);
    /* A value from bbhost.toml as "section.key" ("online.online_id"); "" when
     * absent. The pointer is valid until the next call. */
    const char* (*config)(const char* key);
    /* Host paths: the data directory (saves, caches) and the mods overlay
     * ("" when there is none). */
    const char* (*data_dir)(void);
    const char* (*mods_dir)(void);
    /* Replaces the HLE implementation of a PS4 import (its exported name,
     * e.g. "sceKernelUsleep") with fn, a BB_GUEST_ABI function taking the
     * import's own arguments. Only from bb_plugin_init. 0 on success. */
    int (*register_hle)(const char* name, void* fn);

    /* From bb_plugin_image on. */
    /* SHA-256 of the loaded eboot, hex. */
    const char* (*eboot_sha256)(void);
    /* 1 when the loaded eboot is the 1.09 build every address here means. */
    int (*eboot_is_109)(void);
    /* Runtime address of a Binary Ninja address, 0 when not the 1.09 build
     * or outside the image. */
    uint64_t (*guest_addr)(uint64_t bn_addr);
    /* Copies n bytes from a Binary Ninja address inside the image, or from a
     * runtime address the guest has mapped (its heaps, above the image or,
     * under Windows, below the slid image) or above the image. 0 on success. */
    int (*read)(uint64_t bn_addr, void* out, size_t n);
    /* Writes n bytes to a data page. 0 on success. */
    int (*write)(uint64_t bn_addr, const void* data, size_t n);
    /* Writes n code bytes at a Binary Ninja address after checking that
     * `expect` is there; the page ends read-only executable. 0 on success,
     * 1 when the bytes differ, 2 when the page cannot be written. */
    int (*patch)(uint64_t bn_addr, const void* expect, const void* bytes, size_t n);
    /* Hooks a function's entry: `prologue` (n >= 14 bytes, none of them
     * rip-relative) must be the function's first bytes; fn runs on every
     * call with the argument registers before the function does. 0 on
     * success, 1 when the bytes differ, 2 when the hook cannot be placed. */
    int (*hook)(uint64_t bn_addr, const void* prologue, size_t n, BbHookFn fn, void* user);

    /* Version 2: engine services, from bb_plugin_image
     * on. A version-1 host's table ends above: check `size` (or `version`)
     * before calling them. They name the game's things, not its addresses. */
    /* fn(user) once a game frame, on the game's main thread, from the
     * frame-time manager - the first thing each frame. 0 on success. */
    int (*on_frame)(void (*fn)(void* user), void* user);
    /* A param row by table name, as the log names the tables
     * ("EquipParamWeapon"), and row id: where it lies in the game's memory,
     * and its size into *bytes; NULL when the table is not loaded yet (they
     * load during the boot) or has no such row. */
    void* (*param_row)(const char* table, uint32_t id, size_t* bytes);
    /* A field of a param row by the game's own field name
     * ("correctStrength"; "name[2]" for an array element), as text into out
     * (n bytes). 0 on success. */
    int (*param_get)(const char* table, uint32_t id, const char* field, char* out, size_t n);
    /* Writes a field of a param row from text. 0 on success. */
    int (*param_set)(const char* table, uint32_t id, const char* field, const char* value);
    /* Raises a named Lua event the way the game's scripts do, on the main
     * thread at the next frame. 0 when queued. */
    int (*lua_event)(const char* name);

    /* Version 3: the world's state and the player, by name. */
    /* An event flag - the world's state as numbered bits: bosses, doors,
     * NPC steps - read into *value (0 or 1) / written. 0 on success; 1 when
     * the flag's block does not exist (yet). Write from on_frame: the game
     * reads them on its main thread. */
    int (*event_flag_get)(uint32_t id, int* value);
    int (*event_flag_set)(uint32_t id, int value);
    /* The local player's numbers by name: "level", "echoes", "insight",
     * "vitality", "endurance", "strength", "skill", "bloodtinge", "arcane",
     * "hp", "max_hp", "stamina", "max_stamina", and the save's counters
     * "ng_cycle", "deaths", "true_deaths", "coop_helps", "invader_kills",
     * "play_time_ms" (these load with the world: at the title they read
     * 0). 0 on success; 1 for an unknown name or when no character is
     * loaded. Write from on_frame.
     * "hp" and "stamina" are set on the character in the world and kept
     * within their maximum; 0 hit points kill the hunter. "max_hp" and
     * "max_stamina" can only be set there (1 at the title). They are what the
     * maximum comes to with the runes and effects that are on now, and go up
     * and down with those; a higher "max_hp" gives as many hit points as it
     * adds, as a rune does, so set "hp" after it. They last until the next
     * loading screen or level-up, when the game takes the hunter's own again.
     * (Before host v0.3.1 none of the four had an effect in play.) */
    int (*player_stat_get)(const char* name, int64_t* value);
    int (*player_stat_set)(const char* name, int64_t value);

    /* Version 4: world events as they happen. */
    /* fn(id, value, user) for every event flag a setter flips - the game's
     * own (a boss dies, a door opens, an NPC moves on) or a plugin's - on the
     * main thread at the next frame, oldest first. The flags a save loads
     * with are not changes. 0 on success. */
    int (*on_event_flag)(void (*fn)(uint32_t id, int value, void* user), void* user);

    /* Version 5: where things are. */
    /* The main player's position (x, y, z; y is up) and facing (radians)
     * into xyz / *yaw (either may be NULL). 0 on success; 1 before the world
     * has a player (the title, a load). */
    int (*player_position)(float xyz[3], float* yaw);
    /* The follow camera: where it is and the point it looks at (the player
     * raised by the camera's height). 0 on success; 1 when there is none. */
    int (*camera_get)(float pos[3], float focus[3]);

    /* Version 6: the player's map block, and a test-only move. */
    /* The map block the main player is in, as the game packs it: area,
     * block, then two sub-ids, a byte each (m24_01_00_00 = 0x18010000).
     * 0 on success; 1 before the world has a player. */
    int (*player_block)(uint32_t* block);
    /* Moves the main player to xyz facing yaw (radians, as player_position
     * reads it) through the game's own warp, at the start of the next frame:
     * inside the block it is in (block 0), or into another block given as
     * player_block packs it, which must be resident. Off unless the host
     * runs with BBHOST_TEST_WARP=1 (tools/map_validation.sh) or the player
     * turned on a plugin flagged BB_PLUGIN_OPT_IN | BB_PLUGIN_GAMEPLAY (a
     * boss rush). 0 when queued; 1 when off or there is no player. */
    int (*player_warp)(uint32_t block, const float xyz[3], float yaw);

    /* Version 7: lamp travel. */
    /* Travels to a lamp the way the Hunter's Dream headstones do - the
     * game's WarpNextStage_Bonfire, a full map load - by its
     * ReturnPointParam row id (the lamp's entity id + 1000: 2412951 is
     * Central Yharnam's lamp). Gated as player_warp is;
     * at the start of the next frame. 0 when queued. The host's
     * BBHOST_TEST_UNLOCK_LAMPS=1 lights every lamp at each load. */
    int (*lamp_warp)(int32_t return_point);

    /* Version 8: the engine SDK (include/bbhost/), and hooks and calls that
     * carry everything. */
    /* The Binary Ninja address of a named engine symbol - any name in
     * bbhost/engine/symbols.hpp's ALL_SYMBOLS ("WORLD_CHR_MAN_SINGLETON_PTR")
     * - 0 when unknown or not the 1.09 build. */
    uint64_t (*symbol)(const char* name);
    /* Calls a game function at a Binary Ninja address with regs, under the
     * guest's thread state; regs->ret / ret_xmm0 hold the result. From the
     * game's main thread (on_frame, a hook) only. 0 on success. The call goes
     * in by the function's entry, so through every hook on it, other plugins'
     * too. A hook that calls the function it is on, to do something after it,
     * is therefore called again itself and must let that call through; and a
     * hook that comes before it in the chain runs twice. */
    int (*call_guest)(uint64_t bn_addr, BbCallRegs* regs);
    /* hook() with a BbHookCtx: float arguments, rewritable arguments and a
     * chosen return value. `prologue` may be NULL to take the bytes that are
     * there (n of them, still whole instructions, none rip-relative) - or the
     * hook, or the function of bbhost's own, that has the entry by now: this
     * one runs first and goes on to it. */
    int (*hook2)(uint64_t bn_addr, const void* prologue, size_t n, BbHookFn2 fn, void* user);
    /* A param table's row ids in order: up to max into ids, the table's row
     * count into *count (ids may be NULL to ask for the count). 0 on success;
     * 1 when the table is not loaded. */
    int (*param_ids)(const char* table, uint32_t* ids, size_t max, size_t* count);
    /* fn(block, user) on the main thread each time the player is placed in a
     * map - a load, a warp, a death, a lamp - with the block player_block
     * packs, once the world holds them: for a load, while its screen is
     * still up (loading_screen, version 12). */
    int (*on_world_load)(void (*fn)(uint32_t block, void* user), void* user);
    /* The characters WorldChrMan holds: up to max into out, the total into
     * *count. From the main thread; the pointers are good until the next
     * frame. 0 on success; 1 before the world exists. */
    int (*chr_list)(BbChr* out, size_t max, size_t* count);
    /* Applies a SpEffectParam row to a character (BbChr.ins; NULL for the
     * main player) the way the game's scripts do. Main thread. 0 on success;
     * 1 when the world no longer holds that character. */
    int (*sp_effect_apply)(void* chr, int32_t sp_effect);
    /* Whether a SpEffectParam row is on a character now. */
    int (*sp_effect_has)(void* chr, int32_t sp_effect);
    /* The calling plugin's own folder, for its saves and generated files:
     * <data>/plugins/<name>/ (made on first call). `name` is the plugin's
     * BbPluginInfo name. */
    const char* (*plugin_dir)(const char* name);
    /* A line of text on the screen for `seconds`, over the game (a banner:
     * "Round 2 - Father Gascoigne"). Any thread. 0 when shown. */
    int (*show_message)(const char* text, float seconds);
    /* Game time against real time: 0.5 is slow motion at half speed, 2.0
     * double speed as far as the machine keeps up (clamped to 0.1-4; 1 is
     * normal). At 30 fps the game advances a fixed step each frame, so this
     * paces the frames; at the other frame rates it scales the step (at most
     * 1/30 s a frame) and the frames keep their pace. Any thread. 0 on
     * success. */
    int (*set_time_scale)(float scale);

    /* Version 9: settings and actions from the plugin menus, and files. */
    /* fn(key, value, user) when the player changes one of the calling
     * plugin's options in the in-game menu (key without the section; value
     * as text). `name` is the plugin's BbPluginInfo name. Main thread.
     * Version 21: a BB_PLUGIN_LIVE_SWITCH plugin also gets the key "" when
     * the player turns it on ("true") or off ("false"). */
    int (*on_option)(const char* name, void (*fn)(const char* key, const char* value, void* user), void* user);
    /* fn(action, user) when the player presses one of the plugin's
     * BB_OPT_ACTION buttons in the in-game menu. Main thread. */
    int (*on_action)(const char* name, void (*fn)(const char* action, void* user), void* user);
    /* A game file by its /app0 path ("/dvdroot_ps4/map/mapstudio/m24_01_00_00.msb.dcx"),
     * as the game would read it without the plugins' overlays (the player's
     * mods first, never a plugin's own output), DCX-decompressed,
     * into a buffer the host owns until the next call: *data and *size. 0 on
     * success. From bb_plugin_image (before the game reads it) on. */
    int (*game_file)(const char* path, const void** data, size_t* size);
    /* Writes a file into the calling plugin's overlay - which the game reads
     * in place of its own file of that path, behind the player's mods and
     * ahead of the dump - DCX-compressed again when the path ends in .dcx.
     * Write before the game opens the file (bb_plugin_image is early
     * enough for maps). An overlay is cleared at each start: write what
     * this run needs. 0 on success. */
    int (*overlay_file)(const char* name, const char* path, const void* data, size_t size);

    /* Version 10: rules that change while the game runs, and other players'. */
    /* The plugin's entry in the session's rules, which every request
     * carries (X-BBHost-Ruleset): "randomizer;seed=<token>" (bb::seed_token).
     * Set it again when the plugin's seed changes. Any thread. */
    int (*set_rules)(const char* name, const char* rules);
    /* fn(rules, user) when the player joins another's world as a guest whose
     * host plays by other rules - with the host's entry for this plugin
     * ("randomizer;seed=<token>"), or "" when the host plays without it (a
     * vanilla world) - and fn(NULL, user) when they go back to their own. Called before that world loads, on the network thread: a
     * plugin with BB_PLUGIN_ADOPTS_RULES rewrites what the next load reads
     * (overlay_file) and returns; it may not touch game objects here. */
    int (*on_world_rules)(const char* name, void (*fn)(const char* rules, void* user), void* user);
    /* 1 when the plugin is loaded only as a visitor: the player has it off,
     * but it has BB_PLUGIN_ADOPTS_RULES, so it is there to play other
     * players' worlds (on_world_rules) and must change nothing of the
     * player's own - no params, no layouts, no set_rules. */
    int (*visitor)(const char* name);

    /* Version 11: the game's own text. */
    /* Every reference to each string - the lea instructions that load its
     * address, the pointers to it in the image's data - names a copy of the
     * new text instead (the host keeps it); the string itself stays as it
     * was. For the 1.09 image's read-only UTF-16 strings, by Binary Ninja
     * address; from bb_plugin_image only, before the game runs. The number of
     * references moved, or -1 outside the image phase or for another eboot.
     * A string the code reaches some other way keeps its text. */
    int (*replace_text)(const BbText* texts, size_t count);

    /* Version 12: the loading screen. */
    /* 1 while a loading screen is up - the game's NowLoading request with no
     * in-game frame run since, the host's own test, which its log's
     * "loading:" lines come from - and 0 in the world, at the title and in
     * its menus. The host reads it once a frame, after the on_frame
     * callbacks: they see the frame before's. A plugin that moves the player
     * waits for 0: on_world_load comes as soon as a load has built the
     * player, with its screen still up, and a warp asked then lands before
     * the world is ready, a lamp travel is refused once the load replaces
     * the player. Any thread. */
    int (*loading_screen)(void);

    /* Version 13: controls and a view of a plugin's own (a first-person mode). */
    /* What the keyboard and mouse hold now, and the presses, motion and wheel
     * since the last read (one reader: two plugins reading would share them -
     * since version 29 input_as gives a plugin reads of its own, and this is
     * the read of the plugins that do not name themselves). Main thread. 0 on
     * success; 1 without a window (headless). */
    int (*input)(BbInput* out);
    /* Takes inputs from the game while the player is playing
     * (BbInput.playing): the keys listed (scancodes) no longer press what they
     * are bound to, nor the mouse buttons in `buttons` (BbInput's bits);
     * `wheel` nonzero keeps the wheel's notches from the game, and `motion`
     * nonzero keeps the mouse from turning the game's camera. The menus keep
     * every key. A call replaces the last; nothing taken gives everything
     * back - a key held then stays taken until it is let go (version 29), so
     * the game never sees it go down, while a key a call leaves out as it
     * goes on taking others is the game's again at once. Since version 29 this
     * is the take of the plugins that do not name themselves: input_take_as's
     * named takes add to it, and nothing a plugin does here gives theirs
     * back. Any thread. 0 on success. */
    int (*input_take)(const uint16_t* scancodes, size_t n, uint32_t buttons, int wheel, int motion);
    /* fn(cam, user) each frame once the game has placed the player's camera
     * (its follow camera and the blend of the cameras it owns) and before
     * anything is drawn from it or a scripted camera (a cutscene's) takes its
     * place: the plugin may move it, turn it and change its projection. The
     * character's own update has run by then; the next frame's movement reads
     * the direction the camera looks. Main thread. 0 on success; 1 for another
     * eboot. */
    int (*on_camera)(void (*fn)(BbCamera* cam, void* user), void* user);
    /* 1 when the player's key bindings put a game action on this key (an SDL
     * scancode), 0 when the key is free - for a plugin that offers keys of its
     * own only where they press nothing else. Actions that work in menus only
     * (Menu Confirm, the menu pages and options) do not count: in play they
     * press nothing. */
    int (*key_bound)(uint16_t scancode);

    /* Version 14: text a plugin places itself. */
    /* A line of text over the game for `seconds`, fading over its last half
     * second: its box's corner at (x, y), fractions of the window (0,0 the
     * top left, 1,1 the bottom right), `align` the box's side the point is
     * (BB_TEXT_LEFT: the box runs right of it, BB_TEXT_CENTRE: centred on it,
     * BB_TEXT_RIGHT: to its left; with BB_TEXT_BOTTOM the box rises from the
     * point instead of hanging under it), `scale` the host's text size (1 is
     * the FPS counter's). One line for all plugins - a new one replaces the
     * last - apart from show_message's banner. Any thread. 0 on success. */
    int (*show_text)(const char* text, float seconds, float x, float y, float scale, uint32_t align);

    /* Version 15: drawing inside the scene. */
    /* fn(cc, user) once a frame on the GX worker that records the first chunk
     * of the scene's render queue at or after `pass` - a sort key's category
     * and sub-category, (bits 22-27 << 6) | bits 16-21: 0xf85 is 3e/05;
     * BBHOST_SCENE_CATEGORIES=1 logs those a frame holds - in a GX command
     * context of its own: the pass of that chunk's first item set up on it
     * (its targets bound), queued just ahead of the chunk, so what fn records
     * there draws into the scene before it. `cc` is the game's GX command
     * context - what its draw code records into: the debug draw lists' play
     * takes it as its parameters' first field. fn runs under the guest's
     * thread state, on a worker: call only the game's draw code (BB_GUEST_ABI
     * pointers from guest_addr) and nothing of the host's but log. Not called
     * on a frame whose scene has nothing at or after the pass. One pass for
     * each fn and user (version 17, up to four in all; one for all plugins
     * before) - a later call with the same fn and user replaces it; -1 takes
     * it away. 0 on success; 1 for another eboot. */
    int (*on_scene_category)(int32_t pass, void (*fn)(uint64_t cc, void* user), void* user);

    /* Version 16. */
    /* Inside an on_scene_category fn: the draws the game's code records on
     * this thread from then on, restyled until set back to BB_DRAW_AS_IS,
     * which fn must do before it returns. The or of: BB_DRAW_LINES - each
     * triangle's edges, a pixel wide, pulled toward the viewer so they show
     * over the faces they outline (BBHOST_WIREFRAME_BIAS), the depth not
     * written; BB_DRAW_BLACK - zero written to every target; BB_DRAW_SUBTRACT -
     * the draw's colour less the target's, once a pixel (the nearest face
     * there; pulled toward the viewer a little, its depth written). A shader
     * that shades from the triangle's slope on screen draws its lines dark:
     * white lines are drawn as black ones over white faces, then the faces
     * again subtracting. Version 17: BB_DRAW_DEPTH_ONLY - no colour written,
     * the depth tested and written; BB_DRAW_DEPTH_EQUAL - the depth tested
     * less-or-equal and not written, pulled toward the viewer a little: a draw
     * made depth-only early in the scene (an occluder for the game's
     * occlusion queries) and again later lands on its own depth. Version 19:
     * BB_DRAW_GBUFFER - drawn into the G-buffer, where the game's lighting
     * lights it as it does the map (the sun, the lamps and their shadows, the
     * fog), with the host's pixel shader in place of the draw's: for the
     * game's simple coloured draw (the debug draw's), rgb the albedo (linear)
     * and alpha the face's world normal when negative - -(1 + u + 2048 v), u
     * and v its octahedral coordinates in 11 bits each (gbuffer_flat.frag).
     * The draw marks the stencil as the map's G-buffer draws do, which the
     * lights test. Only where the G-buffer is bound (a pass of the scene
     * ahead of 3e/13, such as 3e/0c); elsewhere the draw is drawn as it is. */
    void (*draw_style)(int style);

    /* Version 18: the 3D's look. What the camera's draws - the 3D world, its
     * characters, its sky and effects: the draws with the scene's depth that
     * are not full-screen rect lists, as the upscaler's jitter takes them - are
     * drawn with. The shadow maps, the post-processing and the HUD and menus
     * keep the game's own. scene_scale and scene_colour_bits decide the scene's
     * targets: call them from bb_plugin_init for the start, or once the game
     * runs from the main thread (on_frame, on_option), which makes the targets
     * again at the next quiet point, as a Resolution change does - from
     * bb_plugin_image they change nothing until then. The others: any thread,
     * from the next frame. */
    /* The 3D's vertices moved, as their stage writes them, to the nearest
     * corner of a grid of the screen `lines` cells high and as many across as
     * the 3D's shape gives (240: 427 x 240 at 16:9), as the PS1's landed on
     * its pixels; BB_SNAP_PIXELS the 3D's own pixels; 0 off. */
    void (*scene_snap)(uint32_t lines);
    /* How the 3D samples its textures: BB_FILTER_NEAREST - the nearest texel of
     * the nearest mip, no anisotropy (depth comparisons keep their own) - or
     * BB_FILTER_AS_IS. */
    void (*scene_filter)(int filter);
    /* The 3D's size against the game's: BB_SCALE_NEAREST draws the game, its
     * HUD and menus at the window's size and the 3D at the Resolution - or
     * `lines` high (0: the Resolution) as wide as the window's shape - brought
     * up to the window texel for texel, with no smoothing: no upscaler and no
     * anti-aliasing; a Resolution as large as the window or larger draws the
     * 3D at the window's size.
     * BB_SCALE_AS_IS gives it back to the Resolution, Upscaling and
     * anti-aliasing settings. */
    void (*scene_scale)(int scale, uint32_t lines);
    /* The scene's colour targets - the lit scene, its light and its
     * reflections - in 8 bits a channel (RGBA8, as the rgba8f patch makes
     * them), or (0) in the game's and its patches' formats. */
    void (*scene_colour_bits)(int bits);
    /* The colour grading's table - the area's CGrading textures
     * (map/mXX/mXX_cgrading.tpf: m24_00_CGrading0001 ...), copied each frame
     * into a 16x16x16 table that the post-processing's grading pass samples -
     * sampled BB_FILTER_NEAREST, the grading stepping from entry to entry (16
     * shades a channel), or BB_FILTER_AS_IS, smoothly between them. */
    void (*grading_filter)(int filter);
    /* Version 19: BB_DRAW_GBUFFER draws' indirect light - what a lightmap
     * gives the map, which they have none of - from the next frame (0.03 by
     * default; 0 leaves what no lamp reaches black). */
    void (*gbuffer_ambient)(float level);

    /* Version 20: the camera the scene is drawn from. */
    /* fn(cam, user) each frame once the game has copied the player's camera
     * (on_camera's, after its callbacks) into the scene's, before a scripted
     * camera (a cutscene's) replaces it: what fn writes is what is drawn, while
     * the game's own camera - the one the follow camera keeps, the controls
     * move by and the aim reads - stays as on_camera left it. Not called in
     * the game state on_camera reaches through its second hook (a warp's),
     * nor, since version 29, while cutscene() is 1: a cutscene's camera is
     * its own. A view fn changes is another camera's picture to the other
     * plugins (world_state's BB_WORLD_VIEW, version 29). Main thread. 0 on
     * success; 1 for another eboot. */
    int (*on_view)(void (*fn)(BbCamera* cam, void* user), void* user);

    /* Version 21: old-hardware sound. Everything the game plays - its final
     * mix, as it reaches the device - low-passed at `lowpass_hz` (a one-pole
     * filter: the muffled top end of a PS1-era sound chip), held down to
     * `rate_hz` (sample-and-hold, the steps kept across buffers), rounded to
     * `bits` a sample (no dither: the crunch; quieter than half a step is
     * silence) and, after a hold, smoothed at 0.45 of `rate_hz` as a DAC's
     * output filter smoothed its steps. 0 turns each off; all three
     * 0 is the game's own sound, which costs nothing. Any thread, from the
     * next buffer. */
    void (*audio_crush)(int rate_hz, int bits, float lowpass_hz);

    /* Version 22: a cutaway for a high camera (the Isometric's). The camera's
     * draws - the world, its characters, the effects, not the shadows - are
     * clipped where they lie within `radius` of the view's axis and nearer
     * than `near_z` along it (both in metres, view space): what stands between
     * the camera and the character at the screen's middle, `near_z` the
     * character's distance less a margin. `tan_x` and `tan_y` are the tangents
     * of half the drawn view's field of view across and up (on_view's fov_y
     * and aspect). radius 0 turns it off. Each new set of numbers makes the
     * camera draws' pipelines again (rounded to 1/4 m), so set it as the
     * distance or the field of view change, not every frame. Any thread. */
    void (*view_cutaway)(float tan_x, float tan_y, float near_z, float radius);

    /* Version 23: the cutaway per pixel, faded (BbCutaway). The map's own
     * camera draws (never the characters, the objects or their parts) leave out, in their pixel
     * stage, what lies within `radius` of the view's axis - `widen` metres
     * wider for each metre nearer the camera than the point looked at - more
     * than `height` metres above that point and more than `margin` in front of
     * it, fading in over `feather` metres at each of those edges (a dither:
     * the G-buffer has no blending). The view only turns and moves: `pitch`
     * (radians below the horizon) and `distance` (to the point looked at, at
     * the screen's middle) place it; the field of view and the depth come from
     * the drawn view itself. NULL or radius 0 turns it off. Turning it on
     * makes the camera draws' pipelines again once; after that (since version
     * 26) the numbers are read live, so a new set each frame - a zoom easing
     * in - builds nothing. Any thread. */
    void (*view_cutaway2)(const struct BbCutaway* cut);
    /* Version 24: view_cutaway2's cone for the map's objects too (never the
     * characters or what they carry), its tip `start` of the way from the
     * point looked at toward the camera - 0.5 halfway - and the rest of it
     * as view_cutaway2 sets it. Below 0 (the default) the objects are never
     * cut. Read live since version 26: it may change each frame. Any
     * thread. */
    void (*view_cutaway_objects)(float start);
    /* Version 25: the finished picture - the 3D and its post effects, before
     * the HUD and the menus are drawn over it - rounded to `bits` a channel
     * through the PS1 GPU's 4x4 ordered dither, a cell of the pattern a pixel
     * of the 3D (scene_scale's lines: as coarse as the 3D). 5 is the PS1's
     * 15-bit colour; 0 (the default) off. Any thread. */
    void (*scene_dither)(uint32_t bits);
    /* Version 26: the player's Camera Zoom presses (the wheel and the middle
     * button by default, as bound; in the world only) since the last call:
     * `steps` notches out (in when negative), `reset` 1 when Camera Zoom
     * Reset was pressed. From the first call on they are the plugin's and
     * the game's camera no longer zooms. Any thread. 0 on success. */
    int (*camera_zoom)(int* steps, int* reset);

    /* Version 27: the frame as it is drawn, plugins' compute work in it,
     * and who does the anti-aliasing (the conventions above BbFrameCamera). */
    /* The 3D frame being recorded (inside a hook), else the last one
     * described, into *out: set out->size to sizeof(*out) first; the host
     * fills as much as both know and sets out->size to that. From the first
     * call on (or the first on_render) the host describes every 3D frame.
     * Any thread. 0 on success; 1 before a frame is described, or for a size
     * under 8. */
    int (*frame_info)(BbFrameInfo* out);
    /* fn(call, user) at each of `points` (BB_RENDER_BEFORE_UPSCALE,
     * BB_RENDER_AFTER_UPSCALE, or-ed; | BB_RENDER_MOTION for the motion) of
     * every 3D frame, on the thread that records the frame - not the game's
     * main thread - with the renderer's lock held: the command buffer is
     * outside any render pass, every image in `call` is in the layout it
     * gives, and what the frame wrote to them is visible to compute and
     * transfer. fn records compute and transfer work only - dispatches,
     * copies, blits, clears and the barriers between its own steps: no render
     * pass, draw, graphics pipeline or dynamic state - and leaves each image
     * in its layout. It never submits, ends the command buffer or waits for
     * the GPU (no queue, fence, semaphore or query-wait calls), and calls
     * nothing of the host's but log, frame_info and on_render. The host makes
     * what fn wrote visible to what follows and binds its own state again
     * after it. A later call with the same fn and user replaces its points;
     * no points take it away. `name` is the plugin's BbPluginInfo name: its
     * hooks are not called while it is off (BB_PLUGIN_LIVE_SWITCH), and go if
     * it is unloaded. Several hooks run in the order they were registered.
     * From bb_plugin_init on, any thread. 0 on success; 1 for a bad
     * argument. */
    int (*on_render)(const char* name, uint32_t points, BbRenderFn fn, void* user);
    /* The calling plugin's anti-aliasing claim: BB_AA_NONE, BB_AA_LEAVE or
     * BB_AA_TAKE (its BbPluginInfo.flags' BB_PLUGIN_AA_* is the claim it
     * starts with). The strongest claim of the plugins that are on holds -
     * BB_AA_TAKE before BB_AA_LEAVE - and a plugin that is off has none. From
     * bb_plugin_init for the start, or once the game runs from the main
     * thread (on_frame, on_option): the 3D's size follows at the next quiet
     * point, as at a Resolution change. Never from a render hook. 0 on
     * success; 1 for a bad argument or from a hook. */
    int (*aa_claim)(const char* name, int claim);

    /* Version 27: shader overrides (docs/plugins.md, "Shaders") - a plugin's
     * HLSL in place of one of the game's shaders, as an edited file in
     * <data>/bbhost/shaders replaces one (docs/modding.md). `shader` is named
     * as BBHOST_HLSL_DUMP=1 names the shader's file, less ".hlsl":
     * "GXGuiShader_Tex.ppo@6d921b0b.ps" - its bundle entry and GX's name, then
     * the stage (vs, ps, hs, ds, gs or cs) - for every variant of the shader in
     * that stage whose interface the source declares;
     * "GXGuiShader_Tex.ppo@6d921b0b.ps~7de085b59d21219a" for that one variant;
     * "<lift hash>.ps" for a shader whose name is not known; and since version
     * 31 any of these followed by "#<n>" (1 to 65535) for the draws the plugin's
     * on_draw gives variant n alone ("GXGuiShader_Tex.ppo@6d921b0b.ps#1"). The source is
     * compiled by DXC for each variant met, and drawn with where it declares
     * the stage's interface (the dumped file's bindings, inputs and outputs)
     * and its SPIR-V validates; anywhere else the shader keeps its own. Only on
     * the HLSL path (the Shaders setting's default). The player's own file of
     * the same name comes first, then the plugin loaded first (by file name).
     * A change is compiled for the variants met so far, then takes effect at
     * the shader's next draw, which builds the pipelines drawing with it again
     * - once: going back to a source drawn with before takes the pipelines made
     * for it and compiles nothing. A value that changes goes through
     * shader_data, not the text. Any thread. */
    /* `hlsl` (UTF-8, ended by a 0, at most 4 MiB) for `shader`; NULL takes the
     * plugin's away. The same text again changes nothing. 0 on success; 1 for
     * a name that is no shader's, an unknown plugin or too long a text. */
    int (*shader_override)(const char* name, const char* shader, const char* hlsl);
    /* Every <shader>.hlsl file in `dir` - absolute, or relative to the
     * plugin's own folder (plugin_dir) - as shader_override takes a text, each
     * read when its shader is built (and again when it changes, with
     * BBHOST_SHADER_WATCH=1). The plugin's shader_override texts come before
     * its folders' files, and a folder before the ones added after it. NULL
     * takes all its folders away. The number of .hlsl files in it, or -1 when
     * it is not a folder. */
    int (*shader_folder)(const char* name, const char* dir);
    /* What became of the plugin's override of `shader` (BB_SHADER_*), and why
     * into `why` (n bytes with its ending 0; may be NULL): DXC's first error,
     * the interface that differs, the file or plugin that comes first, why
     * overrides are off. */
    int (*shader_state)(const char* name, const char* shader, char* why, size_t n);
    /* The HLSL this build prints for `shader`, as BBHOST_HLSL_DUMP writes it -
     * "<name>.<stage>": the first variant this run met; "...~<lift hash>":
     * that one - so a plugin can patch the game's own source rather than ship
     * whole copies, which an update that changes the shader's interface
     * refuses. Into a buffer the host owns until the calling thread's next
     * call: *hlsl, and its length without the ending 0 in *size. 0 on success;
     * 1 while no stage of it has been built this run (as the game creates or
     * first draws it: ask again from on_frame); 2 when overrides do not apply
     * (BB_SHADER_OFF). */
    int (*shader_source)(const char* shader, const char** hlsl, size_t* size);
    /* `size` bytes at `offset` into the plugin's shader data -
     * BB_SHADER_DATA_BYTES of its own, 0 at the start - which its overrides
     * read with bbhost.hlsli's bb_data_* (#include "bbhost.hlsli"). Each frame's
     * draws read one copy: the data as it stood when the frame before had been
     * recorded, so write what goes together in one call. Changing it builds
     * nothing. Any thread. 0 on success; 1 past the end or for an unknown
     * plugin. */
    int (*shader_data)(const char* name, uint32_t offset, const void* data, uint32_t size);

    /* Version 28: the recompiled follow camera's visual target. Register once
     * from bb_plugin_image. fn receives the character whose controls the
     * camera uses and returns a live ChrIns to follow, or NULL for unchanged.
     * Called on the game thread for each update; never retain a dead actor.
     * Only the model and moving-floor position are redirected, not input.
     * Native-camera builds still require the plugin's native camera hooks.
     * 0 on success; 1 outside image setup, for NULL, or if already owned. */
    int (*on_camera_target)(void* (*fn)(void* character, void* user), void* user);

    /* Version 29: the world held still, the controller, and who else is in
     * the world (a photo mode's). */
    /* The world held still - its characters, physics, AI, events, effects and
     * cloth - while frames go on being drawn and on_view goes on being called:
     * the game's own pause, the one it holds while it leaves a world. `paused`
     * 1 asks for it for the plugin named `name` (its BbPluginInfo name), 0 lets
     * it go; the world is held while any plugin asks. It takes hold at the
     * world's next update. A load lets every hold go (a new world starts
     * running), and so does the plugin being turned off. Any thread. 0 on
     * success; 1 for another eboot or an unknown plugin. */
    int (*world_pause)(const char* name, int paused);
    /* While the plugin holds the world: `updates` more of its updates run, one
     * a frame, and then it is held again (a frame advance). A later call adds
     * to what is left. Any thread. 0 on success; 1 when the plugin holds no
     * pause. */
    int (*world_step)(const char* name, uint32_t updates);
    /* The controller, into *out (set out->size first): its own buttons and
     * sticks - the dead zones applied, the player's key bindings not - pressed
     * or not, as the game would read them before pad_take takes any, and
     * (BbPad.play) what the held buttons press in play under the player's
     * bindings; a test's taps (BBHOST_AUTOPRESS, the "tap" request) count as
     * the controller's. The presses are the frame's: every plugin reading in
     * it sees the same. While bbhost's own menus or a text box have the
     * controller it reads nothing held. Main thread (on_frame). 0 on success;
     * 1 for a size under 8. */
    int (*pad)(BbPad* out);
    /* Takes the controller's buttons (BB_PAD_*, the controller's own) and axes
     * (BB_PAD_LEFT_STICK, BB_PAD_RIGHT_STICK, BB_PAD_TRIGGERS) from the game
     * for the plugin named `name`: the game reads them let go and at rest -
     * whatever they are bound to in play is not pressed - while pad still
     * reads them. Keys are input_take_as's. Each plugin's take is its own and
     * the game loses what any plugin takes; a call replaces the plugin's last.
     * 0, 0 gives its buttons back - one held then stays taken until it is let
     * go, so the game never sees it go down - while a button a call leaves
     * out as it goes on taking others is the game's again at once. The plugin
     * being turned off gives its take back. Any thread. 0 on success; 1 for
     * an unknown plugin. */
    int (*pad_take)(const char* name, uint32_t buttons, uint32_t axes);
    /* What the world is doing and who else is in it (BbWorldState), into *out
     * (set out->size first). Main thread. 0 on success; 1 for another eboot or
     * a size under 8. */
    int (*world_state)(BbWorldState* out);
    /* The game's HUD, menus and prompts left out of the picture: the game
     * draws them as always and they are left out where the picture is put
     * together for the screen (the point frame generation takes its picture
     * without the HUD from), so nothing of the game's own state changes - its
     * HUD option keeps its value. bbhost's own overlay and menus are drawn as
     * always, and so is a plugin's menu in the game's dialog: while one is up
     * the game's HUD option is held off instead (prompts may show). `hidden` 1 asks for it for the plugin named `name`, 0 lets it
     * go; it is left out while any plugin asks, and the plugin being turned
     * off lets go. From the next frame; while on, two copies of the picture a
     * frame. `hidden` -1 asks for the HUD shown instead, even where the
     * player's own HUD option hides it: that option is held on while any
     * plugin asks so (and none asks for it left out) and is the player's
     * again when none does. A plugin's ask replaces its last. Any thread. 0 on
     * success; 1 for an unknown plugin. */
    int (*hud_hide)(const char* name, int hidden);
    /* The picture's look over the area's own (BbLook): written every view
     * into the numbers the area gives the post-processing and the fog, so
     * nothing of the game's is kept or written back - `look` NULL (or `set`
     * 0) gives the area's own from the next frame. One look for all plugins:
     * the last call holds, and the plugin being turned off takes its look
     * away. Depth of field and motion blur show while the look sets them on
     * whatever the Graphics settings say, and are left out while it sets
     * them off; Performance mode jumps past every depth of field pass and
     * leaves the scene's motion blur off, so those two cannot show then.
     * `available` (may be NULL) gets the BB_LOOK_* groups that can show now.
     * Values outside what the post effect takes are clamped. Any thread. 0 on
     * success; 1 for an unknown plugin or a size under 8. */
    int (*post_look)(const char* name, const BbLook* look, uint32_t* available);
    /* The plugin's in-game menu up (BbPanel) or down (NULL) - docs/plugins.md,
     * In-game menus: the pages of its options table it marks with
     * BB_OPT_PANEL, as pages of the game's own options dialog - its rows,
     * cursor, sounds, line help and key guide, read from the player's dump -
     * at the dialog's place with the screen dimmed behind it, or smaller at
     * the bottom right with BB_PANEL_CORNER; their changes going to on_option
     * as the menus' do (the rows want BB_OPT_LIVE). A BOOL is the game's
     * On/Off, a CHOICE of two its pair, a number its slider (an INT from 0 to
     * 10 the game's own; another range a position a step - 1 for an INT, a
     * hundredth of the range for a FLOAT - its number the host's). The line
     * help shows a row's help as one line: its first sentence, cut at a word
     * with "..." to fit, then the guide - about 68 characters in all - so a
     * row's help wants a short first sentence. The controller drives it - the
     * d-pad up and down to a row, left and right to change it, Cross to set a
     * switch or press a button, L1 and R1 the pages, Circle goes back or
     * closes it - as do the keyboard (the arrows, Enter, Page Up and Page
     * Down, Escape or Backspace) and the pointer. While a centred menu is up
     * neither the game's play nor any plugin reads the controller, the
     * keyboard or the mouse; while a corner one is, only what the dialog
     * moves by, which reaches it even when the plugin takes the controller
     * from the game (the plugin's pad and input read the rest). The game's
     * own interruptions close a centred menu as the player would
     * (panel_state's `closed`): a loading screen coming up, a cutscene
     * starting, the player's character dying - not one already under way
     * when it opened. The game's messages leave it up, and a corner one
     * stays: the plugin takes it down. Where the game cannot open its dialog
     * (another eboot, no options movie, its menus locked or closed frame
     * after frame), the host draws the same pages in a panel of its own. One
     * menu at a time - a later call replaces another plugin's - and the
     * plugin being turned off takes it down. Main thread. 0 on success; 1 for
     * an unknown plugin, a size under 8, a page it has not got (or `pages`
     * naming one), or none at all. */
    int (*panel_show)(const char* name, const BbPanel* panel);
    /* Whether the plugin's panel is up, whether it was closed since the last
     * call - by the player, or by the game (panel_show) - and its page
     * (BbPanelState; set out->size first). Main thread. 0 on success; 1 for
     * an unknown plugin or a size under 8. */
    int (*panel_state)(const char* name, BbPanelState* out);
    /* One of the plugin's options set to `value` (text, as the config holds
     * it) as the menus set it: kept in the player's config, and on_option
     * called with it from the next frame. Any thread. 0 on success; 1 for an
     * unknown plugin or option. */
    int (*option_set)(const char* name, const char* key, const char* value);
    /* input_take for the plugin named `name`: the plugins' takes add up, each
     * call replacing only that plugin's last, so one plugin giving its keys
     * back leaves another's taken (input_take's own is the take of every
     * plugin that does not name itself). Nothing taken gives the plugin's
     * back - a key held then stays taken until it is let go - while a key a
     * call leaves out as it goes on taking others is the game's again at
     * once. The plugin being turned off gives its take back. Any thread. 0 on
     * success; 1 for an unknown plugin. */
    int (*input_take_as)(const char* name, const uint16_t* scancodes, size_t n, uint32_t buttons, int wheel, int motion);
    /* input for the plugin named `name`: the presses, motion and wheel since
     * that plugin's own last read, so plugins reading each frame never take
     * them from one another (input's own are the read of every plugin that
     * does not name itself). The first read starts its count. Main thread or
     * the game's, as input. 0 on success; 1 for an unknown plugin or without
     * a window (headless). */
    int (*input_as)(const char* name, BbInput* out);
    /* Version 29: an in-game menu's page filled at run time. `page`'s rows
     * from now on (`rows` copied, strings too; n 0 gives it the table's
     * again): a list (lamps, items, saves), INFO rows, settings that are not
     * kept. The page must be a PANEL heading of the table, which gives its
     * title, help and menu. Its rows' values are the host's, never in the
     * config, each its `def` until panel_value or the player changes it; a
     * change comes to on_option and a press to on_action with the key
     * "<page>/<key>" (a table row's come with its own key, as before). Main
     * thread. 0 on success; 1 for an unknown plugin or page. */
    int (*panel_rows)(const char* name, const char* page, const BbOption* rows, size_t n);
    /* One run-time row's value (panel_rows), shown at once if its page is up.
     * Main thread. 0 on success; 1 for an unknown plugin, page or row. */
    int (*panel_value)(const char* name, const char* page, const char* key, const char* value);
    /* `page` opened on top of the page shown (a sub-page: an item's details
     * from its list's on_action); Circle there comes back. Main thread. 0 on
     * success; 1 for an unknown plugin or page, or no menu of its up. */
    int (*panel_open)(const char* name, const char* page);

    /* Version 29: cutscenes. 1 while one of the game's cutscenes (a Remo
     * scene: the story's, a boss's entrance, a lamp's first lighting) is asked
     * for or playing, 0 otherwise. The cutscene places the hunter and the
     * camera itself: a plugin that moves either, hides the body, holds its
     * gravity or takes the controls gives them back to the game for its
     * length and takes them up again from wherever it leaves the hunter.
     * on_view is not called while it is 1 (on_camera still is, so a plugin
     * can see it begin and end). Any thread. */
    int (*cutscene)(void);

    /* Version 30: a plugin's 2D over the picture. The triangles (BbScreenTri)
     * the plugin named `name` shows, in place of the ones it gave before;
     * n = 0 takes them away. The host draws them with its own overlay (the
     * FPS counter's, the pointer's) over every frame it presents, after the
     * game's HUD and under the host's text boxes, menus and pointer - never
     * into the 3D: frame generation, the upscalers, the motion blur and the
     * TAA leave them alone, as they leave the HUD. They stay up a quarter of a
     * second after the last call, so a plugin keeps them up by calling each
     * frame (on_camera, on_frame) and they go by themselves once it stops;
     * also while the plugin is off. At most 2048 triangles. Main thread. 0 on
     * success; 1 for a bad argument, too many, or a plugin that is off. */
    int (*screen_shapes)(const char* name, const BbScreenTri* tris, size_t n);

    /* Version 31: the game's draws one by one, as they are recorded. */
    /* fn(draw, edit, user) for each of the game's draws, on the thread that
     * records it, before bbhost takes it: GX's draws - the scene's, each from
     * an item of its render queue (draw->tagged), and the engine's own - and
     * the post-processing's, the menus' and the wrapper's (BbDraw::from).
     * `draw` is the host's, valid for the call only: read it as it is, no lock
     * needed. What fn writes into `edit` is applied to that draw alone: drop
     * it, restyle it, give it other state descriptions, a shader variant of
     * the plugin's (its "<shader>#<n>" overrides) or other textures.
     * Several recording threads call it at once, for draws of the same frame,
     * so fn must be safe on any thread and fast: it never waits (no lock that
     * a game thread or another call may hold, no file, no sleep) and calls
     * nothing of the host's but log and the draw_* calls below - of which
     * draw_texture_name and draw_state_make may take a lock, so call them once
     * a view or a state and keep the answer (by the view's id). Every draw of
     * a frame passes through it: what it costs is the game's frame time on its
     * recording threads. A C++ exception it throws is caught where the host
     * can catch it - its hook is then taken away, with a log line; a crash in
     * it ends the game as a crash in any plugin does, and the crash report
     * names the plugin and on_draw.
     * `name` is the plugin's BbPluginInfo name: its hook is not called while
     * it is off (BB_PLUGIN_LIVE_SWITCH) and goes if it is unloaded. A later
     * call with the same fn and user replaces it; fn NULL takes the plugin's
     * hook with `user` away - once that returns, fn is not running on any
     * thread and is not called again. Plugins' hooks run in the order they
     * were registered: a drop or a style from any of them applies, and each
     * kind of state id comes from the first that gives one. From
     * bb_plugin_image on (not from inside fn). 0 on success; 1 for a bad
     * argument, too early or from inside a hook; 2 when the game's draws are
     * not offered - this run does not take GX's draws (its hooks could not be
     * placed, or another eboot; the log says which): fn would never be called,
     * so it is not kept. */
    int (*on_draw)(const char* name, BbDrawFn fn, void* user);
    /* The name of the texture a BbDrawView's view shows, "<pack>/<entry>" as
     * the game's files name it ("m24_00_0000.tpfbhd/m24_00_wall_03_a"), into
     * `out` (n bytes with its ending 0). 0 on success; 1 for a view whose
     * texture was not loaded from a pack (a render target, a texture the
     * engine made); 2 for a view that is gone (`id` no longer its). May take
     * a lock: once a view, not every draw. Any thread. */
    int (*draw_texture_name)(uint64_t view, uint32_t id, char* out, size_t n);
    /* The state description behind `id` (BbDraw's blend, depth_stencil or
     * raster) into `out`: a BbBlendState, BbDepthStencilState or
     * BbRasterState, up to `size` bytes. Its BB_STATE_* kind; 0 for an id no
     * description has. Lock-free: from on_draw too. */
    int (*draw_state)(uint32_t id, void* out, size_t size);
    /* A description of the plugin's own - a BbBlendState, BbDepthStencilState
     * or BbRasterState, `kind` BB_STATE_* - as an id a BbDrawEdit can give a
     * draw. The same description gives the same id (the game's own among
     * them). Ids are never taken back: one stays valid for the run, after the
     * plugin is unloaded too (nothing of the plugin's is called through it).
     * May take a lock: make the ids once (at the image phase, or the first
     * time one is wanted), never per draw. 0 for a bad kind or size, or a full
     * table. Any thread. */
    uint32_t (*draw_state_make)(uint32_t kind, const void* desc, size_t size);
    /* Version 32: the main loop's points. A frame of the game is one list of
     * 76 task groups, run in the same order every frame on the game's main
     * thread: the files, the pad, the menus, the map with its characters and
     * event scripts, damage, physics, the camera, sound, cloth, the drawing
     * (docs/plugins.md has the list, bbhost/engine/sprj/task.hpp the names).
     * fn(task, user) is called before the tasks of `group` or after them
     * (`when`, BB_TASK_*), once a frame, whether or not the group has any task
     * in it. `group` is the game's name ("TaskLineIdx_InGame_MoveMapStep") or
     * its last part ("MoveMapStep"); `name` the plugin's BbPluginInfo name.
     *
     * From bb_plugin_image on, any thread. Everything on_frame may do, fn may
     * do. The same fn and user again for a point change nothing; fn NULL takes
     * the one with that user away from it, and once that returns it is not
     * running and is not called again (from inside a callback: not called
     * again). Not called while the plugin is off. One that throws is caught
     * where the host can and not called until it is registered again. What
     * the callbacks take stands in the log's performance lines as "plugins'
     * callbacks". 0 on success; 1 for a group there is not, or another bad
     * argument; 2 when this run has the game's own version of the list
     * (another eboot than 1.09's, BBHOST_DECOMP=0). */
    int (*on_task)(const char* name, const char* group, uint32_t when, BbTaskFn fn, void* user);
    /* Version 32: lines of the scripts that are the plugin's. A modder's event
     * script (event/<map>.emevd) can hold instructions the game does not have,
     * and a talk script (script/talk/<map>.talkesdbnd) such functions and
     * commands: the game skips the first and the last and gets 0 from the
     * second. These four give one a meaning: fn is called on the game's main
     * thread where the script has it, and everything on_frame may do, fn may
     * do.
     *
     *   event_instruction  fn does the line's work, and says in call->then how
     *                      the event goes on: to the next line, to one further
     *                      down (call->skip), here again in the next frame
     *                      (call->calls and call->waited count that), over, or
     *                      from its start.
     *   event_condition    fn answers whether it holds, once as the event comes
     *                      to it and then every frame while it is waited for.
     *                      The line's first argument is a byte: the condition's
     *                      group, as with the game's own (0 waits here; 1 to 15
     *                      all must hold; -1 to -15 one of them).
     *   talk_function      fn gives a number for the expression it stands in.
     *   talk_command       fn does what the script asks as a state begins, goes
     *                      on or ends.
     *
     * What a callback has the game's own functions do to the event it is asked
     * for - end it, start it over - happens once it has returned, as if it had
     * answered BB_EVENT_END or BB_EVENT_RESTART.
     *
     * `name` is the plugin's BbPluginInfo name, and the plugin must say that
     * it changes the game (BB_PLUGIN_GAMEPLAY): its worlds are then its own
     * online. Banks from 3000 on are free for instructions and conditions,
     * which share their numbers; talk functions from 63 and commands from 88.
     * A number belongs to one plugin. A line nobody has claimed, or whose
     * plugin is off, does what it does in the game: nothing, once in the log.
     * An event that already waits for a condition nobody answers any more
     * waits on, until the number is claimed again or the plugin is back on.
     *
     * From bb_plugin_image on, any thread. The same number again replaces the
     * plugin's fn; fn NULL gives it back, and once that returns it is not
     * running and is not called again (from inside a callback: not called
     * again). One that throws is caught where the host can and not called
     * until it is claimed again. 0 on success; 1 for a number that is the
     * game's, a plugin without the flag, or another bad argument; 2 when this
     * run has the game's own interpreter (another eboot than 1.09's,
     * BBHOST_DECOMP=0); 3 when another plugin has the number (the log says
     * which). */
    int (*event_instruction)(const char* name, int32_t bank, int32_t id, BbEventInstructionFn fn, void* user);
    int (*event_condition)(const char* name, int32_t bank, int32_t id, BbEventConditionFn fn, void* user);
    int (*talk_function)(const char* name, int32_t id, BbTalkFn fn, void* user);
    int (*talk_command)(const char* name, int32_t id, BbTalkFn fn, void* user);
    /* Version 33: a character's own time. The game gives each character the
     * length of its frame in seconds, and what the character does goes by it:
     * its AI, its moves and falls, its animations and attacks, its stamina, the
     * effects on it. fn(update, user) is called with every character whose turn
     * it is in this frame - the player, those near, and in their turn those the
     * game updates every few frames - before any of them begins it, and may
     * change update->step. The pause of a hit is the game's own use of the
     * same thing, and comes on top.
     *
     * Multiply the step rather than set it, so that what another plugin has
     * made of it stays. 0 is a step as any other; one below 0, or no number, is
     * not taken. What has left a character, a bullet or a spell, goes by the
     * frame's own time, as does everything that is no character
     * (set_time_scale is for the whole game).
     *
     * On the game's main thread, once a frame for each. fn may read, change a
     * character's values and call the game; not from here: anything that loads
     * or removes characters or maps (from on_frame). `name` is the plugin's
     * BbPluginInfo name, and the plugin must say that it changes the game
     * (BB_PLUGIN_GAMEPLAY).
     *
     * From bb_plugin_image on, any thread. The same fn and user again change
     * nothing; fn NULL takes the one with that user away, and once that returns
     * it is not running and is not called again (from inside a callback: not
     * called again). Not called while the plugin is off. One that throws is
     * caught where the host can and not called until it is registered again. 0
     * on success; 1 for a plugin without the flag, or a bad argument; 2 when
     * this run has the game's own version of the characters' frame (another
     * eboot than 1.09's, BBHOST_DECOMP=0). */
    int (*on_chr_update)(const char* name, BbChrUpdateFn fn, void* user);
} BbHostApi;

#define BB_SNAP_PIXELS 0xffffffffu /* version 18: scene_snap's grid the 3D's own pixels */

#define BB_SHADER_DATA_BYTES 65536u /* version 27: a plugin's shader data (shader_data) */
/* Version 27: shader_state. */
#define BB_SHADER_NONE 0     /* the plugin has no override of that shader */
#define BB_SHADER_WAITING 1  /* none of the shader's stages built with it yet: not met since it was set (or compiling) */
#define BB_SHADER_TAKEN 2    /* compiled and drawn with (why: a variant it does not fit, if any) */
#define BB_SHADER_REFUSED 3  /* refused - DXC, another interface, invalid SPIR-V, the driver: the shader keeps its own */
#define BB_SHADER_SHADOWED 4 /* not used: the player's own file of that name, or an earlier plugin's, comes first */
#define BB_SHADER_OFF 5      /* overrides do not apply: the lift alone (the Shaders setting at Lifted,
                                BBHOST_HLSL=0) or video.shader_overrides = false (without DXC every
                                override is refused instead: "DXC not found") */
#define BB_FILTER_AS_IS 0          /* version 18: scene_filter, grading_filter: the game's filtering */
#define BB_FILTER_NEAREST 1        /* version 18: the nearest texel of the nearest mip */
#define BB_SCALE_AS_IS 0           /* version 18: scene_scale: the settings' sizes */
#define BB_SCALE_NEAREST 1         /* version 18: the 3D at its own size, brought up nearest */

#define BB_DRAW_AS_IS 0
#define BB_DRAW_LINES 1
#define BB_DRAW_BLACK 2
#define BB_DRAW_SUBTRACT 4
#define BB_DRAW_DEPTH_ONLY 8   /* version 17: no colour written, the depth tested and written */
#define BB_DRAW_DEPTH_EQUAL 16 /* version 17: the depth tested less-or-equal, not written, pulled toward the viewer a little */
#define BB_DRAW_GBUFFER 32     /* version 19: into the G-buffer, lit by the game (see draw_style) */

#define BB_TEXT_LEFT 0u
#define BB_TEXT_CENTRE 1u
#define BB_TEXT_RIGHT 2u
#define BB_TEXT_BOTTOM 4u

#ifdef __cplusplus
}
#endif

#endif
