/* The plugin API's version 33 structures as a C compiler lays them out - the
 * layout plugins are built against, which a host may append to and never
 * move: their sizes, the places of the fields read most, and the API table's
 * version 27 calls right after version 26's camera_zoom - the frame's three,
 * then the shaders' five, followed by version 28's camera target hook and
 * version 29's world pause, controller, world state and menus, ending with
 * its cutscene(), version 30's screen_shapes(), version 31's draws -
 * on_draw(), draw_texture_name(), draw_state() and draw_state_make() -
 * version 32's on_task() and its lines of the scripts, ending with
 * talk_command(), and version 33's on_chr_update().
 * Built as C99, so the header stays C. */
#include "bbhost_plugin.h"

#include <stddef.h>
#include <stdio.h>

_Static_assert(sizeof(BbCamera) == 80, "BbCamera");
_Static_assert(sizeof(BbFrameCamera) == 336, "BbFrameCamera");
_Static_assert(offsetof(BbFrameCamera, view) == 80, "BbFrameCamera.view");
_Static_assert(offsetof(BbFrameCamera, inv_view_proj) == 272, "BbFrameCamera.inv_view_proj");
_Static_assert(sizeof(BbFrameInfo) == 736, "BbFrameInfo");
_Static_assert(offsetof(BbFrameInfo, frame) == 8, "BbFrameInfo.frame");
_Static_assert(offsetof(BbFrameInfo, render_width) == 24, "BbFrameInfo.render_width");
_Static_assert(offsetof(BbFrameInfo, method) == 40, "BbFrameInfo.method");
_Static_assert(offsetof(BbFrameInfo, jitter_x) == 48, "BbFrameInfo.jitter_x");
_Static_assert(offsetof(BbFrameInfo, reset) == 60, "BbFrameInfo.reset");
_Static_assert(offsetof(BbFrameInfo, now) == 64, "BbFrameInfo.now");
_Static_assert(offsetof(BbFrameInfo, prev) == 400, "BbFrameInfo.prev");
_Static_assert(sizeof(BbRenderImage) == 48, "BbRenderImage");
_Static_assert(offsetof(BbRenderImage, format) == 24, "BbRenderImage.format");
_Static_assert(offsetof(BbRenderImage, flags) == 44, "BbRenderImage.flags");
_Static_assert(sizeof(BbRenderDevice) == 56, "BbRenderDevice");
_Static_assert(offsetof(BbRenderDevice, get_device_proc_addr) == 40, "BbRenderDevice.get_device_proc_addr");
_Static_assert(offsetof(BbRenderDevice, frames_in_flight) == 52, "BbRenderDevice.frames_in_flight");
_Static_assert(sizeof(BbRenderCall) == 272, "BbRenderCall");
_Static_assert(offsetof(BbRenderCall, command_buffer) == 8, "BbRenderCall.command_buffer");
_Static_assert(offsetof(BbRenderCall, scene) == 32, "BbRenderCall.scene");
_Static_assert(offsetof(BbRenderCall, picture) == 224, "BbRenderCall.picture");
_Static_assert(offsetof(BbHostApi, frame_info) == offsetof(BbHostApi, camera_zoom) + sizeof(void*), "frame_info after camera_zoom");
_Static_assert(offsetof(BbHostApi, on_render) == offsetof(BbHostApi, frame_info) + sizeof(void*), "on_render after frame_info");
_Static_assert(offsetof(BbHostApi, aa_claim) == offsetof(BbHostApi, on_render) + sizeof(void*), "aa_claim after on_render");
_Static_assert(BB_PLUGIN_AA_LEAVE == 16u && BB_PLUGIN_AA_TAKE == 32u, "the claim's flags");
_Static_assert(BB_AA_NONE == 0 && BB_AA_LEAVE == 1 && BB_AA_TAKE == 2, "the claims");
_Static_assert(offsetof(BbHostApi, shader_override) == offsetof(BbHostApi, aa_claim) + sizeof(void*), "shader_override after aa_claim");
_Static_assert(offsetof(BbHostApi, shader_folder) == offsetof(BbHostApi, shader_override) + sizeof(void*), "shader_folder after shader_override");
_Static_assert(offsetof(BbHostApi, shader_state) == offsetof(BbHostApi, shader_folder) + sizeof(void*), "shader_state after shader_folder");
_Static_assert(offsetof(BbHostApi, shader_source) == offsetof(BbHostApi, shader_state) + sizeof(void*), "shader_source after shader_state");
_Static_assert(offsetof(BbHostApi, shader_data) == offsetof(BbHostApi, shader_source) + sizeof(void*), "shader_data after shader_source");
_Static_assert(offsetof(BbHostApi, on_camera_target) == offsetof(BbHostApi, shader_data) + sizeof(void*), "on_camera_target after shader_data");
_Static_assert(offsetof(BbHostApi, world_pause) == offsetof(BbHostApi, on_camera_target) + sizeof(void*), "world_pause after on_camera_target");
_Static_assert(offsetof(BbHostApi, world_step) == offsetof(BbHostApi, world_pause) + sizeof(void*), "world_step after world_pause");
_Static_assert(offsetof(BbHostApi, pad) == offsetof(BbHostApi, world_step) + sizeof(void*), "pad after world_step");
_Static_assert(offsetof(BbHostApi, pad_take) == offsetof(BbHostApi, pad) + sizeof(void*), "pad_take after pad");
_Static_assert(offsetof(BbHostApi, world_state) == offsetof(BbHostApi, pad_take) + sizeof(void*), "world_state after pad_take");
_Static_assert(offsetof(BbHostApi, hud_hide) == offsetof(BbHostApi, world_state) + sizeof(void*), "hud_hide after world_state");
_Static_assert(offsetof(BbHostApi, post_look) == offsetof(BbHostApi, hud_hide) + sizeof(void*), "post_look after hud_hide");
_Static_assert(offsetof(BbHostApi, panel_show) == offsetof(BbHostApi, post_look) + sizeof(void*), "panel_show after post_look");
_Static_assert(offsetof(BbHostApi, panel_state) == offsetof(BbHostApi, panel_show) + sizeof(void*), "panel_state after panel_show");
_Static_assert(offsetof(BbHostApi, option_set) == offsetof(BbHostApi, panel_state) + sizeof(void*), "option_set after panel_state");
_Static_assert(offsetof(BbHostApi, input_take_as) == offsetof(BbHostApi, option_set) + sizeof(void*), "input_take_as after option_set");
_Static_assert(offsetof(BbHostApi, input_as) == offsetof(BbHostApi, input_take_as) + sizeof(void*), "input_as after input_take_as");
_Static_assert(offsetof(BbHostApi, panel_rows) == offsetof(BbHostApi, input_as) + sizeof(void*), "panel_rows after input_as");
_Static_assert(offsetof(BbHostApi, panel_value) == offsetof(BbHostApi, panel_rows) + sizeof(void*), "panel_value after panel_rows");
_Static_assert(offsetof(BbHostApi, panel_open) == offsetof(BbHostApi, panel_value) + sizeof(void*), "panel_open after panel_value");
_Static_assert(offsetof(BbHostApi, cutscene) == offsetof(BbHostApi, panel_open) + sizeof(void*), "cutscene after panel_open");
_Static_assert(offsetof(BbHostApi, screen_shapes) == offsetof(BbHostApi, cutscene) + sizeof(void*), "screen_shapes after cutscene");
_Static_assert(offsetof(BbHostApi, on_draw) == offsetof(BbHostApi, screen_shapes) + sizeof(void*), "on_draw after screen_shapes");
_Static_assert(offsetof(BbHostApi, draw_texture_name) == offsetof(BbHostApi, on_draw) + sizeof(void*), "draw_texture_name after on_draw");
_Static_assert(offsetof(BbHostApi, draw_state) == offsetof(BbHostApi, draw_texture_name) + sizeof(void*), "draw_state after draw_texture_name");
_Static_assert(offsetof(BbHostApi, draw_state_make) == offsetof(BbHostApi, draw_state) + sizeof(void*), "draw_state_make after draw_state");
_Static_assert(offsetof(BbHostApi, on_task) == offsetof(BbHostApi, draw_state_make) + sizeof(void*), "on_task after draw_state_make");
_Static_assert(offsetof(BbHostApi, event_instruction) == offsetof(BbHostApi, on_task) + sizeof(void*), "event_instruction after on_task");
_Static_assert(offsetof(BbHostApi, event_condition) == offsetof(BbHostApi, event_instruction) + sizeof(void*),
               "event_condition after event_instruction");
_Static_assert(offsetof(BbHostApi, talk_function) == offsetof(BbHostApi, event_condition) + sizeof(void*), "talk_function after event_condition");
_Static_assert(offsetof(BbHostApi, talk_command) == offsetof(BbHostApi, talk_function) + sizeof(void*), "talk_command after talk_function");
_Static_assert(offsetof(BbHostApi, on_chr_update) == offsetof(BbHostApi, talk_command) + sizeof(void*), "on_chr_update after talk_command");
_Static_assert(sizeof(BbHostApi) == offsetof(BbHostApi, on_chr_update) + sizeof(void*), "on_chr_update ends the API table");
_Static_assert(sizeof(BbChrUpdate) == 24 && offsetof(BbChrUpdate, chr) == 8 && offsetof(BbChrUpdate, step) == 16 &&
                   offsetof(BbChrUpdate, game_step) == 20,
               "BbChrUpdate");
_Static_assert(sizeof(BbEventCall) == 64 && offsetof(BbEventCall, bank) == 4 && offsetof(BbEventCall, map) == 12 &&
                   offsetof(BbEventCall, line) == 24 && offsetof(BbEventCall, args_size) == 28 && offsetof(BbEventCall, args) == 32 &&
                   offsetof(BbEventCall, calls) == 40 && offsetof(BbEventCall, waited) == 44 && offsetof(BbEventCall, step) == 48 &&
                   offsetof(BbEventCall, then) == 52 && offsetof(BbEventCall, skip) == 56,
               "BbEventCall");
_Static_assert(BB_EVENT_NEXT == 0u && BB_EVENT_AGAIN == 1u && BB_EVENT_END == 2u && BB_EVENT_RESTART == 3u, "how an event goes on");
_Static_assert(sizeof(BbTalkValue) == 24 && offsetof(BbTalkValue, i) == 4 && offsetof(BbTalkValue, f) == 8 && offsetof(BbTalkValue, text) == 16,
               "BbTalkValue");
_Static_assert(sizeof(BbTalkCall) == 48 && offsetof(BbTalkCall, id) == 4 && offsetof(BbTalkCall, entity) == 8 && offsetof(BbTalkCall, count) == 12 &&
                   offsetof(BbTalkCall, args) == 16 && offsetof(BbTalkCall, result) == 24,
               "BbTalkCall");
_Static_assert(BB_TALK_FLOAT == 1u && BB_TALK_INT == 2u && BB_TALK_TEXT == 3u, "a talk value's types");
_Static_assert(offsetof(BbTask, when) == 4 && offsetof(BbTask, group) == 8 && offsetof(BbTask, step) == 8 + sizeof(void*) &&
                   sizeof(BbTask) == 16 + sizeof(void*),
               "BbTask");
_Static_assert(BB_TASK_BEFORE == 0u && BB_TASK_AFTER == 1u, "a point's sides");
_Static_assert(sizeof(BbDrawView) == 16 && offsetof(BbDrawView, id) == 8 && offsetof(BbDrawView, slot) == 13, "BbDrawView");
_Static_assert(sizeof(BbDrawTarget) == 16 && offsetof(BbDrawTarget, width) == 12, "BbDrawTarget");
_Static_assert(sizeof(BbDraw) == 752 && offsetof(BbDraw, category) == 20 && offsetof(BbDraw, frame) == 32 && offsetof(BbDraw, blend) == 36 &&
                   offsetof(BbDraw, shader) == 48 && offsetof(BbDraw, n_views) == 88 && offsetof(BbDraw, view) == 96 &&
                   offsetof(BbDraw, target) == 608 && offsetof(BbDraw, depth) == 736,
               "BbDraw");
_Static_assert(sizeof(BbDrawEdit) == 96 && offsetof(BbDrawEdit, style) == 8 && offsetof(BbDrawEdit, raster) == 20 &&
                   offsetof(BbDrawEdit, variant) == 24 && offsetof(BbDrawEdit, n_swaps) == 28 && offsetof(BbDrawEdit, swap) == 32,
               "BbDrawEdit");
_Static_assert(sizeof(BbDrawSwap) == 16 && offsetof(BbDrawSwap, id) == 4 && offsetof(BbDrawSwap, view) == 8 && BB_DRAW_SWAPS == 4, "BbDrawSwap");
_Static_assert(sizeof(BbBlendState) == 66 && sizeof(BbDepthStencilState) == 16 && sizeof(BbRasterState) == 20, "the state descriptions");
_Static_assert(offsetof(BbRasterState, depth_bias) == 8 && offsetof(BbDepthStencilState, front) == 8, "the state descriptions' fields");
_Static_assert(BB_DRAW_FROM_GX == 0 && BB_DRAW_FROM_WRAPPER == 3 && BB_STAGE_PS == 4 && BB_DRAW_VIEWS == 32, "the draws' values");
_Static_assert(sizeof(BbScreenTri) == 28 && offsetof(BbScreenTri, rgba) == 24, "BbScreenTri");
_Static_assert(BB_OPT_PANEL == 0x400u && BB_PANEL_DEFAULTS == 1u && BB_PANEL_CORNER == 2u, "the panel's flags");
_Static_assert(BB_OPT_MENU == 0x800u && BB_OPT_SUBPAGE == 0x1000u && BB_OPT_OPEN == 0x2000u && BB_OPT_CONFIRM == 0x4000u &&
                   BB_OPT_INFO == 8,
               "the menus' option flags and INFO");
_Static_assert(offsetof(BbPanel, page) == 8 && offsetof(BbPanel, pages) == 8 + 3 * sizeof(void*) &&
                   offsetof(BbPanel, page_count) == 8 + 4 * sizeof(void*),
               "BbPanel");
_Static_assert(sizeof(BbPanelState) == 44 && offsetof(BbPanelState, page) == 12, "BbPanelState");
_Static_assert(sizeof(BbLook) == 128 && BB_LOOK_DOF_RANGE == 64u, "BbLook");
_Static_assert(offsetof(BbLook, vignette) == 28 && offsetof(BbLook, dof) == 32 && offsetof(BbLook, aberration) == 52, "BbLook's groups");
_Static_assert(offsetof(BbLook, motion_blur) == 72 && offsetof(BbLook, blur_samples) == 88 && offsetof(BbLook, fog_distance) == 92 &&
                   offsetof(BbLook, fog_height_offset) == 108 && offsetof(BbLook, dof_near_end) == 112 &&
                   offsetof(BbLook, dof_far_fade) == 124,
               "BbLook's last groups");
_Static_assert(sizeof(BbPad) == 44 && offsetof(BbPad, play) == 40, "BbPad");
_Static_assert(offsetof(BbPad, pressed) == 8 && offsetof(BbPad, connected) == 12, "BbPad's presses");
_Static_assert(offsetof(BbPad, lx) == 16 && offsetof(BbPad, r2) == 36, "BbPad's axes");
_Static_assert(sizeof(BbWorldState) == 20, "BbWorldState");
_Static_assert(BB_WORLD_PAUSED == 16u && BB_WORLD_OPEN == 64u && BB_WORLD_VIEW == 128u, "the world's flags");
_Static_assert(offsetof(BbWorldState, others) == 8 && offsetof(BbWorldState, session) == 16, "BbWorldState's fields");
_Static_assert(BB_PAD_CROSS == 0x4000u && BB_PAD_CIRCLE == 0x2000u && BB_PAD_L1 == 0x400u && BB_PAD_R1 == 0x800u &&
                   BB_PAD_L3 == 0x2u && BB_PAD_R3 == 0x4u && BB_PAD_OPTIONS == 0x8u && BB_PAD_TOUCHPAD == 0x100000u,
               "the controller's buttons");
_Static_assert(BB_SESSION_NONE == 0 && BB_SESSION_HOST == 3 && BB_SESSION_GUEST == 6 && BB_SESSION_LEAVING == 7, "the session roles");
_Static_assert(BB_SHADER_NONE == 0 && BB_SHADER_WAITING == 1 && BB_SHADER_TAKEN == 2 && BB_SHADER_REFUSED == 3 && BB_SHADER_SHADOWED == 4 &&
                   BB_SHADER_OFF == 5,
               "shader_state's values");
_Static_assert(BB_SHADER_DATA_BYTES == 65536u, "a plugin's shader data");

/* An event line's arguments: read at any place, 0 past their end. */
static int arguments(void) {
    const uint8_t bytes[11] = {0xff, 0x80, 0x34, 0x12, 0x00, 0x00, 0x20, 0xc1, 0x78, 0x56, 0x34};
    BbEventCall c = {0};
    c.args = bytes;
    c.args_size = sizeof(bytes);
    return bb_event_u8(&c, 0) == 255 && bb_event_i8(&c, 0) == -1 && bb_event_i8(&c, 1) == -128 && bb_event_i16(&c, 2) == 0x1234 &&
           bb_event_f32(&c, 4) == -10.0f && bb_event_i32(&c, 0) == 0x123480ff && bb_event_i32(&c, 7) == 0x345678c1 && bb_event_i32(&c, 8) == 0 &&
           bb_event_i16(&c, 9) == 0x3456 && bb_event_i16(&c, 10) == 0 && bb_event_u8(&c, 10) == 0x34 && bb_event_u8(&c, 11) == 0 &&
           bb_event_i32(&c, 0xfffffffdu) == 0;
}

int main(void) {
    if (!arguments()) {
        printf("plugin_abi_test: a script line's arguments are misread\n");
        return 1;
    }
    printf("plugin_abi_test: version %d's structures as plugins see them\n", BB_PLUGIN_API_VERSION);
    return BB_PLUGIN_API_VERSION >= 29 ? 0 : 1;
}
