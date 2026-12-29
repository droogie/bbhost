// Every engine area's functions on the decomp list, in one place
// (docs/decomp.md, "Adding one"). Each area's file adds its functions in a
// decomp_<area>_add(); hle/runtime.cpp calls decomp_add_areas() once,
// before decomp_install(), and the list places them.
#include "decomp/decomp.h"

void decomp_flag_store_add();          // events/flag_store.cpp: SprjEventFlagMan's four flag functions
void decomp_event_interpreter_add();   // events/interpreter.cpp: the EMEVD interpreter
void decomp_player_data_add();         // player/player_data.cpp: echoes, the level price, item discovery
void decomp_item_lots_add();           // items/item_lots.cpp: the item-lot roll
void decomp_talk_evaluator_add();      // talk/evaluator.cpp: the EzState expression evaluator
void decomp_talk_commands_add();       // talk/commands.cpp: the talk scripts' commands past the game's own
void decomp_chalice_ritual_add();      // chalice/ritual.cpp: a chalice ritual's roll, map uid and pairs
void decomp_follow_camera_add();       // camera/follow_camera.cpp: ChrExFollowCam::Update
void decomp_gx_flush_wait_add();       // gx/flush_wait.cpp: the render path's flush wait
void decomp_gx_block_reclaim_add();    // gx/block_reclaim.cpp: the resource tables' block reclaim
void decomp_gx_block_release_add();    // gx/block_release.cpp: the block pool's releases - the game's labels, or host completions
void decomp_gx_arena_retire_add();     // gx/arena_retire.cpp: the command arena's chunk retirement - the game's label, or a host completion
void decomp_gx_rename_wait_add();      // gx/rename_wait.cpp: GX's discard rename, with a wait when it finds no room
void decomp_gx_drain_token_add();      // gx/drain_token.cpp: the pipeline drain as a barrier token
void decomp_gx_query_token_add();      // gx/query_token.cpp: an occlusion query's packets as one token
void decomp_gx_dead_packets_add();     // gx/dead_packets.cpp: the Gnm packet writers nothing reads
void decomp_gx_labels_add();           // gx/labels.cpp: the Gnm label, wait, inline-data and predication writers
void decomp_gx_dma_add();              // gx/dma.cpp: the Gnm DMA_DATA writer
void decomp_gx_constant_engine_add();  // gx/constant_engine.cpp: the Gnm constant-engine writers
void decomp_gx_draw_add();             // gx/draw.cpp: GX's draw, dispatch and commit methods, the post-draw, the buffer's flush
void decomp_gx_command_list_add();     // gx/command_list.cpp: GX's command lists finished and executed, a segment to the GPU
void decomp_gx_present_add();          // gx/present.cpp: the swap chain's present - the frame's end and its pacing
void decomp_gx_resources_add();        // gx/resources.cpp: GX's CreateBuffer - a buffer's holder, handed to the host as it is made
void decomp_water_gate_add();          // gx/water_gate.cpp: the water interaction's wave steps at 30 a game second
void decomp_gx_blink_add();            // gx/blink.cpp: the GX lights' blink, its cycles begun on whole 1/30 s of game time
void decomp_gx_upload_heap_add();      // gx/upload_heap.cpp: the upload heap's pool made over its region - the host's, when it gives one
void decomp_gx_render_queue_add();     // gx/render_queue.cpp: the scene's render queue cut into GX jobs, and its census (BBHOST_RQ_CENSUS=1)
void decomp_gx_job_barrier_add();      // gx/job_barrier.cpp: the job barrier's step on the main thread, which keeps stealing
void decomp_gx_movie_draw_add();       // gx/movie_draw.cpp: the movie player's frame draw, on the immediate context once GXRenderThread is idle
void decomp_gnmx_cue_add();            // gnmx/cue.cpp: Gnmx's constant update engine around the flip pass's draw
void decomp_yebis_gnm_add();           // yebis/gnm.cpp: YEBIS's Gnm draw and dispatch wrappers
void decomp_yebis_context_add();       // yebis/context.cpp: YEBIS's D3D11-shaped context: targets, draws, flushes, waits
void decomp_yebis_ppfx_add();          // yebis/ppfx.cpp: PPFX's entry points - the post-processing chain as one call
void decomp_yebis_ppfx_setters_add();  // yebis/ppfx_setters.cpp: PPFX's parameter setters - each frame's post-processing parameters
void decomp_yebis_clear_add();         // yebis/clear.cpp: ClearRenderTargetView and its compute clear
void decomp_game_memcpy_add();         // memory/game_memcpy.cpp: the eboot's memcpy
void decomp_ez_copy_add();             // memory/ez_copy.cpp: the streamed data's parallel copy
void decomp_files_unpack_add();        // files/unpack.cpp: the packed files' unpacking, with bbhost's own inflate
void decomp_sfx_ribbons_add();         // sfx/ribbons.cpp: the effect ribbons' writers
void decomp_sfx_step_gate_add();       // sfx/step_gate.cpp: the effects' frames between whole steps
void decomp_sfx_node_update_add();     // sfx/node_update.cpp: the effects' node update
void decomp_sfx_node_emit_add();       // sfx/node_emit.cpp: the effects' node emission
void decomp_sfx_camera_quad_add();     // sfx/camera_quad.cpp: the quads an effect fills the view with, from the camera
void decomp_adaptive_mutex_add();      // sync/adaptive_mutex.cpp: DLAdaptiveMutex::Lock
void decomp_ez_work_add();             // sync/ez_work.cpp: CSEzWork::ProcessOne - the work pools' job pop, and their node caches
void decomp_job_group_add();           // sync/job_group.cpp: the work pools' job groups - a wait for one covers all its jobs
void decomp_task_runner_add();         // tasks/runner.cpp: the main loop's call of a task, with its time by group
void decomp_physics_ragdoll_drive_add();  // physics/ragdoll_drive.cpp: the ragdoll keyframe controller's drive, by the frame clock's step
void decomp_chr_frame_add();               // chr/chr_frame.cpp: the characters' frame - who is updated in it, and the steps in order
void decomp_chr_replay_manipulator_add();  // chr/replay_manipulator.cpp: the replay ghosts' update, by game time with the frame clock
void decomp_chr_sync_add();               // chr/chr_sync.cpp: the local player's character sync, by game time with the frame clock
void decomp_chr_move_blend_add();         // chr/move_blend.cpp: a move's distance as it fades in, the same at every frame rate
void decomp_pad_vibration_add();          // input/pad_vibration.cpp: a pad's update - both motors by their own strengths

void decomp_add_areas() {
    decomp_flag_store_add();
    decomp_event_interpreter_add();
    decomp_player_data_add();
    decomp_item_lots_add();
    decomp_talk_evaluator_add();
    decomp_talk_commands_add();
    decomp_chalice_ritual_add();
    decomp_follow_camera_add();
    decomp_gx_flush_wait_add();
    decomp_gx_block_reclaim_add();
    decomp_gx_block_release_add();
    decomp_gx_arena_retire_add();
    decomp_gx_rename_wait_add();
    decomp_gx_drain_token_add();
    decomp_gx_query_token_add();
    decomp_gx_dead_packets_add();
    decomp_gx_labels_add();
    decomp_gx_dma_add();
    decomp_gx_constant_engine_add();
    decomp_gx_draw_add();
    decomp_gx_command_list_add();
    decomp_gx_present_add();
    decomp_gx_resources_add();
    decomp_water_gate_add();
    decomp_gx_blink_add();
    decomp_gx_upload_heap_add();
    decomp_gx_render_queue_add();
    decomp_gx_job_barrier_add();
    decomp_gx_movie_draw_add();
    decomp_gnmx_cue_add();
    decomp_yebis_gnm_add();
    decomp_yebis_context_add();
    decomp_yebis_ppfx_add();
    decomp_yebis_ppfx_setters_add();
    decomp_yebis_clear_add();
    decomp_game_memcpy_add();
    decomp_ez_copy_add();
    decomp_files_unpack_add();
    decomp_sfx_ribbons_add();
    decomp_sfx_step_gate_add();
    decomp_sfx_node_update_add();
    decomp_sfx_camera_quad_add();
    decomp_sfx_node_emit_add();
    decomp_adaptive_mutex_add();
    decomp_ez_work_add();
    decomp_job_group_add();
    decomp_task_runner_add();
    decomp_physics_ragdoll_drive_add();
    decomp_chr_frame_add();
    decomp_chr_replay_manipulator_add();
    decomp_chr_sync_add();
    decomp_chr_move_blend_add();
    decomp_pad_vibration_add();
}
