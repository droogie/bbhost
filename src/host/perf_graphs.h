#pragma once

// The graphs over the game (Kyo, 2026-12-18): Frame time, CPU use and GPU
// use, each a setting of its own on the Game page (F9 and the setup window).
// The look is Agnosis's F10 graph (Kyogame's Game::drawFpsCounter): a dark
// panel, a bar a frame on a fixed scale - 0 to 33.3 ms unless changed - its
// colour the rate that time would hold (purple past 300 fps, white past 200,
// light blue to 100, blue to 60, green to 30, orange to 15, red below), a line
// through the bars' tops, and faint lines at 8.3 and 16.7 ms.
//
//   Frame time: present to present of the game's frames (window.cpp's
//               vk_present, as the present goes out after the present
//               pacer's hold): its pacing as the screen got it, frame
//               generation's frames left out.
//   CPU use:    its line the busiest of the threads a frame waits on (the
//               game's main, render and worker threads, bbhost's GPU
//               command, recording, submit and presenter threads), % of one
//               core: near 100% that thread holds the frame rate. Its grey
//               columns the whole CPU's use, every core and program, as Task
//               Manager has it (GetSystemTimes; /proc/stat).
//   GPU use:    the GPU busy meter's time (host/gpu_busy.cpp: bbhost's work,
//               on the GPU's own clock) against the wall clock's: the FPS
//               counter's GPU %, and its ms a frame shown in the label.
//   The two uses are 0 to 100%, each over the last half second: a frame's
//   own share jumps (the system's 15.6 ms ticks, the meter's late spans).
//   They were milliseconds a frame at first, the main loop's work and the
//   GPU's: 6 ms a frame at 141 fps read as an idle GPU on a 33 ms scale while
//   it was 86% busy (Kyo, 2026-12-18).
//
// A bar a presented frame, all three. While no menu is up they are drawn by
// the overlay (host/overlay.h) at each present, after its frame is taken
// (host_overlay_set_late): drawn from the window's pump, every 4 ms and out
// of step with the frames, they scrolled by none, one or two bars a present
// and the line shook (Kyo, 2026-12-18). With F9 open the menu draws them
// instead, as windows of their own behind it: drag one to move it, its corner
// to size it, the mouse wheel over it for its range, a double-click to put it
// back. Their places are fractions of the display, saved in the options
// file's [graphs] section once moved.

#include <cstdint>
#include <cstdio>

enum PerfGraph { kGraphFrame, kGraphCpu, kGraphGpu, kGraphCount };

// The samples, at each present (`fresh`: of a frame the game had not shown
// yet). Each costs a setting's load when its graph is off.
void perf_graphs_present(bool fresh);
// The Frame time graph's sample: as the present goes out, after the present
// pacer's hold (host/window.cpp), so the graph shows the presents' pacing -
// at a cap, taken as the frame was picked up, it showed the wobble the pacer
// then evens out (Kyo, 2026-12-19: 60 + frame generation "a lot worse" than
// 120 on the graph).
void perf_graphs_frame_presented(bool fresh);

// A graph's setting is on.
bool perf_graph_on(int g);
// Where it is: fractions of the display (x, y its top left; w, h its size).
struct PerfGraphPlace {
    float x = 0, y = 0, w = 0, h = 0;
};
PerfGraphPlace perf_graph_place(int g);
// Moved or sized in the menu: saved with the options (host_options_save_now
// when the drag ends; the caller's).
void perf_graph_set_place(int g, PerfGraphPlace p);
void perf_graph_reset(int g);  // its place and range as they were
// The mouse wheel over it: a step up or down its ranges (8.3 to 100 ms).
void perf_graph_zoom(int g, int steps);

// What a graph is drawn with, in its own units: the overlay's display pixels,
// or the menu's (ImGui's) pixels. Colours 0xRRGGBBAA.
struct PerfGraphSink {
    virtual ~PerfGraphSink() = default;
    virtual void rect(float x, float y, float w, float h, std::uint32_t rgba) = 0;
    virtual void tri(float x0, float y0, float x1, float y1, float x2, float y2, std::uint32_t rgba) = 0;
    // `scale`: 1 is the overlay's 12x24 cell in display pixels.
    virtual void text(float x, float y, float scale, std::uint32_t rgba, const char* s) = 0;
    virtual float text_width(float scale, const char* s) = 0;
};
// One graph in the box (x, y, w, h); `px`: a display pixel in the sink's units.
void perf_graph_draw(int g, PerfGraphSink& out, float x, float y, float w, float h, float px);
// Every graph that is on, at its place, into the overlay (window.cpp's
// presenter, host_overlay_set_late, while no menu is up): dw x dh the display.
void perf_graphs_overlay(float dw, float dh);

// Where the display's pixels land in the presented image (the overlay's own
// mapping, window.cpp, each present): for the menu, which draws in the image's.
struct PerfGraphView {
    float ax = 0, ay = 0, aw = 0, ah = 0;  // the picture's rectangle in the image
    float dw = 0, dh = 0;                  // the display it shows
};
void perf_graphs_set_view(const PerfGraphView& v);
PerfGraphView perf_graphs_view();

// The options file's [graphs] section (host/options.cpp).
void perf_graphs_parse(const char* key, const char* val);
void perf_graphs_save(std::FILE* f);
