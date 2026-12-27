#pragma once
// How bbhost holds the game's memory on the GPU it runs on: one decision,
// made once for the device (gpu.cpp host_gpu_memory_policy, from the device's
// kind as first known - the probe before the device is made, else the
// device's own) and logged once (`gpu: memory: ...`). Its parts:
// - GX's buffers bound by handle from copies of their own, or where the game
//   keeps them, or today's path (BBHOST_GXVK_BUFFERS, BBHOST_GXVK_IN_PLACE;
//   host/gxvk.h buffers_mode_for, in_place_for);
// - a budget for those copies (BBHOST_GXVK_BUFFERS_BUDGET_MB;
//   host/gxvk_budget.h budget_bytes);
// - the game's memory imported whole or a 16 MB window at a time
//   (BBHOST_IMPORT_WINDOWS, gpu.import_windows; host/import_mode.h decide);
// - the upload staging kept or given back down to its floor in play
//   (BBHOST_STAGING_RETURN, gpu.staging_return; host/apu_memory.h
//   staging_return);
// - with window imports, a window import idle a minute let go
//   (BBHOST_IMPORT_RETIRE; host/import_retire.h), at any check or at loads
//   (BBHOST_IMPORT_RETIRE_AT).
// Each part's switch wins on any device. Unset, the device decides:
//
//   the device                                  GX's buffers         imports          upload staging   idle windows
//   a discrete GPU with room (7.5 GiB+ free)    by handle            by window        kept             let go (***)
//   one with small video memory                 by handle, budgeted  by window        given back (**)  let go (***)
//   one taken as tight (BBHOST_TIGHT_MEMORY=1)  by handle (****)     whole            kept             (no windows)
//   an integrated GPU with 8 GiB or more        by handle            by platform (*)  by platform (*)  let go
//   a smaller integrated GPU (a Steam Deck)     by handle (****)     by platform (*)  by platform (*)  let go
//   (*) by window and given back under Windows; whole and kept under Linux,
//   where the Steam Deck's kit asks for window imports in its own toml.
//   (**) kept on NVIDIA's driver, whose free of a 64 MiB staging chunk stalls
//   the frame it falls in.
//   (***) kept on NVIDIA's driver under Windows, which imports a window wanted
//   again in 23-57 ms, and mostly on the command processor, at the draw that
//   wants it: an area come back to after a minute away arrived with a frame
//   of 0.24-0.34 s against 0.06 with them kept, and a frame in play took
//   65 ms. An integrated GPU's driver (AMD's under Windows, RADV) imported
//   them again on the import thread inside the load, 13 ms the longest, at
//   the same frame rate, with 0.6-1.45 GB less pinned at a place's end.
//   Window imports asked for on any other GPU (BBHOST_IMPORT_WINDOWS,
//   gpu.import_windows) let idle windows go too.
//   A smaller integrated GPU under Linux (the Steam Deck's kit) lets them go
//   at a load, and in play only over 85% of the driver's budget for their
//   heap, a window every 4 s (host/import_retire.h kLoads): on a Steam Deck
//   10 of the 13 submissions in play of 100 ms or more (50 runs) fell within
//   1.5 s after a free, where a sixth of the time in play lies; at a load the
//   frees fall behind its screen. Elsewhere at any check, as before
//   (unmeasured there).
//   (****) where the game keeps them, no copies (a smaller integrated GPU
//   since v0.2.42, tight memory since v0.3.0).
//
// Why: a card with room has the video memory for the copies, and with them,
// the twins of what the GPU writes and the copies of the vertex data GX
// rewrites it reads next to nothing where the game has it: its imports are a
// window at a time, not the 5 GiB of system memory whole ones pinned (1.5 s
// of an RTX 4070's start). Its staging is kept: each 64 MiB chunk's
// vkFreeMemory took 22-29 ms on an RTX 4070, and the frame it fell in ran
// 29-47 ms against 14-17 around it, one every two seconds for the 16 s after
// every load (gpu.cpp start_memory_reserve) - on NVIDIA's driver a small card
// keeps it too, for the ~0.5 GiB of system memory the return would give
// back; AMD's frees one in 0.4-3.7 ms (a Radeon 680M under Windows), so a
// small card there gives it back. A small card's whole imports pin 4-5 GiB of
// system memory beside it, which Windows counts as shared GPU memory, and
// without the copies the buffer shadow's mirrors carried the meshes: refused
// room at a 4 GB card's budget, 16.8 M draws read their vertices across the
// bus. The copies there are budgeted (an eighth of the video memory free at
// the start, 256-512 MiB): the least recently bound go first, and the pool
// gives room back before the mirrors are refused. An integrated GPU's video
// memory is the system's: Windows' driver pins whole imports and counts them
// as shared (a Radeon 680M: 8.0 -> 6.2 GB with windows at the same frame
// rate); one with 8 GiB or more (a Strix Halo's carve-out) reads GX's buffers
// from copies in the carve-out: the Radeon 8060S's frame took ~7.5% less GPU
// time for 256 MiB of copies (docs/list-resolve.md). A smaller one gains
// nothing by reading copies in the same RAM: it reads them where they lie.
// By handle all the same, for the drawing pool, which commits only draws whose
// vertices are bound so and made a Steam Deck's slow frames about a fifth
// shorter (docs/rendering.md). A graphics card taken as one with tight memory
// holds nothing more than it must: it reads them where they lie too, by handle
// for the same pool.
//
// A graphics card's class goes by its video memory alone (tight, small_vram
// below). Until v0.2.42 one with under 12 GiB in all its heaps was taken as
// tight - under Windows every 4 GB card in a PC with 16 GB of memory, half of
// which the GPU may share: 12,016 MiB in all on a player's Radeon RX 570.
// Tight, it held neither copies nor mirrors, and read every mesh the game draws
// across the bus, every frame, with more than 1 GiB of its video memory unused.
// Held to that card's 3,245 MiB free (BBHOST_TEST_VRAM_MB), 1080p, an RTX 4070
// took 39.9, 44.6, 17.1 and 73.5 ms of GPU time a frame that way at Old
// Yharnam, Central Yharnam, Vicar Amelia's room and the Nightmare of Mensis,
// and 8.8, 10.1, 7.7 and 8.7 as the small card it is. BBHOST_TIGHT_MEMORY=1
// takes any GPU as tight.
//
// Kept apart from Vulkan so a test can drive it.
#include <cstdint>
#include <cstdio>
#include <string>

#include "host/apu_memory.h"
#include "host/gxvk.h"
#include "host/gxvk_budget.h"
#include "host/import_mode.h"
#include "host/import_retire.h"

namespace memory_policy {

// The device as the defaults see it (gxvk.h's classes).
using Device = gxvk::BuffersDevice;

// From the device's kind: integrated first (with 8 GiB of video memory or
// more, and not tight, a roomy one), then tight memory, then small video
// memory (small_vram below: a discrete GPU under 7.5 GiB free at the start).
inline Device device_of(bool integrated, bool integrated_room, bool tight, bool small_vram) {
    if (integrated) return integrated_room && !tight ? Device::kIntegratedRoomy : Device::kIntegrated;
    if (tight) return Device::kTight;
    return small_vram ? Device::kSmallVram : Device::kRoomy;
}
inline bool is_integrated(Device d) { return d == Device::kIntegrated || d == Device::kIntegratedRoomy; }

// The switches as given (null or empty: unset): the environment's, and the
// config's for the two parts the config has.
struct Switches {
    const char* buffers = nullptr;      // BBHOST_GXVK_BUFFERS
    const char* in_place = nullptr;     // BBHOST_GXVK_IN_PLACE
    const char* budget = nullptr;       // BBHOST_GXVK_BUFFERS_BUDGET_MB
    const char* imports_env = nullptr;  // BBHOST_IMPORT_WINDOWS
    const char* imports_cfg = nullptr;  // gpu.import_windows
    const char* staging_env = nullptr;  // BBHOST_STAGING_RETURN
    const char* staging_cfg = nullptr;  // gpu.staging_return
    const char* small = nullptr;        // BBHOST_SMALL_VRAM (only said: gpu.cpp small_vram reads it for the device's kind)
    const char* retire = nullptr;       // BBHOST_IMPORT_RETIRE
    const char* retire_at = nullptr;    // BBHOST_IMPORT_RETIRE_AT
};
inline bool given(const char* s) { return s && *s; }

// ---- The device's kind from its heaps (gpu.cpp choose_device reads them) ----

struct Heaps {
    bool discrete = false;    // a graphics card of its own
    bool integrated = false;  // (neither: a virtual device or one in software)
    std::uint64_t all = 0;    // every heap, device-local or not, in bytes
    std::uint64_t local = 0;  // the device-local ones
    std::uint64_t free = 0;   // video memory free for us at the start (BBHOST_TEST_VRAM_MB's limit when a smaller card is acted out)
};
constexpr std::uint64_t kTightHeaps = 12ull << 30;
constexpr std::uint64_t kSmallVramFree = 7680ull << 20;
constexpr std::uint64_t kShortShared = 6ull << 30;

// Whether the device has little memory for everything it holds: under 12 GiB in all its heaps together, where every
// buffer the host makes has to fit in them at once (RADV keeps every allocation resident, for device addresses) beside
// ~4.7 GiB of the game's memory: a Steam Deck (1 GiB of VRAM, 8 GiB of GTT) failed its submissions in the world. Not a
// graphics card, whose class is its video memory's (the note above). `env`: BBHOST_TIGHT_MEMORY, 1 or 0 for any device.
inline bool tight(const char* env, const Heaps& h) {
    if (given(env)) return env[0] != '0';
    return !h.discrete && h.all < kTightHeaps;
}
// Whether it is a graphics card with little video memory free for us: under 7.5 GiB at the start. Then the settings that
// hold memory ahead are cut - spare image heap blocks, display buffers for sizes the run may never use - on top of the
// reserve and the live mirror share. `env`: BBHOST_SMALL_VRAM; `tight_env`: BBHOST_TIGHT_MEMORY.
inline bool small_vram(const char* env, const char* tight_env, const Heaps& h) {
    if (given(env)) return env[0] != '0';
    if (h.integrated || tight(tight_env, h)) return false;
    return h.free < kSmallVramFree;
}
// Whether the PC has little memory to share with its graphics card: the heaps that are not the card's own under 6 GiB
// (half of the memory of a PC with 12 GB or less), and under 12 GiB with them. The card keeps its own class; what a
// smaller GPU leaves out of the system's memory it leaves out too (gpu.cpp start_memory_reserve, engine/live_resolution.cpp).
// BBHOST_TIGHT_MEMORY=0 says otherwise, =1 is tight.
inline bool short_shared(const char* tight_env, const Heaps& h) {
    if (given(tight_env) || !h.discrete || h.all >= kTightHeaps) return false;
    return h.all - (h.local < h.all ? h.local : h.all) < kShortShared;
}

struct Policy {
    Device device = Device::kRoomy;
    bool windows_host = false;
    bool nvidia = false;                        // NVIDIA's driver (the staging's return)
    std::uint64_t free_at_start = 0;            // video memory free for us at the start, bytes (the budget's base)
    gxvk::Buffers buffers = gxvk::Buffers::kOff;  // GX's buffers
    bool in_place = false;                      // bound by handle where the game keeps them, not from copies
    std::uint64_t budget = 0;                   // their copies' budget in bytes, 0 none
    bool windows = false;                       // the game's memory imported a window at a time
    bool staging_return = false;                // the upload staging given back in play
    int retire = 0;                             // window imports idle a while let go: 0 kept, 1 let go, 2 counted (host/import_retire.h)
    int retire_at = import_retire::kAnytime;    // when: at any check, or at loads (import_retire::When)
};

// `nvidia`: the device's driver is NVIDIA's (PCI vendor 0x10de).
inline Policy decide(Device d, bool windows_host, std::uint64_t free_at_start, bool nvidia, const Switches& s) {
    Policy p;
    p.device = d;
    p.windows_host = windows_host;
    p.nvidia = nvidia;
    p.free_at_start = free_at_start;
    const int integrated = is_integrated(d) ? 1 : 0, small = d == Device::kSmallVram ? 1 : 0;
    p.buffers = gxvk::buffers_mode_for(s.buffers, d);
    p.in_place = p.buffers != gxvk::Buffers::kOff && gxvk::in_place_for(s.in_place, d);
    // A budget only where the copies are made, and never on an integrated GPU (its video memory is the system's: no
    // reserve trims it, and BBHOST_GXVK_BUFFERS_BUDGET_MB is for a discrete GPU).
    p.budget = p.buffers != gxvk::Buffers::kOff && !p.in_place && !integrated ? gxvk_budget::budget_bytes(s.budget, small == 1, free_at_start) : 0;
    const int own_copies = d == Device::kRoomy || small ? 1 : 0;
    p.windows = import_mode::decide(s.imports_env, s.imports_cfg, integrated, windows_host, own_copies) == import_mode::Mode::kWindows;
    // The staging's return on a small card only where the driver frees a chunk without stalling a frame.
    p.staging_return = apu_memory::staging_return(s.staging_env, s.staging_cfg, integrated, windows_host, small && !nvidia ? 1 : 0);
    // Idle windows let go wherever windows are imported, but on NVIDIA's driver under Windows, whose import of a
    // window wanted again stalls the command processor 23-57 ms (the table's note).
    const int retire_dflt = nvidia && windows_host ? import_retire::kOff : import_retire::kOn;
    p.retire = !p.windows ? 0 : import_retire::parse(s.retire, nullptr, nullptr, retire_dflt).mode;
    // When: at loads on a smaller integrated GPU under Linux (the table's note), elsewhere at any check.
    p.retire_at = import_retire::when_of(s.retire_at, d == Device::kIntegrated && !windows_host ? import_retire::kLoads : import_retire::kAnytime);
    return p;
}

// The log's line for it (after `gpu: memory: `): the device, then each part and what decided it.
inline std::string describe(const Policy& p, const Switches& s) {
    const unsigned long long free_mib = p.free_at_start >> 20;
    char b[640];
    std::string out;
    switch (p.device) {
        case Device::kRoomy:
            if (free_mib)
                std::snprintf(b, sizeof b, "a graphics card with room in its video memory (%llu MiB free at the start)", free_mib);
            else
                std::snprintf(b, sizeof b, "a graphics card with room in its video memory");  // (no device asked: BBHOST_GPU=0)
            break;
        case Device::kSmallVram:
            std::snprintf(b, sizeof b,
                          "a graphics card with small video memory (%llu MiB free at the start, %s): no spare image heap blocks in play",
                          free_mib, given(s.small) ? "BBHOST_SMALL_VRAM" : "under 7680; BBHOST_SMALL_VRAM=0 says otherwise");
            break;
        case Device::kIntegratedRoomy:
            std::snprintf(b, sizeof b, "an integrated GPU with 8 GiB of video memory or more");
            break;
        case Device::kIntegrated:
            std::snprintf(b, sizeof b, "an integrated GPU");
            break;
        case Device::kTight:
            std::snprintf(b, sizeof b, "a GPU taken as one with tight memory (a graphics card by BBHOST_TIGHT_MEMORY=1 alone)");
            break;
    }
    out = b;
    // GX's buffers and their budget.
    const char* by = given(s.buffers) ? " (BBHOST_GXVK_BUFFERS)" : "";
    switch (p.buffers) {
        case gxvk::Buffers::kOn:
        case gxvk::Buffers::kCompare:
            if (p.budget) {
                std::snprintf(b, sizeof b,
                              "; GX's buffers bound by handle%s%s, their copies within a budget of %llu MiB (%s), the least recently bound "
                              "going first",
                              p.buffers == gxvk::Buffers::kCompare ? " and compared with today's path" : "", by,
                              static_cast<unsigned long long>(p.budget >> 20),
                              given(s.budget) ? "BBHOST_GXVK_BUFFERS_BUDGET_MB" : "an eighth of the free memory, 256-512 MiB");
            } else {
                std::snprintf(b, sizeof b, "; GX's buffers bound by handle%s%s%s%s",
                              p.buffers == gxvk::Buffers::kCompare ? " and compared with today's path" : "", by,
                              p.in_place                 ? ", where the game keeps them"
                              : is_integrated(p.device) ? ", from their copies in its video memory"
                              : given(s.in_place)       ? ", from their copies"
                                                        : "",
                              given(s.in_place) ? " (BBHOST_GXVK_IN_PLACE)" : "");
            }
            break;
        case gxvk::Buffers::kOff:
            std::snprintf(b, sizeof b, "; GX's buffers on today's path%s", by[0] ? by : ", read where they are");
            break;
    }
    out += b;
    // The imports.
    const char* imp = given(s.imports_env) ? " (BBHOST_IMPORT_WINDOWS)" : given(s.imports_cfg) ? " (gpu.import_windows)" : "";
    std::snprintf(b, sizeof b, "; the game's memory imported %s%s", p.windows ? "a 16 MB window at a time as the GPU first needs it" : "whole", imp);
    out += b;
    // The upload staging.
    const char* st = given(s.staging_env) ? " (BBHOST_STAGING_RETURN)" : given(s.staging_cfg) ? " (gpu.staging_return)" : "";
    std::snprintf(b, sizeof b, "; the upload staging %s%s%s", p.staging_return ? "given back down to its floor in play" : "kept", st,
                  !p.staging_return && !st[0] && p.device == Device::kSmallVram && p.nvidia
                      ? ", as NVIDIA's driver stalls the frame a staging chunk's free falls in"
                      : "");
    out += b;
    // Idle windows (with window imports).
    if (p.windows) {
        const char* why = given(s.retire) ? " (BBHOST_IMPORT_RETIRE)"
                          : p.retire == import_retire::kOff && p.nvidia && p.windows_host
                              ? ", as NVIDIA's driver under Windows takes 23-57 ms to import a window wanted again, on the command processor"
                              : "";
        std::snprintf(b, sizeof b, "; %s%s",
                      p.retire == import_retire::kOn      ? "a window import a minute without a use let go"
                      : p.retire == import_retire::kCount ? "idle window imports counted, none let go"
                                                          : "every window import kept",
                      why);
        out += b;
        if (p.retire != import_retire::kOff && p.retire_at == import_retire::kLoads) {
            std::snprintf(b, sizeof b, ", at a load (in play only over 85%% of the driver's budget for them, a window every 4 s)%s",
                          given(s.retire_at) ? " (BBHOST_IMPORT_RETIRE_AT)" : "");
            out += b;
        } else if (p.retire != import_retire::kOff && given(s.retire_at)) {
            out += ", at any check (BBHOST_IMPORT_RETIRE_AT)";
        }
    }
    out += " - BBHOST_GXVK_BUFFERS, BBHOST_GXVK_IN_PLACE, BBHOST_GXVK_BUFFERS_BUDGET_MB, BBHOST_IMPORT_WINDOWS, BBHOST_STAGING_RETURN, "
           "BBHOST_IMPORT_RETIRE and BBHOST_IMPORT_RETIRE_AT change a part (docs/running.md)";
    return out;
}

}  // namespace memory_policy
