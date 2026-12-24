// Occlusion queries, the way the console's depth blocks do them.
//
// The hardware has no begin and end: each depth block (DB, eight on a base
// PS4) counts the samples that pass, and an EVENT_WRITE of ZPASS_DONE /
// PIXEL_PIPE_STAT_DUMP makes every DB store its count, bit 63 set, at the
// dump's address + 16 * db. Gnm's occlusion query is a block of eight
// {begin, end} pairs the game zeroes, dumps into before (+0) and after (+8)
// the draw it measures, and reads back: the sum of end - begin is how many
// samples passed. Bloodborne measures its culling proxies that way (GX
// GetData 0x256a2f0) - each window one draw, about 180 of them a frame in a
// dense view - and YEBIS its luminance. Until now every dump wrote a rising
// fake count (gnm_exec.cpp), so every object the game tested was visible and
// it culled nothing: on the same APU, Kyo measured the game at ~51% GPU with
// real counts against ~89% without, and 90 -> 130 fps uncapped in a heavy
// spot, with 86-88% of the tested objects occluded.
//
// Here (the design is Kyo's KyoPS4x counter, #217-#220, done natively):
// - The counted draws. After a dump the next draws get a Vulkan occlusion
//   query each, begun and ended around the draw on the recorder's thread
//   (DrawCall::query_pool), so a query never spans a render pass. 64 of them
//   after a dump to the first half of a 16-byte cell (a Gnm block's begin;
//   BBHOST_OCCLUSION_CAP), one after any other dump (an end, or a block that
//   is not 16-aligned). A draw past those, or one that reached no query (a
//   draw bbhost did not record, a full pool), is "unmeasured": it adds a
//   large count, so a difference spanning it reads visible, never occluded.
// - The dumps. The command processor records the stream as items - query,
//   unmeasured, dump - and the GPU walks them (shaders/occlusion.comp) once
//   the draws have run: query results are copied with their availability,
//   a running total T is kept the way the DBs keep theirs, and each dump
//   leaves its T in a buffer of ours (SlotOcc::held). Once the submission has
//   run, the host writes it over the eight DBs' words with the valid bit into
//   the game's block (land_dump, by label_landing.h), in the stream's order
//   and ahead of the submission's labels, so the counts are there when the
//   game's end-of-pipe fence says the GPU is done. A query's begin clears the
//   block as it lands: no copy on the GPU's timeline for it, which ended the
//   render pass at every begin, so the proxies are drawn in one pass, and the
//   block's memory need not be imported. (Before v0.3.0 the shader could write
//   the counts into guest memory itself.)
//   A query not available when the copy runs reads plainly visible, and its
//   dump is written all the same. AMD's driver resolves none while the
//   window is unfocused or there is none (Kyo #220; a copy that waits for
//   them loses the device, headless), and a dump left unwritten kept its
//   block not ready for good: Bloodborne's GX culling entries stay pending
//   on such a block and it starts no other test, so one alt-tab, or one
//   query late, ended the game's culling until the next start - with it on,
//   slower than off (its occluders still drawn, nothing culled).
// - Precise counts when the device has occlusionQueryPrecise (the game sets
//   PERFECT_ZPASS_COUNTS); without it a nonzero result counts as plainly
//   visible (NVIDIA's unprecise results are 0/1, and one sample read as
//   "culled" was the best explanation of a black world on KyoPS4x, #219).
// - No predication: the game sets no predicate (one it set would be counted
//   as a packet not run, gnm_exec.cpp, and its draws drawn).
//
// - Counted by fragments, where the driver leaves occlusion queries undone.
//   AMD's own driver completes none while the desktop is composited - the
//   game in a window, its window not in front, or a headless run beside other
//   windows (a probe of nothing but a depth target and eight queries: every
//   one unavailable while a browser, a terminal or Explorer is the window in
//   front, and still so after the submission retired; all of them answered
//   while a full-screen game is). A pipeline-statistics query's fragment shader
//   invocations are answered either way, so there a draw that writes nothing -
//   no colour target, depth-tested, no depth write, no stencil: every one of
//   the game's culling proxies - is drawn with the counting stage
//   (shaders/occlusion_count.frag: the depth test first, then one store) in
//   place of its pixel shader, inside such a query: the fragments shaded are
//   the samples that passed. Its pipeline is the draw's own, linked with that
//   stage (render.cpp, count_pipeline_locked). Any other counted draw (YEBIS's
//   luminance) keeps its occlusion query. BBHOST_OCCLUSION_FRAGMENTS=1 / 0:
//   on any driver / never.
//
// DB_COUNT_CONTROL is not honoured: the context registers are not kept for
// token draws, and counting a draw the game left uncounted only makes a
// result more visible. PIXEL_PIPE_STAT_RESET is ignored, as by KyoPS4x.
//
// BBHOST_OCCLUSION=0: the old fake. Counts in the 300-flip report and at
// exit ("occlusion:").

#include "host/gpu_internal.h"
#include "host/label_landing.h"
#include "host/query_block.h"
#include "host/shaders/occlusion.spv.h"
#include "host/shaders/occlusion_count_frag.spv.h"
#include "log.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace gpu {
namespace {

constexpr std::uint32_t kQueries = 4096;  // a recording's queries (one slot's pool)
constexpr std::uint32_t kItems = 16384;   // a recording's items
constexpr std::uint32_t kHeld = 8192;     // a recording's dumps

// An item of the stream the shader walks (shaders/occlusion.comp): x its kind,
// y a query's number or a dump's word of SlotOcc::held.
enum : std::uint32_t { kItemQuery = 0, kItemUnmeasured = 1, kItemDump = 2 };
struct Item {
    std::uint32_t x, y, z, w;
};
// The shader's counters (State::counters).
enum { kGpuWritten, kGpuNotReady, kGpuUnavailable, kGpuCounters = 4 };
struct State {
    std::uint64_t total, acc;
    std::uint32_t bad, pad;
    std::uint32_t counters[kGpuCounters];
};
struct Push {
    std::uint64_t items, results, state, held;
    std::uint32_t count, flags;
};
static_assert(sizeof(Push) == 40 && sizeof(State) == 40, "the shader's push-constant block and its state");

const bool g_wanted = [] {
    const char* e = std::getenv("BBHOST_OCCLUSION");
    return !(e && e[0] == '0');
}();
// Queries after a block's begin dump: Bloodborne's windows are one draw.
const std::uint32_t g_cap = [] {
    const char* e = std::getenv("BBHOST_OCCLUSION_CAP");
    const long v = e && *e ? std::strtol(e, nullptr, 10) : 64;
    return static_cast<std::uint32_t>(v < 1 ? 1 : v > 1024 ? 1024 : v);
}();

// BBHOST_OCCLUSION_WAIT=1 (a diagnostic): the copy of the results waits on
// the GPU for each query. Off, a query not yet available when the copy runs
// reads visible; on, a query a driver never resolves hangs the GPU (AMD's,
// headless: the device was lost within 20 dumps, 2026-10-14).
const bool g_wait = [] {
    const char* e = std::getenv("BBHOST_OCCLUSION_WAIT");
    return e && e[0] == '1';
}();

// BBHOST_OCCLUSION_FRAGMENTS: 1 counts by fragments on any driver, 0 never;
// unset, on AMD's own driver (decided at device creation: g_fragments).
const int g_fragments_wanted = [] {
    const char* e = std::getenv("BBHOST_OCCLUSION_FRAGMENTS");
    return e && *e ? (e[0] == '0' ? 0 : 1) : -1;
}();

bool g_on = false;  // decided at device creation
bool g_precise = false;
bool g_fragments = false;  // the proxies are counted by fragments (a pipeline-statistics query)
VkShaderModule g_count_module = VK_NULL_HANDLE;  // shaders/occlusion_count.frag
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipeline g_pipeline = VK_NULL_HANDLE;
DevBuffer g_state;  // State, host-visible: the report reads its counters
// g_fragments: the word every fragment of the counting stage writes and nothing
// reads (shaders/occlusion_count.frag), in the GPU's own memory. Not a word of
// State: that lies in cached host memory, and a discrete GPU would write it
// across the bus for each fragment of each proxy.
DevBuffer g_sink;

// Per command-buffer slot: its queries, its items and where their results go.
struct SlotOcc {
    VkQueryPool pool = VK_NULL_HANDLE;
    VkQueryPool frag_pool = VK_NULL_HANDLE;           // g_fragments: fragment shader invocations; its results follow the pool's
    DevBuffer items, results;
    DevBuffer held;                                    // each dump's T, in the order made (host-cached)
    std::vector<label_landing::Applied> lands;         // and where each goes, handed over at the submission
    std::uint32_t queries = 0, nitems = 0;            // used by this recording
    std::uint32_t queries_done = 0, items_done = 0;   // resolved so far
    std::uint32_t to_reset = kQueries;                 // reset at the next recording's start (all, the first time)
    std::uint32_t frag_queries = 0, frag_done = 0, frag_to_reset = kQueries;  // the same, frag_pool's
    bool ready = false;                                // this recording reset its queries
};
SlotOcc g_occ[kSlots];

// The interval since the last dump (under g.mu).
struct Interval {
    bool open = false;
    bool unmeasured = false;  // a counted draw in it got no query
    std::uint32_t cap = 0, queries = 0;
    std::uint64_t issued_at = 0;   // g_issued at the dump
    std::uint64_t measured = 0;    // draws that got a query
    std::uint64_t last_draw = 0;
};
Interval g_iv;
// Draws entering host_gpu_draw, and the one being drawn: a draw that never
// reached a query (failed, skipped, turned into a clear) is told apart from
// one that did by these.
std::atomic<std::uint64_t> g_issued{0};
thread_local std::uint64_t t_draw = 0;


struct Counts {
    std::uint64_t dumps = 0, fake = 0, lost = 0, queries = 0, by_fragments = 0, unmeasured = 0, unmeasured_intervals = 0, resolves = 0;
    std::uint64_t visible = 0, occluded = 0;  // the blocks' pairs, as they landed
    std::uint32_t gpu[kGpuCounters] = {};
};
Counts g_counts;

// The host's landings of the counts (label_landing.h), on its thread or a
// waiting one's.
std::atomic<std::uint64_t> g_land_begins{0}, g_land_others{0}, g_land_visible{0}, g_land_occluded{0}, g_land_unpaired{0};

// How a dump lands (label_landing::Applied::arg).
enum : std::uint32_t { kLandBegin = 1, kLandEnd = 2 };

// A dump's T into the game's block. A begin clears the block's ends too: the
// game cleared the block when it began the query, before an older count still
// on its way there could land.
void land_dump(std::uint64_t va, const void* src, std::uint32_t how) {
    std::uint64_t total = 0;
    std::memcpy(&total, src, sizeof(total));
    auto* const w = reinterpret_cast<std::uint64_t*>(static_cast<std::uintptr_t>(va));
    query_block::store(w, total, how & kLandBegin);
    if (!(how & kLandEnd)) {
        ++((how & kLandBegin) ? g_land_begins : g_land_others);
        return;
    }
    // An end: how the pair reads, for the report.
    std::uint64_t passed = 0;
    ++(!query_block::samples(w - 1, &passed) ? g_land_unpaired : passed ? g_land_visible : g_land_occluded);
}

void push_item(SlotOcc& so, std::uint32_t kind, std::uint32_t y = 0) {
    static_cast<Item*>(so.items.map)[so.nitems++] = Item{kind, y, 0, 0};
}

bool make_pipeline_locked() {
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_occlusion_spv);
    smi.pCode = k_occlusion_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    bool ok = vkCreatePipelineLayout(g.device, &pli, nullptr, &g_layout) == VK_SUCCESS;
    if (ok) {
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = g_layout;
        ok = vkCreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &ci, nullptr, &g_pipeline) == VK_SUCCESS;
    }
    vkDestroyShaderModule(g.device, module, nullptr);
    return ok;
}

// The items recorded since the last resolve, walked on the GPU now: the
// render pass ends, the queries' results are copied out, the shader runs.
// At a submission's end.
void resolve_locked() {
    SlotOcc& so = g_occ[g.slot];
    if (!so.ready || so.items_done == so.nitems) return;
    transfer_flush_locked();
    render_end_pass_locked();
    // Ops of the command stream (recorder.cpp): the recorder replays them
    // after the draws whose queries they read; without it, in place.
    // The draws (their queries end with them) before the copy and the shader.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    if (so.queries > so.queries_done) {
        // With availability and without waiting: a query AMD never resolves
        // must not hang the GPU; its dump reads visible.
        rec().copy_query_results(so.pool, so.queries_done, so.queries - so.queries_done, so.results.buffer, 16ull * so.queries_done, 16,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | (g_wait ? VK_QUERY_RESULT_WAIT_BIT : 0));
    }
    if (so.frag_queries > so.frag_done) {  // counted by fragments: after the occlusion pool's kQueries results
        rec().copy_query_results(so.frag_pool, so.frag_done, so.frag_queries - so.frag_done, so.results.buffer, 16ull * (kQueries + so.frag_done), 16,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | (g_wait ? VK_QUERY_RESULT_WAIT_BIT : 0));
    }
    if (so.queries > so.queries_done || so.frag_queries > so.frag_done) {
        VkMemoryBarrier cb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        cb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        cb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cb, 0, nullptr, 0, nullptr);
    }
    const Push push{so.items.address + 16ull * so.items_done, so.results.address, g_state.address, so.held.address, so.nitems - so.items_done,
                    g_precise ? 0u : 1u};
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_pipeline);
    rec().push_constants(g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    rec().dispatch(1, 1, 1);
    // The counts and the running total in memory before anything after them -
    // the host's landing, the next resolve.
    VkMemoryBarrier ab{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ab.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    ab.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &ab, 0,
                           nullptr, 0, nullptr);
    so.items_done = so.nitems;
    so.queries_done = so.queries;
    so.frag_done = so.frag_queries;
    ++g_counts.resolves;
}

}  // namespace

bool occlusion_on() { return g_on; }

bool occlusion_by_fragments() { return g_on && g_fragments; }

VkShaderModule occlusion_count_stage(std::uint32_t sink[2]) {
    sink[0] = static_cast<std::uint32_t>(g_sink.address);
    sink[1] = static_cast<std::uint32_t>(g_sink.address >> 32);
    return g_count_module;
}

void occlusion_device_features(VkPhysicalDeviceFeatures& enable) {
    if (!g_wanted) {
        host_log("occlusion: off (BBHOST_OCCLUSION=0): every query the game makes reads visible, and nothing is culled by it");
        return;
    }
    if (glitch_on()) {
        host_log("occlusion: off while the glitch hunt has a query around every draw (BBHOST_GLITCH)");
        return;
    }
    VkPhysicalDeviceFeatures sup{};
    vkGetPhysicalDeviceFeatures(g.phys, &sup);
    g_precise = sup.occlusionQueryPrecise == VK_TRUE;
    if (g_precise) enable.occlusionQueryPrecise = VK_TRUE;
    {
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &drv;
        vkGetPhysicalDeviceProperties2(g.phys, &p2);
        const bool wanted = g_fragments_wanted < 0 ? drv.driverID == VK_DRIVER_ID_AMD_PROPRIETARY : g_fragments_wanted != 0;
        g_fragments = wanted && sup.pipelineStatisticsQuery == VK_TRUE;
        if (g_fragments) enable.pipelineStatisticsQuery = VK_TRUE;
    }
    g_on = true;
}

void occlusion_device_ready_locked() {
    if (!g_on) return;
    g_on = false;
    const char* failed = nullptr;
    if (!make_pipeline_locked()) failed = "its compute pipeline";
    MemOwner own_mem("occlusion queries");
    if (!failed && !create_dev_buffer(g_state, sizeof(State), true, true)) failed = "its state buffer";
    if (!failed) std::memset(g_state.map, 0, sizeof(State));
    for (int k = 0; !failed && k < g.slot_count; ++k) {
        SlotOcc& so = g_occ[k];
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_OCCLUSION;
        qci.queryCount = kQueries;
        VkQueryPoolCreateInfo fci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        fci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        fci.queryCount = kQueries;
        fci.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
        if (vkCreateQueryPool(g.device, &qci, nullptr, &so.pool) != VK_SUCCESS) failed = "a query pool";
        else if (g_fragments && vkCreateQueryPool(g.device, &fci, nullptr, &so.frag_pool) != VK_SUCCESS) failed = "a fragment-count query pool";
        else if (!create_dev_buffer(so.items, 16ull * kItems, true)) failed = "an item buffer";
        else if (!create_dev_buffer(so.results, 16ull * 2 * kQueries, false)) failed = "a result buffer";
        else if (!create_dev_buffer(so.held, 8ull * kHeld, true, true)) failed = "a buffer for the counts the host writes";
    }
    if (!failed && g_fragments) {
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizeof(k_occlusion_count_frag_spv);
        smi.pCode = k_occlusion_count_frag_spv;
        if (vkCreateShaderModule(g.device, &smi, nullptr, &g_count_module) != VK_SUCCESS) failed = "the counting stage";
        else if (!create_dev_buffer(g_sink, 16, false)) failed = "the counting stage's word";
    }
    if (failed) {
        host_log("occlusion: off - %s could not be made; every query reads visible, as before", failed);
        return;
    }
    g_on = true;
    host_log("occlusion: real sample counts - a query on each of the %u draws after a block's first dump (1 after any other), "
             "written into guest memory by the host once their submission has run, ahead of its labels%s; %s; %s "
             "(BBHOST_OCCLUSION=0: the old always-visible fake)",
             g_cap,
             g_wait ? " (the copy waits for every query: BBHOST_OCCLUSION_WAIT=1)" : "", g_precise ? "precise" : "not precise (the device has no occlusionQueryPrecise: a nonzero count reads plainly visible)",
             g_fragments ? "a draw that writes nothing (the culling proxies) counted by its fragments, a pipeline-statistics query - this driver leaves "
                           "occlusion queries undone while the desktop is composited (BBHOST_OCCLUSION_FRAGMENTS=0: occlusion queries alone)"
                         : "every counted draw an occlusion query (BBHOST_OCCLUSION_FRAGMENTS=1: the culling proxies by their fragments)");
}

void occlusion_begin_recording_locked() {
    if (!g_on) return;
    SlotOcc& so = g_occ[g.slot];
    // The queries the slot's last recording used; its submission has retired.
    if (so.to_reset) rec().reset_query_pool(so.pool, 0, so.to_reset);
    if (so.frag_pool && so.frag_to_reset) rec().reset_query_pool(so.frag_pool, 0, so.frag_to_reset);
    so.to_reset = so.frag_to_reset = 0;
    so.queries = so.nitems = so.queries_done = so.items_done = so.frag_queries = so.frag_done = 0;
    so.lands.clear();
    so.ready = true;
}

bool occlusion_draw_plain() {
    if (!g_on || !g_iv.open) return true;
    // A draw that would take no query (the interval's queries spent, the pool full) leaves its interval unmeasured
    // (occlusion_draw_locked); left undrawn, it does the same - issued and never measured (the dump's check). One that
    // would take a query adds its count, which a draw left undrawn cannot.
    const SlotOcc& so = g_occ[g.slot];
    return !so.ready || g_iv.queries >= g_iv.cap || so.queries >= kQueries || so.frag_queries >= kQueries || so.nitems + 64 > kItems;
}

// A run's parts commit no draw that takes a query: the interval since the
// last dump has given out its cap of them (or has no room), so every draw left
// in it is unmeasured - which the join notes for them all.
bool occlusion_run_ok() {
    if (!g_on || !g_iv.open) return true;
    const SlotOcc& so = g_occ[g.slot];
    return !so.ready || g_iv.queries >= g_iv.cap || so.queries >= kQueries || so.frag_queries >= kQueries || so.nitems + 64 > kItems;
}

void occlusion_run_issued(std::uint64_t n) {
    if (!g_on || !n) return;
    g_issued.fetch_add(n, std::memory_order_relaxed);
    if (g_iv.open) {
        g_iv.unmeasured = true;
        g_counts.unmeasured += n;
    }
}

void occlusion_draw_entry() {
    if (g_on) t_draw = g_issued.fetch_add(1, std::memory_order_relaxed) + 1;
}

bool occlusion_draw_counted() {
    if (!g_on || !g_iv.open || run_part() || (t_run_draw && t_run_draw->list)) return false;
    const SlotOcc& so = g_occ[g.slot];
    return so.ready && g_iv.queries < g_iv.cap && so.queries < kQueries && so.frag_queries < kQueries && so.nitems + 64 <= kItems;
}

void occlusion_draw_locked(DrawCall& call, VkPipeline count, VkPipeline restore) {
    if (!g_on) return;
    // Stage 4b.1b's list mode: no query - its splice is made only where a draw
    // takes none (occlusion_draw_plain), as issued there.
    if (t_run_draw && t_run_draw->list) return;
    // A run part's draw (BBHOST_RUN_COMMIT): forked only where no draw takes a
    // query (occlusion_run_ok), and noted unmeasured at the join.
    if (!g_iv.open || run_part()) return;
    SlotOcc& so = g_occ[g.slot];
    // Room is left for the dumps: a full item buffer must not lose one.
    if (!so.ready || g_iv.queries >= g_iv.cap || so.queries >= kQueries || so.frag_queries >= kQueries || so.nitems + 64 > kItems) {
        g_iv.unmeasured = true;
        ++g_counts.unmeasured;
        return;
    }
    if (count && so.frag_pool) {
        // Counted by fragments: the draw with `count` bound, the draw's pipeline with the counting stage.
        call.query_pool = so.frag_pool;
        call.query = so.frag_queries++;
        call.query_flags = 0;
        call.query_pipeline = count;
        call.query_restore = restore;
        so.frag_to_reset = so.frag_queries;
        push_item(so, kItemQuery, kQueries + call.query);
        ++g_counts.by_fragments;
    } else {
        call.query_pool = so.pool;
        call.query = so.queries++;
        call.query_flags = g_precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
        so.to_reset = so.queries;
        push_item(so, kItemQuery, call.query);
    }
    ++g_iv.queries;
    ++g_counts.queries;
    if (t_draw != g_iv.last_draw) {
        g_iv.last_draw = t_draw;
        ++g_iv.measured;
    }
}

void occlusion_submit_locked() {
    if (!g_on) return;
    resolve_locked();
    SlotOcc& so = g_occ[g.slot];
    // Its counts go into the game's blocks once it has run, ahead of its labels (handed over after this).
    if (!so.lands.empty()) label_landing::add_applied(g.flushes, so.lands.data(), so.lands.size(), &land_dump);
    so.lands.clear();
    so.ready = false;  // until the slot's next recording resets its queries
}

std::string occlusion_report(bool totals) {
    static Counts last;
    Counts now = g_counts;
    if (g_state.map) {
        State st;
        std::memcpy(&st, g_state.map, sizeof(st));  // the GPU's, as far as it has got
        std::memcpy(now.gpu, st.counters, sizeof(now.gpu));
    }
    now.visible = g_land_visible.load(std::memory_order_relaxed);
    now.occluded = g_land_occluded.load(std::memory_order_relaxed);
    const Counts& base = totals ? Counts{} : last;
    const auto d = [&](std::uint64_t Counts::*m) { return static_cast<unsigned long long>(now.*m - base.*m); };
    const auto dg = [&](int k) { return static_cast<unsigned long long>(now.gpu[k] - base.gpu[k]); };
    const unsigned long long visible = d(&Counts::visible), occluded = d(&Counts::occluded);
    char buf[1400];
    int n = std::snprintf(buf, sizeof(buf),
                  "occlusion%s: %llu dumps (%llu fake: not mapped; %llu lost), %llu queries (%llu counted by fragments), %llu unmeasured draws (%llu intervals read visible), %llu resolves; "
                  "on the GPU %llu dumps written, %llu of them read visible for a query not available (%llu queries), pairs %llu "
                  "visible / %llu occluded (%.1f%% occluded)",
                  totals ? " totals" : "", d(&Counts::dumps), d(&Counts::fake), d(&Counts::lost), d(&Counts::queries), d(&Counts::by_fragments),
                  d(&Counts::unmeasured), d(&Counts::unmeasured_intervals), d(&Counts::resolves), dg(kGpuWritten), dg(kGpuNotReady),
                  dg(kGpuUnavailable), visible, occluded, visible + occluded ? 100.0 * static_cast<double>(occluded) / static_cast<double>(visible + occluded) : 0.0);
    if (totals && n > 0 && n < static_cast<int>(sizeof(buf))) {
        const auto v = [](const std::atomic<std::uint64_t>& a) { return static_cast<unsigned long long>(a.load(std::memory_order_relaxed)); };
        std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                      "; written into the blocks by the host: %llu begins, %llu ends, %llu others (%llu ends found no begin in their block)",
                      v(g_land_begins), v(g_land_visible) + v(g_land_occluded) + v(g_land_unpaired), v(g_land_others), v(g_land_unpaired));
    }
    if (!totals) last = now;
    return buf;
}

}  // namespace gpu

using namespace gpu;

bool host_gpu_zpass_dump(std::uint64_t va, bool begins_block) {
    if (!g_on) return false;
    std::lock_guard<GpuMutex> lock(g.mu);
    if (!g.ok || (va & 7)) return false;
    const ImportSite site("an occlusion dump");
    // What it writes: every other word of the block, a query's begin all of it.
    const std::uint64_t bytes = begins_block ? query_block::kBytes : query_block::kDumpBytes;
    // The game reads the block on the CPU (GetData): never a GX twin's copy
    // (BBHOST_GX_TWINS) - one over it is copied back and let go first.
    if (twins_on()) twins_keep_in_guest_locked(va, bytes);
    if (!hle_kernel_va_mapped(va, bytes)) {  // the caller's fake
        if (g_counts.fake++ < 4)
            host_log("occlusion: a dump to 0x%llx is not in mapped memory; it gets the old fake count", static_cast<unsigned long long>(va));
        return false;
    }
    begin_recording_locked();
    SlotOcc& so = g_occ[g.slot];
    if (!so.ready) return false;
    const std::uint64_t issued = g_issued.load(std::memory_order_relaxed);
    // Every draw since the last dump measured? Otherwise the interval reads visible.
    const bool unmeasured = !g_iv.open || g_iv.unmeasured || issued - g_iv.issued_at != g_iv.measured;
    if (so.nitems + 2 > kItems || so.lands.size() >= kHeld) {
        ++g_counts.lost;  // not written: the block stays not ready
    } else {
        if (unmeasured) {
            push_item(so, kItemUnmeasured);
            ++g_counts.unmeasured_intervals;
        }
        const std::uint32_t held = static_cast<std::uint32_t>(so.lands.size());  // its word of so.held
        const std::uint32_t how = begins_block ? static_cast<std::uint32_t>(kLandBegin) : (va & 15) == 8 ? static_cast<std::uint32_t>(kLandEnd) : 0u;
        so.lands.push_back({va, static_cast<const std::uint64_t*>(so.held.map) + held, static_cast<std::uint32_t>(bytes), how});
        push_item(so, kItemDump, held);
        // Lands behind the submission, as a label does: a write still to come for whoever reads the memory in place, takes
        // a copy of it or gives it back.
        shadow_written_locked(va, bytes, true);
        ++g_counts.dumps;
    }
    g_iv.open = true;
    g_iv.unmeasured = false;
    g_iv.cap = (va & 15) == 0 ? g_cap : 1;
    g_iv.queries = 0;
    g_iv.issued_at = issued;
    g_iv.measured = 0;
    g_iv.last_draw = t_draw;
    return true;
}

std::string host_gpu_occlusion_report() {
    if (!g_on) return {};
    std::lock_guard<GpuMutex> lock(g.mu);
    return occlusion_report(false);
}
