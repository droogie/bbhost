// The command stream: draws, and with BBHOST_STREAM_SUBMIT the command
// buffers themselves, recorded on their own thread (BBHOST_RECORDER, on
// unless 0).
//
// Of each draw's ~11 us on the command processor, ~2.5 went to the driver:
// vkUpdateDescriptorSets, then the binds, dynamic state and draw call. A draw
// puts those in a packet, and a recorder thread (bb-record) replays them into
// the command buffer in order while the command processor resolves the next
// draw. The packets travel in one ordered stream of blocks; a block is an
// arena of typed op records (host/stream_ops.h) - a draw's packet is one op,
// kDrawState, and every other command the stream carries is an op of its own:
// barriers, fills, copies, query resets, timestamps, dispatches, and the
// command buffer's begin and its end-and-submit.
//
// With BBHOST_STREAM_SUBMIT (on unless 0, or with the recorder off) bb-record
// owns the command pool's buffers: it begins each one (kBegin), records into
// it, ends it and hands the submission to bb-submit (kEndSubmit). The submit
// path's barriers, fills and copies are ops, so a submission no longer
// waits for the recorder to finish the draws before it, and the command
// processor makes no driver call for it at all. The presenter's blit goes
// into the stream too (kForeignSubmit), behind the frame it shows. Anything
// still recorded in place takes the command buffer through g_cmd(), which
// publishes what is open and waits for the recorder to replay every block
// published so far: one ordered stream of commands, whichever thread
// records them. BBHOST_STREAM_SUBMIT=0: the command processor begins, ends
// and submits, and every op is recorded in place, as before the stream.
//
// Only the thread holding g.mu appends, publishes or drains. The recorder
// takes no lock: it owns the command buffer between a publish and the drain
// that follows. The descriptor sets it writes belong to the packet or op
// (vkUpdateDescriptorSets needs only the set synchronised, not its pool, so
// the command processor keeps allocating). The buffer shadow's copies go to
// a command buffer of their own pool, ended on the command processor.
//
// Write combining. AMD's Windows driver records into
// write-combined memory, and x86 orders a core's write-combining buffers
// against later stores only with a fence or a locked instruction. So every
// hand-over fences on the writing core: the recorder after each block it
// replays (R1); the producer before it publishes (R2: the command processor's
// writes to host-visible memory the GPU reads after a submission the
// recorder makes, and the presenter's own command buffer;
// BBHOST_STREAM_FENCE=kick fences only at the submissions and after an
// in-place section); the producer before its first publish after it
// recorded in place (R3); and the recorder again before a command buffer goes
// to bb-submit (R4).

#include "host/front_compare.h"
#include "host/gpu_internal.h"
#include "core/profile.h"
#include "host/gpu_markers.h"
#include "host/gxvk_lists.h"
#include "host/list_hold.h"
#include "host/list_resolve.h"
#include "host/recorder_rest.h"
#include "host/stream_ops.h"
#include "host/stream_words.h"

#include <algorithm>
#include "core/futex.h"
#include "core/host_clock.h"
#include "core/portable.h"

#include "log.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#if defined(__x86_64__)
#include <immintrin.h>
#include <cpuid.h>
#include <x86intrin.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace gpu {

const char* stream::op_name(stream::Op op) {
    static const char* const names[] = {"begin",          "end+submit",   "foreign submit", "draw",       "barrier",       "transfer barrier",
                                        "copy order",     "end rendering",  "begin rendering", "fill",     "copy",
                                        "copy to image",  "copy to buffer", "clear",        "reset queries", "begin query", "end query",
                                        "copy queries",   "timestamp",    "bind pipeline",  "bind sets",     "push constants", "update sets",
                                        "dispatch",       "clear depth",  "copy image",     "dispatch indirect", "marker",
                                        "push buffers",   "list draw",    "list run",       "update buffer",
                                        "marker window",  "held draw",    "host draw",      "cut"};
    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<std::size_t>(stream::Op::kCount), "a name for every op");
    const auto k = static_cast<std::size_t>(op);
    return k < static_cast<std::size_t>(stream::Op::kCount) ? names[k] : "?";
}

StreamStats g_stream_stats;

namespace {

using stream::Op;

// The recorder's driver calls and its waits for the submission thread, for
// the slow-call registry (host/slow_calls.h).
constexpr slow_calls::Site kBeginSite{slow_calls::kBeginCommands, "the recorder's"};
constexpr slow_calls::Site kEndSite{slow_calls::kEndCommands, "the recorder's"};
constexpr slow_calls::Site kSubmittedSite{slow_calls::kSubmitted, "a submission"};

inline void cpu_relax() {
#if defined(__x86_64__)
    _mm_pause();
#endif
}

// The recorder's wait for the next block, between a burst's draws: on a CPU
// that has one, a monitored wait on g_published's line (AMD's MONITORX/MWAITX,
// Intel's UMONITOR/UMWAIT, both unprivileged) instead of a loop of pauses. The
// core idles in it - its power to the rest of the package (an integrated GPU's
// share above all) and the whole core to its other hardware thread - and wakes
// at the command processor's store to the line, as soon as the loop would see
// it, with no system call on either side. Windows still counts the time as the
// thread's (it is not descheduled): the thread meter's figure is not its cost.
// BBHOST_RECORDER_MWAIT=0: the loop of pauses.
enum class LineWait { kPause, kMwaitx, kUmwait };
const LineWait g_line_wait = [] {
    const char* e = std::getenv("BBHOST_RECORDER_MWAIT");
    if (e && e[0] == '0') return LineWait::kPause;
#if defined(__x86_64__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(0x80000001u, &a, &b, &c, &d) && (c & (1u << 29))) return LineWait::kMwaitx;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 5))) return LineWait::kUmwait;
#endif
    return LineWait::kPause;
}();
const char* line_wait_name() {
    switch (g_line_wait) {
    case LineWait::kMwaitx: return "MWAITX";
    case LineWait::kUmwait: return "UMWAIT";
    default: return "pauses";
    }
}
#if defined(__x86_64__)
// One wait: until `word` is written or about `tsc` time-stamp ticks pass (a
// spurious wake is fine: the caller reads the word again). Armed before the
// word is read, so a store between the read and the wait still ends it.
__attribute__((target("mwaitx"))) inline void mwaitx_line(const std::atomic<std::uint64_t>& word, std::uint64_t seen, std::uint32_t tsc) {
    _mm_monitorx(const_cast<std::atomic<std::uint64_t>*>(&word), 0, 0);
    if (word.load(std::memory_order_acquire) != seen) return;
    _mm_mwaitx(0x2, 0, tsc);  // ECX bit 1: the timer in EBX; EAX 0: C1
}
__attribute__((target("waitpkg"))) inline void umwait_line(const std::atomic<std::uint64_t>& word, std::uint64_t seen, std::uint32_t tsc) {
    _umonitor(const_cast<std::atomic<std::uint64_t>*>(&word));
    if (word.load(std::memory_order_acquire) != seen) return;
    _umwait(1, __rdtsc() + tsc);  // 1: C0.1, the faster wake
}
#endif
// The pauses' worth in nanoseconds of the spin budgets (BBHOST_RECORDER_SPIN
// counts pauses), measured once: a monitored wait spends the same time.
double pause_ns() {
    static const double ns = [] {
        const std::uint64_t t0 = host_clock_monotonic_ns();
        for (int i = 0; i < 4000; ++i) cpu_relax();
        return std::max(1.0, static_cast<double>(host_clock_monotonic_ns() - t0) / 4000.0);
    }();
    return ns;
}
#if defined(__x86_64__)
// The time-stamp counter's ticks a nanosecond, measured once against the clock over 2 ms.
double tsc_per_ns() {
    static const double r = [] {
        const std::uint64_t n0 = host_clock_monotonic_ns(), c0 = __rdtsc();
        while (host_clock_monotonic_ns() - n0 < 2'000'000) cpu_relax();
        const std::uint64_t n1 = host_clock_monotonic_ns(), c1 = __rdtsc();
        return std::max(0.1, static_cast<double>(c1 - c0) / static_cast<double>(n1 - n0));
    }();
    return r;
}
#endif
// Waits up to `pauses` pauses' worth for `word` to leave `seen`; its value then.
std::uint64_t wait_line(const std::atomic<std::uint64_t>& word, std::uint64_t seen, int pauses) {
    std::uint64_t v = word.load(std::memory_order_acquire);
    if (g_line_wait == LineWait::kPause) {
        for (int i = 0; i < pauses && v == seen; ++i) {
            cpu_relax();
            v = word.load(std::memory_order_acquire);
        }
        return v;
    }
#if defined(__x86_64__)
    // The budget in time-stamp ticks, each slice the rest of it at most (10 us at most): a slice past the budget
    // would keep a resting recorder (100 pauses, about a microsecond) awake ten times as long - its CPU at a 60
    // cap went from 12% of a core to 21-26% with fixed 10 us slices.
    const std::uint64_t budget = static_cast<std::uint64_t>(pause_ns() * pauses * tsc_per_ns());
    const std::uint64_t t0 = __rdtsc();
    while (v == seen) {
        const std::uint64_t spent = __rdtsc() - t0;
        if (spent >= budget) break;
        const auto slice = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget - spent, 40000));
        if (g_line_wait == LineWait::kMwaitx) mwaitx_line(word, seen, slice);
        else umwait_line(word, seen, slice);
        v = word.load(std::memory_order_acquire);
    }
#endif
    return v;
}

struct alignas(64) DrawPacket {  // a line of its own: the recorder reads the one before
    std::uint64_t number = 0;  // its place in the packet ring's sequence
    // Descriptor writes, applied first and in order. Each write's info
    // pointer is an index into buffers / images until the replay.
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> buffers;
    std::vector<VkDescriptorImageInfo> images;
    std::vector<std::int32_t> write_buffer, write_image;  // first info of each write, or -1
    // take_sets: a draw's writes, their pointers already final.
    std::vector<VkWriteDescriptorSet> taken_writes;
    std::vector<VkDescriptorImageInfo> taken_images;
    std::vector<VkDescriptorBufferInfo> taken_buffers;
    VkDescriptorBufferInfo extra[2] = {};

    VkPipeline pipeline = VK_NULL_HANDLE;  // null: keep the bound one
    bool raster_discard = false;           // the pipeline's dynamic rasterizer discard, set on after the bind
    bool library = false;
    DrawLibraryState lib{};
    bool has_depth_bounds = false;
    bool bind_sets = false;
    bool bindless = false;  // set 3, the global views and samplers, too
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet sets[2] = {};
    std::uint32_t dynamic_count = 0, dynamic[2] = {};
    // A set of the pipeline's own past the shared ones (bind_stage_set),
    // bound after them: a native hull pipeline's LS and hull resources.
    bool stage_set_bound = false;
    std::uint32_t stage_set_index = 0;
    VkPipelineLayout stage_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet stage_set = VK_NULL_HANDLE;
    std::uint32_t stage_set_dynamic_count = 0, stage_set_dynamic[2] = {};
    std::uint32_t pushes = 0;  // constant buffers pushed into set 2 after the binds: binding and range
    std::uint32_t push_uniform = 0;  // bit k: push k a uniform buffer (DrawCmds::push_buffers)
    std::uint32_t push_binding[2 * gcn::kMaxBuffers];
    VkDescriptorBufferInfo push_infos[2 * gcn::kMaxBuffers];
    bool viewport = false, scissor = false, bounds = false, stencil = false, blend = false;
    VkViewport vp{};
    VkRect2D sc{};
    float depth_bounds[2] = {};
    std::uint32_t stencil_words[6] = {};
    float blend_const[4] = {};
    bool index = false;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VkDeviceSize index_offset = 0;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    std::uint32_t vertex_buffers = 0;
    VkBuffer vb[kMaxVertexBindings] = {};
    VkDeviceSize vb_offset[kMaxVertexBindings] = {};
    bool vb_strides = false;  // the bindings' strides are dynamic (render.cpp GfxPipeline::dynamic_stride)
    VkDeviceSize vb_stride[kMaxVertexBindings] = {};
    DrawCall call{};
    bool draw = false;
    std::vector<mesh_runs::Range> ranges;  // the call's (DrawCall::ranges)
    // Native+: the draw again with this pipeline, then second_restore bound back (DrawCmds::second_draw).
    VkPipeline second = VK_NULL_HANDLE, second_restore = VK_NULL_HANDLE;
    // AMD's buffer markers just before the draw, on a start after a lost
    // device (gpu_write_markers): here, so such a start still records its
    // draws on the recorder.
    bool marker = false;
    std::uint32_t marker_value = 0;
    // What it does to a pass whose walls go first, and its own of them (DrawCmds::front).
    bool fronted = false;
    DrawFront front{};
    std::vector<mesh_runs::Range> front_ranges;  // DrawFront::ranges
    // Pass changes, replayed after the descriptor writes and before the binds.
    bool end_pass = false, begin_pass = false;
    bool end_pass_barrier = true;  // the end's barrier with it
    // A transfer batch, between the pass end and the pass begin: the barrier
    // into the transfer stage, buffer copies, the barrier out of it.
    bool xfer_begin = false, xfer_end = false;
    // A copy-version batch is ~25 copies; past this many the rest are
    // ops of the stream (or, without it, recorded in place).
    static constexpr std::uint32_t kCopies = 32;
    std::uint32_t ncopies = 0;
    std::uint32_t copy_orders = 0;  // bit k: the copies before copy k finish first (copy_order)
    VkBuffer copy_src[kCopies] = {}, copy_dst[kCopies] = {};
    VkBufferCopy copies[kCopies] = {};
    // Region copies (textures.cpp rt_copied_view), after the transfer batch:
    // a draw binds up to a few of a glare pyramid's levels.
    static constexpr std::uint32_t kRegionCopies = 4;
    std::uint32_t nregions = 0;
    struct RegionCopy {
        VkImage src, dst;
        std::uint32_t width, height;
        bool dst_initialised;
    } regions[kRegionCopies] = {};
    VkRenderingInfo rendering{};
    VkRenderingAttachmentInfo colors[8]{}, depth_att{}, stencil_att{};
    bool has_depth = false, has_stencil = false;

    void reset() {
        taken_writes.clear();
        writes.clear();
        buffers.clear();
        images.clear();
        write_buffer.clear();
        write_image.clear();
        pipeline = VK_NULL_HANDLE;
        raster_discard = false;
        library = bind_sets = viewport = scissor = bounds = stencil = blend = index = draw = marker = fronted = false;
        second = second_restore = VK_NULL_HANDLE;
        stage_set_bound = false;
        end_pass = begin_pass = false;
        end_pass_barrier = true;
        xfer_begin = xfer_end = false;
        ncopies = 0;
        copy_orders = 0;
        nregions = 0;
        pushes = 0;
        vertex_buffers = 0;
        vb_strides = false;
        // (There are 16 thousand list packets: each keeps room for a short list, a long one's goes back.)
        if (ranges.capacity() > 32) std::vector<mesh_runs::Range>().swap(ranges);
        if (front_ranges.capacity() > 32) std::vector<mesh_runs::Range>().swap(front_ranges);
    }
};

// The lines of a packet every draw writes - its header and vectors, the
// binds, the pushed constant buffers' first entries, the dynamic state, the
// geometry and the call - asked for with the intent to write them, for the
// draw after the one taking a packet now. The ring comes round every 1,024
// draws, so a packet's lines were last the recorder's and are long cold:
// written field by field they cost a read for ownership each, in turn, on
// the command processor. BBHOST_PACKET_PREFETCH=0: not asked for.
const bool g_packet_prefetch = [] {
    const char* e = std::getenv("BBHOST_PACKET_PREFETCH");
    return !(e && e[0] == '0');
}();
inline void prefetchw_line(const void* p) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    asm volatile("prefetchw %0" : : "m"(*static_cast<const char*>(p)));
#else
    (void)p;
#endif
}
void prefetch_packet_for_write(const DrawPacket& p) {
    if (!g_packet_prefetch) return;
    const auto* b = reinterpret_cast<const char*>(&p);
    const auto line = [](const void* at) { prefetchw_line(at); };
    // The header, the vectors, the binds and sets, up to the pushes' bindings.
    for (const char* at = b; at < reinterpret_cast<const char*>(&p.push_binding[0]) + 64; at += 64) line(at);
    line(&p.push_infos[0]);
    line(reinterpret_cast<const char*>(&p.push_infos[0]) + 64);
    line(reinterpret_cast<const char*>(&p.push_infos[0]) + 128);
    line(&p.viewport);
    line(&p.stencil_words[0]);
    line(&p.index);
    line(&p.vb[0]);
    line(&p.vb_offset[0]);
    line(&p.call);
    line(&p.draw);
}

// Nothing a pass change must precede is in the packet yet.
bool before_binds(const DrawPacket& p) {
    return !p.pipeline && !p.library && !p.bind_sets && !p.stage_set_bound && !p.pushes && !p.viewport && !p.scissor && !p.bounds && !p.stencil && !p.blend &&
           !p.index && !p.vertex_buffers && !p.draw;
}

// A block of the stream: op records, in the order they were appended.
struct alignas(64) Block {  // the same
    VkCommandBuffer cmd = VK_NULL_HANDLE;  // the command buffer it records into
    stream_words::Words words;             // the records; grown once past the first op's size, never shrunk
    std::size_t used = 0;                  // words in use
    std::uint32_t ops = 0;
    bool kick = false;
};

// Blocks in flight: about two frames of draws here (one a draw).
constexpr std::uint64_t kBlocks = 2048;
// Draw packets in flight. A packet stays open while its draw resolves, so
// it lives beside the blocks; its kDrawState op goes into the block open
// when the draw is done.
constexpr std::uint64_t kPackets = 1024;
// A block whose records pass this many words is handed over at once.
constexpr std::size_t kBlockWords = 4096;
// A block's words once it grows past its first op's size: a whole block's and room for the op that ends it.
constexpr std::size_t kBlockWhole = kBlockWords + 1024;

enum Mode : int { kModeOff, kModeInline, kModeThread };

// The rings' pointers, which the recorder reads at every block and packet and
// the command processor at every op: a cache line of their own, written once.
// Beside the command processor's own counters (g_appends, g_splits: written at
// every op), each such write took the line from the recorder's core and its next
// read took it back - a line crossing between the cores at every draw (the
// command processor's samples stood on the ring's pointer check, 1.3% of it).
struct alignas(64) RingPointers {
    Block* blocks = nullptr;
    DrawPacket* packets = nullptr;
    DrawPacket* list_packets = nullptr;
    std::atomic<std::uint64_t>* list_spliced = nullptr;
    std::atomic<std::uint64_t>* list_replayed = nullptr;
};
// (used: kept whole - the optimizer would split it into its five pointers and pack the next globals behind them)
[[gnu::used]] RingPointers g_rings;
static_assert(sizeof(RingPointers) == 64, "the rings' pointers fill their line alone");
Block*& g_blocks = g_rings.blocks;
Block g_inline_block;  // kModeInline: replayed as it is published
DrawPacket*& g_packets = g_rings.packets;
// Stage 4b.1b: the packets the pool's threads commit ahead (render.cpp
// lists_commit), one a token slot (the same index), spliced into the stream
// as kListDraw ops. The token's id each was last spliced for, and replayed
// for: a pool thread reuses one only once the recorder has replayed what was
// spliced (recorder_list_packet_free).
constexpr std::uint64_t kListPackets = 16384;
DrawPacket*& g_list_packets = g_rings.list_packets;
std::atomic<std::uint64_t>*& g_list_spliced = g_rings.list_spliced;
std::atomic<std::uint64_t>*& g_list_replayed = g_rings.list_replayed;
std::once_flag g_list_made;
// Each counter on a cache line of its own: the producer writes g_published
// at every draw and the recorder g_done and g_pk_done after every block, and
// sharing a line with them made every publish a miss across the cores (two
// core complexes on a Ryzen AI Max: ~600 ns a draw packet in the self-test,
// ~100 once apart). The producer reads the recorder's counters only when its
// own copy says a ring may be full.
alignas(64) std::atomic<std::uint64_t> g_published{0};  // blocks handed over (written under g.mu)
alignas(64) std::atomic<std::uint64_t> g_done{0};       // blocks replayed (written by the recorder)
alignas(64) std::atomic<std::uint64_t> g_pk_done{0};    // packets replayed: the last one's number + 1
alignas(64) std::atomic<bool> g_sleeping{false};        // written by the recorder only as it sleeps and wakes
// The recorder's rest at a frame cap (host/recorder_rest.h): set by host_gpu_recorder_paced on the main thread, read
// by the recorder at each spin and by the producer at each publish to a sleeping recorder.
alignas(64) std::atomic<bool> g_rest{false};
std::uint32_t g_rest_unwoken = 0;  // resting: blocks published to a sleeping recorder since the last wake (under g.mu)
std::atomic<std::uint64_t> g_rest_ns{0}, g_rests{0}, g_rest_at{0};  // the rests' time (ended ones), count, the one under way's start
std::uint64_t rest_ns_total(std::uint64_t now) {
    const std::uint64_t at = g_rest_at.load(std::memory_order_relaxed);
    return g_rest_ns.load(std::memory_order_relaxed) + (g_rest.load(std::memory_order_relaxed) && at && now > at ? now - at : 0);
}
// The recorder's sleep on g_published and the producer's wake. std::atomic's
// wait and notify are, in this build's libstdc++ on Windows, a mutex and a
// winpthreads condition variable from a shared pool: each wake of a sleeping
// recorder was a semaphore release, an event set and a thread alert on the
// command processor - 7.8% of bb-cp0 in Kyo's Central Yharnam save once the
// command processor ran fast enough to catch up with the game between its
// submissions (the recorder spins out and sleeps there). WaitOnAddress /
// WakeByAddressSingle are one system call to wake a sleeper and none when
// nobody sleeps. BBHOST_RECORDER_WAKE=std: std::atomic's.
const bool g_native_wake = [] {
    const char* e = std::getenv("BBHOST_RECORDER_WAKE");
    return !(e && std::strcmp(e, "std") == 0);
}();
void published_sleep(std::uint64_t seen) {
    if (g_native_wake) host_futex_wait64(&g_published, seen);
    else g_published.wait(seen, std::memory_order_seq_cst);
}
void published_wake() {
    if (g_native_wake) host_futex_wake_one64(&g_published);
    else g_published.notify_one();
}
alignas(64) std::uint64_t g_pk_taken = 0;               // packets taken (under g.mu)
std::uint64_t g_done_seen = 0, g_pk_done_seen = 0;      // the producer's last reads of g_done and g_pk_done
bool g_block_open = false;                  // the block at g_published is being appended to (under g.mu)
bool g_inplace_dirty = false;               // recorded in place since the last publish (R3)
std::uint64_t g_appends = 0, g_inplace_seq = 0;  // ops appended, in-place sections (under g.mu): stage 4b.1b's chained splices
std::atomic<std::uint64_t> g_block_growths{0};  // blocks' words allocated (host/stream_words.h)
DrawCmds* g_open = nullptr;  // under g.mu
bool g_thread_started = false;

// Producer counters (under g.mu).
struct Counts {
    std::uint64_t drains = 0, drain_waits = 0, drain_ns = 0;
    std::uint64_t full_waits = 0, packet_waits = 0;
    std::uint64_t submitted_waits = 0, submitted_wait_ns = 0;
    std::uint64_t blocks = 0, draws = 0;
    std::uint64_t ops[static_cast<std::size_t>(Op::kCount)] = {};
};
Counts g_counts;
std::uint64_t g_splits = 0;  // draws split (DrawCmds::split; under g.mu), for the census line
// A draw's call kept back (DrawCmds::draw_held; under g.mu): its packet is in the stream, with everything it binds, and
// the call goes in ahead of the next record or in-place command (release_held), so whatever comes finds it in its place -
// unless that next record is a draw that covers all it wrote (DrawCmds::draw_over), which leaves it out.
struct HeldCall {
    bool on = false;
    const void* pair = nullptr;  // whose first draw it is: only that pair's second leaves it out
    stream::HeldDraw call{};
    HeldDraws counts;
} g_held;

// The recorder's own counters (written by it alone), and what it replayed
// last, for the device-loss report: lines of their own, away from what the
// producer touches per draw.
struct alignas(64) RecorderOwn {
    std::atomic<std::uint64_t> spin_ns{0}, replay_ns{0}, sleeps{0};
    std::atomic<std::uint32_t> last_kind{0xffff};
    std::atomic<std::uint64_t> last_block{0}, last_serial{~0ull};
};
RecorderOwn g_own;
std::atomic<std::uint64_t>& g_spin_ns = g_own.spin_ns;
std::atomic<std::uint64_t>& g_replay_ns = g_own.replay_ns;
std::atomic<std::uint64_t>& g_sleeps = g_own.sleeps;
std::atomic<std::uint32_t>& g_last_kind = g_own.last_kind;
std::atomic<std::uint64_t>& g_last_block = g_own.last_block;
std::atomic<std::uint64_t>& g_last_serial = g_own.last_serial;
inline void add_relaxed(std::atomic<std::uint64_t>& c, std::uint64_t n) { c.store(c.load(std::memory_order_relaxed) + n, std::memory_order_relaxed); }

int g_mode = [] {
    const char* e = std::getenv("BBHOST_RECORDER");
    if (e && e[0] == '0') return kModeOff;
    // BBHOST_RECORDER_INLINE=1 (a diagnostic): the blocks are replayed on the
    // publishing thread at once, no recorder thread - the stream's command
    // order, recorded in place.
    const char* i = std::getenv("BBHOST_RECORDER_INLINE");
    return i && i[0] == '1' ? kModeInline : kModeThread;
}();
// BBHOST_STREAM_SUBMIT=0 (or BBHOST_STREAM=0): the command processor begins,
// ends and submits, and every op is recorded in place.
bool g_submit_on = [] {
    const char* e = std::getenv("BBHOST_STREAM_SUBMIT");
    const char* s = std::getenv("BBHOST_STREAM");
    return !(e && e[0] == '0') && !(s && s[0] == '0');
}();
// BBHOST_STREAM_FENCE=kick: the producer fences only at the submissions and
// after an in-place section, not at every publish (R2).
const bool g_fence_all = [] {
    const char* e = std::getenv("BBHOST_STREAM_FENCE");
    return !(e && std::strcmp(e, "kick") == 0);
}();
// BBHOST_CMD_CENSUS=1: the in-place recording sites, counted.
const bool g_census_on = [] {
    const char* e = std::getenv("BBHOST_CMD_CENSUS");
    return e && e[0] == '1';
}();
std::unordered_map<void*, std::uint64_t> g_census;  // under g.mu

// How long the recorder spins for the next block before it sleeps, in
// pauses (BBHOST_RECORDER_SPIN, 4000). That rides the few microseconds between
// a burst's draws. On a Steam Deck 61% of the recorder's time is this loop and
// 12% its work, but spinning less did not give its GPU the power: 300 and 50
// pauses, windowed, 56.7 and 56.6 fps against 57.0 - the command processor
// waited longer on the recorder's wake-ups instead. With 16 hardware threads
// or more the spin costs a core nothing else wants, and 20000: each wake of a
// sleeping recorder is a system call on the command processor, ~2.5-3% of
// bb-cp0 in Kyo's Central Yharnam save on a Ryzen AI Max+ 395 (CP-bound),
// which ran 144.8 and 148.9 fps at 20000 against 141.0 and 144.9 at 4000
// (alternate runs); 200 pauses there cost it a fifth of its frame rate.
const int g_recorder_spin = [] {
    const char* e = std::getenv("BBHOST_RECORDER_SPIN");
    if (e && *e) return std::max(0, std::atoi(e));
    return std::thread::hardware_concurrency() >= 16 ? 20000 : 4000;
}();

// Stage 4b.1b: a list packet spliced right after another (`prev`, the op
// before it, nothing recorded in place between) leaves out what that one bound
// already - each list packet binds everything, its commit not knowing what the
// draws before it bound - as the command processor's own packets leave it out
// (RecordedState): the pipeline, and with it unchanged its library and dynamic
// state, the sets with their offsets, the indices and the vertex buffers.
std::atomic<std::uint64_t> g_list_binds_skipped{0}, g_list_chained{0};
// The ops between the draws, for a device-loss report (host/gpu_markers.h):
// while the markers are on, each op the replay records between two draws gets
// a note and the top-of-pipe marker with its number.
gpu_markers::Ring<4096> g_op_notes;  // under g_op_notes_mu
std::mutex g_op_notes_mu;
// The markers' window as the replay has met it (host/gpu_markers.h Window):
// set at a beginning and cleared at an end (record_marker_window), by whichever
// thread replays them in the stream's order - bb-record, or the command
// processor where the ops are recorded in place - so the ops between them,
// and none outside, are noted and get their words.
std::atomic<bool> g_ops_live{false};
thread_local std::uint32_t t_after = 0;            // the last draw or dispatch marker replayed on this thread
thread_local std::uint32_t t_dispatch_marker = 0;  // a dispatch's marker, waiting for its dispatch (the notes' "after")
// BBHOST_MARKER_TRACE=<pipeline prefix>[:<n>] (a check of the marks, with the
// markers on): after the first n (4) draws of pipelines whose name starts with
// the prefix ("*": any draw), the ops the replay marks up to the next draw or
// dispatch, logged; and the first notes another thread makes (the presenter's).
struct MarkerTrace {
    std::string prefix;
    std::atomic<int> left{0};
};
MarkerTrace& marker_trace() {
    static MarkerTrace t;
    static const bool read = [] {
        if (const char* e = std::getenv("BBHOST_MARKER_TRACE"); e && *e) {
            const std::string v = e;
            const std::size_t colon = v.find(':');
            t.prefix = v.substr(0, colon);
            t.left.store(colon == std::string::npos ? 4 : std::max(0, std::atoi(v.c_str() + colon + 1)), std::memory_order_relaxed);
        }
        return true;
    }();
    (void)read;
    return t;
}
thread_local bool t_tracing = false;
std::string recorder_op_note_text_locked(const gpu_markers::Note& n);
void trace_mark(std::uint32_t value) {  // a draw or dispatch with its marker, replayed
    MarkerTrace& t = marker_trace();
    if (t.prefix.empty()) return;
    const std::uint64_t index = value & 0x3fffffffu;
    const char* name = (value >> 30) == 1 ? draw_record_name(index) : nullptr;
    if (t_tracing) {
        host_log("marker trace: then %s %llu %s", (value >> 30) == 1 ? "draw" : "dispatch", static_cast<unsigned long long>(index),
                 name ? name : "");
        t_tracing = false;
    }
    if (name && (t.prefix == "*" || std::strncmp(name, t.prefix.c_str(), t.prefix.size()) == 0) &&
        t.left.fetch_sub(1, std::memory_order_relaxed) > 0) {
        host_log("marker trace: draw %llu %s - replayed; the ops marked before the next draw or dispatch:",
                 static_cast<unsigned long long>(index), name);
        t_tracing = true;
    }
}
// Which ops between draws get the front end's word (host/gpu_markers.h): those where the front end stops or the pass
// changes - barriers, pass ends and begins, the host's own dispatches. (The presenter's command buffer has a word of its
// own.) Every op is noted all the same. The front end runs on past the others until such an op, so the word it
// leaves at a loss is one of these as a rule, and the loss report lists the ops after it that had none. What that
// gives up: where the front end itself was held between two of them (a full queue ahead of it), which a word on every
// op would show. BBHOST_GPU_MARKER_OPS=all writes it before every op, for that, at a cost: on NVIDIA's GPUs a word
// between two copies or fills held them apart (an RTX 3070 Ti Laptop GPU uncapped: 4.2% slower than the two words a
// draw alone, against 1.5% for these).
bool word_on(Op kind) {
    static const bool every_op = [] {
        const char* e = std::getenv("BBHOST_GPU_MARKER_OPS");
        return e && std::strcmp(e, "all") == 0;
    }();
    if (every_op) return true;
    switch (kind) {
    case Op::kBarrier:
    case Op::kTransferBarrier:
    case Op::kCopyOrderBarrier:
    case Op::kEndRendering:
    case Op::kBeginRendering:
    case Op::kDispatch:
    case Op::kDispatchIndirect:
    case Op::kMarkerWindow: return true;
    default: return false;
    }
}
void op_marker(VkCommandBuffer cmd, Op kind, std::uint64_t a = 0, std::uint64_t b = 0, std::uint64_t c = 0) {
    if (!g_ops_live.load(std::memory_order_relaxed)) return;
    std::uint32_t seq;
    std::string traced;
    {
        std::lock_guard<std::mutex> lk(g_op_notes_mu);
        seq = g_op_notes.note(static_cast<std::uint16_t>(kind), t_after, a, b, c);
        if (t_tracing) traced = recorder_op_note_text_locked(*g_op_notes.find(seq));
    }
    if (t_tracing) host_log("marker trace:   op %u: %s", seq, traced.c_str());
    // (The host's own dispatches - the depth copy's - are logged the first times wherever they fall.)
    static std::atomic<int> host_dispatches{0};
    if (!t_tracing && (kind == Op::kDispatch || kind == Op::kDispatchIndirect) && !marker_trace().prefix.empty() &&
        host_dispatches.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::lock_guard<std::mutex> lk(g_op_notes_mu);
        host_log("marker trace: op %u: %s", seq, recorder_op_note_text_locked(*g_op_notes.find(seq)).c_str());
    }
    if (word_on(kind)) gpu_write_op_marker(cmd, seq);
}
// The markers' window begins or ends here (host/gpu_markers.h Window, its
// mark `value`): noted as an op, and its mark written into all three words -
// the started and finished words (top and bottom of the pipe: the front end
// reached it, and everything before it had finished) and the op word - so a
// loss past it reads as past it, whatever the words said before. From a
// beginning the ops are noted as after it; at an end nothing more is written
// until the next beginning.
void record_marker_window(VkCommandBuffer cmd, std::uint32_t value) {
    if (!g.cmd_buffer_marker) return;
    const bool begins = (value & 1) != 0;
    if (begins) {
        g_ops_live.store(true, std::memory_order_relaxed);
        t_after = value;
    }
    t_dispatch_marker = 0;
    std::uint32_t seq;
    {
        std::lock_guard<std::mutex> lk(g_op_notes_mu);
        seq = g_op_notes.note(static_cast<std::uint16_t>(Op::kMarkerWindow), t_after, value >> 1, begins ? 1 : 0, 0);
    }
    gpu_write_markers(cmd, value);
    gpu_write_op_marker(cmd, seq);
    static std::atomic<int> traced{0};
    if (!marker_trace().prefix.empty() && traced.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("marker trace: op %u: the markers' window %u %s", seq, value >> 1, begins ? "begins" : "ends");
    }
    if (!begins) {
        g_ops_live.store(false, std::memory_order_relaxed);
        t_after = 0;
        t_tracing = false;
    }
}
std::uint64_t extent_word(const VkRect2D& r) { return static_cast<std::uint64_t>(r.extent.width) << 32 | r.extent.height; }

// A packet's constant buffers, pushed into set 2.
void push_packet_buffers(VkCommandBuffer cmd, const DrawPacket& p) {
    if (!p.pushes) return;
    VkWriteDescriptorSet writes[2 * gcn::kMaxBuffers];
    for (std::uint32_t k = 0; k < p.pushes; ++k) {
        writes[k] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[k].dstBinding = p.push_binding[k];
        writes[k].descriptorCount = 1;
        writes[k].descriptorType = (p.push_uniform >> k) & 1 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[k].pBufferInfo = &p.push_infos[k];
    }
    g.cmd_push_descriptor_set(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 2, p.pushes, writes);
}
void bind_packet_vertices(VkCommandBuffer cmd, const DrawPacket& p) {
    if (p.vb_strides) vkCmdBindVertexBuffers2(cmd, 0, p.vertex_buffers, p.vb, p.vb_offset, nullptr, p.vb_stride);
    else vkCmdBindVertexBuffers(cmd, 0, p.vertex_buffers, p.vb, p.vb_offset);
}

// ---- the walls of a pass first (BBHOST_DEPTH_FIRST, host/depth_first.h) ----
//
// Where such a pass begins the recording is cut (Op::kCut): its command buffer is ended, and the pass and all behind it goes
// into another, with a third to come between the two for the depth of the walls. A render pass may go on from one command
// buffer of a submission in the next (VK_RENDERING_SUSPENDING_BIT, VK_RENDERING_RESUMING_BIT). So the walls' is the beginning of
// the pass itself, with its attachments and what they are loaded with, and between the two nothing is flushed or waited for.
// The pass's draws are replayed as they come, and as each is, the walls it has go into the walls' command buffer, which will
// run ahead of all of them: as long as the draws up to it allow that, which depth_first::Pass says.
//
// All of it is the replaying thread's; whoever records in place has drained the recorder, and may touch it then (in_place).
struct Front {
    VkCommandBuffer cmd = VK_NULL_HANDLE;    // the walls'; null: no pass that is cut
    VkCommandBuffer whole = VK_NULL_HANDLE;  // to compare: the pass's as it comes, into the images of `job`; null: not compared
    front_compare::Job* job = nullptr;
    bool compared = false;                   // ... and nothing came in it that cannot be drawn twice
    bool begun = false;                      // the pass, in all of them
    depth_first::Pass pass;
    // What is bound in the walls'.
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkViewport viewport{};
    VkRect2D scissor{};
    VkCullModeFlags cull = ~0u;
    VkFrontFace face = VK_FRONT_FACE_MAX_ENUM;
    VkBool32 depth_clamp = ~0u;
};
Front g_front;
struct FrontCounts {  // the replaying thread's, read by the report
    std::atomic<std::uint64_t> passes{0}, draws{0}, walled{0}, ranges{0}, triangles{0};
    std::atomic<std::uint64_t> ended[depth_first::kWhys] = {};
    std::atomic<std::uint64_t> not_compared{0};
} g_front_counts;
std::mutex g_front_enders_mu;
std::map<std::string, std::uint64_t> g_front_enders;  // under it: the draws after which no wall may go first, by their pipelines

// The pass is not compared after all.
void front_not_compared() {
    if (std::exchange(g_front.compared, false)) add_relaxed(g_front_counts.not_compared, 1);
}
// Something else than a draw in the pass.
void front_other() {
    if (!g_front.begun) return;
    g_front.pass.other();
    front_not_compared();
}
// The pass is over, or the recording is.
void front_end() {
    Front& f = g_front;
    if (!f.cmd) return;
    if (f.begun) {
        vkCmdEndRendering(f.cmd);
        add_relaxed(g_front_counts.passes, 1);
        add_relaxed(g_front_counts.ended[f.pass.why], 1);
    }
    vkEndCommandBuffer(f.cmd);
    if (f.whole) {
        if (f.begun) vkCmdEndRendering(f.whole);
        vkEndCommandBuffer(f.whole);
    }
    f = Front{};
}
void begin_rendering(VkCommandBuffer cmd, const VkRenderingInfo& ri) {
    Front& f = g_front;
    if (!f.cmd || f.begun) {
        vkCmdBeginRendering(cmd, &ri);
        return;
    }
    f.begun = true;
    if (f.whole) front_compare::begin(f.whole, *f.job, ri);
    VkRenderingInfo part = ri;
    part.flags = ri.flags | VK_RENDERING_SUSPENDING_BIT;
    vkCmdBeginRendering(f.cmd, &part);
    part.flags = ri.flags | VK_RENDERING_RESUMING_BIT;
    vkCmdBeginRendering(cmd, &part);
}
// The pass's end, in the command buffer that goes on.
void end_rendering(VkCommandBuffer cmd, bool barrier) {
    front_compare::Job* const job = g_front.begun && g_front.compared ? g_front.job : nullptr;
    front_end();
    record_end_rendering(cmd, barrier);
    if (job) front_compare::compare(cmd, *job);
}
// The records that leave a pass's draws as they are: the draws, and what goes on beside them.
bool front_passes_over(Op kind) {
    switch (kind) {
    case Op::kDrawState:
    case Op::kListDraw:
    case Op::kListRun:
    case Op::kUpdateSets:
    case Op::kTimestamp:
    case Op::kMarker:
    case Op::kMarkerWindow:
    case Op::kEndRendering:
    case Op::kEndSubmit: return true;
    default: return false;
    }
}
// A draw of the pass: its walls, where they may go first. `dyn`: as replay_packet has it.
void front_draw(const DrawPacket& p, const std::uint32_t* dyn) {
    Front& f = g_front;
    if (f.pass.why != depth_first::kOpen || !p.draw) return;
    add_relaxed(g_front_counts.draws, 1);
    const bool plain = p.fronted && !p.second && !p.call.query_pool && !p.call.query_pipeline;
    if (!plain) f.pass.other();
    else f.pass.draw(p.front.effect);
    if (f.pass.why != depth_first::kOpen) {
        static constexpr const char* kHow[depth_first::kWhys] = {"", ", its tests", ", what it leaves", ", more than a draw"};
        std::lock_guard<std::mutex> lk(g_front_enders_mu);
        ++g_front_enders[(p.fronted && p.front.who ? *p.front.who : std::string("a draw that says nothing of itself")) + kHow[f.pass.why]];
        return;
    }
    const DrawFront& w = p.front;
    if (!w.pipeline) return;
    if (f.pipeline != w.pipeline) vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, f.pipeline = w.pipeline);
    if (std::memcmp(&f.viewport, &w.viewport, sizeof(f.viewport)) != 0) {
        f.viewport = w.viewport;
        vkCmdSetViewport(f.cmd, 0, 1, &f.viewport);
    }
    if (std::memcmp(&f.scissor, &w.scissor, sizeof(f.scissor)) != 0) {
        f.scissor = w.scissor;
        vkCmdSetScissor(f.cmd, 0, 1, &f.scissor);
    }
    if (f.cull != w.cull) vkCmdSetCullMode(f.cmd, f.cull = w.cull);
    if (f.face != w.face) vkCmdSetFrontFace(f.cmd, f.face = w.face);
    if (g.dynamic_depth_clamp && f.depth_clamp != w.depth_clamp) g.cmd_set_depth_clamp_enable(f.cmd, f.depth_clamp = w.depth_clamp);
    vkCmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 2, p.sets, p.dynamic_count, dyn);
    if (p.bindless) vkCmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 3, 1, &g.bindless_set, 0, nullptr);
    push_packet_buffers(f.cmd, p);
    vkCmdBindIndexBuffer(f.cmd, w.indices, w.at, w.type);
    bind_packet_vertices(f.cmd, p);
    DrawCall walls;
    walls.kind = DrawCall::kIndexed;
    walls.instances = p.call.instances;
    walls.cut = true;
    walls.ranges = p.front_ranges.data();
    walls.nranges = static_cast<std::uint32_t>(p.front_ranges.size());
    record_draw_call(f.cmd, walls);
    std::uint64_t indices = 0;
    for (const mesh_runs::Range& r : p.front_ranges) indices += r.count;
    add_relaxed(g_front_counts.walled, 1);
    add_relaxed(g_front_counts.ranges, p.front_ranges.size());
    add_relaxed(g_front_counts.triangles, indices / 3);
}

// What a packet has before its draw: the descriptor writes, and the pass changes and copies.
void replay_packet_head(DrawPacket& p, VkCommandBuffer cmd) {
    if (!p.taken_writes.empty()) {
        vkUpdateDescriptorSets(g.device, static_cast<std::uint32_t>(p.taken_writes.size()), p.taken_writes.data(), 0, nullptr);
    }
    if (!p.writes.empty()) {
        for (std::size_t i = 0; i < p.writes.size(); ++i) {
            VkWriteDescriptorSet& w = p.writes[i];
            if (p.write_buffer[i] >= 0) w.pBufferInfo = &p.buffers[static_cast<std::size_t>(p.write_buffer[i])];
            if (p.write_image[i] >= 0) w.pImageInfo = &p.images[static_cast<std::size_t>(p.write_image[i])];
        }
        vkUpdateDescriptorSets(g.device, static_cast<std::uint32_t>(p.writes.size()), p.writes.data(), 0, nullptr);
    }
    if (p.end_pass) {
        op_marker(cmd, Op::kEndRendering, p.end_pass_barrier);
        end_rendering(cmd, p.end_pass_barrier);
    }
    if (p.xfer_begin) {
        op_marker(cmd, Op::kTransferBarrier, 1);
        record_transfer_barrier(cmd, true);
    }
    for (std::uint32_t k = 0; k < p.ncopies; ++k) {
        if (p.copy_orders >> k & 1) {
            op_marker(cmd, Op::kCopyOrderBarrier);
            record_copy_order_barrier(cmd);
        }
        op_marker(cmd, Op::kCopyBuffer, reinterpret_cast<std::uint64_t>(p.copy_src[k]), reinterpret_cast<std::uint64_t>(p.copy_dst[k]),
                  p.copies[k].size);
        vkCmdCopyBuffer(cmd, p.copy_src[k], p.copy_dst[k], 1, &p.copies[k]);
    }
    if (p.xfer_end) {
        op_marker(cmd, Op::kTransferBarrier, 0);
        record_transfer_barrier(cmd, false);
    }
    for (std::uint32_t k = 0; k < p.nregions; ++k) {
        const DrawPacket::RegionCopy& r = p.regions[k];
        op_marker(cmd, Op::kCopyImage, reinterpret_cast<std::uint64_t>(r.src), reinterpret_cast<std::uint64_t>(r.dst),
                  static_cast<std::uint64_t>(r.width) << 32 | r.height);
        record_region_copy(cmd, r.src, r.dst, r.width, r.height, r.dst_initialised);
    }
    if (p.begin_pass) {
        p.rendering.pColorAttachments = p.colors;
        p.rendering.pDepthAttachment = p.has_depth ? &p.depth_att : nullptr;
        p.rendering.pStencilAttachment = p.has_stencil ? &p.stencil_att : nullptr;
        op_marker(cmd, Op::kBeginRendering, p.rendering.colorAttachmentCount, p.has_depth, extent_word(p.rendering.renderArea));
        begin_rendering(cmd, p.rendering);
    }
}
// Its binds and its draw, as replay_packet has them.
void replay_packet_draw(const DrawPacket& p, VkCommandBuffer cmd, const DrawPacket* prev, const std::uint32_t* p_dyn, const std::uint32_t* q_dyn,
                        bool whole) {
    // (A packet with a pass change, copies or a transfer is never chained: its own work comes between.)
    const bool same_pl = prev && p.pipeline && prev->pipeline == p.pipeline && prev->raster_discard == p.raster_discard && !p.end_pass &&
                         !p.begin_pass && !p.xfer_begin && !p.ncopies && !p.nregions;
    std::uint32_t skipped = 0;
    if (p.pipeline && !same_pl) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.pipeline);
    else if (p.pipeline) ++skipped;
    if (p.pipeline && p.raster_discard && !same_pl) vkCmdSetRasterizerDiscardEnable(cmd, VK_TRUE);
    if (p.library) {
        if (same_pl && prev->library && prev->has_depth_bounds == p.has_depth_bounds && std::memcmp(&prev->lib, &p.lib, sizeof(p.lib)) == 0) ++skipped;
        else record_library_state(cmd, p.lib, p.has_depth_bounds);
    }
    bool bind_sets = p.bind_sets;
    if (bind_sets) {
        // (prev's sets as it bound them: one that left its own out had them bound already, the same.)
        if (same_pl && prev->bind_sets && prev->layout == p.layout && prev->bindless == p.bindless && prev->sets[0] == p.sets[0] &&
            prev->sets[1] == p.sets[1] && prev->dynamic_count == p.dynamic_count && q_dyn[0] == p_dyn[0] &&
            q_dyn[1] == p_dyn[1] && !p.stage_set_bound && !prev->stage_set_bound) {
            ++skipped;
            bind_sets = false;  // (the bindless set with them, below)
        }
    }
    if (bind_sets) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 2, p.sets, p.dynamic_count, p_dyn);
    if (bind_sets && p.bindless) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 3, 1, &g.bindless_set, 0, nullptr);
    if (p.stage_set_bound) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.stage_set_layout, p.stage_set_index, 1, &p.stage_set,
                                p.stage_set_dynamic_count, p.stage_set_dynamic);
    }
    push_packet_buffers(cmd, p);
    const auto same_dyn = [&](bool mine, bool theirs, const void* a, const void* b, std::size_t n) {
        const bool same = same_pl && mine && theirs && std::memcmp(a, b, n) == 0;
        if (same) ++skipped;
        return same;
    };
    if (p.viewport && !same_dyn(p.viewport, prev && prev->viewport, &p.vp, prev ? &prev->vp : nullptr, sizeof(p.vp))) vkCmdSetViewport(cmd, 0, 1, &p.vp);
    if (p.scissor && !same_dyn(p.scissor, prev && prev->scissor, &p.sc, prev ? &prev->sc : nullptr, sizeof(p.sc))) vkCmdSetScissor(cmd, 0, 1, &p.sc);
    if (p.bounds && !same_dyn(p.bounds, prev && prev->bounds, p.depth_bounds, prev ? prev->depth_bounds : nullptr, sizeof(p.depth_bounds)))
        vkCmdSetDepthBounds(cmd, p.depth_bounds[0], p.depth_bounds[1]);
    if (p.stencil && !same_dyn(p.stencil, prev && prev->stencil, p.stencil_words, prev ? prev->stencil_words : nullptr, sizeof(p.stencil_words)))
        record_stencil_words(cmd, p.stencil_words);
    if (p.blend && !same_dyn(p.blend, prev && prev->blend, p.blend_const, prev ? prev->blend_const : nullptr, sizeof(p.blend_const)))
        vkCmdSetBlendConstants(cmd, p.blend_const);
    // The indices and the vertex buffers are the command buffer's whatever the pipeline.
    const bool same_ib = prev && p.index && prev->index && prev->index_buffer == p.index_buffer && prev->index_offset == p.index_offset &&
                         prev->index_type == p.index_type;
    if (p.index && !same_ib) vkCmdBindIndexBuffer(cmd, p.index_buffer, p.index_offset, p.index_type);
    else if (p.index) ++skipped;
    const bool same_vb = prev && p.vertex_buffers && prev->vertex_buffers == p.vertex_buffers &&
                         std::memcmp(prev->vb, p.vb, sizeof(VkBuffer) * p.vertex_buffers) == 0 &&
                         std::memcmp(prev->vb_offset, p.vb_offset, sizeof(VkDeviceSize) * p.vertex_buffers) == 0 && prev->vb_strides == p.vb_strides &&
                         (!p.vb_strides || std::memcmp(prev->vb_stride, p.vb_stride, sizeof(VkDeviceSize) * p.vertex_buffers) == 0);
    if (p.vertex_buffers && !same_vb) bind_packet_vertices(cmd, p);
    else if (p.vertex_buffers) ++skipped;
    if (prev) {
        g_list_chained.fetch_add(1, std::memory_order_relaxed);
        if (skipped) g_list_binds_skipped.fetch_add(skipped, std::memory_order_relaxed);
    }
    if (p.marker) gpu_write_markers(cmd, p.marker_value);
    if (p.draw) {
        DrawCall all;
        const DrawCall* call = &p.call;
        if (whole && call->cut) {
            all = p.call;
            all.cut = false;
            call = &all;
        }
        record_draw_call(cmd, *call, p.viewport ? &p.vp : nullptr);
        if (p.second) record_second_draw(cmd, p.second, p.second_restore, *call);
    }
    if (p.marker && p.draw && g.cmd_buffer_marker) {  // (host/gpu_markers.h: the ops after it are noted as after it)
        t_after = p.marker_value;
        trace_mark(p.marker_value);
    }
}
// A draw packet replayed into `cmd`. A segment's (stage 4b.2, kListRun): `dyn`
// and `prev_dyn` the dynamic offsets of this packet and the one before, its
// params blocks' places in the pool's region (the packets keep their block
// indices: one that falls back is spliced as before). Nothing in the packet is
// written: it may be replayed again.
// `whole`: its draw is drawn whole, cut or not.
void replay_packet(DrawPacket& p, VkCommandBuffer cmd, const DrawPacket* prev = nullptr, const std::uint32_t* dyn = nullptr,
                   const std::uint32_t* prev_dyn = nullptr, bool whole = false) {
    const std::uint32_t* const p_dyn = dyn ? dyn : p.dynamic;
    const std::uint32_t* const q_dyn = prev ? (prev_dyn ? prev_dyn : prev->dynamic) : nullptr;
    replay_packet_head(p, cmd);
    if (g_front.begun) {
        front_draw(p, p_dyn);
        // (What a draw counts, or writes beside its pass, happens once.)
        if (p.call.query_pool || p.call.query_pipeline || p.marker) front_not_compared();
        if (g_front.compared) replay_packet_draw(p, g_front.whole, prev, p_dyn, q_dyn, whole);
    }
    replay_packet_draw(p, cmd, prev, p_dyn, q_dyn, whole);
}

// ---- reading records ----

constexpr std::size_t round8(std::size_t n) { return (n + 7) & ~static_cast<std::size_t>(7); }

template <class T> const T* tail(const std::uint8_t*& at, std::size_t n) {
    const T* t = reinterpret_cast<const T*>(at);
    at += round8(n * sizeof(T));
    return t;
}

// n storage buffers pushed into set `set` (Op::kPushBuffers, Rec::push_buffers).
void push_buffer_writes(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipelineLayout layout, std::uint32_t set, std::uint32_t n,
                        const std::uint32_t* bindings, const VkDescriptorBufferInfo* infos) {
    VkWriteDescriptorSet writes[2 * gcn::kMaxBuffers];
    n = std::min<std::uint32_t>(n, 2 * gcn::kMaxBuffers);
    for (std::uint32_t k = 0; k < n; ++k) {
        writes[k] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[k].dstBinding = bindings[k];
        writes[k].descriptorCount = 1;
        writes[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[k].pBufferInfo = &infos[k];
    }
    g.cmd_push_descriptor_set(cmd, bind_point, layout, set, n, writes);
}

// The list packet the recorder replayed last, while nothing else has been
// replayed after it (stage 4b.1b's chained splices; the recorder's thread).
thread_local const DrawPacket* t_list_prev = nullptr;
thread_local bool t_list_prev_kept = false;
// That packet is held from the pool (its replay not published, recorder_list_packet_free) while the next chained
// replay may still compare against it: published once that one is replayed, or the chain ends (host/list_hold.h).
thread_local list_hold::Held t_list_held;
void list_publish(std::uint64_t index, std::uint64_t id) { g_list_replayed[index].store(id, std::memory_order_release); }
void replay_block(const Block& b) {
    const VkCommandBuffer cmd = b.cmd;
    std::size_t at = 0;
    while (at < b.used) {
        const auto* h = reinterpret_cast<const stream::Header*>(&b.words[at]);
        const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(h + 1);
        g_last_kind.store(static_cast<std::uint32_t>(h->kind), std::memory_order_relaxed);
        t_list_prev_kept = false;
        struct ListPrevEnd {
            ~ListPrevEnd() {
                if (!t_list_prev_kept) {
                    t_list_prev = nullptr;
                    t_list_held.end(list_publish);
                }
            }
        } list_prev_end;
        if (g_front.begun && !front_passes_over(h->kind)) front_other();
        switch (h->kind) {
        case Op::kBegin: {
            const auto* r = reinterpret_cast<const stream::Begin*>(p);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            slow_calls::Scope timed(kBeginSite, 0, true);  // its clock reads the figure's too
            vkBeginCommandBuffer(r->cmd, &bi);
            add_relaxed(g_stream_stats.endbegin_ns, timed.end());
            break;
        }
        case Op::kEndSubmit: {
            const auto* r = reinterpret_cast<const stream::EndSubmit*>(p);
            slow_calls::Scope timed(kEndSite, 0, true);  // its clock reads the figure's too
            front_end();                                  // (a recording cut and its pass not ended, or never begun)
            vkEndCommandBuffer(r->cmds[r->ncmds - 1]);
            add_relaxed(g_stream_stats.endbegin_ns, timed.end());
            add_relaxed(g_stream_stats.endbegin_n, 1);
            // R4: this core's commands are in memory before another thread
            // submits them (enqueue's mutex would also drain them).
            write_combine_fence();
            g_last_serial.store(r->serial, std::memory_order_relaxed);
            stream_submit_job(r->cmds, r->ncmds, r->wait, r->wait_stage, VK_NULL_HANDLE, r->fence, r->items, r->serial, 0, r->xfer, r->ring_wait,
                              r->wait_value);
            break;
        }
        case Op::kForeignSubmit: {
            const auto* r = reinterpret_cast<const stream::ForeignSubmit*>(p);
            stream_submit_job(&r->cmd, 1, r->wait, r->wait_stage, r->signal, r->fence, 0, ~0ull, r->id, VK_NULL_HANDLE, 0, 0, r->hold, r->hold_arg);
            break;
        }
        case Op::kDrawState: {
            const auto* r = reinterpret_cast<const stream::DrawState*>(p);
            replay_packet(g_packets[r->packet % kPackets], cmd);
            g_pk_done.store(r->packet + 1, std::memory_order_release);
            break;
        }
        case Op::kListDraw: {
            const auto* r = reinterpret_cast<const stream::ListDraw*>(p);
            op_marker(cmd, Op::kListDraw, r->index, r->id);
            const DrawPacket* const prev = r->chained && t_list_prev ? t_list_prev : nullptr;
            replay_packet(g_list_packets[r->index], cmd, prev, nullptr, nullptr, r->whole != 0);
            t_list_held.replayed(r->index, r->id, list_publish);  // (the packet before it is no one's `prev` now)
            t_list_prev = &g_list_packets[r->index];
            t_list_prev_kept = true;
            break;
        }
        case Op::kListRun: {
            const auto* r = reinterpret_cast<const stream::ListRun*>(p);
            op_marker(cmd, Op::kListRun, r->n);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* d = tail<stream::ListRunDraw>(q, r->n);
            const DrawPacket* prev = nullptr;
            const std::uint32_t* prev_dyn = nullptr;
            list_hold::Held held;  // as t_list_held: each packet published once the next is replayed
            for (std::uint32_t k = 0; k < r->n; ++k) {
                DrawPacket& pk = g_list_packets[d[k].index % kListPackets];
                replay_packet(pk, cmd, prev, d[k].dyn, prev_dyn, d[k].whole != 0);
                held.replayed(d[k].index % kListPackets, d[k].id, list_publish);
                prev = &pk;
                prev_dyn = d[k].dyn;
            }
            held.end(list_publish);
            break;
        }
        case Op::kBarrier: {
            const auto* r = reinterpret_cast<const stream::Barrier*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* mem = tail<VkMemoryBarrier>(q, r->nmem);
            const auto* buf = tail<VkBufferMemoryBarrier>(q, r->nbuf);
            const auto* img = tail<VkImageMemoryBarrier>(q, r->nimg);
            op_marker(cmd, Op::kBarrier, r->src, r->dst, static_cast<std::uint64_t>(r->nmem) << 32 | r->nbuf << 16 | r->nimg);
            vkCmdPipelineBarrier(cmd, r->src, r->dst, r->dep, r->nmem, r->nmem ? mem : nullptr, r->nbuf, r->nbuf ? buf : nullptr, r->nimg,
                                 r->nimg ? img : nullptr);
            break;
        }
        case Op::kTransferBarrier: {
            const bool begin = reinterpret_cast<const stream::Flag*>(p)->value != 0;
            op_marker(cmd, Op::kTransferBarrier, begin);
            record_transfer_barrier(cmd, begin);
            break;
        }
        case Op::kCopyOrderBarrier:
            op_marker(cmd, Op::kCopyOrderBarrier);
            record_copy_order_barrier(cmd);
            break;
        case Op::kEndRendering: {
            const bool barrier = reinterpret_cast<const stream::Flag*>(p)->value != 0;
            op_marker(cmd, Op::kEndRendering, barrier);
            end_rendering(cmd, barrier);
            break;
        }
        case Op::kBeginRendering: {
            const auto* r = reinterpret_cast<const stream::BeginRendering*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* att = tail<VkRenderingAttachmentInfo>(q, r->ncolor + r->has_depth + r->has_stencil);
            VkRenderingInfo ri{};
            ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
            ri.flags = r->flags;
            ri.renderArea = r->area;
            ri.layerCount = r->layers;
            ri.viewMask = r->view_mask;
            ri.colorAttachmentCount = r->ncolor;
            ri.pColorAttachments = r->ncolor ? att : nullptr;
            ri.pDepthAttachment = r->has_depth ? att + r->ncolor : nullptr;
            ri.pStencilAttachment = r->has_stencil ? att + r->ncolor + r->has_depth : nullptr;
            op_marker(cmd, Op::kBeginRendering, r->ncolor, r->has_depth, extent_word(r->area));
            begin_rendering(cmd, ri);
            break;
        }
        case Op::kCut: {
            const auto* r = reinterpret_cast<const stream::Cut*>(p);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            slow_calls::Scope timed(kBeginSite, 0, true);  // its clock reads the figure's too
            vkEndCommandBuffer(r->head);
            vkBeginCommandBuffer(r->front, &bi);
            vkBeginCommandBuffer(r->rest, &bi);
            if (r->whole) vkBeginCommandBuffer(r->whole, &bi);
            add_relaxed(g_stream_stats.endbegin_ns, timed.end());
            g_front = Front{};
            g_front.cmd = r->front;
            g_front.whole = r->whole;
            g_front.compared = r->whole != VK_NULL_HANDLE;
            g_front.job = reinterpret_cast<front_compare::Job*>(r->job);
            break;
        }
        case Op::kFill: {
            const auto* r = reinterpret_cast<const stream::Fill*>(p);
            op_marker(cmd, Op::kFill, reinterpret_cast<std::uint64_t>(r->buffer), r->offset, r->size);
            vkCmdFillBuffer(cmd, r->buffer, r->offset, r->size, r->data);
            break;
        }
        case Op::kCopyBuffer: {
            const auto* r = reinterpret_cast<const stream::CopyBuffer*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const VkBufferCopy* regions = tail<VkBufferCopy>(q, r->n);
            op_marker(cmd, Op::kCopyBuffer, reinterpret_cast<std::uint64_t>(r->src), reinterpret_cast<std::uint64_t>(r->dst),
                      r->n ? regions[0].size : 0);
            vkCmdCopyBuffer(cmd, r->src, r->dst, r->n, regions);
            break;
        }
        case Op::kCopyBufferToImage: {
            const auto* r = reinterpret_cast<const stream::CopyBufferToImage*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            op_marker(cmd, Op::kCopyBufferToImage, reinterpret_cast<std::uint64_t>(r->buffer), reinterpret_cast<std::uint64_t>(r->image), r->n);
            vkCmdCopyBufferToImage(cmd, r->buffer, r->image, r->layout, r->n, tail<VkBufferImageCopy>(q, r->n));
            break;
        }
        case Op::kCopyImageToBuffer: {
            const auto* r = reinterpret_cast<const stream::CopyImageToBuffer*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            op_marker(cmd, Op::kCopyImageToBuffer, reinterpret_cast<std::uint64_t>(r->image), reinterpret_cast<std::uint64_t>(r->buffer), r->n);
            vkCmdCopyImageToBuffer(cmd, r->image, r->layout, r->buffer, r->n, tail<VkBufferImageCopy>(q, r->n));
            break;
        }
        case Op::kClearColor: {
            const auto* r = reinterpret_cast<const stream::ClearColor*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            op_marker(cmd, Op::kClearColor, reinterpret_cast<std::uint64_t>(r->image), r->n);
            vkCmdClearColorImage(cmd, r->image, r->layout, &r->color, r->n, tail<VkImageSubresourceRange>(q, r->n));
            break;
        }
        case Op::kResetQueries: {
            const auto* r = reinterpret_cast<const stream::Queries*>(p);
            op_marker(cmd, Op::kResetQueries, reinterpret_cast<std::uint64_t>(r->pool), r->first, r->count);
            vkCmdResetQueryPool(cmd, r->pool, r->first, r->count);
            break;
        }
        case Op::kBeginQuery: {
            const auto* r = reinterpret_cast<const stream::Queries*>(p);
            op_marker(cmd, Op::kBeginQuery, reinterpret_cast<std::uint64_t>(r->pool), r->first);
            vkCmdBeginQuery(cmd, r->pool, r->first, r->flags);
            break;
        }
        case Op::kEndQuery: {
            const auto* r = reinterpret_cast<const stream::Queries*>(p);
            op_marker(cmd, Op::kEndQuery, reinterpret_cast<std::uint64_t>(r->pool), r->first);
            vkCmdEndQuery(cmd, r->pool, r->first);
            break;
        }
        case Op::kCopyQueryResults: {
            const auto* r = reinterpret_cast<const stream::CopyQueryResults*>(p);
            op_marker(cmd, Op::kCopyQueryResults, reinterpret_cast<std::uint64_t>(r->pool), r->first,
                      reinterpret_cast<std::uint64_t>(r->dst));
            vkCmdCopyQueryPoolResults(cmd, r->pool, r->first, r->count, r->dst, r->offset, r->stride, r->flags);
            break;
        }
        case Op::kTimestamp: {
            const auto* r = reinterpret_cast<const stream::Timestamp*>(p);
            op_marker(cmd, Op::kTimestamp, reinterpret_cast<std::uint64_t>(r->pool), r->query);
            vkCmdWriteTimestamp(cmd, r->stage, r->pool, r->query);
            break;
        }
        case Op::kBindPipeline: {
            const auto* r = reinterpret_cast<const stream::BindPipeline*>(p);
            op_marker(cmd, Op::kBindPipeline, reinterpret_cast<std::uint64_t>(r->pipeline), r->bind_point);
            vkCmdBindPipeline(cmd, r->bind_point, r->pipeline);
            break;
        }
        case Op::kBindSets: {
            const auto* r = reinterpret_cast<const stream::BindSets*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* sets = tail<VkDescriptorSet>(q, r->n);
            const auto* dyn = tail<std::uint32_t>(q, r->ndynamic);
            op_marker(cmd, Op::kBindSets, r->n ? reinterpret_cast<std::uint64_t>(sets[0]) : 0, r->bind_point, static_cast<std::uint64_t>(r->first) << 32 | r->n);
            vkCmdBindDescriptorSets(cmd, r->bind_point, r->layout, r->first, r->n, sets, r->ndynamic, r->ndynamic ? dyn : nullptr);
            break;
        }
        case Op::kPushConstants: {
            const auto* r = reinterpret_cast<const stream::PushConstants*>(p);
            op_marker(cmd, Op::kPushConstants, r->stages, r->offset, r->size);
            vkCmdPushConstants(cmd, r->layout, r->stages, r->offset, r->size, p + round8(sizeof(*r)));
            break;
        }
        case Op::kUpdateSets: {
            const auto* r = reinterpret_cast<const stream::UpdateSets*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* ws = tail<VkWriteDescriptorSet>(q, r->n);
            const auto* fb = tail<std::int32_t>(q, r->n);
            const auto* fi = tail<std::int32_t>(q, r->n);
            const auto* bufs = tail<VkDescriptorBufferInfo>(q, r->nbuffers);
            const auto* imgs = tail<VkDescriptorImageInfo>(q, r->nimages);
            VkWriteDescriptorSet local[16];
            std::vector<VkWriteDescriptorSet> many;
            VkWriteDescriptorSet* w = local;
            if (r->n > 16) {
                many.resize(r->n);
                w = many.data();
            }
            for (std::uint32_t k = 0; k < r->n; ++k) {
                w[k] = ws[k];
                if (fb[k] >= 0) w[k].pBufferInfo = bufs + fb[k];
                if (fi[k] >= 0) w[k].pImageInfo = imgs + fi[k];
            }
            op_marker(cmd, Op::kUpdateSets, r->n, r->nbuffers, r->nimages);  // (on the host, at its place in the stream)
            vkUpdateDescriptorSets(g.device, r->n, w, 0, nullptr);
            break;
        }
        case Op::kDispatch: {
            const auto* r = reinterpret_cast<const stream::Dispatch*>(p);
            // A dispatch of the host's own (the depth copy's pass) has no marker of its own: its op's.
            if (!t_dispatch_marker) op_marker(cmd, Op::kDispatch, r->x, r->y, r->z);
            vkCmdDispatch(cmd, r->x, r->y, r->z);
            if (t_dispatch_marker && g.cmd_buffer_marker) {  // (host/gpu_markers.h: the ops after it are noted as after it)
                t_after = t_dispatch_marker;
                trace_mark(t_dispatch_marker);
            }
            t_dispatch_marker = 0;
            break;
        }
        case Op::kClearDepth: {
            const auto* r = reinterpret_cast<const stream::ClearDepth*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            op_marker(cmd, Op::kClearDepth, reinterpret_cast<std::uint64_t>(r->image), r->n);
            vkCmdClearDepthStencilImage(cmd, r->image, r->layout, &r->value, r->n, tail<VkImageSubresourceRange>(q, r->n));
            break;
        }
        case Op::kMarker: {
            const std::uint32_t value = reinterpret_cast<const stream::Marker*>(p)->value;
            gpu_write_markers(cmd, value);
            if ((value >> 30) == 2) t_dispatch_marker = value;  // a dispatch's: the ops after its dispatch are noted as after it
            break;
        }
        case Op::kMarkerWindow: record_marker_window(cmd, reinterpret_cast<const stream::Marker*>(p)->value); break;
        case Op::kHeldDraw: {
            const auto* r = reinterpret_cast<const stream::HeldDraw*>(p);
            op_marker(cmd, Op::kHeldDraw, r->count, r->instances);
            DrawCall call;
            call.kind = r->indexed ? DrawCall::kIndexed : DrawCall::kDirect;
            call.count = r->count;
            call.instances = r->instances;
            call.vertex_offset = r->vertex_offset;
            record_draw_call(cmd, call);
            break;
        }
        case Op::kCopyImage: {
            const auto* r = reinterpret_cast<const stream::CopyImage*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            op_marker(cmd, Op::kCopyImage, reinterpret_cast<std::uint64_t>(r->src), reinterpret_cast<std::uint64_t>(r->dst), r->n);
            if (r->blit) {
                record_blit_regions(cmd, r->src, r->src_layout, r->dst, r->dst_layout, r->n, tail<VkImageCopy>(q, r->n));
            } else {
                vkCmdCopyImage(cmd, r->src, r->src_layout, r->dst, r->dst_layout, r->n, tail<VkImageCopy>(q, r->n));
            }
            break;
        }
        case Op::kDispatchIndirect: {
            const auto* r = reinterpret_cast<const stream::DispatchIndirect*>(p);
            if (!t_dispatch_marker) op_marker(cmd, Op::kDispatchIndirect, reinterpret_cast<std::uint64_t>(r->buffer), r->offset);
            vkCmdDispatchIndirect(cmd, r->buffer, r->offset);
            if (t_dispatch_marker && g.cmd_buffer_marker) {  // (host/gpu_markers.h: the ops after it are noted as after it)
                t_after = t_dispatch_marker;
                trace_mark(t_dispatch_marker);
            }
            t_dispatch_marker = 0;
            break;
        }
        case Op::kPushBuffers: {
            const auto* r = reinterpret_cast<const stream::PushBuffers*>(p);
            const std::uint8_t* q = p + round8(sizeof(*r));
            const auto* bindings = tail<std::uint32_t>(q, r->n);
            const auto* infos = tail<VkDescriptorBufferInfo>(q, r->n);
            op_marker(cmd, Op::kPushBuffers, r->n ? reinterpret_cast<std::uint64_t>(infos[0].buffer) : 0, r->set, r->n);
            push_buffer_writes(cmd, r->bind_point, r->layout, r->set, r->n, bindings, infos);
            break;
        }
        case Op::kUpdateBuffer: {
            const auto* r = reinterpret_cast<const stream::UpdateBuffer*>(p);
            op_marker(cmd, Op::kUpdateBuffer, reinterpret_cast<std::uint64_t>(r->buffer), r->offset, r->size);
            vkCmdUpdateBuffer(cmd, r->buffer, r->offset, r->size, p + round8(sizeof(*r)));
            break;
        }
        case Op::kHostDraw: {
            const auto* r = reinterpret_cast<const stream::HostDraw*>(p);
            op_marker(cmd, Op::kHostDraw, r->vertices, r->area.extent.width, r->area.extent.height);
            vkCmdSetViewport(cmd, 0, 1, &r->viewport);
            vkCmdSetScissor(cmd, 0, 1, &r->area);
            vkCmdDraw(cmd, r->vertices, 1, 0, 0);
            break;
        }
        case Op::kCount: break;
        }
        at += h->bytes / 8;
    }
}

void recorder_thread() {
    host_thread_set_name("bb-record");
    host_thread_set_class(HostThreadClass::GpuFeed, "bb-record");  // with the command processor it serves
    host_thread_place(HostThreadRole::Recorder, "bb-record");
    // The wait's clocks measured now, on its own core and before any block (2 ms, once).
    (void)pause_ns();
#if defined(__x86_64__)
    if (g_line_wait != LineWait::kPause) (void)tsc_per_ns();
#endif
    const int spin_working = g_recorder_spin;
    std::uint64_t done = g_done.load(std::memory_order_acquire);
    for (;;) {
        if (gxvk_lists::splice()) gxvk_lists::keep_off_pool_cpus();  // (once the pool has its cores)
        std::uint64_t published = g_published.load(std::memory_order_acquire);
        if (published == done) {
            // Draws come in bursts a few microseconds apart: spin through
            // those, sleep through the gaps between frames. Resting at a cap
            // (host/recorder_rest.h) it sleeps almost at once, and is woken in
            // batches.
            const int spin = g_rest.load(std::memory_order_relaxed) ? recorder_rest::kRestSpin : spin_working;
            const std::uint64_t t0 = host_clock_monotonic_ns();
            {
                BB_ZONE("record: spin");
                published = wait_line(g_published, done, spin);
            }
            add_relaxed(g_spin_ns, host_clock_monotonic_ns() - t0);
            if (published == done) {
                add_relaxed(g_sleeps, 1);
                g_sleeping.store(true, std::memory_order_seq_cst);
                BB_ZONE("record: sleep");
                published_sleep(done);
                g_sleeping.store(false, std::memory_order_relaxed);
                continue;
            }
        }
        const std::uint64_t t1 = host_clock_monotonic_ns();
        BB_ZONE("record: replay");
        while (done < published) {
            replay_block(g_blocks[done % kBlocks]);
            g_last_block.store(done, std::memory_order_relaxed);
            ++done;
            // The driver may record into write-combined memory (AMD's
            // Windows driver does: its command chunks are GPU memory the
            // CPU writes through). Write-combining buffers are per core and
            // x86's ordering does not cover them - a release store is a
            // plain store - so without a store fence the command processor
            // could end and submit this command buffer while some of the
            // block's commands still sat in this core's buffers, and the
            // GPU ran whatever was in memory: a device loss in the title's
            // first frames on a Radeon 8060S, every run, while in-place
            // recording (the same commands, one thread) never was.
            write_combine_fence();
            g_done.store(done, std::memory_order_release);
        }
        add_relaxed(g_replay_ns, host_clock_monotonic_ns() - t1);
    }
}

void ensure_rings() {
    if (g_blocks) return;
    g_blocks = new Block[kBlocks];      // never freed: the thread runs until exit
    g_packets = new DrawPacket[kPackets];
}

void ensure_started() {
    ensure_rings();
    if (g_mode == kModeInline) {
        static const bool said = [] {
            host_log("recorder: blocks replayed in place as they are published (BBHOST_RECORDER_INLINE)%s",
                     g_submit_on ? "; the stream begins, ends and hands over the command buffers" : "");
            return true;
        }();
        (void)said;
    }
    if (g_mode != kModeThread || g_thread_started) return;
    g_thread_started = true;
    std::thread(recorder_thread).detach();
    host_log("recorder: draws are recorded on their own thread (BBHOST_RECORDER=0 records them in place); between blocks it waits "
             "with %s (BBHOST_RECORDER_MWAIT=0: pauses)",
             line_wait_name());
    if (g_submit_on) {
        host_log("recorder: it also begins, ends and hands over the command buffers (BBHOST_STREAM_SUBMIT=0: the command processor does); "
                 "%s",
                 g_fence_all ? "a store fence at every hand-over (BBHOST_STREAM_FENCE=kick: at submissions only)"
                             : "a store fence at submissions and after in-place recording (BBHOST_STREAM_FENCE=kick)");
    } else {
        host_log("recorder: the command processor begins, ends and submits the command buffers and records everything but the draws in "
                 "place (BBHOST_STREAM_SUBMIT=0)");
    }
}

// Waits for `ready`, waking a recorder that went to sleep with work unseen
// (publish's wake is not fenced: see there).
template <class F> std::uint64_t wait_recorder(F ready) {
    if (ready()) return 0;
    const std::uint64_t t0 = host_clock_monotonic_ns();
    for (std::uint64_t spins = 0; !ready(); ++spins) {
        if ((spins & 1023) == 0 && g_sleeping.load(std::memory_order_seq_cst)) published_wake();
        if (spins < (1u << 16)) {
            cpu_relax();
        } else {
            std::this_thread::yield();
        }
    }
    return host_clock_monotonic_ns() - t0;
}

Block& current_block() { return g_mode == kModeInline ? g_inline_block : g_blocks[g_published.load(std::memory_order_relaxed) % kBlocks]; }

// The block ops go into, opened when there is none (under g.mu).
Block& open_block() {
    if (g_block_open) return current_block();
    ensure_started();
    if (g_mode == kModeThread) {
        const std::uint64_t published = g_published.load(std::memory_order_relaxed);
        if (published - g_done_seen >= kBlocks) g_done_seen = g_done.load(std::memory_order_acquire);
        if (published - g_done_seen >= kBlocks) {
            ++g_counts.full_waits;
            wait_recorder([published] { return published - g_done.load(std::memory_order_acquire) < kBlocks; });
            g_done_seen = g_done.load(std::memory_order_acquire);
        }
    }
    Block& b = current_block();
    b.used = 0;
    b.ops = 0;
    b.kick = false;
    g_block_open = true;
    return b;
}

// Hands the open block over (under g.mu).
void publish_block(bool kick) {
    if (!g_block_open) return;
    Block& b = current_block();
    g_block_open = false;
    b.cmd = g.cmd_;
    b.kick = kick;
    ++g_counts.blocks;
    if (g_mode == kModeInline) {
        replay_block(b);
        return;
    }
    // R2/R3: what this core wrote for the GPU and for the recorder - host-
    // visible memory a submission reads, commands recorded in place, the
    // presenter's command buffer - leaves its write-combining buffers before
    // the recorder can act on this block.
    if (g_fence_all || kick || g_inplace_dirty) write_combine_fence();
    g_inplace_dirty = false;
    // A release store, not a locked add: that would wait here for this
    // draw's stores (its params blocks among them) to drain.
    g_published.store(g_published.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    if (kick) {
        // A submission is waited for (stream_wait_submitted, the presenter):
        // the recorder must not sleep through it. Against its store of
        // g_sleeping and load of g_published, both sequentially consistent.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (g_sleeping.load(std::memory_order_relaxed)) published_wake();
        g_rest_unwoken = 0;
    } else if (g_sleeping.load(std::memory_order_relaxed) &&
               recorder_rest::wake_now(g_rest.load(std::memory_order_relaxed), g_rest_unwoken)) {
        // Unfenced: the recorder may go to sleep with this block unseen; the
        // next publish or the drain that needs it wakes it. Resting at a cap,
        // only every recorder_rest::kRestBatch blocks: a kick, and any wait
        // on the recorder (wait_recorder, stream_wait_submitted), wakes it
        // regardless.
        published_wake();
    }
}

// Before an op: a packet holding commands goes first, so the op lands after
// them, and its draw goes on in a fresh packet (DrawCmds::split; under g.mu).
void before_op(void* site) {
    if (g.profile_gaps) profile_note_site_locked(site);  // BBHOST_GPU_PROFILE=2: an op is recorded by its caller too
    if (g_open && g_open->holds_commands()) g_open->split();
}

// A record of `payload` bytes appended to the open block; its payload.
void release_held(Op before);
std::uint8_t* append_record(Op kind, std::size_t payload) {
    if (g_held.on) [[unlikely]] release_held(kind);
    Block& b = open_block();
    const std::size_t bytes = sizeof(stream::Header) + round8(payload);
    const std::size_t words = bytes / 8;
    if (b.used + words > b.words.size()) {
        b.words.reserve(b.used, b.used + words, kBlockWhole, 256);
        g_block_growths.fetch_add(1, std::memory_order_relaxed);
    }
    auto* h = reinterpret_cast<stream::Header*>(&b.words[b.used]);
    h->kind = kind;
    h->site = 0;
    h->bytes = static_cast<std::uint32_t>(bytes);
    b.used += words;
    ++b.ops;
    ++g_counts.ops[static_cast<std::size_t>(kind)];
    ++g_appends;
    return reinterpret_cast<std::uint8_t*>(h + 1);
}

// The call kept back goes into the stream, ahead of a record of kind `before` (kCount: a command recorded in place).
void release_held(Op before) {
    g_held.on = false;
    ++g_held.counts.released;
    g_held.counts.last_before = stream::op_name(before);
    if (before == Op::kCount) g_held.counts.last_before = "a command in place";
    *reinterpret_cast<stream::HeldDraw*>(append_record(Op::kHeldDraw, sizeof(stream::HeldDraw))) = g_held.call;
}

// After a non-kick op: a block grown past kBlockWords goes now.
void after_op() {
    if (g_block_open && current_block().used >= kBlockWords) publish_block(false);
}

template <class T> T* put_struct(std::uint8_t*& at) {
    T* t = reinterpret_cast<T*>(at);
    at += round8(sizeof(T));
    return t;
}
template <class T> void put_array(std::uint8_t*& at, const T* src, std::size_t n) {
    if (n) std::memcpy(at, src, n * sizeof(T));
    at += round8(n * sizeof(T));
}

// The command buffer, for recording in place: everything published first and
// replayed (under g.mu). `site` is who records, for the census and
// BBHOST_GPU_PROFILE=2's gaps.
VkCommandBuffer in_place(void* site) {
    if (g.profile_gaps) profile_note_site_locked(site);
    if (g_census_on) ++g_census[site];
    if (g_mode != kModeOff && g_blocks) {
        // An open draw whose packet already holds commands goes first (and
        // goes on in a fresh packet: DrawCmds::split). Descriptor writes alone
        // need not: they only have to land before the draw's own binds, which
        // come after them in the same packet.
        if (g_open && g_open->holds_commands()) g_open->split();
        if (g_held.on) release_held(Op::kCount);
        publish_block(false);
        recorder_drain();
        front_other();  // (the recorder rests)
        if (g_mode == kModeThread) g_inplace_dirty = true;
    }
    ++g_inplace_seq;
    return g.cmd_;
}

bool warn_pnext(const char* what) {
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 4) host_log("stream: %s with a pNext chain; recorded in place", what);
    return true;
}

}  // namespace

bool stream_on() { return g_mode != kModeOff && g_submit_on; }
bool stream_split_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_STREAM_SPLIT");
        return !(e && e[0] == '0');
    }();
    return on;
}
bool recorder_enabled() { return g_mode != kModeOff; }

// ---- BBHOST_RUN_COMMIT: a forked run's packets (render.cpp run_commit) ----

bool recorder_threaded() { return g_mode == kModeThread; }

std::uint64_t recorder_reserve_packets(std::uint32_t n) {
    ensure_started();
    if (g_open) g_open->publish();  // one left open goes first, as at a draw's start
    // The last of them reuses the slot of packet number first + n - 1 - kPackets.
    if (g_pk_taken + n - g_pk_done_seen > kPackets) g_pk_done_seen = g_pk_done.load(std::memory_order_acquire);
    if (g_pk_taken + n - g_pk_done_seen > kPackets) {
        ++g_counts.packet_waits;
        publish_block(false);  // everything taken before them is in a published block
        const std::uint64_t need = g_pk_taken + n;
        wait_recorder([need] { return need - g_pk_done.load(std::memory_order_acquire) <= kPackets; });
        g_pk_done_seen = g_pk_done.load(std::memory_order_acquire);
    }
    const std::uint64_t first = g_pk_taken;
    g_pk_taken += n;
    return first;
}

std::uint64_t recorder_next_packet() { return g_pk_taken; }

void recorder_append_packet(std::uint64_t number) {
    std::uint8_t* at = append_record(Op::kDrawState, sizeof(stream::DrawState));
    put_struct<stream::DrawState>(at)->packet = number;
    after_op();
}

void recorder_publish_appended() { publish_block(false); }

// ---- Stage 4b.1b: the pool's list packets (render.cpp lists_commit / host_gpu_splice) ----

void list_packets_make() {
    std::call_once(g_list_made, [] {
        g_list_packets = new DrawPacket[kListPackets];
        g_list_spliced = new std::atomic<std::uint64_t>[kListPackets];
        g_list_replayed = new std::atomic<std::uint64_t>[kListPackets];
        for (std::uint64_t k = 0; k < kListPackets; ++k) {
            g_list_spliced[k].store(0, std::memory_order_relaxed);
            g_list_replayed[k].store(0, std::memory_order_relaxed);
        }
    });
}

std::string recorder_list_report() {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "list packets replayed after another %llu, binds left out %llu",
                  static_cast<unsigned long long>(g_list_chained.load()), static_cast<unsigned long long>(g_list_binds_skipped.load()));
    return buf;
}

void* recorder_list_packet(std::uint64_t index) {
    list_packets_make();
    return &g_list_packets[index % kListPackets];
}

bool recorder_list_packet_free(std::uint64_t index) {
    list_packets_make();
    const std::uint64_t k = index % kListPackets;
    const std::uint64_t spliced = g_list_spliced[k].load(std::memory_order_acquire);
    return !spliced || g_list_replayed[k].load(std::memory_order_acquire) == spliced;
}

void recorder_splice_list_packet(std::uint64_t index, std::uint64_t id, const std::uint32_t* params_offsets, std::uint32_t nparams, bool whole) {
    const std::uint64_t k = index % kListPackets;
    DrawPacket& p = g_list_packets[k];
    // Its params blocks' offsets: the commit put each block's index in the
    // set binding's dynamic offsets (gpu.cpp alloc_params_slot_locked).
    for (std::uint32_t i = 0; i < p.dynamic_count && i < 2; ++i) {
        if (p.dynamic[i] < nparams) p.dynamic[i] = params_offsets[p.dynamic[i]];
    }
    if (g_open) g_open->publish();  // one left open goes first, as at a draw's start
    g_list_spliced[k].store(id, std::memory_order_release);
    // Chained: the op before it is the list packet spliced just before, nothing recorded in place since.
    static std::uint64_t last_appends = ~0ull, last_inplace = ~0ull;  // (under g.mu)
    const bool chained = g_appends == last_appends && g_inplace_seq == last_inplace;
    std::uint8_t* at = append_record(Op::kListDraw, sizeof(stream::ListDraw));
    auto* r = put_struct<stream::ListDraw>(at);
    r->index = k;
    r->id = id;
    r->chained = chained ? 1 : 0;
    r->whole = whole ? 1 : 0;
    last_appends = g_appends;
    last_inplace = g_inplace_seq;
    after_op();
    // Handed over every eighth splice in a row (an op recorded in order after
    // them hands them over with its own): one publish - and at most one wake of
    // a sleeping recorder - for a run of them, not one each.
    static std::uint32_t since = 0;  // (under g.mu)
    if (++since >= 8) {
        since = 0;
        publish_block(false);
    }
}

// ---- Stage 4b.2: segments (render.cpp lists_segment / host_gpu_splice_segment) ----

// Whether list packet `index` holds a draw a segment can take as it is:
// nothing a pass or the stream around it must do - no descriptor writes, no
// pass change, no transfer or copies, no markers - and its draw.
bool recorder_list_packet_plain(std::uint64_t index) {
    list_packets_make();
    const DrawPacket& p = g_list_packets[index % kListPackets];
    return p.draw && p.taken_writes.empty() && p.writes.empty() && !p.end_pass && !p.begin_pass && !p.xfer_begin &&
           !p.xfer_end && !p.ncopies && !p.nregions && !p.marker && p.dynamic_count <= 2;
}

// The dynamic offsets list packet `index` binds its sets with: its params
// blocks' indices (0, 1) where it binds them (recorder_splice_list_packet's
// patch, here into `out` for a segment's own blocks).
std::uint32_t recorder_list_packet_dynamic(std::uint64_t index, std::uint32_t (&out)[2]) {
    const DrawPacket& p = g_list_packets[index % kListPackets];
    out[0] = p.dynamic[0];
    out[1] = p.dynamic[1];
    return p.dynamic_count;
}

// The command processor: a segment's list packets replayed here inline, chained
// - `n` of them, packet indices[k] spliced for token ids[k] with
// dynamic offsets dyn[k], drawn whole where whole[k] says so. Each packet is held from the pool until the recorder
// has replayed it (recorder_list_packet_free).
void recorder_splice_list_run(const std::uint64_t* indices, const std::uint64_t* ids, const std::uint32_t (*dyn)[2], const bool* whole, std::uint32_t n) {
    if (g_open) g_open->publish();
    for (std::uint32_t k = 0; k < n; ++k) g_list_spliced[indices[k] % kListPackets].store(ids[k], std::memory_order_release);
    std::uint8_t* at = append_record(Op::kListRun, round8(sizeof(stream::ListRun)) + round8(n * sizeof(stream::ListRunDraw)));
    stream::ListRun* r = put_struct<stream::ListRun>(at);
    r->n = n;
    r->pad = 0;
    auto* d = reinterpret_cast<stream::ListRunDraw*>(at);
    for (std::uint32_t k = 0; k < n; ++k) {
        d[k].index = static_cast<std::uint32_t>(indices[k] % kListPackets);
        d[k].whole = whole[k] ? 1 : 0;
        d[k].id = ids[k];
        d[k].dyn[0] = dyn[k][0];
        d[k].dyn[1] = dyn[k][1];
    }
    after_op();
    publish_block(false);
}

namespace {
// A note of the ring (host/gpu_markers.h) as one line: its kind, its words, the draw or dispatch before it.
std::string recorder_op_note_text_locked(const gpu_markers::Note& n) {
    using ull = unsigned long long;
    const auto a = static_cast<ull>(n.a), b = static_cast<ull>(n.b), c = static_cast<ull>(n.c);
    char w[200] = "";
    switch (static_cast<Op>(n.kind)) {
    case Op::kFill: std::snprintf(w, sizeof(w), "buffer 0x%llx at %llu, %llu bytes", a, b, c); break;
    case Op::kCopyBuffer: std::snprintf(w, sizeof(w), "buffer 0x%llx to buffer 0x%llx, %llu bytes", a, b, c); break;
    case Op::kCopyBufferToImage: std::snprintf(w, sizeof(w), "buffer 0x%llx to image 0x%llx, %llu regions", a, b, c); break;
    case Op::kCopyImageToBuffer: std::snprintf(w, sizeof(w), "image 0x%llx to buffer 0x%llx, %llu regions", a, b, c); break;
    case Op::kCopyImage:
        if (c >> 32) std::snprintf(w, sizeof(w), "image 0x%llx to image 0x%llx, a %llux%llu region", a, b, c >> 32, c & 0xffffffffu);
        else std::snprintf(w, sizeof(w), "image 0x%llx to image 0x%llx, %llu regions", a, b, c);
        break;
    case Op::kClearColor:
    case Op::kClearDepth: std::snprintf(w, sizeof(w), "image 0x%llx, %llu ranges", a, b); break;
    case Op::kBarrier:
        std::snprintf(w, sizeof(w), "stages 0x%llx to 0x%llx; %llu memory, %llu buffer, %llu image barriers", a, b, c >> 32, (c >> 16) & 0xffff,
                      c & 0xffff);
        break;
    case Op::kTransferBarrier: std::snprintf(w, sizeof(w), "%s", a ? "into the transfer stage" : "out of the transfer stage"); break;
    case Op::kEndRendering: std::snprintf(w, sizeof(w), "%s", a ? "with its barrier" : "its barrier left for later"); break;
    case Op::kBeginRendering: std::snprintf(w, sizeof(w), "%llu colour attachments%s, %llux%llu", a, b ? " and depth" : "", c >> 32, c & 0xffffffffu); break;
    case Op::kResetQueries: std::snprintf(w, sizeof(w), "pool 0x%llx, queries %llu..+%llu", a, b, c); break;
    case Op::kBeginQuery:
    case Op::kEndQuery:
    case Op::kTimestamp: std::snprintf(w, sizeof(w), "pool 0x%llx, query %llu", a, b); break;
    case Op::kCopyQueryResults: std::snprintf(w, sizeof(w), "pool 0x%llx from query %llu into buffer 0x%llx", a, b, c); break;
    case Op::kUpdateBuffer: std::snprintf(w, sizeof(w), "buffer 0x%llx at %llu, %llu bytes", a, b, c); break;
    case Op::kListDraw: std::snprintf(w, sizeof(w), "list packet %llu (token %llu)", a, b); break;
    case Op::kListRun: std::snprintf(w, sizeof(w), "%llu list packets", a); break;
    case Op::kBindPipeline: std::snprintf(w, sizeof(w), "pipeline 0x%llx (%s)", a, b == VK_PIPELINE_BIND_POINT_COMPUTE ? "compute" : "graphics"); break;
    case Op::kBindSets:
        std::snprintf(w, sizeof(w), "set 0x%llx and %llu more from %llu (%s)", a, (c & 0xffffffffu) ? (c & 0xffffffffu) - 1 : 0, c >> 32,
                      b == VK_PIPELINE_BIND_POINT_COMPUTE ? "compute" : "graphics");
        break;
    case Op::kPushConstants: std::snprintf(w, sizeof(w), "stages 0x%llx, %llu bytes at %llu", a, c, b); break;
    case Op::kUpdateSets: std::snprintf(w, sizeof(w), "%llu writes (%llu buffers, %llu images), on the host", a, b, c); break;
    case Op::kDispatch: std::snprintf(w, sizeof(w), "the host's own, %llux%llux%llu groups", a, b, c); break;
    case Op::kDispatchIndirect: std::snprintf(w, sizeof(w), "the host's own, arguments in buffer 0x%llx at %llu", a, b); break;
    case Op::kPushBuffers: std::snprintf(w, sizeof(w), "buffer 0x%llx and %llu more into set %llu", a, c ? c - 1 : 0, b); break;
    case Op::kHostDraw: std::snprintf(w, sizeof(w), "%llu vertices over %llux%llu", a, b, c); break;
    case Op::kForeignSubmit: std::snprintf(w, sizeof(w), "the presenter's command buffer, its %s", a ? "end" : "start"); break;
    case Op::kMarkerWindow: std::snprintf(w, sizeof(w), "the markers' window %llu %s", a, b ? "begins" : "ends"); break;
    default: break;
    }
    const unsigned kind = n.after >> 30;
    char after[64] = "";
    if (kind == 1 || kind == 2) std::snprintf(after, sizeof(after), "; after %s %u", kind == 1 ? "draw" : "dispatch", n.after & 0x3fffffffu);
    return std::string(stream::op_name(static_cast<Op>(n.kind))) + (w[0] ? " - " : "") + w + after;
}

}  // namespace

// A note of an op recorded in a command buffer of another thread's (the presenter's, which the stream submits in its
// order: kForeignSubmit), numbered from the same ring (host/gpu_markers.h).
std::uint32_t recorder_note_op(std::uint16_t kind, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    std::uint32_t seq;
    std::string traced;
    static std::atomic<int> traces{0};
    const bool trace = !marker_trace().prefix.empty() && traces.fetch_add(1, std::memory_order_relaxed) < 4;
    {
        std::lock_guard<std::mutex> lk(g_op_notes_mu);
        seq = g_op_notes.note(kind, 0, a, b, c);
        if (trace) traced = recorder_op_note_text_locked(*g_op_notes.find(seq));
    }
    if (trace) host_log("marker trace: op %u (another thread's): %s", seq, traced.c_str());
    return seq;
}

namespace {
// The notes' lock for a report: tried for up to ~50 ms, never waited on beyond that - a device-loss report must not stop
// behind a thread that holds it (the recorder holds it only while it writes a note).
bool notes_try_lock(std::unique_lock<std::mutex>& lk) {
    for (int k = 0; k < 500; ++k) {
        if (lk.try_lock()) return true;
        host_sleep_us(100);
    }
    return false;
}
}  // namespace

// The recorder's note of op `seq` (host/gpu_markers.h) as one line.
std::string recorder_op_note_text(std::uint32_t seq) {
    std::unique_lock<std::mutex> lk(g_op_notes_mu, std::defer_lock);
    if (!notes_try_lock(lk)) return std::string();
    const gpu_markers::Note* f = g_op_notes.find(seq);
    return f ? recorder_op_note_text_locked(*f) : std::string();
}

std::string recorder_note_text(const gpu_markers::Note& n, bool with_after) {
    gpu_markers::Note m = n;  // (a copy: formatted without the ring's lock)
    if (!with_after) m.after = 0;
    return recorder_op_note_text_locked(m);
}

std::string recorder_note_waits_for(const gpu_markers::Note& n) {
    switch (static_cast<Op>(n.kind)) {
    case Op::kTransferBarrier: return n.a ? "everything before it has finished" : "the copies and fills before it have finished";
    case Op::kCopyOrderBarrier: return "the copies and fills before it have finished";  // transfer to transfer
    case Op::kEndRendering: return n.a ? "the draws before it have finished" : "";        // its pass barrier
    case Op::kBarrier: {
        if (n.a & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) return "everything before it has finished";
        char w[96];
        std::snprintf(w, sizeof(w), "the work of stages 0x%llx before it has finished", static_cast<unsigned long long>(n.a));
        return w;
    }
    default: return "";
    }
}

int recorder_note_buffers(const gpu_markers::Note& n, NoteBuffer (&out)[2]) {
    const auto one = [&](int i, std::uint64_t buffer, std::uint64_t offset, std::uint64_t bytes, bool known, bool writes) {
        out[i] = NoteBuffer{buffer, offset, bytes, known, writes};
    };
    switch (static_cast<Op>(n.kind)) {
    case Op::kFill:
    case Op::kUpdateBuffer: one(0, n.a, n.b, n.c, true, true); return 1;
    case Op::kCopyBuffer:  // (the note keeps no offsets: the replay's hot path notes the size alone)
        one(0, n.a, 0, n.c, false, false);
        one(1, n.b, 0, n.c, false, true);
        return 2;
    case Op::kCopyBufferToImage: one(0, n.a, 0, 0, false, false); return 1;
    case Op::kCopyImageToBuffer: one(0, n.b, 0, 0, false, true); return 1;
    case Op::kCopyQueryResults: one(0, n.c, 0, 0, false, true); return 1;
    case Op::kDispatchIndirect: one(0, n.a, n.b, 12, true, false); return 1;
    default: return 0;
    }
}

// The last op number given to an op of the stream with the front end's word (host/gpu_markers.h, word_on), 0 before any.
std::uint32_t recorder_last_op_note() {
    std::lock_guard<std::mutex> lk(g_op_notes_mu);
    std::uint32_t seq = g_op_notes.last;
    for (std::uint32_t steps = 0; seq && steps < 4096; --seq, ++steps) {
        const gpu_markers::Note* n = g_op_notes.find(seq);
        if (!n) break;
        const Op kind = static_cast<Op>(n->kind);
        if (kind != Op::kForeignSubmit && word_on(kind)) return seq;
    }
    return 0;
}

// The ops around the front end's word (gpu_internal.h OpWindow). A barrier
// holds the front end for the draw when its source stages take in a draw's
// last ones (the pass end's and the pass barrier's all-graphics, the transfer
// barrier's all-commands), for a dispatch when they take in the compute stage.
// The ops after the word are those noted after `started` when it is a draw's,
// a dispatch's or a window's beginning, else after the word's own draw or
// dispatch (a submission's mark does not move it).
OpWindow recorder_op_window(std::uint32_t started, std::uint32_t reached, std::size_t max_after) {
    const unsigned kind = started >> 30;
    const bool inferable = kind == 1 || kind == 2 || (kind == 0 && (started & 1));
    const auto classify = [kind](const gpu_markers::Note& n) -> int {
        constexpr std::uint64_t kDrawEnds = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        constexpr std::uint64_t kDispatchEnds =
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        switch (static_cast<Op>(n.kind)) {
        case Op::kForeignSubmit: return gpu_markers::kOtherThread;
        case Op::kTransferBarrier: return n.a ? gpu_markers::kHolds : gpu_markers::kPlain;  // into the transfer stage: from all commands
        case Op::kEndRendering: return n.a && kind == 1 ? gpu_markers::kHolds : gpu_markers::kPlain;  // with its pass barrier
        case Op::kBarrier: return (n.a & (kind == 2 ? kDispatchEnds : kDrawEnds)) ? gpu_markers::kHolds : gpu_markers::kPlain;
        default: return gpu_markers::kPlain;
        }
    };
    const auto word = [](const gpu_markers::Note& n) { return word_on(static_cast<Op>(n.kind)); };
    OpWindow w;
    std::unique_lock<std::mutex> lk(g_op_notes_mu, std::defer_lock);
    if (!reached || !notes_try_lock(lk)) return w;
    w.read = true;
    if (const gpu_markers::Note* n = g_op_notes.find(reached)) w.word = *n;
    w.other = w.word.seq && classify(w.word) == gpu_markers::kOtherThread;
    if (w.other) return w;  // the presenter's: its place among the stream's ops is not known
    if (inferable) {
        w.reach = gpu_markers::reach_after(g_op_notes, started, reached, classify);
        std::uint32_t seq = w.reach.first;
        for (std::uint32_t steps = 0; w.reach.ops && seq != reached && steps < 4096; ++steps) {
            if (const gpu_markers::Note* n = g_op_notes.find(seq); n && classify(*n) != gpu_markers::kOtherThread) w.before.push_back(*n);
            if (++seq == 0) seq = 1;
        }
    }
    if (inferable || w.word.seq) {
        w.past = gpu_markers::past_word(g_op_notes, reached, inferable ? started : w.word.after, static_cast<std::uint32_t>(max_after), classify,
                                        word, [&w](const gpu_markers::Note& n) { w.after.push_back(n); });
        if (const gpu_markers::Note* s = w.past.stop ? g_op_notes.find(w.past.stop) : nullptr) w.stop = *s;
    }
    return w;
}

// BBHOST_TEST_LOSS_REPORT's words (gpu.cpp test_loss_report): newest first, a transfer barrier out after a draw whose
// batch holds copies and fills (else fills; else after no draw), not among the newest notes (the ops after the word are
// what it shows).
TestWords recorder_test_words() {
    TestWords t;
    std::unique_lock<std::mutex> lk(g_op_notes_mu, std::defer_lock);
    if (!notes_try_lock(lk)) return t;
    t.noted = g_op_notes.last;
    int best = -1;
    std::uint32_t seq = g_op_notes.last;
    for (std::uint32_t steps = 0; seq && steps < 4096; --seq, ++steps) {
        const gpu_markers::Note* n = g_op_notes.find(seq);
        if (!n) break;
        if (static_cast<Op>(n->kind) != Op::kTransferBarrier) continue;
        if (n->a) {
            if (!t.in) t.in = seq;
            continue;
        }
        if (steps < 16) continue;
        std::uint32_t copies = 0, fills = 0;
        for (std::uint32_t s = seq - 1, k = 0; s && k < 4096; --s, ++k) {
            const gpu_markers::Note* m = g_op_notes.find(s);
            if (!m || m->after != n->after) break;
            copies += static_cast<Op>(m->kind) == Op::kCopyBuffer;
            fills += static_cast<Op>(m->kind) == Op::kFill;
        }
        // (After a draw first; the stream self-test's draws have no markers, its ops follow the window's beginning.)
        const int score = ((n->after >> 30) == 1 ? 4 : 0) + (copies && fills ? 2 : fills ? 1 : 0);
        if (score > best) {
            best = score;
            t.out = seq;
            t.out_after = n->after;
            t.out_copies = copies;
            t.out_fills = fills;
        }
        if (best == 6 && t.in) break;
    }
    return t;
}

void recorder_drain() {
    if (g_mode != kModeThread || !g_blocks) return;
    const std::uint64_t published = g_published.load(std::memory_order_relaxed);  // only the g.mu holder publishes
    ++g_counts.drains;
    if (g_done.load(std::memory_order_acquire) == published) return;
    ++g_counts.drain_waits;
    g_counts.drain_ns += wait_recorder([published] { return g_done.load(std::memory_order_acquire) == published; });
}

void stream_drain_published() {
    if (g_mode != kModeThread || !g_blocks) return;
    const std::uint64_t published = g_published.load(std::memory_order_acquire);
    wait_recorder([published] { return g_done.load(std::memory_order_acquire) >= published; });
}

void stream_wait_submitted(std::uint64_t serial) {
    if (stream_submitted_serial() > serial) return;
    // The submission's kEndSubmit was published with a kick; the recorder
    // replays it and bb-submit submits it. With 16 slots this rarely waits,
    // but a flush waits for the submission it just made. The same holds when
    // the command processor hands its submissions to bb-submit itself
    // (BBHOST_STREAM_SUBMIT=0, BBHOST_RECORDER=0): a fence waited for while
    // bb-submit was still submitting it was used on two threads at once
    // (vkQueueSubmit's fence must be externally synchronised), which the
    // validation layer reports and AMD's driver answered once with a
    // 10-second timeout in the self-test.
    ++g_counts.submitted_waits;
    slow_calls::Scope timed(kSubmittedSite, 0, true);  // a slow call's, its clock reads the count's too
    for (std::uint64_t spins = 0; stream_submitted_serial() <= serial; ++spins) {
        if ((spins & 1023) == 0 && g_mode == kModeThread && g_sleeping.load(std::memory_order_seq_cst)) published_wake();
        if (spins < 4096) {
            cpu_relax();
        } else if (spins < 8192) {
            std::this_thread::yield();
        } else {
            host_sleep_us(20);
        }
    }
    g_counts.submitted_wait_ns += timed.end();
}

std::string stream_last_op() {
    if (!g_blocks || g_mode == kModeOff) return {};
    const std::uint32_t k = g_last_kind.load(std::memory_order_relaxed);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "the recorder's last op: %s in block %llu (%llu published, %llu replayed), last submission handed over %lld",
                  k < static_cast<std::uint32_t>(Op::kCount) ? stream::op_name(static_cast<Op>(k)) : "none",
                  static_cast<unsigned long long>(g_last_block.load()), static_cast<unsigned long long>(g_published.load()),
                  static_cast<unsigned long long>(g_done.load()), static_cast<long long>(g_last_serial.load()));
    return buf;
}

bool stream_test_set_mode(int mode, bool submit) {
    // Only between rounds of the self-test: nothing open, nothing recording.
    if (g_open || g_block_open || g.recording) return false;
    if (g_mode == kModeThread && g_blocks) stream_drain_published();
    g_mode = mode == 0 ? kModeOff : mode == 1 ? kModeInline : kModeThread;
    g_submit_on = submit && g_mode != kModeOff;
    ensure_started();
    return true;
}

StreamTestCounts stream_test_counts() {
    StreamTestCounts c;
    c.blocks = g_counts.blocks;
    c.draws = g_counts.ops[static_cast<std::size_t>(Op::kDrawState)];
    for (std::uint64_t n : g_counts.ops) c.ops += n;
    c.submits = g_counts.ops[static_cast<std::size_t>(Op::kEndSubmit)];
    c.drains = g_counts.drains;
    c.drain_waits = g_counts.drain_waits;
    return c;
}

VkCommandBuffer g_cmd() { return in_place(__builtin_return_address(0)); }

}  // namespace gpu

bool host_gpu_recorder_ns(std::uint64_t* replay_ns, std::uint64_t* spin_ns) {
    using namespace gpu;
    if (g_mode != kModeThread || !g_blocks) return false;
    *replay_ns = g_replay_ns.load(std::memory_order_relaxed);
    *spin_ns = g_spin_ns.load(std::memory_order_relaxed);
    return true;
}

namespace {
std::atomic<int> g_rest_test{-1};
// BBHOST_RECORDER_REST: 1 the rule (unset), 0 never rests, 2 always rests.
const int g_rest_env = [] {
    const char* e = std::getenv("BBHOST_RECORDER_REST");
    if (!e || !*e) return 1;
    if (std::strcmp(e, "always") == 0) return 2;
    return e[0] == '0' ? 0 : 1;
}();
}
void host_gpu_recorder_test_rest(int rest) { g_rest_test.store(rest, std::memory_order_relaxed); }
namespace gpu {
bool recorder_rest_reads_gpu_load() { return g_mode == kModeThread && g_rest_env == 1; }
}  // namespace gpu

void host_gpu_recorder_paced(std::uint64_t wait_ns, float cap_fps, bool loading) {
    using namespace gpu;
    const int test = g_rest_test.load(std::memory_order_relaxed);
    const int mode = test < 0 ? g_rest_env : test ? 2 : 0;
    if (g_mode != kModeThread || !g_blocks) return;
    const std::uint64_t now = host_clock_monotonic_ns();
    if (!mode) {
        if (g_rest.load(std::memory_order_relaxed)) {  // a test's turn without the rest
            const std::uint64_t at = g_rest_at.load(std::memory_order_relaxed);
            g_rest.store(false, std::memory_order_relaxed);
            g_rest_ns.fetch_add(at && now > at ? now - at : 0, std::memory_order_relaxed);
        }
        return;
    }
    if (mode == 2) {
        if (!g_rest.load(std::memory_order_relaxed)) {
            g_rest_at.store(now, std::memory_order_relaxed);
            g_rest.store(true, std::memory_order_relaxed);
            g_rests.fetch_add(1, std::memory_order_relaxed);
            static int said = 0;
            if (said++ < 2) host_log("recorder: rests from here on (BBHOST_RECORDER_REST=always, or a test's turn)");
        }
        return;
    }
    // The main thread's alone: windows of half a second (or 120 frames), each decided by host/recorder_rest.h.
    static std::uint64_t last = 0, win_ns = 0, win_wait = 0, frames = 0, gpu_at = 0, cp_at = 0;
    static bool win_loading = false, gpu_known = false;
    static recorder_rest::State state;
    static int logs = 0;
    if (!last) {
        last = now;
        const GpuBusy b = host_gpu_busy();
        gpu_known = b.on;
        gpu_at = b.busy_ns;
        cp_at = gxvk_lists::cp_cpu_ns();
        return;
    }
    win_ns += now - last;
    last = now;
    win_wait += wait_ns;
    win_loading = win_loading || loading;
    ++frames;
    if (win_ns < 500'000'000ull && frames < 120) return;
    const double slack = static_cast<double>(win_wait) / static_cast<double>(win_ns);
    const double fps = static_cast<double>(frames) * 1e9 / static_cast<double>(win_ns);
    const GpuBusy b = host_gpu_busy();
    const double gpu = b.on && gpu_known ? static_cast<double>(b.busy_ns - gpu_at) / static_cast<double>(win_ns) : -1.0;
    gpu_known = b.on;
    gpu_at = b.busy_ns;
    // The command processor's busy share: bb-cp0's CPU time, on every setup (its jobs' time would take in its waits for
    // the GPU - 98-101% of the window on the Radeon 680M at 32-37 fps, the thread busy 29-44%).
    const std::uint64_t cp_now = gxvk_lists::cp_cpu_ns();
    const double cp = cp_now && cp_at ? static_cast<double>(cp_now - cp_at) / static_cast<double>(win_ns) : -1.0;
    cp_at = cp_now;
    const bool was = state.resting(), was_loading = win_loading;
    const bool rest = recorder_rest::step(state, slack, gpu, cp, win_loading);
    win_ns = win_wait = frames = 0;
    win_loading = false;
    if (rest == was) return;
    if (rest) {
        g_rest_at.store(now, std::memory_order_relaxed);
        g_rest.store(true, std::memory_order_relaxed);
        g_rests.fetch_add(1, std::memory_order_relaxed);
        if (logs++ < 48) {
            char why[160];
            if (state.cap)
                std::snprintf(why, sizeof(why), "the frame waits %.0f%% of its time for its cap (%.0f fps at %.0f)", 100.0 * slack, fps,
                              static_cast<double>(cap_fps));
            else if (cp >= 0)
                std::snprintf(why, sizeof(why), "the frame is the GPU's (busy %.0f%% of the window, %.0f fps; the command processor %.0f%%)",
                              100.0 * gpu, fps, 100.0 * cp);
            else
                std::snprintf(why, sizeof(why), "the frame is the GPU's (busy %.0f%% of the window, %.0f fps)", 100.0 * gpu, fps);
            host_log("recorder: rests - %s: it spins %d pauses before it sleeps and is woken every %u blocks or at a submission "
                     "(BBHOST_RECORDER_REST=0: never)",
                     why, recorder_rest::kRestSpin, recorder_rest::kRestBatch);
        }
    } else {
        const std::uint64_t at = g_rest_at.load(std::memory_order_relaxed);
        g_rest.store(false, std::memory_order_relaxed);
        g_rest_ns.fetch_add(at && now > at ? now - at : 0, std::memory_order_relaxed);
        if (logs++ < 48)
            host_log("recorder: works again after %.1f s - the frame waits %.0f%% of its time (%.0f fps, cap %.0f), the GPU busy %s, "
                     "the command processor %s%s",
                     at && now > at ? static_cast<double>(now - at) / 1e9 : 0.0, 100.0 * slack, fps, static_cast<double>(cap_fps),
                     gpu >= 0 ? (std::to_string(static_cast<int>(100.0 * gpu + 0.5)) + "%").c_str() : "-",
                     cp >= 0 ? (std::to_string(static_cast<int>(100.0 * cp + 0.5)) + "%").c_str() : "-",
                     was_loading ? "; a loading screen" : "");
    }
}

namespace gpu {

std::string walls_first_report() {
    const FrontCounts& c = g_front_counts;
    const auto n = [](const std::atomic<std::uint64_t>& v) { return static_cast<unsigned long long>(v.load(std::memory_order_relaxed)); };
    const double passes = static_cast<double>(c.passes.load(std::memory_order_relaxed));
    if (passes <= 0) return {};
    char b[512];
    std::snprintf(b, sizeof(b),
                  "%llu passes begun with the depth of their walls (BBHOST_DEPTH_FIRST): %.1f of the first %.1f draws of each had some, %.1f ranges of %.0f "
                  "triangles in all; no more after a draw whose tests are not plain in %llu, one that may leave something standing in %llu, something else than a "
                  "draw in %llu, open to the end in %llu",
                  n(c.passes), static_cast<double>(n(c.walled)) / passes, static_cast<double>(n(c.draws)) / passes, static_cast<double>(n(c.ranges)) / passes,
                  static_cast<double>(n(c.triangles)) / passes, n(c.ended[depth_first::kTests]), n(c.ended[depth_first::kLeft]), n(c.ended[depth_first::kOther]),
                  n(c.ended[depth_first::kOpen]));
    std::string out = b;
    std::vector<std::pair<std::string, std::uint64_t>> enders;
    {
        std::lock_guard<std::mutex> lk(g_front_enders_mu);
        enders.assign(g_front_enders.begin(), g_front_enders.end());
    }
    std::sort(enders.begin(), enders.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    for (std::size_t k = 0; k < enders.size() && k < 6; ++k) {
        out += (k ? ", " : "; the draws that ended it: ") + enders[k].first + " " + std::to_string(enders[k].second);
    }
    if (n(c.not_compared)) out += "; " + std::to_string(n(c.not_compared)) + " not compared: something in them that cannot be drawn twice";
    return out;
}

std::string recorder_report() {
    if (!g_blocks) return std::string();
    struct Last {
        Counts c;
        std::uint64_t spin = 0, replay = 0, sleeps = 0, endbegin_ns = 0, endbegin_n = 0, retire_ns = 0, retires = 0, fence_ns = 0, submits = 0;
        std::uint64_t flip = 0, rested = 0;
    };
    static Last last;
    const Counts& c = g_counts;
    const Counts& l = last.c;
    const auto ull = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    const auto op = [&](Op k) { return c.ops[static_cast<std::size_t>(k)] - l.ops[static_cast<std::size_t>(k)]; };
    std::uint64_t all = 0;
    for (std::size_t k = 0; k < static_cast<std::size_t>(Op::kCount); ++k) all += c.ops[k] - l.ops[k];
    const std::uint64_t fills = op(Op::kFill);
    const std::uint64_t barriers = op(Op::kBarrier) + op(Op::kTransferBarrier) + op(Op::kCopyOrderBarrier);
    const std::uint64_t copies = op(Op::kCopyBuffer) + op(Op::kCopyBufferToImage) + op(Op::kCopyImageToBuffer);
    const std::uint64_t passes = op(Op::kEndRendering) + op(Op::kBeginRendering);
    const std::uint64_t queries = op(Op::kResetQueries) + op(Op::kBeginQuery) + op(Op::kEndQuery) + op(Op::kCopyQueryResults) + op(Op::kTimestamp);
    const std::uint64_t submits = op(Op::kEndSubmit) + op(Op::kForeignSubmit) + op(Op::kBegin);
    const std::uint64_t draws = op(Op::kDrawState);
    const std::uint64_t spin = g_spin_ns.load(), replay = g_replay_ns.load(), sleeps = g_sleeps.load();
    const std::uint64_t rested = rest_ns_total(host_clock_monotonic_ns());
    const StreamStats& s = g_stream_stats;
    const std::uint64_t eb_ns = s.endbegin_ns.load(), eb_n = s.endbegin_n.load(), r_ns = s.retire_ns.load(), r_n = s.retires.load(),
                        f_ns = s.fence_ns.load(), subs = s.submits.load();
    const std::uint64_t flip = hle_video_flip_count();
    char buf[1400];
    int n = std::snprintf(
        buf, sizeof(buf),
        "recorder: %llu draws replayed; %llu drains, %llu of them waited; %llu waits for a free packet. This window: %llu blocks "
        "(%llu draws), %llu ops (fill %llu, barrier %llu, copy %llu, pass %llu, query %llu, begin/submit %llu, other %llu); drains %llu "
        "(%llu waited, %llu us); submitted-waits %llu (%llu us); waits for a free block %llu / packet %llu; recorder spin %llu ms, "
        "replay %llu ms, sleeps %llu, resting %llu ms; blocks' words allocated %llu%s",
        ull(g_pk_done.load()), ull(c.drains), ull(c.drain_waits), ull(c.packet_waits), ull(c.blocks - l.blocks), ull(draws), ull(all),
        ull(fills), ull(barriers), ull(copies), ull(passes), ull(queries), ull(submits),
        ull(all - fills - barriers - copies - passes - queries - submits - draws), ull(c.drains - l.drains), ull(c.drain_waits - l.drain_waits),
        ull((c.drain_ns - l.drain_ns) / 1000), ull(c.submitted_waits - l.submitted_waits), ull((c.submitted_wait_ns - l.submitted_wait_ns) / 1000),
        ull(c.full_waits - l.full_waits), ull(c.packet_waits - l.packet_waits), ull((spin - last.spin) / 1000000),
        ull((replay - last.replay) / 1000000), ull(sleeps - last.sleeps), ull((rested - last.rested) / 1000000),
        ull(g_block_growths.load(std::memory_order_relaxed)), g_mode == kModeOff ? " (recorder off)" : g_mode == kModeInline ? " (inline)" : stream_on() ? "" : " (BBHOST_STREAM_SUBMIT=0)");
    // What a submission costs on its way, wherever it runs.
    const std::uint64_t ns = subs - last.submits;
    if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
        n += std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                           "\n[bbhost]   submit: %llu, end+begin %llu us (%.1f us each), retire %llu us (%llu retired; fence %llu us)", ull(ns),
                           ull((eb_ns - last.endbegin_ns) / 1000),
                           eb_n > last.endbegin_n ? static_cast<double>(eb_ns - last.endbegin_ns) / 1000.0 / static_cast<double>(eb_n - last.endbegin_n) : 0.0,
                           ull((r_ns - last.retire_ns) / 1000), ull(r_n - last.retires), ull((f_ns - last.fence_ns) / 1000));
    }
    std::string out = buf;
    if (g_census_on && !g_census.empty()) {
        // The in-place recording sites, the top twelve, as offsets in
        // bbhost's image (tools/gpu_gaps.py --census names them).
        std::vector<std::pair<void*, std::uint64_t>> v(g_census.begin(), g_census.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        const double flips = flip > last.flip ? static_cast<double>(flip - last.flip) : 1.0;
        char head[96];
        std::snprintf(head, sizeof(head), "\n[bbhost]   cmd census (draws split %llu):", ull(g_splits));
        out += head;
        for (std::size_t i = 0; i < v.size() && i < 12; ++i) {
            char e[64];
            std::snprintf(e, sizeof(e), " %llx=%.1f/flip", ull(reinterpret_cast<std::uintptr_t>(v[i].first) - host_image_base()),
                          static_cast<double>(v[i].second) / flips);
            out += e;
        }
        g_census.clear();
    }
    last.c = c;
    last.spin = spin;
    last.replay = replay;
    last.sleeps = sleeps;
    last.rested = rested;
    last.endbegin_ns = eb_ns;
    last.endbegin_n = eb_n;
    last.retire_ns = r_ns;
    last.retires = r_n;
    last.fence_ns = f_ns;
    last.submits = subs;
    last.flip = flip;
    return out;
}


// ---- Rec: the command processor's vkCmd* calls, as ops of the stream ----
//
// Each mirrors its vkCmd* call without the command buffer. With the stream
// on it appends a record (the arrays copied in); otherwise it records in
// place on g_cmd()'s command buffer, so one call site serves both.

#define REC_SITE __builtin_return_address(0)

Rec& rec() {
    static Rec r;
    return r;
}

void Rec::begin(VkCommandBuffer cmd) {
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBegin, sizeof(stream::Begin));
    put_struct<stream::Begin>(at)->cmd = cmd;
    after_op();
}

void Rec::end_submit(const stream::EndSubmit& s) {
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kEndSubmit, sizeof(stream::EndSubmit));
    *put_struct<stream::EndSubmit>(at) = s;
    publish_block(true);
}

void Rec::cut(const stream::Cut& cut) {
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCut, sizeof(stream::Cut));
    *put_struct<stream::Cut>(at) = cut;
    publish_block(false);  // (a block is one command buffer's)
    g.cmd_ = cut.rest;
}

std::uint64_t Rec::foreign_submit(VkCommandBuffer cmd, VkSemaphore wait, VkPipelineStageFlags wait_stage, VkSemaphore signal, VkFence fence,
                                  PresenterHold hold, std::uint64_t hold_arg) {
    static std::uint64_t next = 0;  // under g.mu
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kForeignSubmit, sizeof(stream::ForeignSubmit));
    stream::ForeignSubmit* r = put_struct<stream::ForeignSubmit>(at);
    *r = stream::ForeignSubmit{};
    r->cmd = cmd;
    r->wait = wait;
    r->wait_stage = wait_stage;
    r->signal = signal;
    r->fence = fence;
    r->hold = hold;
    r->hold_arg = hold_arg;
    r->id = ++next;
    const std::uint64_t id = r->id;
    publish_block(true);  // (inline: replayed here, and the record may be reused after)
    return id;
}

void Rec::pipeline_barrier(VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags dep, std::uint32_t nmem,
                           const VkMemoryBarrier* mem, std::uint32_t nbuf, const VkBufferMemoryBarrier* buf, std::uint32_t nimg,
                           const VkImageMemoryBarrier* img) {
    bool chained = false;
    for (std::uint32_t k = 0; k < nmem; ++k) chained |= mem[k].pNext != nullptr;
    for (std::uint32_t k = 0; k < nbuf; ++k) chained |= buf[k].pNext != nullptr;
    for (std::uint32_t k = 0; k < nimg; ++k) chained |= img[k].pNext != nullptr;
    if (!stream_on() || (chained && warn_pnext("a barrier"))) {
        vkCmdPipelineBarrier(in_place(REC_SITE), src, dst, dep, nmem, mem, nbuf, buf, nimg, img);
        return;
    }
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBarrier, round8(sizeof(stream::Barrier)) + round8(nmem * sizeof(VkMemoryBarrier)) +
                                                       round8(nbuf * sizeof(VkBufferMemoryBarrier)) + round8(nimg * sizeof(VkImageMemoryBarrier)));
    *put_struct<stream::Barrier>(at) = stream::Barrier{src, dst, dep, nmem, nbuf, nimg};
    put_array(at, mem, nmem);
    put_array(at, buf, nbuf);
    put_array(at, img, nimg);
    after_op();
}

namespace {
void flag_op(Op kind, std::uint32_t value, void* site) {
    before_op(site);
    std::uint8_t* at = append_record(kind, sizeof(stream::Flag));
    *put_struct<stream::Flag>(at) = stream::Flag{value, 0};
    after_op();
}
}  // namespace

void Rec::transfer_barrier(bool begin) {
    if (!stream_on()) return record_transfer_barrier(in_place(REC_SITE), begin);
    flag_op(Op::kTransferBarrier, begin ? 1 : 0, REC_SITE);
}

void Rec::copy_order_barrier() {
    if (!stream_on()) return record_copy_order_barrier(in_place(REC_SITE));
    flag_op(Op::kCopyOrderBarrier, 0, REC_SITE);
}

void Rec::end_rendering(bool barrier) {
    if (!stream_on()) return record_end_rendering(in_place(REC_SITE), barrier);
    flag_op(Op::kEndRendering, barrier ? 1 : 0, REC_SITE);
}

void Rec::begin_rendering(const VkRenderingInfo& ri) {
    bool chained = ri.pNext != nullptr;
    for (std::uint32_t k = 0; k < ri.colorAttachmentCount; ++k) chained |= ri.pColorAttachments[k].pNext != nullptr;
    if (ri.pDepthAttachment) chained |= ri.pDepthAttachment->pNext != nullptr;
    if (ri.pStencilAttachment) chained |= ri.pStencilAttachment->pNext != nullptr;
    if (!stream_on() || (chained && warn_pnext("a rendering begin"))) {
        vkCmdBeginRendering(in_place(REC_SITE), &ri);
        return;
    }
    const std::uint32_t natt = ri.colorAttachmentCount + (ri.pDepthAttachment ? 1 : 0) + (ri.pStencilAttachment ? 1 : 0);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBeginRendering, round8(sizeof(stream::BeginRendering)) + round8(natt * sizeof(VkRenderingAttachmentInfo)));
    stream::BeginRendering* r = put_struct<stream::BeginRendering>(at);
    *r = stream::BeginRendering{};
    r->flags = ri.flags;
    r->layers = ri.layerCount;
    r->view_mask = ri.viewMask;
    r->ncolor = ri.colorAttachmentCount;
    r->area = ri.renderArea;
    r->has_depth = ri.pDepthAttachment ? 1 : 0;
    r->has_stencil = ri.pStencilAttachment ? 1 : 0;
    // The attachments one after another: colours, depth, stencil.
    if (ri.colorAttachmentCount) std::memcpy(at, ri.pColorAttachments, ri.colorAttachmentCount * sizeof(VkRenderingAttachmentInfo));
    auto* next = reinterpret_cast<VkRenderingAttachmentInfo*>(at) + ri.colorAttachmentCount;
    if (ri.pDepthAttachment) *next++ = *ri.pDepthAttachment;
    if (ri.pStencilAttachment) *next++ = *ri.pStencilAttachment;
    after_op();
}

void Rec::fill_buffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, std::uint32_t data) {
    if (!stream_on()) return vkCmdFillBuffer(in_place(REC_SITE), buffer, offset, size, data);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kFill, sizeof(stream::Fill));
    *put_struct<stream::Fill>(at) = stream::Fill{buffer, offset, size, data, 0};
    after_op();
}

void Rec::update_buffer(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, const void* data) {
    if (!stream_on()) return vkCmdUpdateBuffer(in_place(REC_SITE), buffer, offset, size, data);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kUpdateBuffer, round8(sizeof(stream::UpdateBuffer)) + round8(static_cast<std::size_t>(size)));
    *put_struct<stream::UpdateBuffer>(at) = stream::UpdateBuffer{buffer, offset, size};
    put_array(at, static_cast<const std::uint8_t*>(data), static_cast<std::size_t>(size));
    after_op();
}

void Rec::copy_buffer(VkBuffer src, VkBuffer dst, std::uint32_t n, const VkBufferCopy* regions) {
    if (!stream_on()) return vkCmdCopyBuffer(in_place(REC_SITE), src, dst, n, regions);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyBuffer, round8(sizeof(stream::CopyBuffer)) + round8(n * sizeof(VkBufferCopy)));
    *put_struct<stream::CopyBuffer>(at) = stream::CopyBuffer{src, dst, n, 0};
    put_array(at, regions, n);
    after_op();
}

void Rec::copy_buffer_to_image(VkBuffer buffer, VkImage image, VkImageLayout layout, std::uint32_t n, const VkBufferImageCopy* regions) {
    if (!stream_on()) return vkCmdCopyBufferToImage(in_place(REC_SITE), buffer, image, layout, n, regions);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyBufferToImage, round8(sizeof(stream::CopyBufferToImage)) + round8(n * sizeof(VkBufferImageCopy)));
    *put_struct<stream::CopyBufferToImage>(at) = stream::CopyBufferToImage{buffer, image, layout, n};
    put_array(at, regions, n);
    after_op();
}

void Rec::copy_image_to_buffer(VkImage image, VkImageLayout layout, VkBuffer buffer, std::uint32_t n, const VkBufferImageCopy* regions) {
    if (!stream_on()) return vkCmdCopyImageToBuffer(in_place(REC_SITE), image, layout, buffer, n, regions);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyImageToBuffer, round8(sizeof(stream::CopyImageToBuffer)) + round8(n * sizeof(VkBufferImageCopy)));
    *put_struct<stream::CopyImageToBuffer>(at) = stream::CopyImageToBuffer{image, buffer, layout, n};
    put_array(at, regions, n);
    after_op();
}

void Rec::clear_color_image(VkImage image, VkImageLayout layout, const VkClearColorValue& color, std::uint32_t n,
                            const VkImageSubresourceRange* ranges) {
    if (!stream_on()) return vkCmdClearColorImage(in_place(REC_SITE), image, layout, &color, n, ranges);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kClearColor, round8(sizeof(stream::ClearColor)) + round8(n * sizeof(VkImageSubresourceRange)));
    *put_struct<stream::ClearColor>(at) = stream::ClearColor{image, layout, n, color};
    put_array(at, ranges, n);
    after_op();
}

void Rec::reset_query_pool(VkQueryPool pool, std::uint32_t first, std::uint32_t count) {
    if (!stream_on()) return vkCmdResetQueryPool(in_place(REC_SITE), pool, first, count);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kResetQueries, sizeof(stream::Queries));
    *put_struct<stream::Queries>(at) = stream::Queries{pool, first, count, 0, 0};
    after_op();
}

void Rec::begin_query(VkQueryPool pool, std::uint32_t query, VkQueryControlFlags flags) {
    if (!stream_on()) return vkCmdBeginQuery(in_place(REC_SITE), pool, query, flags);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBeginQuery, sizeof(stream::Queries));
    *put_struct<stream::Queries>(at) = stream::Queries{pool, query, 1, flags, 0};
    after_op();
}

void Rec::end_query(VkQueryPool pool, std::uint32_t query) {
    if (!stream_on()) return vkCmdEndQuery(in_place(REC_SITE), pool, query);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kEndQuery, sizeof(stream::Queries));
    *put_struct<stream::Queries>(at) = stream::Queries{pool, query, 1, 0, 0};
    after_op();
}

void Rec::copy_query_results(VkQueryPool pool, std::uint32_t first, std::uint32_t count, VkBuffer dst, VkDeviceSize offset, VkDeviceSize stride,
                             VkQueryResultFlags flags) {
    if (!stream_on()) return vkCmdCopyQueryPoolResults(in_place(REC_SITE), pool, first, count, dst, offset, stride, flags);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyQueryResults, sizeof(stream::CopyQueryResults));
    *put_struct<stream::CopyQueryResults>(at) = stream::CopyQueryResults{pool, first, count, dst, offset, stride, flags, 0};
    after_op();
}

void Rec::write_timestamp(VkPipelineStageFlagBits stage, VkQueryPool pool, std::uint32_t query) {
    if (!stream_on()) return vkCmdWriteTimestamp(in_place(REC_SITE), stage, pool, query);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kTimestamp, sizeof(stream::Timestamp));
    *put_struct<stream::Timestamp>(at) = stream::Timestamp{pool, stage, query};
    after_op();
}

void Rec::bind_pipeline(VkPipelineBindPoint bind_point, VkPipeline pipeline) {
    if (!stream_on()) return vkCmdBindPipeline(in_place(REC_SITE), bind_point, pipeline);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBindPipeline, sizeof(stream::BindPipeline));
    *put_struct<stream::BindPipeline>(at) = stream::BindPipeline{pipeline, bind_point, 0};
    after_op();
}

void Rec::bind_sets(VkPipelineBindPoint bind_point, VkPipelineLayout layout, std::uint32_t first, std::uint32_t n, const VkDescriptorSet* sets,
                    std::uint32_t ndynamic, const std::uint32_t* dynamic) {
    if (!stream_on()) return vkCmdBindDescriptorSets(in_place(REC_SITE), bind_point, layout, first, n, sets, ndynamic, dynamic);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kBindSets, round8(sizeof(stream::BindSets)) + round8(n * sizeof(VkDescriptorSet)) +
                                                        round8(ndynamic * sizeof(std::uint32_t)));
    *put_struct<stream::BindSets>(at) = stream::BindSets{layout, bind_point, first, n, ndynamic};
    put_array(at, sets, n);
    put_array(at, dynamic, ndynamic);
    after_op();
}

void Rec::push_constants(VkPipelineLayout layout, VkShaderStageFlags stages, std::uint32_t offset, std::uint32_t size, const void* data) {
    if (!stream_on()) return vkCmdPushConstants(in_place(REC_SITE), layout, stages, offset, size, data);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kPushConstants, round8(sizeof(stream::PushConstants)) + round8(size));
    *put_struct<stream::PushConstants>(at) = stream::PushConstants{layout, stages, offset, size, 0};
    put_array(at, static_cast<const std::uint8_t*>(data), size);
    after_op();
}

void Rec::update_sets(std::uint32_t n, const VkWriteDescriptorSet* writes) {
    if (!n) return;
    bool chained = false, texel = false;
    std::uint32_t nbuf = 0, nimg = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        chained |= writes[k].pNext != nullptr;
        texel |= writes[k].pTexelBufferView != nullptr;
        if (writes[k].pBufferInfo) nbuf += writes[k].descriptorCount;
        if (writes[k].pImageInfo) nimg += writes[k].descriptorCount;
    }
    if (!stream_on() || texel || (chained && warn_pnext("a descriptor write"))) {
        vkUpdateDescriptorSets(g.device, n, writes, 0, nullptr);
        return;
    }
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kUpdateSets, round8(sizeof(stream::UpdateSets)) + round8(n * sizeof(VkWriteDescriptorSet)) +
                                                          2 * round8(n * sizeof(std::int32_t)) + round8(nbuf * sizeof(VkDescriptorBufferInfo)) +
                                                          round8(nimg * sizeof(VkDescriptorImageInfo)));
    *put_struct<stream::UpdateSets>(at) = stream::UpdateSets{n, nbuf, nimg, 0};
    auto* ws = reinterpret_cast<VkWriteDescriptorSet*>(at);
    put_array(at, writes, n);
    auto* fb = reinterpret_cast<std::int32_t*>(at);
    at += round8(n * sizeof(std::int32_t));
    auto* fi = reinterpret_cast<std::int32_t*>(at);
    at += round8(n * sizeof(std::int32_t));
    auto* bufs = reinterpret_cast<VkDescriptorBufferInfo*>(at);
    at += round8(nbuf * sizeof(VkDescriptorBufferInfo));
    auto* imgs = reinterpret_cast<VkDescriptorImageInfo*>(at);
    std::uint32_t b = 0, im = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        fb[k] = fi[k] = -1;
        if (writes[k].pBufferInfo) {
            fb[k] = static_cast<std::int32_t>(b);
            std::memcpy(bufs + b, writes[k].pBufferInfo, writes[k].descriptorCount * sizeof(VkDescriptorBufferInfo));
            b += writes[k].descriptorCount;
        }
        if (writes[k].pImageInfo) {
            fi[k] = static_cast<std::int32_t>(im);
            std::memcpy(imgs + im, writes[k].pImageInfo, writes[k].descriptorCount * sizeof(VkDescriptorImageInfo));
            im += writes[k].descriptorCount;
        }
        ws[k].pBufferInfo = nullptr;
        ws[k].pImageInfo = nullptr;
    }
    after_op();
}

void Rec::dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (!stream_on()) return vkCmdDispatch(in_place(REC_SITE), x, y, z);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kDispatch, sizeof(stream::Dispatch));
    *put_struct<stream::Dispatch>(at) = stream::Dispatch{x, y, z, 0};
    after_op();
}

void Rec::push_buffers(VkPipelineBindPoint bind_point, VkPipelineLayout layout, std::uint32_t set, std::uint32_t n, const std::uint32_t* bindings,
                       const VkDescriptorBufferInfo* infos) {
    if (!n) return;
    if (!stream_on()) return push_buffer_writes(in_place(REC_SITE), bind_point, layout, set, n, bindings, infos);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kPushBuffers, round8(sizeof(stream::PushBuffers)) + round8(n * sizeof(std::uint32_t)) +
                                                           round8(n * sizeof(VkDescriptorBufferInfo)));
    *put_struct<stream::PushBuffers>(at) = stream::PushBuffers{layout, bind_point, set, n, 0};
    put_array(at, bindings, n);
    put_array(at, infos, n);
    after_op();
}

void Rec::marker(std::uint32_t value) {
    if (!markers_live()) return;  // outside the markers' window (host/gpu_markers.h): nothing
    if (!stream_on()) return gpu_write_markers(in_place(REC_SITE), value);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kMarker, sizeof(stream::Marker));
    *put_struct<stream::Marker>(at) = stream::Marker{value, 0};
    after_op();
}

void Rec::marker_window(std::uint32_t value) {
    if (!stream_on()) return record_marker_window(in_place(REC_SITE), value);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kMarkerWindow, sizeof(stream::Marker));
    *put_struct<stream::Marker>(at) = stream::Marker{value, 0};
    after_op();
}

void Rec::clear_depth_stencil_image(VkImage image, VkImageLayout layout, const VkClearDepthStencilValue& value, std::uint32_t n,
                                    const VkImageSubresourceRange* ranges) {
    if (!stream_on()) return vkCmdClearDepthStencilImage(in_place(REC_SITE), image, layout, &value, n, ranges);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kClearDepth, round8(sizeof(stream::ClearDepth)) + round8(n * sizeof(VkImageSubresourceRange)));
    *put_struct<stream::ClearDepth>(at) = stream::ClearDepth{image, layout, n, value};
    put_array(at, ranges, n);
    after_op();
}

void Rec::copy_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n, const VkImageCopy* regions) {
    if (!stream_on()) return vkCmdCopyImage(in_place(REC_SITE), src, src_layout, dst, dst_layout, n, regions);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyImage, round8(sizeof(stream::CopyImage)) + round8(n * sizeof(VkImageCopy)));
    *put_struct<stream::CopyImage>(at) = stream::CopyImage{src, dst, src_layout, dst_layout, n, 0};
    put_array(at, regions, n);
    after_op();
}

void record_blit_regions(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n,
                         const VkImageCopy* regions) {
    for (std::uint32_t k = 0; k < n; ++k) {
        const VkImageCopy& c = regions[k];
        VkImageBlit b{};
        b.srcSubresource = c.srcSubresource;
        b.dstSubresource = c.dstSubresource;
        b.srcOffsets[0] = c.srcOffset;
        b.srcOffsets[1] = {c.srcOffset.x + static_cast<std::int32_t>(c.extent.width), c.srcOffset.y + static_cast<std::int32_t>(c.extent.height),
                           c.srcOffset.z + static_cast<std::int32_t>(c.extent.depth)};
        b.dstOffsets[0] = c.dstOffset;
        b.dstOffsets[1] = {c.dstOffset.x + static_cast<std::int32_t>(c.extent.width), c.dstOffset.y + static_cast<std::int32_t>(c.extent.height),
                           c.dstOffset.z + static_cast<std::int32_t>(c.extent.depth)};
        vkCmdBlitImage(cmd, src, src_layout, dst, dst_layout, 1, &b, VK_FILTER_NEAREST);
    }
}

void Rec::blit_image(VkImage src, VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout, std::uint32_t n, const VkImageCopy* regions) {
    if (!stream_on()) return record_blit_regions(in_place(REC_SITE), src, src_layout, dst, dst_layout, n, regions);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kCopyImage, round8(sizeof(stream::CopyImage)) + round8(n * sizeof(VkImageCopy)));
    *put_struct<stream::CopyImage>(at) = stream::CopyImage{src, dst, src_layout, dst_layout, n, 1};
    put_array(at, regions, n);
    after_op();
}

void Rec::dispatch_indirect(VkBuffer buffer, VkDeviceSize offset) {
    if (!stream_on()) return vkCmdDispatchIndirect(in_place(REC_SITE), buffer, offset);
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kDispatchIndirect, sizeof(stream::DispatchIndirect));
    *put_struct<stream::DispatchIndirect>(at) = stream::DispatchIndirect{buffer, offset};
    after_op();
}

void Rec::draw(const VkViewport& viewport, const VkRect2D& area, std::uint32_t vertices) {
    if (!stream_on()) {
        const VkCommandBuffer cmd = in_place(REC_SITE);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &area);
        return vkCmdDraw(cmd, vertices, 1, 0, 0);
    }
    before_op(REC_SITE);
    std::uint8_t* at = append_record(Op::kHostDraw, sizeof(stream::HostDraw));
    *put_struct<stream::HostDraw>(at) = stream::HostDraw{viewport, area, vertices, 0};
    after_op();
}

#undef REC_SITE

}  // namespace gpu

std::string host_gpu_recorder_report() {
    std::lock_guard<GpuMutex> lock(gpu::g.mu);
    std::string r = gpu::recorder_report();
    if (gpu::set_cache_on()) r += "; " + gpu::set_cache_report();
    if (const std::string cv = gpu::copy_versions_report(); !cv.empty()) r += "; " + cv;
    if (const std::string hc = gpu::home_copies_report(); !hc.empty()) host_log("  %s", hc.c_str());
    if (const std::string rs = gpu::staged_rings_report(); !rs.empty()) host_log("  %s", rs.c_str());
    // A line of its own: the recorder's runs past the log's 1 KiB a line.
    if (const std::string sm = gpu::submit_merge_report(); !sm.empty()) host_log("  %s", sm.c_str());
    return r;
}

namespace gpu {

// ---- DrawCmds: a draw's commands, packed or recorded in place ----

DrawCmds::DrawCmds(bool deferred) { start(deferred); }

void DrawCmds::start(bool deferred) {
    if (packet_) {
        if (!deferred) publish();  // started early, and the draw records in place after all
        return;
    }
    if (!deferred || g_mode == kModeOff) return;
    ensure_started();
    // One packet open at a time: one another draw left open goes first.
    if (g_open && g_open != this) g_open->publish();
    if (g_pk_taken - g_pk_done_seen >= kPackets) g_pk_done_seen = g_pk_done.load(std::memory_order_acquire);
    if (g_pk_taken - g_pk_done_seen >= kPackets) {
        // Every packet taken before this one is in a published block.
        ++g_counts.packet_waits;
        const std::uint64_t taken = g_pk_taken;
        wait_recorder([taken] { return taken - g_pk_done.load(std::memory_order_acquire) < kPackets; });
        g_pk_done_seen = g_pk_done.load(std::memory_order_acquire);
    }
    DrawPacket& p = g_packets[g_pk_taken % kPackets];
    p.reset();
    if (draw_ctx()) list_resolve::count(list_resolve::kCtxOutPackets);  // BBHOST_DRAW_CONTEXT's census
    p.number = g_pk_taken++;
    packet_ = &p;
    fresh_ = true;
    g_open = this;
    prefetch_packet_for_write(g_packets[g_pk_taken % kPackets]);
}

void DrawCmds::start_reserved(std::uint64_t number, bool part) {
    if (packet_) return;
    DrawPacket& p = g_packets[number % kPackets];
    p.reset();
    p.number = number;
    packet_ = &p;
    part_ = part;
    fresh_ = false;
    if (part) return;
    if (g_open && g_open != this) g_open->publish();
    g_open = this;
}

void DrawCmds::start_list(void* packet) {
    if (packet_) return;
    DrawPacket& p = *static_cast<DrawPacket*>(packet);
    p.reset();
    packet_ = &p;
    fresh_ = false;
    part_ = true;  // out of the stream when published: the command processor splices it (recorder_splice_list_packet)
}

DrawCmds* DrawCmds::open() { return g_open; }

std::uint64_t DrawCmds::number() const { return packet_ ? static_cast<const DrawPacket*>(packet_)->number : 0; }

// Stage 4b.2: whether the recorder has replayed draw packet `number` (packets are replayed in their numbers' order).
bool recorder_packet_replayed(std::uint64_t number) {
    if (g_mode != kModeThread) return true;  // (replayed as published, on the publishing thread)
    return g_pk_done.load(std::memory_order_acquire) > number;
}

bool DrawCmds::holds_commands() const {
    if (!packet_) return false;
    const DrawPacket& p = *static_cast<const DrawPacket*>(packet_);
    return !before_binds(p) || p.end_pass || p.begin_pass || p.xfer_begin || p.xfer_end || p.ncopies || p.nregions;
}

bool DrawCmds::goes_on() const { return packet_ && !part_ && (!holds_commands() || (fresh_ && stream_split_on())); }

DrawCmds::~DrawCmds() { publish(); }

void DrawCmds::publish() {
    if (!packet_) return;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    packet_ = nullptr;
    // Its call kept back - or drawn in its packet after all, where a marker or a second draw belongs to it.
    const bool hold = held_ && !p.marker && !p.second;
    if (held_ && !hold) p.draw = true;
    held_ = false;
    const bool over = std::exchange(over_, false);
    const void* const pair = std::exchange(pair_, nullptr);
    if (part_) {  // a run part's: the command processor appends it at the join
        part_ = false;
        return;
    }
    if (g_open == this) g_open = nullptr;
    if (over && held(pair)) {  // nothing came between: this packet's draw covers what the one before was to draw
        g_held.on = false;
        ++g_held.counts.left_out;
    }
    // The packet's place in the stream: after every op appended before it
    // (they were appended while it held no commands, or it went first).
    std::uint8_t* at = append_record(Op::kDrawState, sizeof(stream::DrawState));
    put_struct<stream::DrawState>(at)->packet = p.number;
    if (hold) {
        g_held.call = {p.call.kind == DrawCall::kIndexed ? 1u : 0u, p.call.count, p.call.instances, p.call.vertex_offset};
        g_held.on = true;
        g_held.pair = pair;
        ++g_held.counts.held;
    }
    publish_block(false);
}

// The open draw's packet, holding commands, with an op or an in-place command to
// come after them: published now, and the draw goes on in a fresh packet, so its
// later commands - its pass begin, binds and draw - are replayed after that op as
// before, not recorded in place. Recorded in place, a draw drained the recorder at
// its first command: 2-4 draws a flip at Old Yharnam, Central Yharnam and the
// Nightmare of Mensis, each with ~10 commands, after a batch of home copies too
// long for one packet (DrawPacket::kCopies). Only a packet start() took: the
// recorder counts packets replayed by their numbers (g_pk_done), so one reserved
// for a run (start_reserved) keeps the old way, a fresh number not overtaking the
// run's. BBHOST_STREAM_SPLIT=0: left without a packet, the rest of the draw
// recorded in place, as before.
void DrawCmds::split() {
    const bool fresh = fresh_;
    publish();
    if (!fresh || !stream_split_on()) return;
    ++g_splits;
    start(true);
}

void DrawCmds::update_sets(const VkWriteDescriptorSet* writes, std::size_t n) {
    if (!n) return;
    if (!packet_) {
        vkUpdateDescriptorSets(g.device, static_cast<std::uint32_t>(n), writes, 0, nullptr);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    for (std::size_t i = 0; i < n; ++i) {
        VkWriteDescriptorSet w = writes[i];
        std::int32_t b = -1, im = -1;
        if (w.pBufferInfo) {
            b = static_cast<std::int32_t>(p.buffers.size());
            p.buffers.insert(p.buffers.end(), w.pBufferInfo, w.pBufferInfo + w.descriptorCount);
            w.pBufferInfo = nullptr;
        }
        if (w.pImageInfo) {
            im = static_cast<std::int32_t>(p.images.size());
            p.images.insert(p.images.end(), w.pImageInfo, w.pImageInfo + w.descriptorCount);
            w.pImageInfo = nullptr;
        }
        p.writes.push_back(w);
        p.write_buffer.push_back(b);
        p.write_image.push_back(im);
    }
}

void DrawCmds::take_sets(std::vector<VkWriteDescriptorSet>& writes, std::vector<VkDescriptorImageInfo>& images,
                         const std::vector<VkDescriptorBufferInfo>& buffers, const VkDescriptorBufferInfo* extra, std::size_t n_extra) {
    if (writes.empty()) return;
    if (!packet_) {
        vkUpdateDescriptorSets(g.device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    const VkDescriptorBufferInfo* const b0 = buffers.data();
    const VkDescriptorBufferInfo* const b1 = b0 + buffers.size();
    const VkDescriptorImageInfo* const i0 = images.data();
    const VkDescriptorImageInfo* const i1 = i0 + images.size();
    // Taken only when every info is one of these and nothing came before
    // (the packet's writes are applied in the order they came).
    bool takeable = n_extra <= 2 && p.writes.empty() && p.taken_writes.empty();
    for (std::size_t k = 0; takeable && k < writes.size(); ++k) {
        const VkWriteDescriptorSet& w = writes[k];
        if (w.pBufferInfo) {
            takeable = (w.pBufferInfo >= b0 && w.pBufferInfo + w.descriptorCount <= b1) ||
                       (w.pBufferInfo >= extra && w.pBufferInfo + w.descriptorCount <= extra + n_extra);
        }
        if (takeable && w.pImageInfo) takeable = w.pImageInfo >= i0 && w.pImageInfo + w.descriptorCount <= i1;
        if (takeable && w.pTexelBufferView) takeable = false;
    }
    if (!takeable) {
        update_sets(writes.data(), writes.size());
        return;
    }
    p.taken_buffers.assign(buffers.begin(), buffers.end());
    for (std::size_t k = 0; k < n_extra; ++k) p.extra[k] = extra[k];
    for (VkWriteDescriptorSet& w : writes) {
        if (!w.pBufferInfo) continue;
        if (w.pBufferInfo >= b0 && w.pBufferInfo < b1) {
            w.pBufferInfo = p.taken_buffers.data() + (w.pBufferInfo - b0);
        } else {
            w.pBufferInfo = p.extra + (w.pBufferInfo - extra);
        }
    }
    p.taken_writes.swap(writes);  // image infos keep their buffer, and the writes' pointers into it
    p.taken_images.swap(images);
}

void DrawCmds::bind_pipeline(VkPipeline pipeline, bool discard) {
    if (!packet_) {
        vkCmdBindPipeline(g_cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        if (discard) vkCmdSetRasterizerDiscardEnable(g_cmd(), VK_TRUE);
        return;
    }
    static_cast<DrawPacket*>(packet_)->pipeline = pipeline;
    static_cast<DrawPacket*>(packet_)->raster_discard = discard;
}

void DrawCmds::library_state(const DrawLibraryState& s, bool has_depth_bounds) {
    if (!packet_) {
        record_library_state(g_cmd(), s, has_depth_bounds);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.library = true;
    p.lib = s;
    p.has_depth_bounds = has_depth_bounds;
}

void DrawCmds::bind_sets(VkPipelineLayout layout, const VkDescriptorSet sets[2], const std::uint32_t* dynamic, bool bindless) {
    if (!packet_) {
        vkCmdBindDescriptorSets(g_cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, dynamic ? 2 : 0, dynamic);
        if (bindless) vkCmdBindDescriptorSets(g_cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, 1, &g.bindless_set, 0, nullptr);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.bind_sets = true;
    p.bindless = bindless;
    p.layout = layout;
    p.sets[0] = sets[0];
    p.sets[1] = sets[1];
    p.dynamic_count = dynamic ? 2 : 0;
    if (dynamic) {
        p.dynamic[0] = dynamic[0];
        p.dynamic[1] = dynamic[1];
    }
}

void DrawCmds::bind_stage_set(VkPipelineLayout layout, std::uint32_t index, VkDescriptorSet set, std::uint32_t dynamic_count,
                              const std::uint32_t* dynamic) {
    dynamic_count = std::min<std::uint32_t>(dynamic_count, 2);
    if (!packet_) {
        vkCmdBindDescriptorSets(g_cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout, index, 1, &set, dynamic_count, dynamic);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.stage_set_bound = true;
    p.stage_set_index = index;
    p.stage_set_layout = layout;
    p.stage_set = set;
    p.stage_set_dynamic_count = dynamic_count;
    for (std::uint32_t k = 0; k < dynamic_count; ++k) p.stage_set_dynamic[k] = dynamic[k];
}

void DrawCmds::push_buffers(VkPipelineLayout layout, const std::uint32_t* bindings, const VkDescriptorBufferInfo* infos, std::uint32_t n,
                            std::uint32_t uniform) {
    if (!n) return;
    if (!packet_) {
        VkWriteDescriptorSet writes[2 * gcn::kMaxBuffers];
        for (std::uint32_t k = 0; k < n; ++k) {
            writes[k] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[k].dstBinding = bindings[k];
            writes[k].descriptorCount = 1;
            writes[k].descriptorType = (uniform >> k) & 1 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[k].pBufferInfo = &infos[k];
        }
        g.cmd_push_descriptor_set(g_cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, n, writes);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.layout = layout;
    p.pushes = n;
    p.push_uniform = uniform;
    std::memcpy(p.push_binding, bindings, n * sizeof(std::uint32_t));
    std::memcpy(p.push_infos, infos, n * sizeof(VkDescriptorBufferInfo));
}

void DrawCmds::viewport(const VkViewport& vp) {
    if (!packet_) {
        vkCmdSetViewport(g_cmd(), 0, 1, &vp);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.viewport = true;
    p.vp = vp;
}

void DrawCmds::scissor(const VkRect2D& sc) {
    if (!packet_) {
        vkCmdSetScissor(g_cmd(), 0, 1, &sc);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.scissor = true;
    p.sc = sc;
}

void DrawCmds::depth_bounds(float lo, float hi) {
    if (!packet_) {
        vkCmdSetDepthBounds(g_cmd(), lo, hi);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.bounds = true;
    p.depth_bounds[0] = lo;
    p.depth_bounds[1] = hi;
}

void DrawCmds::stencil(const std::uint32_t words[6]) {
    if (!packet_) {
        record_stencil_words(g_cmd(), words);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.stencil = true;
    std::memcpy(p.stencil_words, words, sizeof(p.stencil_words));
}

void DrawCmds::blend_constants(const float c[4]) {
    if (!packet_) {
        vkCmdSetBlendConstants(g_cmd(), c);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.blend = true;
    std::memcpy(p.blend_const, c, sizeof(p.blend_const));
}

void DrawCmds::index_buffer(VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
    if (!packet_) {
        vkCmdBindIndexBuffer(g_cmd(), buffer, offset, type);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.index = true;
    p.index_buffer = buffer;
    p.index_offset = offset;
    p.index_type = type;
}

void DrawCmds::marker(std::uint32_t value) {
    if (!packet_) {
        gpu_write_markers(g_cmd(), value);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.marker = true;
    p.marker_value = value;
}

void DrawCmds::vertex_buffers(std::uint32_t n, const VkBuffer* buffers, const VkDeviceSize* offsets, const VkDeviceSize* strides) {
    if (!n) return;
    if (!packet_ || n > kMaxVertexBindings) {
        if (packet_) {
            publish();  // too many to pack: this draw records the rest in place
        }
        if (strides) vkCmdBindVertexBuffers2(g_cmd(), 0, n, buffers, offsets, nullptr, strides);
        else vkCmdBindVertexBuffers(g_cmd(), 0, n, buffers, offsets);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.vertex_buffers = n;
    std::memcpy(p.vb, buffers, n * sizeof(VkBuffer));
    std::memcpy(p.vb_offset, offsets, n * sizeof(VkDeviceSize));
    p.vb_strides = strides != nullptr;
    if (strides) std::memcpy(p.vb_stride, strides, n * sizeof(VkDeviceSize));
}

void DrawCmds::front(const DrawFront& f) {
    if (!packet_) return;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.fronted = true;
    p.front = f;
    p.front.ranges = nullptr;
    p.front_ranges.assign(f.ranges, f.ranges + f.nranges);
}

void DrawCmds::draw(const DrawCall& call) {
    if (!packet_) {
        record_draw_call(g_cmd(), call);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.draw = true;
    p.call = call;
    if (call.cut) {  // (its ranges are the caller's until here)
        p.ranges.assign(call.ranges, call.ranges + call.nranges);
        p.call.ranges = p.ranges.data();
    }
}

bool DrawCmds::draw_held(const DrawCall& call, const void* pair) {
    DrawPacket* const p = static_cast<DrawPacket*>(packet_);
    if (!p || part_ || (call.kind != DrawCall::kDirect && call.kind != DrawCall::kIndexed) || call.query_pool || call.query_pipeline) {
        draw(call);
        return false;
    }
    p->call = call;
    held_ = true;  // (publish() keeps it back)
    pair_ = pair;
    return true;
}

void DrawCmds::draw_over(const DrawCall& call, const void* pair) {
    draw(call);
    // (Not where this packet copies an image first: that may read what the draw before was to write.)
    over_ = packet_ && !part_ && !static_cast<const DrawPacket*>(packet_)->nregions;
    pair_ = pair;
}

bool DrawCmds::held(const void* pair) { return g_held.on && g_held.pair == pair; }
const HeldDraws& DrawCmds::held_counts() { return g_held.counts; }

// Native+'s HDR draw of a composite (host/nativeplus.h): the draw again with `second` bound - the
// same layout, so the bound sets stay - then `restore`, the pipeline the draw bound, again. No
// query: that is the game draw's.
void record_second_draw(VkCommandBuffer cmd, VkPipeline second, VkPipeline restore, const DrawCall& call) {
    DrawCall c = call;
    c.query_pool = VK_NULL_HANDLE;
    c.query_pipeline = VK_NULL_HANDLE;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, second);
    record_draw_call(cmd, c);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, restore);
}

void DrawCmds::second_draw(VkPipeline second, VkPipeline restore, const DrawCall& call) {
    if (!packet_) {
        record_second_draw(g_cmd(), second, restore, call);
        return;
    }
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    p.second = second;
    p.second_restore = restore;
}

bool DrawCmds::end_rendering(bool barrier) {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || p.end_pass || p.nregions) return false;
    p.end_pass = true;
    p.end_pass_barrier = barrier;
    return true;
}

// The transfer batch's parts go between the pass end and the pass begin, so
// a packet takes them only while nothing after that point is in it.
bool DrawCmds::transfer_begin() {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || p.xfer_begin || p.xfer_end || p.ncopies || p.nregions) return false;
    p.xfer_begin = true;
    return true;
}

bool DrawCmds::copy_buffer(VkBuffer src, VkBuffer dst, const VkBufferCopy& region) {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || p.xfer_end || p.nregions || p.ncopies >= DrawPacket::kCopies) return false;
    p.copy_src[p.ncopies] = src;
    p.copy_dst[p.ncopies] = dst;
    p.copies[p.ncopies] = region;
    ++p.ncopies;
    return true;
}

bool DrawCmds::copy_order() {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || p.xfer_end || p.nregions || p.ncopies >= DrawPacket::kCopies) return false;
    p.copy_orders |= 1u << p.ncopies;
    return true;
}

bool DrawCmds::transfer_end() {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || p.xfer_end || p.nregions) return false;
    p.xfer_end = true;
    return true;
}

bool DrawCmds::copy_region(VkImage src, VkImage dst, std::uint32_t width, std::uint32_t height, bool dst_initialised) {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    // After a transfer batch's start its end must come first (replay order).
    if (!before_binds(p) || p.begin_pass || (p.xfer_begin && !p.xfer_end) || p.nregions >= DrawPacket::kRegionCopies) return false;
    p.regions[p.nregions++] = {src, dst, width, height, dst_initialised};
    return true;
}

bool DrawCmds::begin_rendering(const VkRenderingInfo& ri) {
    if (!packet_) return false;
    DrawPacket& p = *static_cast<DrawPacket*>(packet_);
    if (!before_binds(p) || p.begin_pass || ri.colorAttachmentCount > 8 || ri.pNext) return false;
    p.begin_pass = true;
    p.rendering = ri;
    for (std::uint32_t k = 0; k < ri.colorAttachmentCount; ++k) p.colors[k] = ri.pColorAttachments[k];
    p.has_depth = ri.pDepthAttachment != nullptr;
    if (p.has_depth) p.depth_att = *ri.pDepthAttachment;
    p.has_stencil = ri.pStencilAttachment != nullptr;
    if (p.has_stencil) p.stencil_att = *ri.pStencilAttachment;
    return true;
}

// ---- the commands themselves, shared by both paths ----

void record_library_state(VkCommandBuffer cmd, const DrawLibraryState& s, bool has_depth_bounds) {
    vkCmdSetCullMode(cmd, s.cull);
    vkCmdSetFrontFace(cmd, s.front);
    vkCmdSetDepthTestEnable(cmd, s.depth_test);
    vkCmdSetDepthWriteEnable(cmd, s.depth_write);
    vkCmdSetDepthCompareOp(cmd, s.depth_compare);
    if (has_depth_bounds) vkCmdSetDepthBoundsTestEnable(cmd, s.bounds_test);
    vkCmdSetStencilTestEnable(cmd, s.stencil_test);
    vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_BIT, s.front_ops.failOp, s.front_ops.passOp, s.front_ops.depthFailOp, s.front_ops.compareOp);
    vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_BACK_BIT, s.back_ops.failOp, s.back_ops.passOp, s.back_ops.depthFailOp, s.back_ops.compareOp);
    vkCmdSetDepthBias(cmd, s.bias_constant, s.bias_clamp, s.bias_slope);
    if (g.dynamic_depth_clamp) g.cmd_set_depth_clamp_enable(cmd, s.depth_clamp);
    if (g.vrs) {
        // The pipeline rate alone: KEEP takes it over the primitive and attachment rates, which nothing sets.
        static const VkFragmentShadingRateCombinerOpKHR keep[2] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
                                                                   VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
        const VkExtent2D rate = s.shading_rate ? VkExtent2D{2, 2} : VkExtent2D{1, 1};
        g.cmd_set_shading_rate(cmd, &rate, keep);
    }
}

void record_stencil_words(VkCommandBuffer cmd, const std::uint32_t w[6]) {
    vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, w[0]);
    vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, w[1]);
    vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, w[2]);
    vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, w[3]);
    vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, w[4]);
    vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, w[5]);
}

// BBHOST_RENDER_MIN=1: a test client. Everything is recorded but the draws
// and dispatches themselves, so the game sees its labels, flips and
// readbacks and the GPU does next to nothing - several instances on one
// GPU for the online tests. The screen is whatever the clears leave.
const bool g_render_min = [] {
    const char* e = std::getenv("BBHOST_RENDER_MIN");
    return e && e[0] == '1';
}();

// A draw of some ranges of its index list, instance by instance and in the list's order: what is left of an instance in one
// call where the device has VK_EXT_multi_draw.
void record_draw_ranges(VkCommandBuffer cmd, const DrawCall& c) {
    using mesh_runs::Range;
    static_assert(offsetof(Range, first) == offsetof(VkMultiDrawIndexedInfoEXT, firstIndex) && offsetof(Range, count) == offsetof(VkMultiDrawIndexedInfoEXT, indexCount) &&
                  offsetof(Range, base) == offsetof(VkMultiDrawIndexedInfoEXT, vertexOffset) && sizeof(Range) % 4 == 0);
    for (const Range *r = c.ranges, *const end = r + c.nranges; r != end;) {
        const Range* next = c.instances > 1 ? r + 1 : end;
        while (next != end && next->instance == r->instance) ++next;
        if (next - r > 1 && g.cmd_draw_multi_indexed) {
            g.cmd_draw_multi_indexed(cmd, static_cast<std::uint32_t>(next - r), reinterpret_cast<const VkMultiDrawIndexedInfoEXT*>(r), 1, r->instance, sizeof(Range),
                                     nullptr);
        } else {
            for (const Range* k = r; k != next; ++k) vkCmdDrawIndexed(cmd, k->count, 1, k->first, k->base, k->instance);
        }
        r = next;
    }
}

void record_draw_call(VkCommandBuffer cmd, const DrawCall& c, const VkViewport* viewport) {
    if (g_render_min) return;
    if (c.query_pipeline) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c.query_pipeline);
    if (c.query_pool) vkCmdBeginQuery(cmd, c.query_pool, c.query, c.query_flags);
    switch (c.kind) {
    case DrawCall::kIndexedIndirect: vkCmdDrawIndexedIndirect(cmd, c.buffer, c.offset, 1, 20); break;
    case DrawCall::kIndirect: vkCmdDrawIndirect(cmd, c.buffer, c.offset, 1, 16); break;
    case DrawCall::kIndexed:
        if (!c.cut) {
            vkCmdDrawIndexed(cmd, c.count, c.instances, 0, c.vertex_offset, 0);
            break;
        }
        record_draw_ranges(cmd, c);
        if (c.who) record_left_out(cmd, c, viewport);
        break;
    case DrawCall::kDirect: vkCmdDraw(cmd, c.count, c.instances, static_cast<std::uint32_t>(c.vertex_offset), 0); break;
    case DrawCall::kRegions: record_glow_regions(cmd, c.count, c.instances); break;
    }
    if (c.query_pool) vkCmdEndQuery(cmd, c.query_pool, c.query);
    if (c.query_pipeline) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, c.query_restore);
}

}  // namespace gpu
