// GX on Vulkan, stage 1: the command processor's side of GX buffers by
// handle (host/gxvk.h, host/gxvk_table.h).
//
// An entry's copy is placed at the first draw that binds it: a range of a
// device-local pool block (64 MiB blocks, first fit at 256-byte steps; a
// larger buffer a block of its own) while video memory is above the reserve
// kept for render targets and device buffers. With small video memory the
// pool has a budget (host/gxvk_budget.h): a copy over it takes the room of
// copies not bound for two seconds, the least recently bound first - the
// entry goes back to made, and its next binding copies it again - else its
// draw takes today's path that time; the pool keeps the mirrors' cushion
// above the reserve, drops idle copies when video memory falls under it,
// and gives an emptied block back. Short of room the entry is
// retired and its buffer keeps today's path - resolved by address, as the
// buffer shadow serves it, which gives its mirrors back and takes them again
// as memory comes and goes - never a copy in host memory on a discrete GPU:
// one placed there during a dip stayed for the session, and every draw of it
// read across the bus (Nightmare of Mensis with 6 GB: the GPU 18.3 ms a flip
// against 5.7). On an integrated GPU host memory is the same RAM, and a
// host-visible block is still taken there once video memory is short.
// Its bytes come from the buffer's memory in the recording's uploads - the
// buffer shadow's command buffer, which runs before the recording's own work
// (buffer_shadow.cpp) - from the import, or with window imports through
// upload staging. Nothing earlier in the recording read the range: it is
// new, or its last user's work has run (a retired entry's range is free
// again only once the recording that retired it has completed).
//
// Bound where the game keeps them (BBHOST_GXVK_IN_PLACE: a smaller integrated
// GPU) there is no copy and no pool: an entry's first binding looks its
// buffer's memory up once and names the import that holds it, the range today's
// path binds. While it stays placed nothing is looked up again, by the pool's
// draws neither. An import that goes sends its entries back to made, under the
// lock that shuts the pool's draws out, and is freed once no draw committed
// before can name it (host/import_linger.h).
//
// With BBHOST_GXVK_BUFFERS=2 every binding takes today's path, and the
// handle's is checked beside it: that the handle names the holder's live
// entry and covers the range, that today's path finds the bytes in guest
// memory as they stand (no copy version, draw window or snapshot over them),
// that the vertex input planned from the handles is today's, that the
// buffer's bytes still hash as they did when copied (the first bindings,
// then one in 64), and that the device copy holds those bytes (read back
// when the recording has run) or, bound where the game keeps it, that today's
// path finds them at that very place. A disagreement is counted by kind,
// logged the first times, and retires the entry.
#include "host/cache_rw.h"
#include "host/gpu_internal.h"
#include "host/gxvk_budget.h"
#include "host/memory_policy.h"
#include "host/mesh_table.h"
#include "host/gxvk_table.h"
#include "hle/modules.h"
#include "log.h"

#include <utility>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpu {

namespace {

using ull = unsigned long long;
using gxvk::BufferEntry;

constexpr VkDeviceSize kBlockBytes = 64ull << 20, kAlign = 256;

struct Block {
    DevBuffer buf;
    std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> size: disjoint, merged with their neighbours
    VkDeviceSize free_bytes = 0;
    bool host = false;       // host-visible memory (video memory was down to the reserve, or full)
    bool dedicated = false;  // one buffer's, larger than a block: let go once free
};
std::vector<Block> g_blocks;  // under g.mu
struct Dead {
    std::uint64_t serial;  // the recording that let it go: free once that has completed
    int block;
    VkDeviceSize offset, size;
};
std::deque<Dead> g_dead;  // under g.mu, oldest first

// Counters (the command processor writes them, the report reads them).
std::atomic<std::uint64_t> g_placed[2], g_placed_bytes[2], g_blocks_made[2], g_block_bytes[2], g_uploads{0}, g_upload_bytes{0},
    g_staged{0}, g_ranges_freed{0}, g_taken_back{0};
std::atomic<std::uint64_t> g_blocks_refused{0};  // device-local blocks that went to host memory, given back (discrete GPU)
// The pool's budget (gxvk_budget.h; small video memory), under g.mu: ~0 until the first placement asks, 0 none.
std::uint64_t g_budget = ~0ull;
bool budgeted() { return g_budget && g_budget != ~0ull; }  // a budget decided, and one there is
std::uint64_t g_live_bytes = 0, g_live_peak = 0;  // device-local copies' ranges held now (dropped ones at once), and at most
std::vector<std::pair<std::uint32_t, std::uint32_t>> g_placed_list;  // copies placed under a budget: (index, generation)
std::atomic<std::uint32_t> g_cur_flip{0};              // the flip at the current recording's start (a pool's draw asks too)
inline std::uint32_t cur_flip() { return g_cur_flip.load(std::memory_order_relaxed); }
std::uint64_t g_room_scan_serial = ~0ull;           // a recording whose room scan found too little idle: no second scan in it
std::uint64_t g_last_shrink_flip = 0;
std::atomic<std::uint64_t> g_dropped{0}, g_dropped_bytes{0}, g_over_budget{0}, g_shrinks{0}, g_shrunk_bytes{0}, g_blocks_given_back{0};
std::atomic<std::uint64_t> g_part_place_stops{0};  // under a budget: run parts' draws that stopped at a copy to place (BBHOST_RUN_COMMIT)
std::atomic<std::uint64_t> g_disagree[gxvk_kDisagrees], g_checks{0}, g_readbacks{0}, g_readback_bytes{0}, g_readbacks_skipped{0};
std::atomic<int> g_disagree_logged{0};
std::uint64_t g_barrier_serial = ~0ull;  // the recording whose uploads have the source barrier

const char* const kDisagreeName[gxvk_kDisagrees] = {"a copy version over the bytes", "the bytes in a draw window", "the bytes snapshotted",
                                                    "another vertex input", "the guest bytes changed since the copy",
                                                    "the device copy differs", "a draw reading past the buffer's end",
                                                    "bound at another place than today's path finds"};
std::atomic<std::uint64_t> g_overrun{0};  // vertex records whose V# counts past the buffer's end, bound to its copy's end
const char* const kFallName[gxvk::kFalls] = {"no GX object", "not kept", "a handle of no entry", "taken back since the call",
                                             "retired by a write", "past the buffer's end", "no memory", "bytes out of reach",
                                             "indirect", "a binding shared with another buffer", "the copy pool at its budget"};
// BBHOST_GXVK_ROOM_RETRY (on unless 0): a copy that finds no room - video
// memory down to the reserve, or under a budget to the mirrors' cushion above
// it - leaves its entry made and its binding on today's path, and a later
// binding places it once there is room: that entry's next try waits
// kRoomHoldFlips flips, so a dip costs it a block scan every half second, not
// one a binding (another buffer's copy may still fit in a block's free room
// meanwhile). The entry used to be retired: taken back at the next recording,
// its holder's handle no longer named it, and every draw of the buffer read it
// from guest memory for the rest of the session - on a 4 GB card 109 such
// buffers, 9.9 M vertex records and 1.9 M index ranges over a 3.5-minute tour,
// their windows imported for them and their vertices read across the bus. =0
// retires it, as before.
const bool g_room_retry = [] {
    const char* e = std::getenv("BBHOST_GXVK_ROOM_RETRY");
    return !(e && e[0] == '0');
}();
constexpr std::uint32_t kRoomHoldFlips = 30;
std::atomic<std::uint64_t> g_room_refused{0}, g_room_held{0}, g_room_placed_later{0};
// Entries retired while placed, until the flip given (8 on from the
// retirement's taking): one retired by its end kept bindable for the draws
// recorded before it, any other for the draws the pool committed before, which
// name its copy and may be spliced for kListMaxAge flips yet (render.cpp) - its
// range is not another buffer's before then.
constexpr std::uint64_t kEndFlips = 8;
std::deque<std::pair<std::uint32_t, std::uint64_t>> g_ending;  // under g.mu: index, the flip it is taken back at

std::uint64_t hash_bytes(const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    std::uint64_t h = 0x9e3779b97f4a7c15ull ^ n;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t v;
        std::memcpy(&v, b + i, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

bool compare_mode() { return gxvk::buffers_mode() == gxvk::Buffers::kCompare; }

// Bound where the game keeps them (gxvk_in_place()): the entries placed in each import, by its buffer (index and
// generation; one gone since is dropped as the list is gone through), under g.mu.
struct PlacedIn {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> who;
    std::size_t sweep_at = 64;  // gone through at this many, so one no import's end or idle check visits stays short
};
std::unordered_map<std::uint64_t, PlacedIn> g_in_place;
std::atomic<std::uint64_t> g_ip_placed{0}, g_ip_placed_bytes{0}, g_ip_refused{0}, g_ip_held{0}, g_ip_sent_back{0}, g_ip_imports_gone{0};

// The entry `p` names while it is placed in the import whose buffer is `import`, else null.
BufferEntry* placed_there(const std::pair<std::uint32_t, std::uint32_t>& p, std::uint64_t import) {
    BufferEntry* const e = gxvk::entry_at(p.first);
    if (!e || e->block != gxvk::kInPlaceBlock || e->vk_buffer != import) return nullptr;
    return gxvk::entry_gen(e->word.load(std::memory_order_acquire)) == p.second ? e : nullptr;
}
// The list's entries still placed there kept, `fn` called with each.
template <class Fn>
void go_through(PlacedIn& in, std::uint64_t import, Fn fn) {
    std::size_t keep = 0;
    for (const auto& p : in.who) {
        BufferEntry* const e = placed_there(p, import);
        if (!e) continue;
        in.who[keep++] = p;
        fn(*e, p);
    }
    in.who.resize(keep);
    in.sweep_at = std::max<std::size_t>(64, keep * 2);
}

void range_free_locked(int block, VkDeviceSize offset, VkDeviceSize size) {
    Block& bl = g_blocks[static_cast<std::size_t>(block)];
    bl.free_bytes += size;
    auto it = bl.free.emplace(offset, size).first;
    if (const auto nx = std::next(it); nx != bl.free.end() && it->first + it->second == nx->first) {
        it->second += nx->second;
        bl.free.erase(nx);
    }
    if (it != bl.free.begin()) {
        if (const auto pv = std::prev(it); pv->first + pv->second == it->first) {
            pv->second += it->second;
            bl.free.erase(it);
        }
    }
    g_ranges_freed.fetch_add(1, std::memory_order_relaxed);
    // A block of one buffer's goes once that buffer's range is free; under a budget (small video memory) any block does,
    // so what the pool drops goes back to the driver and the mirrors.
    if ((bl.dedicated || (budgeted() && !bl.host)) && bl.free_bytes == bl.buf.size) {
        if (!bl.dedicated) g_blocks_given_back.fetch_add(1, std::memory_order_relaxed);
        defer_destroy(bl.buf);
        g_block_bytes[bl.host].fetch_sub(bl.buf.size, std::memory_order_relaxed);
        bl = Block{};
    }
}

void reclaim_locked() {
    while (!g_dead.empty() && g_dead.front().serial < g.completed_submits) {
        const Dead d = g_dead.front();
        g_dead.pop_front();
        range_free_locked(d.block, d.offset, d.size);
    }
}

bool take_from_locked(int b, VkDeviceSize need, gxvk::Place& p) {
    Block& bl = g_blocks[static_cast<std::size_t>(b)];
    for (auto it = bl.free.begin(); it != bl.free.end(); ++it) {
        if (it->second < need) continue;
        const VkDeviceSize off = it->first, rest = it->second - need;
        bl.free.erase(it);
        if (rest) bl.free.emplace(off + need, rest);
        bl.free_bytes -= need;
        if (!bl.host) g_live_peak = std::max(g_live_peak, g_live_bytes += need);
        p = {reinterpret_cast<std::uint64_t>(bl.buf.buffer), off, b};
        return true;
    }
    return false;
}

int new_block_locked(VkDeviceSize size, bool host, bool dedicated) {
    Block nb;
    MemOwner own_mem("gxvk buffer copies");
    if (!create_dev_buffer(nb.buf, size, host)) return -1;
    // A device-local block that found video memory full went to host memory
    // (create_dev_buffer's fallback): not on a discrete GPU (above).
    if (!host && nb.buf.in_host && !g.integrated) {
        vkDestroyBuffer(g.device, nb.buf.buffer, nullptr);
        vkFreeMemory(g.device, nb.buf.memory, nullptr);
        g_blocks_refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    nb.host = host || nb.buf.in_host;
    nb.dedicated = dedicated;
    nb.free.emplace(0, size);
    nb.free_bytes = size;
    g_blocks_made[nb.host].fetch_add(1, std::memory_order_relaxed);
    g_block_bytes[nb.host].fetch_add(size, std::memory_order_relaxed);
    for (std::size_t b = 0; b < g_blocks.size(); ++b) {
        if (!g_blocks[b].buf.buffer) {
            g_blocks[b] = std::move(nb);
            return static_cast<int>(b);
        }
    }
    g_blocks.push_back(std::move(nb));
    return static_cast<int>(g_blocks.size() - 1);
}

// Whether placing `need` more would reach the reserve. BBHOST_TEST_GXVK_NO_ROOM=N
// (tests): once N copies are placed, it would, as in a dip.
bool pool_short_locked(VkDeviceSize need) {
    static const long long after = [] {
        const char* e = std::getenv("BBHOST_TEST_GXVK_NO_ROOM");
        return e && *e ? std::atoll(e) : -1;
    }();
    if (after >= 0 && static_cast<long long>(g_placed[0].load(std::memory_order_relaxed) + g_placed[1].load(std::memory_order_relaxed)) >= after)
        return true;
    if (budgeted()) return !vram_room_for(need, shadow_mirror_cushion());  // the mirrors' cushion kept
    return vram_within_reserve(need);
}

// A range for `bytes`: video memory while it is above the reserve; host-visible
// memory after it only on an integrated GPU (above). False: no room.
bool pool_place_locked(VkDeviceSize bytes, gxvk::Place& p) {
    reclaim_locked();
    const bool host_ok = g.integrated;
    const VkDeviceSize need = (std::max<VkDeviceSize>(bytes, 1) + kAlign - 1) & ~(kAlign - 1);
    if (need > kBlockBytes) {
        const bool room = !pool_short_locked(need);
        int b = room ? new_block_locked(need, false, true) : -1;
        if (b < 0 && host_ok) b = new_block_locked(need, true, true);
        return b >= 0 && take_from_locked(b, need, p);
    }
    for (int host = 0; host < (host_ok ? 2 : 1); ++host) {
        for (std::size_t b = 0; b < g_blocks.size(); ++b) {
            const Block& bl = g_blocks[b];
            if (!bl.buf.buffer || bl.dedicated || bl.host != (host != 0) || bl.free_bytes < need) continue;
            if (take_from_locked(static_cast<int>(b), need, p)) return true;
        }
        if (host == 0 && !pool_short_locked(kBlockBytes)) {
            const int b = new_block_locked(kBlockBytes, false, false);
            if (b >= 0 && take_from_locked(b, need, p)) return true;
        }
    }
    if (!host_ok) return false;
    const int b = new_block_locked(kBlockBytes, true, false);
    return b >= 0 && take_from_locked(b, need, p);
}

// A place given back: a copy's range once the recording open now has run; nothing where the game keeps the buffer.
void give_back_locked(const gxvk::Place& p, std::uint32_t bytes) {
    if (p.block < 0) return;
    const VkDeviceSize size = (std::max<VkDeviceSize>(bytes, 1) + kAlign - 1) & ~(kAlign - 1);
    g_dead.push_back({g.flushes, p.block, p.vk_offset, size});
    if (!g_blocks[static_cast<std::size_t>(p.block)].host) g_live_bytes -= std::min<std::uint64_t>(g_live_bytes, size);
}
void let_go_locked(BufferEntry& e) { give_back_locked(gxvk::let_go(e), e.bytes); }

// Compare mode's read-backs of device copies, by the slot that made them.
struct Readback {
    DevBuffer buf;
    std::uint64_t hash = 0, bytes = 0;
    std::uint32_t handle = 0;
};
std::vector<Readback> g_readback_slots[kSlots];
std::uint64_t g_readback_serial = ~0ull, g_readback_serial_bytes = 0;
constexpr std::uint64_t kReadbackBytesPerRecording = 64ull << 20;

// The buffer's bytes into its copy at `p`, in the open recording's uploads.
bool fill_locked(BufferEntry& e, const gxvk::Place& p, std::uint32_t handle) {
    const VkCommandBuffer cmd = shadow_upload_cmd_locked();
    if (!cmd) return false;
    VkBuffer src = VK_NULL_HANDLE;
    VkDeviceSize so = 0;
    if (!imports_whole()) {
        if (!hle_kernel_va_mapped(e.memory, e.bytes)) return false;
        DevBuffer sb;
        if (!acquire_staging_locked(sb, e.bytes, so)) return false;
        // Not on the command processor: an area's first frames fill hundreds of MiB (130 ms there at Moonside Lake's
        // arrival). The buffer's bytes stand until its draw has run, as the GPU's copy from an import needs too.
        shadow_staged_copy_locked(sb.map, e.memory, e.bytes);  // sb.map: the placement's own
        src = sb.buffer;
        g_staged.fetch_add(1, std::memory_order_relaxed);
    } else {
        const Located guest = locate_guest(e.memory, e.bytes);
        if (!guest.buffer || guest.avail < e.bytes) return false;
        src = guest.buffer;
        so = guest.offset;
    }
    if (g_barrier_serial != g.flushes) {
        // Earlier submissions' writes of the sources before these reads.
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        g_barrier_serial = g.flushes;
    }
    const VkBuffer dst = reinterpret_cast<VkBuffer>(p.vk_buffer);
    const VkBufferCopy region{so, p.vk_offset, e.bytes};
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    g_uploads.fetch_add(1, std::memory_order_relaxed);
    g_upload_bytes.fetch_add(e.bytes, std::memory_order_relaxed);
    if (compare_mode()) {
        e.hash = hash_bytes(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e.memory)), e.bytes);
        // The copy read back once the recording has run (a capped share of
        // each recording's bytes).
        if (g_readback_serial != g.flushes) g_readback_serial = g.flushes, g_readback_serial_bytes = 0;
        Readback rb;
        MemOwner own_mem("gxvk readbacks");
        if (g_readback_serial_bytes + e.bytes <= kReadbackBytesPerRecording && create_dev_buffer(rb.buf, e.bytes, true, true)) {
            g_readback_serial_bytes += e.bytes;
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            const VkBufferCopy back{p.vk_offset, 0, e.bytes};
            vkCmdCopyBuffer(cmd, dst, rb.buf.buffer, 1, &back);
            // The read-back made available to the host, which reads it once
            // the slot's fence has signalled (the fence alone does not).
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            rb.hash = e.hash;
            rb.bytes = e.bytes;
            rb.handle = handle;
            g_readback_slots[g.slot].push_back(rb);
        } else {
            g_readbacks_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return true;
}

// The pool's budget, read at the first placement: the memory policy's (host/memory_policy.h) - small video memory's,
// or BBHOST_GXVK_BUFFERS_BUDGET_MB on any discrete GPU; none on an integrated GPU.
std::uint64_t budget_locked() {
    if (g_budget == ~0ull) g_budget = host_gpu_memory_policy().budget;
    return g_budget;
}

// Copies placed under the budget and still placed (stale pairs dropped as they are met), with when each was last bound.
void live_copies_locked(std::vector<gxvk_budget::Copy>& copies, std::vector<std::pair<std::uint32_t, std::uint32_t>>& who) {
    std::size_t keep = 0;
    for (const auto& p : g_placed_list) {
        BufferEntry* e = gxvk::entry_at(p.first);
        if (!e) continue;
        const std::uint32_t w = e->word.load(std::memory_order_acquire);
        if (gxvk::entry_gen(w) != p.second || gxvk::entry_state(w) != gxvk::kEntryPlaced || e->block < 0) continue;
        g_placed_list[keep++] = p;
        copies.push_back({e->last_flip.load(std::memory_order_relaxed), (std::max<VkDeviceSize>(e->bytes, 1) + kAlign - 1) & ~(kAlign - 1)});
        who.push_back(p);
    }
    g_placed_list.resize(keep);
}

// Idle copies dropped, the least recently bound first, until `want` bytes went (or no idle one is left): each entry
// back to made - its next binding copies it again - and its range free once this recording has run. The bytes dropped.
// BBHOST_TEST_GXVK_IDLE_FLIPS=N (tests): idle after N flips, not two seconds' - lavapipe draws a flip in seconds.
std::uint64_t drop_idle_locked(std::uint64_t want) {
    static const std::uint32_t idle_flips = [] {
        const char* e = std::getenv("BBHOST_TEST_GXVK_IDLE_FLIPS");
        return e && *e ? static_cast<std::uint32_t>(std::strtoul(e, nullptr, 10)) : gxvk_budget::kIdleFlips;
    }();
    std::vector<gxvk_budget::Copy> copies;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> who;
    live_copies_locked(copies, who);
    std::uint64_t dropped = 0;
    for (const std::size_t i : gxvk_budget::victims(copies, cur_flip(), want, idle_flips)) {
        BufferEntry* e = gxvk::entry_at(who[i].first);
        gxvk::Place was;
        // Not one a draw of the pool's bound since it was read as idle, which names its copy for some flips yet; nor one a
        // writer retired (any thread), whose taking back lets the copy go.
        if (!e || !gxvk::let_go_idle(*e, who[i].second, copies[i].last, was)) continue;
        give_back_locked(was, e->bytes);
        dropped += copies[i].bytes;
        g_dropped.fetch_add(1, std::memory_order_relaxed);
        g_dropped_bytes.fetch_add(copies[i].bytes, std::memory_order_relaxed);
    }
    return dropped;
}

// Room under the budget for `need` more bytes, idle copies dropped for it; one scan a recording when too little is idle.
bool budget_room_locked(VkDeviceSize need) {
    if (g_live_bytes + need <= g_budget) return true;
    if (g_room_scan_serial == g.flushes) return false;
    drop_idle_locked(g_live_bytes + need - g_budget);
    if (g_live_bytes + need <= g_budget) return true;
    g_room_scan_serial = g.flushes;
    return false;
}

// The entry placed where the game keeps its buffer: the import that holds all of its memory, made now if none does (as
// today's path would for this draw). gxvk::kFalls, else why not: no import holds it whole - one the driver refused, or
// memory in two mappings - and it stays made, looked at again kRoomHoldFlips flips on; or retired meanwhile.
int place_in_place_locked(BufferEntry& e, std::uint32_t handle) {
    const std::uint32_t index = gxvk::handle_index(handle), gen = gxvk::handle_gen(handle);
    if (e.room_refused && cur_flip() < e.room_retry_flip) {
        g_ip_held.fetch_add(1, std::memory_order_relaxed);
        return gxvk::kFallNoSource;
    }
    const Located l = locate_guest(e.memory, e.bytes);
    if (!l.buffer || l.avail < e.bytes) {
        g_ip_refused.fetch_add(1, std::memory_order_relaxed);
        e.room_refused = true;
        e.room_retry_flip = cur_flip() + kRoomHoldFlips;
        return gxvk::kFallNoSource;
    }
    e.placed_serial = g.flushes;
    e.last_flip.store(g_import_tick.load(std::memory_order_relaxed), std::memory_order_relaxed);
    if (compare_mode()) {
        e.hash = hle_kernel_va_mapped(e.memory, e.bytes) ? hash_bytes(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e.memory)), e.bytes) : 0;
    }
    if (!gxvk::place(e, gen, {reinterpret_cast<std::uint64_t>(l.buffer), l.offset, gxvk::kInPlaceBlock})) return gxvk::kFallRetired;
    e.room_refused = false;
    PlacedIn& in = g_in_place[e.vk_buffer];
    if (in.who.size() >= in.sweep_at) go_through(in, e.vk_buffer, [](BufferEntry&, const auto&) {});
    in.who.emplace_back(index, gen);
    g_ip_placed.fetch_add(1, std::memory_order_relaxed);
    g_ip_placed_bytes.fetch_add(e.bytes, std::memory_order_relaxed);
    return gxvk::kFalls;
}

// The entry's copy placed and filled: gxvk::kFalls, else why not (no
// memory, its bytes out of reach - the entry retired - or retired meanwhile;
// at the budget - the entry stays made, placed when there is room).
int place_locked(BufferEntry& e, std::uint32_t handle) {
    if (gxvk_in_place()) return place_in_place_locked(e, handle);
    const std::uint32_t index = gxvk::handle_index(handle), gen = gxvk::handle_gen(handle);
    // (Before the budget's room is made: a refused copy's hold drops no idle copy for a placement it then refuses.)
    if (e.room_refused && cur_flip() < e.room_retry_flip) {
        g_room_held.fetch_add(1, std::memory_order_relaxed);
        return gxvk::kFallNoRoom;
    }
    if (budget_locked() && !budget_room_locked((std::max<VkDeviceSize>(e.bytes, 1) + kAlign - 1) & ~(kAlign - 1))) {
        g_over_budget.fetch_add(1, std::memory_order_relaxed);
        return gxvk::kFallBudget;
    }
    // (Before a range is taken for its bytes: its buffer may have ended since the binding was read, see still_made().)
    begin_recording_locked();
    if (!gxvk::still_made(e, gen)) return gxvk::kFallRetired;
    gxvk::Place at;
    if (!pool_place_locked(e.bytes, at)) {
        if (g_room_retry) {  // kept made: placed by a binding once there is room
            g_room_refused.fetch_add(1, std::memory_order_relaxed);
            e.room_refused = true;
            e.room_retry_flip = cur_flip() + kRoomHoldFlips;
            return gxvk::kFallNoRoom;
        }
        gxvk::retire(index, gen, gxvk::kRetireNoRoom);
        return gxvk::kFallNoRoom;
    }
    if (!fill_locked(e, at, handle)) {
        give_back_locked(at, e.bytes);
        gxvk::retire(index, gen, gxvk::kRetireNoSource);
        return gxvk::kFallNoSource;
    }
    e.placed_serial = g.flushes;
    if (!gxvk::place(e, gen, at)) {
        give_back_locked(at, e.bytes);  // retired while it was copied: the range goes back once this recording has run
        return gxvk::kFallRetired;
    }
    if (e.room_refused) {
        e.room_refused = false;
        g_room_placed_later.fetch_add(1, std::memory_order_relaxed);
    }
    const Block& bl = g_blocks[static_cast<std::size_t>(at.block)];
    g_placed[bl.host].fetch_add(1, std::memory_order_relaxed);
    g_placed_bytes[bl.host].fetch_add(e.bytes, std::memory_order_relaxed);
    if (g_budget) g_placed_list.emplace_back(index, gen);
    return gxvk::kFalls;
}

// A compare run's disagreement: counted, the first logged, and the entry
// retired - but for another vertex input, which binds the same bytes
// through other bindings (today's path put two records in one buffer: a
// staging chunk, a snapshot ring) and costs only a pipeline of its own.
void disagree_locked(int kind, std::uint32_t handle, const BufferEntry* e) {
    g_disagree[kind].fetch_add(1, std::memory_order_relaxed);
    if (g_disagree_logged.fetch_add(1, std::memory_order_relaxed) < 12) {
        host_log("gxvk buffers: compare: %s - buffer 0x%llx (memory 0x%llx, %u bytes, usage %u, bind 0x%x)", kDisagreeName[kind],
                 static_cast<ull>(e ? e->holder : 0), static_cast<ull>(e ? e->memory : 0), e ? e->bytes : 0u, e ? e->usage : 0u,
                 e ? e->bind : 0u);
    }
    if (kind != gxvk_kLayout) gxvk::retire(gxvk::handle_index(handle), gxvk::handle_gen(handle), gxvk::kRetireCompare);
}

}  // namespace

bool gxvk_buffers_bind_mode() { return gxvk::buffers_mode() == gxvk::Buffers::kOn; }

bool gxvk_in_place() {
    static const bool on = host_gpu_memory_policy().in_place;
    return on;
}

void gxvk_import_gone_locked(VkBuffer import) {
    // (The pool's draws out whether an entry is placed there or not: past this line none that ran before names the
    // import with a flip still to come.)
    cache_rw::Write cw(cache_rw::kBuffers);
    const auto it = g_in_place.find(reinterpret_cast<std::uint64_t>(import));
    if (it == g_in_place.end()) return;
    go_through(it->second, it->first, [](BufferEntry& e, const std::pair<std::uint32_t, std::uint32_t>& p) {
        // Back to made - or retired already, by any thread: then no draw binds it from here on.
        std::uint32_t placed = (p.second << 8) | gxvk::kEntryPlaced;
        if (e.word.compare_exchange_strong(placed, (p.second << 8) | gxvk::kEntryMade, std::memory_order_acq_rel))
            g_ip_sent_back.fetch_add(1, std::memory_order_relaxed);
        let_go_locked(e);
    });
    g_in_place.erase(it);
    g_ip_imports_gone.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t gxvk_in_place_used_locked(VkBuffer import) {
    const auto it = g_in_place.find(reinterpret_cast<std::uint64_t>(import));
    if (it == g_in_place.end()) return 0;
    std::uint32_t tick = 0;
    go_through(it->second, it->first,
               [&](BufferEntry& e, const auto&) { tick = std::max(tick, e.last_flip.load(std::memory_order_relaxed)); });
    if (it->second.who.empty()) {
        g_in_place.erase(it);
        return 0;
    }
    return (static_cast<std::uint64_t>(tick) + 1) << kImportTickShift;  // the end of the second it was bound in
}

namespace {
thread_local bool g_last_ended = false;  // the last resolve on this thread bound an entry retired by its end
}  // namespace
bool gxvk_last_resolve_ended() { return g_last_ended; }

int gxvk_resolve_locked(int use, std::uint32_t handle, std::uint64_t holder, std::uint64_t va, std::uint64_t bytes, Located& out) {
    g_last_ended = false;
    BufferEntry* e = gxvk::entry_at(gxvk::handle_index(handle));
    if (!e) return gxvk::kFallStale;
    const std::uint32_t w = e->word.load(std::memory_order_acquire);
    if (gxvk::entry_gen(w) != gxvk::handle_gen(handle)) return gxvk::kFallRecycled;
    if (e->holder != holder) return gxvk::kFallStale;
    const std::uint32_t st = gxvk::entry_state(w);
    // Retired by its end: the copy, if there is one, is what the draw reads.
    const bool ended = st == gxvk::kEntryRetired && gxvk::retired_by_end(e->retired_why.load(std::memory_order_relaxed)) && e->vk_buffer;
    if (st == gxvk::kEntryRetired && !ended) return gxvk::kFallRetired;
    if (st != gxvk::kEntryMade && st != gxvk::kEntryPlaced && !ended) return gxvk::kFallStale;
    if (va < e->memory || va - e->memory >= e->bytes) return gxvk::kFallRange;
    if (bytes > e->bytes - (va - e->memory)) {
        if (use != gxvk::kUseVertex) return gxvk::kFallRange;
        bump(g_overrun);
    }
    if (st == gxvk::kEntryMade) {
        // A run part's draw places no copy (BBHOST_RUN_COMMIT): placed in order.
        if (run_part_stop(kRunStopMirror)) {
            if (budgeted()) g_part_place_stops.fetch_add(1, std::memory_order_relaxed);
            return gxvk::kFallStale;
        }
        if (const int r = place_locked(*e, handle); r != gxvk::kFalls) return r;
    }
    if (e->block == gxvk::kInPlaceBlock) {
        // Where the game keeps it: its import in use, for the rule that lets idle ones go - stored about once a second.
        const std::uint32_t tick = g_import_tick.load(std::memory_order_relaxed);
        if (e->last_flip.load(std::memory_order_relaxed) != tick) e->last_flip.store(tick, std::memory_order_relaxed);
    } else if (budgeted() && e->last_flip.load(std::memory_order_relaxed) != cur_flip()) {
        // Under a budget, the flip it was bound at - by a run part's draw too, which places no copy but keeps the one it
        // binds from looking idle - stored only when it moves: once a flip for a copy many draws bind.
        e->last_flip.store(cur_flip(), std::memory_order_relaxed);
    }
    out.buffer = reinterpret_cast<VkBuffer>(e->vk_buffer);
    out.offset = e->vk_offset + (va - e->memory);
    out.avail = e->bytes - (va - e->memory);
    if (ended) {
        g_last_ended = true;
        bump(gxvk::g_bound_after_end[use]);
        return gxvk::kFalls;  // its memory may hold another's bytes by now: no hash check
    }
    if (compare_mode()) {
        // The buffer's bytes as they were copied: the first bindings, then one in 64.
        const std::uint32_t n = e->binds++;
        if (n < 2 || (n & 63) == 0) {
            g_checks.fetch_add(1, std::memory_order_relaxed);
            if (hle_kernel_va_mapped(e->memory, e->bytes) &&
                hash_bytes(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(e->memory)), e->bytes) != e->hash) {
                disagree_locked(gxvk_kGuestChanged, handle, e);
                return gxvk::kFallRetired;
            }
            // ... and, bound where the game keeps it, the place today's path finds them at.
            if (e->block == gxvk::kInPlaceBlock &&
                !same_guest_place_locked(out, locate_guest(va, std::min<std::uint64_t>(std::max<std::uint64_t>(bytes, 1), out.avail)))) {
                disagree_locked(gxvk_kPlace, handle, e);
                return gxvk::kFallRetired;
            }
        }
    }
    return gxvk::kFalls;
}

void gxvk_count_locked(int use, int result) {
    if (result == gxvk::kFalls) bump(gxvk::g_bound[use]);
    else if (result >= 0 && result < gxvk::kFalls) bump(gxvk::g_fallback[use][result]);
}

void gxvk_disagree_locked(int kind, std::uint32_t handle) {
    disagree_locked(kind, handle, gxvk::entry_at(gxvk::handle_index(handle)));
}

void gxvk_begin_recording_locked() {
    if (!gxvk::buffers_on()) return;
    const std::uint64_t flip = hle_video_flip_count();
    g_cur_flip.store(static_cast<std::uint32_t>(flip), std::memory_order_relaxed);
    // Under a budget: with video memory under the mirrors' cushion above the reserve, idle copies go - a block's worth
    // at most, twice a second - before the mirrors are refused room; an emptied block goes back once its ranges are free.
    if (budgeted() && flip >= g_last_shrink_flip + 30 && !vram_room_for(0, shadow_mirror_cushion())) {
        g_last_shrink_flip = flip;
        if (const std::uint64_t n = drop_idle_locked(kBlockBytes)) {
            g_shrinks.fetch_add(1, std::memory_order_relaxed);
            g_shrunk_bytes.fetch_add(n, std::memory_order_relaxed);
        }
    }
    std::optional<cache_rw::Write> cw;  // (the pool's draws shut out once for all of them, not at each)
    const auto take_back = [&cw](std::uint32_t index) {
        if (!cw) cw.emplace(cache_rw::kBuffers);
        if (BufferEntry* e = gxvk::entry_at(index)) {
            let_go_locked(*e);
            mesh_table::forget(*e);
        }
        gxvk::recycle(index);
        g_taken_back.fetch_add(1, std::memory_order_relaxed);
    };
    std::uint32_t taken[256];
    for (;;) {
        const std::size_t n = gxvk::take_retired(taken, 256);
        for (std::size_t k = 0; k < n; ++k) {
            BufferEntry* e = gxvk::entry_at(taken[k]);
            // One retired while placed: by its end, bound for the draws
            // before it that are still to come; by a write, named by draws
            // the pool committed before it. Taken back some flips on.
            if (e && e->vk_buffer) {
                g_ending.emplace_back(taken[k], flip + kEndFlips);
            } else {
                take_back(taken[k]);
            }
        }
        if (n < 256) break;
    }
    while (!g_ending.empty() && g_ending.front().second <= flip) {
        take_back(g_ending.front().first);
        g_ending.pop_front();
    }
    reclaim_locked();
}

void gxvk_slot_retired_locked(int slot) {
    if (slot < 0 || slot >= kSlots || g_readback_slots[slot].empty()) return;
    for (Readback& rb : g_readback_slots[slot]) {
        g_readbacks.fetch_add(1, std::memory_order_relaxed);
        g_readback_bytes.fetch_add(rb.bytes, std::memory_order_relaxed);
        if (rb.buf.map && hash_bytes(rb.buf.map, rb.bytes) != rb.hash) {
            disagree_locked(gxvk_kDeviceCopy, rb.handle, gxvk::entry_at(gxvk::handle_index(rb.handle)));
        }
        vkDestroyBuffer(g.device, rb.buf.buffer, nullptr);
        vkFreeMemory(g.device, rb.buf.memory, nullptr);
    }
    g_readback_slots[slot].clear();
}

std::uint64_t gxvk_room_refusals() { return g_room_refused.load(std::memory_order_relaxed); }

// BBHOST_SLOW_DIAG=1: the GX buffers' counts since the last call - the
// vertex records and index ranges bound by handle against those left on
// today's path for want of room, the copies placed and refused - and the
// pool's ranges held now. Under g.mu (host_gpu_shadow_report).
std::string gxvk_window_report() {
    if (!gxvk::buffers_on()) return {};
    enum : int { kVb, kVnoMem, kVother, kIb, kInoMem, kIother, kPlaced, kPlacedBytes, kRefused, kHeld, kLater, kDropped, kShrinks, kN };
    static std::uint64_t last[kN] = {};
    std::uint64_t now[kN] = {};
    for (int use = gxvk::kUseVertex; use <= gxvk::kUseIndex; ++use) {
        const int base = use == gxvk::kUseVertex ? kVb : kIb;
        now[base] = gxvk::g_bound[use].load();
        for (int k = 0; k < gxvk::kFalls; ++k) {
            const std::uint64_t n = gxvk::g_fallback[use][k].load();
            if (k == gxvk::kFallNoRoom) now[base + 1] += n;
            else now[base + 2] += n;
        }
    }
    now[kPlaced] = g_placed[0].load() + g_placed[1].load();
    now[kPlacedBytes] = g_placed_bytes[0].load() + g_placed_bytes[1].load();
    now[kRefused] = g_room_refused.load();
    now[kHeld] = g_room_held.load();
    now[kLater] = g_room_placed_later.load();
    now[kDropped] = g_dropped.load();
    now[kShrinks] = g_shrinks.load();
    std::uint64_t d[kN];
    for (int k = 0; k < kN; ++k) d[k] = now[k] - last[k], last[k] = now[k];
    const auto pct = [](std::uint64_t a, std::uint64_t b) { return b ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0; };
    char b[512];
    std::snprintf(b, sizeof b,
                  "slow diag: GX buffers in the window: vertex records by handle %llu, left on today's path for want of room %llu (%.1f%%), "
                  "otherwise %llu; index ranges by handle %llu, for want of room %llu (%.1f%%), otherwise %llu; copies placed %llu (%llu MiB), "
                  "refused for room %llu, bindings that waited out a refusal %llu, placed later %llu, dropped %llu, shrinks %llu; the pool holds "
                  "%llu MiB (%llu MiB in its blocks)",
                  static_cast<ull>(d[kVb]), static_cast<ull>(d[kVnoMem]), pct(d[kVnoMem], d[kVb] + d[kVnoMem] + d[kVother]), static_cast<ull>(d[kVother]),
                  static_cast<ull>(d[kIb]), static_cast<ull>(d[kInoMem]), pct(d[kInoMem], d[kIb] + d[kInoMem] + d[kIother]), static_cast<ull>(d[kIother]),
                  static_cast<ull>(d[kPlaced]), static_cast<ull>(d[kPlacedBytes] >> 20), static_cast<ull>(d[kRefused]), static_cast<ull>(d[kHeld]),
                  static_cast<ull>(d[kLater]), static_cast<ull>(d[kDropped]), static_cast<ull>(d[kShrinks]), static_cast<ull>(g_live_bytes >> 20),
                  static_cast<ull>(g_block_bytes[0].load() >> 20));
    return b;
}

std::string gxvk_report() {
    if (!gxvk::buffers_on()) return {};
    std::string s;
    char b[512];
    const auto bound = [](int use) { return gxvk::g_bound[use].load(); };
    const auto falls = [](int use, bool gx_only) {
        std::uint64_t n = 0;
        for (int k = gx_only ? 1 : 0; k < gxvk::kFalls; ++k) n += gxvk::g_fallback[use][k].load();
        return n;
    };
    for (int use = gxvk::kUseVertex; use <= gxvk::kUseIndex; ++use) {
        const std::uint64_t by = bound(use), all = by + falls(use, false), gx = by + falls(use, true);
        std::snprintf(b, sizeof b,
                      "%sgxvk buffers: %s by handle %llu (%.1f%% of all, %.1f%% of those with a GX object; %llu after their buffer's end); "
                      "today's path:",
                      s.empty() ? "" : "\n", use == gxvk::kUseVertex ? "vertex records" : "index ranges", static_cast<ull>(by),
                      all ? 100.0 * static_cast<double>(by) / static_cast<double>(all) : 0.0,
                      gx ? 100.0 * static_cast<double>(by) / static_cast<double>(gx) : 0.0,
                      static_cast<ull>(gxvk::g_bound_after_end[use].load()));
        s += b;
        bool any = false;
        for (int k = 0; k < gxvk::kFalls; ++k) {
            const std::uint64_t n = gxvk::g_fallback[use][k].load();
            if (!n) continue;
            std::snprintf(b, sizeof b, "%s %s %llu", any ? "," : "", kFallName[k], static_cast<ull>(n));
            s += b;
            any = true;
        }
        if (!any) s += " none";
    }
    if (gxvk_in_place()) {
        std::size_t live = 0;
        std::uint64_t live_bytes = 0, imports = 0;
        for (auto& [import, in] : g_in_place) {
            go_through(in, import, [&](BufferEntry& e, const auto&) { ++live, live_bytes += e.bytes; });
            imports += !in.who.empty();
        }
        std::snprintf(b, sizeof b,
                      "\ngxvk buffers: bound where the game keeps them (BBHOST_GXVK_IN_PLACE; no copies): placed %llu times (%llu MiB), now %zu "
                      "(%llu MiB) in %llu imports; sent back as their import went %llu, in %llu imports; no import held one whole %llu times (its "
                      "bindings on today's path meanwhile %llu); entries taken back %llu; vertex bindings whose V# counts past the buffer's end %llu",
                      static_cast<ull>(g_ip_placed.load()), static_cast<ull>(g_ip_placed_bytes.load() >> 20), live, static_cast<ull>(live_bytes >> 20),
                      static_cast<ull>(imports), static_cast<ull>(g_ip_sent_back.load()), static_cast<ull>(g_ip_imports_gone.load()),
                      static_cast<ull>(g_ip_refused.load()), static_cast<ull>(g_ip_held.load()), static_cast<ull>(g_taken_back.load()),
                      static_cast<ull>(g_overrun.load()));
        s += b;
    } else {
        std::snprintf(b, sizeof b,
                      "\ngxvk buffers: copies placed %llu in video memory (%llu MiB), %llu in host memory (%llu MiB); pool blocks made %llu + %llu, "
                      "holding %llu + %llu MiB now; %llu uploads (%llu MiB, %llu through staging); ranges freed %llu, entries taken back %llu; "
                      "vertex bindings whose V# counts past the buffer's end %llu; %s",
                      static_cast<ull>(g_placed[0].load()), static_cast<ull>(g_placed_bytes[0].load() >> 20), static_cast<ull>(g_placed[1].load()),
                      static_cast<ull>(g_placed_bytes[1].load() >> 20), static_cast<ull>(g_blocks_made[0].load()), static_cast<ull>(g_blocks_made[1].load()),
                      static_cast<ull>(g_block_bytes[0].load() >> 20), static_cast<ull>(g_block_bytes[1].load() >> 20), static_cast<ull>(g_uploads.load()),
                      static_cast<ull>(g_upload_bytes.load() >> 20), static_cast<ull>(g_staged.load()), static_cast<ull>(g_ranges_freed.load()),
                      static_cast<ull>(g_taken_back.load()), static_cast<ull>(g_overrun.load()),
                      g.integrated ? "host memory once video memory is short (an integrated GPU)"
                                   : ("no copy in host memory (a discrete GPU): blocks refused there " + std::to_string(g_blocks_refused.load())).c_str());
        s += b;
    }
    if (const std::uint64_t refused = g_room_refused.load()) {
        std::snprintf(b, sizeof b,
                      "\ngxvk buffers: copies that found no room %llu times (their entries kept; BBHOST_GXVK_ROOM_RETRY=0 retires them), "
                      "placed later %llu; bindings that waited out a refusal's hold on today's path %llu",
                      static_cast<ull>(refused), static_cast<ull>(g_room_placed_later.load()), static_cast<ull>(g_room_held.load()));
        s += b;
    }
    if (budgeted()) {
        std::snprintf(b, sizeof b,
                      "\ngxvk buffers: the copy pool's budget %llu MiB (small video memory, or BBHOST_GXVK_BUFFERS_BUDGET_MB): held at most "
                      "%llu MiB; copies dropped for room %llu (%llu MiB), bindings left on today's path at the budget %llu; dropped below the "
                      "mirrors' cushion (%llu MiB above the reserve) %llu times (%llu MiB); emptied blocks given back %llu; run parts stopped "
                      "at a copy to place %llu",
                      static_cast<ull>(g_budget >> 20), static_cast<ull>(g_live_peak >> 20), static_cast<ull>(g_dropped.load()),
                      static_cast<ull>(g_dropped_bytes.load() >> 20), static_cast<ull>(g_over_budget.load()),
                      static_cast<ull>(shadow_mirror_cushion() >> 20), static_cast<ull>(g_shrinks.load()),
                      static_cast<ull>(g_shrunk_bytes.load() >> 20), static_cast<ull>(g_blocks_given_back.load()),
                      static_cast<ull>(g_part_place_stops.load()));
        s += b;
    }
    if (compare_mode()) {
        std::uint64_t total = 0;
        std::string kinds;
        for (int k = 0; k < gxvk_kDisagrees; ++k) {
            const std::uint64_t n = g_disagree[k].load();
            total += n;
            if (!n) continue;
            std::snprintf(b, sizeof b, "%s%s %llu", kinds.empty() ? "" : ", ", kDisagreeName[k], static_cast<ull>(n));
            kinds += b;
        }
        std::snprintf(b, sizeof b,
                      "\ngxvk buffers: compare: %llu disagreements%s%s%s; %llu hash checks of guest bytes, %llu device copies read back (%llu MiB, "
                      "%llu not read back: the per-recording cap)",
                      static_cast<ull>(total), kinds.empty() ? "" : " (", kinds.c_str(), kinds.empty() ? "" : ")",
                      static_cast<ull>(g_checks.load()), static_cast<ull>(g_readbacks.load()), static_cast<ull>(g_readback_bytes.load() >> 20),
                      static_cast<ull>(g_readbacks_skipped.load()));
        s += b;
    }
    return s;
}

// A device-loss report's question (gpu_internal.h buffer_memory_for_report): whether `b` is one of the copies' pool
// blocks. Under g.mu.
bool gxvk_copies_buffer_memory(VkBuffer b, BufferMemory& out) {
    for (std::size_t k = 0; k < g_blocks.size(); ++k) {
        const Block& bl = g_blocks[k];
        if (bl.buf.buffer != b) continue;
        const bool host = bl.host || bl.buf.in_host;
        char d[400];
        std::snprintf(d, sizeof(d), "a block of GX's buffer copies (block %zu of %zu, %llu MiB%s, %llu MiB of it free) - %s", k + 1,
                      g_blocks.size(), static_cast<ull>(bl.buf.size >> 20), bl.dedicated ? ", one buffer's own" : "",
                      static_cast<ull>(bl.free_bytes >> 20), host ? "host memory (video memory was short)" : "device-local");
        out.tag = host ? "GX's buffer copies, host memory" : "GX's buffer copies, device-local";
        out.detail = d;
        return true;
    }
    return false;
}

}  // namespace gpu
