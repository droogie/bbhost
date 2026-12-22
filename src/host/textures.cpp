// Textures and samplers for the renderer: T#/S# words resolved from the
// stage's user data become Vulkan images (untiled on upload) and samplers.
// Render targets sampled as textures alias the render target image.
#include "host/apu_memory.h"
#include "host/copy_census.h"
#include "host/dds.h"
#include "host/detile.h"
#include "host/gpu_internal.h"
#include "host/heap_compact.h"
#include "host/id_view_table.h"
#include "host/nativeplus.h"
#include "host/settings.h"
#include "host/texture_quality.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include "core/image_file.h"
#include "core/portable.h"
#include "engine/gx_resources.h"
#include "engine/gx_written.h"
#include "host/tex_formats.h"
#include "engine/texture_mods.h"
#include "engine/texture_origin.h"
#include "host/fill_pending.h"
#include "host/tex_update.h"
#include "host/gxvk.h"

#include "core/write_watch.h"
#include "hle/modules.h"
#include "log.h"

#include <atomic>
#include <limits>
#include <memory>
#include <deque>
#include <bit>
#include <cstdarg>
#include <vector>
#include <thread>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
#include <tuple>
#include <unordered_map>

namespace gpu {

namespace {
using tex_formats::srgb_sibling;  // (host/tex_formats.h)
using tex_formats::unorm_sibling;

struct FormatInfo {
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t bytes_per_element = 0;  // bytes per texel, or per 4x4 block for BC
    std::uint32_t block = 1;              // texels per block side
};

// T# BASE_ADDRESS is word0 plus word1 bits 7:0 shifted up, all in 256-byte
// units. This title writes 0x40 into those high bits on some descriptors whose
// real base is entirely in word0: the two compute shaders 9a9cf8a9 and
// 10bc83cb resolve a T# reading dfmt 12 / nfmt 7 (RGBA16F), 960x540, pitch
// 1024, tiling 14 - which is exactly the render target at 0x15dcb0000 - and
// with the high byte the address is 0x40015dcb0000, which is in no mapping.
// Taking the low interpretation when the full one is unmapped recovers the
// texture; it can only ever turn a guaranteed failure into a hit.
}  // namespace

std::uint64_t tsharp_base(const std::uint32_t* w) {
    const std::uint64_t full = (static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32)) << 8;
    // The mapped ranges the last few T#s were found in, while the map list
    // stands (its generation): textures sit in a few heaps, and the general
    // lookup's small cache is shared with every other kind of address the
    // command processor checks - the recent-draw ring's T#s alone were 3.6%
    // of it at Mensis, a search of the map list for most.
    thread_local std::uint64_t lo[4] = {}, hi[4] = {}, gen = 0;
    thread_local unsigned next = 0;
    const std::uint64_t maps = hle_kernel_maps_generation();
    if (maps == gen) {
        for (int i = 0; i < 4; ++i) {
            if (full >= lo[i] && full + 16 <= hi[i]) return full;
        }
    } else {
        gen = maps;
        for (int i = 0; i < 4; ++i) lo[i] = hi[i] = 0;
    }
    if (std::uint64_t a = 0, b = 0; hle_kernel_va_mapped_in(full, 16, &a, &b)) {
        const unsigned k = next++ & 3;
        lo[k] = a;
        hi[k] = b;
        return full;
    }
    const std::uint64_t low = static_cast<std::uint64_t>(w[0]) << 8;
    if (hle_kernel_va_mapped(low, 16)) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8) {
            host_log("texture: T# base 0x%llx is unmapped; BASE_ADDRESS_HI 0x%02x is not part of the address, using 0x%llx",
                     static_cast<unsigned long long>(full), w[1] & 0xff, static_cast<unsigned long long>(low));
        }
        return low;
    }
    // A V# is a 4-dword byte address (type bits 31:30 of word3 are 0). A T#
    // is 8 dwords, type 8-15, base in 256-byte units. The fields overlap, so
    // a V# sitting in a T# slot has an unmapped <<8 address and a mapped
    // unshifted one in the GFX heap. Binding that as a tiled 1D texture
    // (NUM_RECORDS+1 wide, pitch from the next dword, 8x8 micro-tile pad)
    // writeback-stomps neighbouring heap headers; Dantelion free_ then dies
    // in coalesce. shadPS4: Image::Valid is (type & 8) != 0 and Address is
    // always << 8; V#s go to the buffer cache, never the texture cache.
    const std::uint64_t vsharp = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32);
    if (vsharp && hle_kernel_va_mapped(vsharp, 16)) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8) {
            host_log("texture: T# base 0x%llx unmapped; descriptor looks like a V# at 0x%llx (not a T#, skipping)",
                     static_cast<unsigned long long>(full), static_cast<unsigned long long>(vsharp));
        }
    }
    return full;
}

namespace {

FormatInfo image_format(std::uint32_t dfmt, std::uint32_t nfmt) {
    const bool srgb = nfmt == 9;
    const bool flt = nfmt == 7;
    const bool uint_ = nfmt == 4;
    const bool sint = nfmt == 5;
    const bool snorm = nfmt == 1;
    switch (dfmt) {
    case 1: return {uint_ ? VK_FORMAT_R8_UINT : sint ? VK_FORMAT_R8_SINT : snorm ? VK_FORMAT_R8_SNORM : srgb ? VK_FORMAT_R8_SRGB : VK_FORMAT_R8_UNORM, 1, 1};
    case 2: return {flt ? VK_FORMAT_R16_SFLOAT : uint_ ? VK_FORMAT_R16_UINT : sint ? VK_FORMAT_R16_SINT : snorm ? VK_FORMAT_R16_SNORM : VK_FORMAT_R16_UNORM, 2, 1};
    case 3: return {uint_ ? VK_FORMAT_R8G8_UINT : sint ? VK_FORMAT_R8G8_SINT : snorm ? VK_FORMAT_R8G8_SNORM : srgb ? VK_FORMAT_R8G8_SRGB : VK_FORMAT_R8G8_UNORM, 2, 1};
    case 4: return {flt ? VK_FORMAT_R32_SFLOAT : sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT, 4, 1};
    case 5: return {flt ? VK_FORMAT_R16G16_SFLOAT : uint_ ? VK_FORMAT_R16G16_UINT : sint ? VK_FORMAT_R16G16_SINT : snorm ? VK_FORMAT_R16G16_SNORM : VK_FORMAT_R16G16_UNORM, 4, 1};
    case 6:
    case 7: return {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, 1};
    case 9: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 1};
    case 10: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : uint_ ? VK_FORMAT_R8G8B8A8_UINT : sint ? VK_FORMAT_R8G8B8A8_SINT : snorm ? VK_FORMAT_R8G8B8A8_SNORM : VK_FORMAT_R8G8B8A8_UNORM, 4, 1};
    case 11: return {flt ? VK_FORMAT_R32G32_SFLOAT : sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT, 8, 1};
    case 12: return {flt ? VK_FORMAT_R16G16B16A16_SFLOAT : uint_ ? VK_FORMAT_R16G16B16A16_UINT : sint ? VK_FORMAT_R16G16B16A16_SINT : snorm ? VK_FORMAT_R16G16B16A16_SNORM : VK_FORMAT_R16G16B16A16_UNORM, 8, 1};
    case 13: return {flt ? VK_FORMAT_R32G32B32_SFLOAT : sint ? VK_FORMAT_R32G32B32_SINT : VK_FORMAT_R32G32B32_UINT, 12, 1};
    case 14: return {flt ? VK_FORMAT_R32G32B32A32_SFLOAT : sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT, 16, 1};
    case 35: return {srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 4};
    case 36: return {srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK, 16, 4};
    case 37: return {srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK, 16, 4};
    case 38: return {snorm ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK, 8, 4};
    case 39: return {snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK, 16, 4};
    case 40: return {snorm ? VK_FORMAT_BC6H_SFLOAT_BLOCK : VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, 4};
    case 41: return {srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK, 16, 4};
    default: return {};
    }
}

// The tiling's address math and the CPU's detile (host/detile.h).
using detile::macro_mode_for;
using detile::MacroMode;
using detile::tile_slice;
using detile::untile_rows;
using detile::untile_slice_reference;
using detile::untile_thick_slice;

VkComponentSwizzle swizzle(std::uint32_t sel) {
    switch (sel & 7) {
    case 0: return VK_COMPONENT_SWIZZLE_ZERO;
    case 1: return VK_COMPONENT_SWIZZLE_ONE;
    case 4: return VK_COMPONENT_SWIZZLE_R;
    case 5: return VK_COMPONENT_SWIZZLE_G;
    case 6: return VK_COMPONENT_SWIZZLE_B;
    case 7: return VK_COMPONENT_SWIZZLE_A;
    default: return VK_COMPONENT_SWIZZLE_IDENTITY;
    }
}

// Untiling was per element on the command processor's thread: every element
// recomputed the slice's macro tile geometry (a bank-height loop included) and
// went through a variable-size memcpy, and large textures were 350-530 ms of a
// world-load stall. Rows are now untiled in bands with the slice constants
// hoisted, the micro tile's pipe, bank and macro offset computed once per tile,
// and a whole tile row copied as four pairs of neighbouring elements
// (host/detile.h). Large slices an upload waits for split their bands across a
// small worker pool (BBHOST_UNTILE_THREADS, 0 = none); the waiting thread runs
// a band itself, so an upload still lands when it did. A texture made ahead
// has frames of lead: its slices are not split, and the prep pool's threads
// each detile a texture of their own. BBHOST_UNTILE_CHECK=1 (checks) also runs
// the reference on the same snapshot of the source and counts slices whose
// bytes differ.
const bool g_untile_check = [] {
    const char* e = std::getenv("BBHOST_UNTILE_CHECK");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_untile_checked{0}, g_untile_mismatched{0};

// A fixed pool for untiling bands. run() hands out indices [0, count) to the
// workers and the calling thread and returns once every one finished.
class UntilePool {
public:
    static UntilePool& get() {
        static UntilePool pool;
        return pool;
    }
    unsigned workers() const { return static_cast<unsigned>(threads_.size()); }
    void run(unsigned count, const std::function<void(unsigned)>& fn) {
        std::lock_guard<std::mutex> one(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            count_ = count;
            next_ = 0;
            pending_ = count;
            ++generation_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0; });
        fn_ = nullptr;
    }
    ~UntilePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

private:
    UntilePool() {
        const char* e = std::getenv("BBHOST_UNTILE_THREADS");
        const unsigned hw = std::max(1u, host_cpu_threads());  // the CPUs this process may run on (its affinity)
        const unsigned n = e ? static_cast<unsigned>(std::strtoul(e, nullptr, 10)) : std::min(7u, hw > 2 ? hw / 2 - 1 : 0u);
        for (unsigned i = 0; i < n; ++i) {
            threads_.emplace_back([this] {
                std::uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [&] { return stop_ || generation_ != seen; });
                        if (stop_) return;
                        seen = generation_;
                    }
                    work();
                }
            });
        }
    }
    void work() {
        for (;;) {
            unsigned i;
            const std::function<void(unsigned)>* fn;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!fn_ || next_ >= count_) return;
                i = next_++;
                fn = fn_;
            }
            (*fn)(i);
            std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }
    std::mutex run_mu_, mu_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(unsigned)>* fn_ = nullptr;
    unsigned count_ = 0, next_ = 0, pending_ = 0;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

// Untiles one 2D slice into `dst` (row-major, tightly packed). Returns false
// for tiling modes that are not supported yet. `split`: a large slice's rows
// split across the untile pool (an upload something waits for).
bool untile_slice(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t tiling,
                  std::uint32_t width_e, std::uint32_t height_e, std::uint32_t pitch_e, std::uint32_t esize, bool split = true,
                  std::uint32_t slice = 0) {
    const std::size_t bytes = static_cast<std::size_t>(width_e) * height_e * esize;
    // The check compares both implementations on one snapshot: guest memory
    // (render-target memory especially) can change between two passes.
    std::vector<std::uint8_t> snapshot;
    if (g_untile_check) {
        snapshot.assign(src, src + src_avail);
        src = snapshot.data();
    }
    UntilePool& pool = UntilePool::get();
    bool ok = true;
    if (split && bytes >= (256u << 10) && height_e >= 32 && pool.workers() > 0) {
        const unsigned bands = std::min<unsigned>(pool.workers() + 1, height_e / 16);
        const std::uint32_t rows = ((height_e + bands - 1) / bands + 7) & ~7u;
        std::atomic<bool> all_ok{true};
        pool.run(bands, [&](unsigned b) {
            const std::uint32_t y0 = std::min(height_e, b * rows), y1 = std::min(height_e, y0 + rows);
            if (y0 < y1 && !untile_rows(dst, src, src_avail, tiling, width_e, pitch_e, esize, y0, y1, slice)) all_ok = false;
        });
        ok = all_ok;
    } else {
        ok = untile_rows(dst, src, src_avail, tiling, width_e, pitch_e, esize, 0, height_e, slice);
    }
    if (g_untile_check) {
        std::vector<std::uint8_t> ref(bytes);
        const bool ref_ok = untile_slice_reference(ref.data(), src, src_avail, tiling, width_e, height_e, pitch_e, esize, slice);
        g_untile_checked.fetch_add(1, std::memory_order_relaxed);
        if (ref_ok != ok || (ok && std::memcmp(ref.data(), dst, bytes) != 0)) {
            if (g_untile_mismatched.fetch_add(1, std::memory_order_relaxed) < 8) {
                host_log("texture: untile check: tiling %u %ux%u pitch %u esize %u differs from the reference (ok %d, reference %d)", tiling,
                         width_e, height_e, pitch_e, esize, ok, ref_ok);
            }
        }
    }
    return ok;
}

std::atomic<std::uint64_t> g_uploads{0}, g_upload_bytes{0}, g_unsupported{0};
std::map<std::uint32_t, std::uint32_t> g_tiling_hist;

// One guest image (by base address): every T# that names this address shares
// the VkImage, so compute stores and later samples see the same pixels.
struct Surface {
    VkImage image = VK_NULL_HANDLE;
    VkImageCreateInfo info{};  // as created (draw capture describes views with it)
    ImageMemory memory;                      // gpu.cpp image heap
    VkFormat format = VK_FORMAT_UNDEFINED;   // storage-capable base format (UNORM for sRGB)
    VkFormat tsharp_format = VK_FORMAT_UNDEFINED;  // the T#'s own (sRGB where it says): what the texture dump names
    std::uint32_t width = 0, height = 0, depth = 1, layers = 1;
    std::uint32_t type = 0;
    std::uint64_t base = 0;
    std::map<std::uint64_t, VkImageView> views;  // by (view format, swizzle, storage)
    bool failed = false;
    // Source description for re-uploads when the guest memory changes.
    std::uint32_t tiling = 0, width_e = 0, height_e = 0, pitch_e = 0, esize = 0, slices = 1;
    bool thick = false;
    // T# POW2_PAD (word 3 bit 25): each level's width and height, and the
    // slice count, are padded to powers of two in memory (see compute_levels).
    bool pow2pad = false;
    std::size_t slice_src_bytes = 0, slice_dst_bytes = 0, total_src = 0;
    // Mip levels (level-major in memory: every slice of level 0, then level 1, ...).
    struct Level {
        std::uint32_t w_e, h_e, pitch_e, tiling;
        std::size_t src_off, src_slice_bytes, dst_off, dst_slice_bytes;
    };
    std::vector<Level> levels;
    std::size_t total_dst = 0;
    // Texture quality (quality_drop): the guest's first `drop` levels are left out of the image, whose level 0 is
    // the guest's level `drop` - the guest's level l is the image's l - drop, and the image is width >> drop by
    // height >> drop. `levels` keeps the guest's whole chain; `src_skip` is where the levels the image has start in
    // its memory (a level's slices all lie before the next level's), so an upload's copy of the tiled bytes starts
    // there. Never on a texture the GPU writes: what is about to be is made again at full size (texture_full_size_locked).
    std::uint32_t drop = 0;
    std::size_t src_skip = 0;
    std::uint64_t content_hash = 0;   // the sampled hash, checked on every bind
    std::uint64_t exact_hash = 0;     // the whole surface; the slow catch-up
    bool hashed = true;               // its last upload took the two hashes (not one known by identity: no_identity_hash)
    // A GX texture made without data and not mapped since, when this surface was made for it.
    bool nodata = false;
    bool made_with_fill = false;  // its image made with its resource's pending fill's colour (nodata_first_content_locked)
    std::uint64_t exact_at_ms = 0;
    std::uint64_t checked_at_ms = 0;
    // The command buffer (Gpu::record_serial) this surface was last brought
    // up to date in; refresh_surface_locked() runs once per surface per
    // command buffer, and a CP write over it (mark_surfaces_dirty_locked)
    // clears this so the next bind looks again.
    std::uint64_t refreshed_serial = 0;
    // The flip and the time (steady clock, ms) it was made at or a shader, a
    // fill, a copy or an upload last wrote its image: its age and order for
    // the reuse retire (textures_retire_reused_locked).
    std::uint64_t written_flip = 0, written_ms = 0;
    std::uint64_t written_seq = 0;  // the submission that wrote it last (hle_gnm_cp_job_seq)
    std::uint32_t hot = 0;  // checks left before backing off again; see below
    std::uint32_t unchanged = 0;  // consecutive checks that found the memory unchanged (check backoff)
    std::uint32_t uploads = 0;
    std::uint32_t block = 1;  // texel block edge: 4 for BC, 1 otherwise
    // A shader stored into it (surface_queue_writeback): the image holds what
    // the guest memory underneath does not.
    bool gpu_written = false;
    // (mip, layer 0) pairs a copy token has written, one bit a mip: the first
    // copy into each goes into the texture's history for F12.
    std::uint32_t copied_mips = 0;
    // Its memory is write-protected (core/write_watch.h): a CPU write marks it,
    // and the next bind uploads it. Armed by every upload that can.
    WriteWatch watch;
    bool watched = false;
    // A surface the CPU keeps rewriting (a movie frame) would fault on every
    // page every frame: past kWatchPagesPerSecond it goes back to the hashes
    // for a while.
    std::uint64_t watch_window_ms = 0, watch_pause_until_ms = 0;
    std::uint32_t watch_window_pages = 0;
    // The census: the GX registry's write sequence for the resource
    // under this surface at its last upload, and whether a command-processor
    // write (mark_surfaces_dirty_locked) has landed on it since.
    std::uint64_t gx_seq = 0;
    bool cp_dirty = false;
    std::uint64_t cp_dirty_serial = 0;  // the submission carrying the last such write (Gpu::flushes when marked)
    bool gx_registered = false;  // its memory is a live GX resource's
    // That resource's generation (GxResourceInfo::gen) at the last upload: the
    // surface is that resource's image, and goes with it (retire_surfaces_locked).
    std::uint64_t gx_gen = 0;
    // The generation an upload token last wrote rows for (0: none): those
    // texels are that resource's, never a later one's to adopt by written_seq.
    std::uint64_t written_gen = 0;
    std::uint64_t gx_memory = 0, gx_bytes = 0;  // that resource's own memory: the surface's layout can reach past it
    std::uint8_t gx_type = 0;  // that resource's type (GxResourceInfo::type): 1 a buffer, 2-4 a texture
    bool gx_dirty = false;  // GX mapped it since its upload (textures_gx_written), or a copy wrote its memory: upload it again
    bool copied_in = false;  // ... a copy (mark_surfaces_dirty_locked): its next upload is counted as the copy's
    // Stage 2 (BBHOST_GXVK_IMAGES): a view entry binds it without refreshing it (IdViewEntry::fast). Whatever changes
    // it then moves g_static_epoch (static_changed), and every such entry refreshes once at its next binding.
    bool static_fast = false;
    // Created at the resource's creation, ahead of its first bind.
    bool ahead = false, ahead_used = false;
    // When it was made or a bind last looked it up (steady ms; a bind the
    // view memos answer stamps it once a recording, from a coarse clock):
    // what the cold-texture eviction ranks by (evict_cold_surfaces_locked).
    std::uint64_t used_ms = 0;
    // The last upload's untile and hashes, while the prep pool still has them
    // (TexturePrep); settle_prep() takes the hashes.
    std::shared_ptr<struct TexturePrep> prep;
    // A replacement from the mods folder (engine/texture_mods.h): the image is the file's - its size, levels, layers
    // and format - not the T#'s, and the file feeds it, not the guest memory. What the T# described is kept for the
    // check that the memory still holds that texture (texture_view_uncached), and the game's bytes it replaces for
    // the video-memory report.
    std::shared_ptr<const texture_mods::Source> repl;
    VkFormat repl_game_format = VK_FORMAT_UNDEFINED;
    std::uint32_t repl_game_width = 0, repl_game_height = 0, repl_game_layers = 0, repl_game_levels = 0;
    std::uint64_t repl_game_bytes = 0;
    std::uint32_t repl_refused = 0;  // the file named for this texture when it was made, and not used for it (its id; 0: none)
    // Made ahead, its upload's GPU work not recorded yet: it is recorded once its prep has copied the tiled bytes
    // (BBHOST_GXVK_AHEAD_DEFER, PendingUpload). Until then the image is UNDEFINED, and whatever uses it records the
    // upload first (record_pending_locked).
    std::shared_ptr<struct PendingUpload> pending;
};

std::uint64_t now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::atomic<std::uint64_t> g_hashes{0}, g_hash_us{0}, g_surface_replacements{0};
// The exact catch-up hash (refresh_surface_locked): what it applies to, how
// often a surface may have one, and the ceiling on how much it may read.
constexpr std::size_t kSampledAbove = 256u << 10;   // content_hash_of hashes whole below this
// A first cut capped this at 4 MiB and glyphs still went missing in other
// menus: the in-game screens use bigger atlases and were simply excluded. With
// a four-lane hash a whole surface is cheap enough that the cap can be where
// texture streaming actually starts rather than where the old hash got slow.
constexpr std::size_t kExactMaxBytes = 8u << 20;
// How often a surface may be hashed whole. A single interval of 100 ms was
// measured at half a second from a glyph being rasterised to it appearing -
// text popped in wrong and corrected itself, which for a menu is *exactly*
// when you are looking at it. A surface the sampled hash has just caught a
// write in is marked `hot`, and hot is precisely the set being written into,
// so that set gets checked about once a frame and everything else stays slow.
constexpr std::uint64_t kExactHotMs = 16;
constexpr std::uint64_t kExactColdMs = 250;
constexpr std::uint64_t kExactMs = 100;  // the budget window
// The only limiter. Every gate tried instead of this was a hole: a 4 MiB cap
// left the bigger atlases out, and "only surfaces uploaded twice" leaves out
// any surface whose every write since its first upload the sampling missed -
// which is the exact case being fixed. The budget starves nobody, because a
// surface that is served steps aside for kExactMs while a surface that is
// denied keeps its old timestamp and stays due, so a busy frame spreads the
// sweep over several windows rather than dropping anyone out of it.
constexpr std::size_t kExactBudgetPerWindow = 16u << 20;  // 160 MB/s ceiling
// BBHOST_TEXTURE_EXACT=0 turns the catch-up off, which is both the kill switch
// and how its cost was measured rather than asserted.
const bool g_exact_enabled = [] {
    const char* e = std::getenv("BBHOST_TEXTURE_EXACT");
    return !e || e[0] != '0';
}();
std::atomic<std::uint64_t> g_exact_catches{0}, g_exact_hashes{0}, g_exact_too_big{0}, g_exact_no_budget{0};

// Everything here runs under the render lock, so a plain window and counter.
bool exact_budget_take(std::size_t bytes) {
    static std::uint64_t window_at = 0;
    static std::size_t spent = 0;
    const std::uint64_t now = now_ms();
    if (now - window_at >= kExactMs) {
        window_at = now;
        spent = 0;
    }
    if (spent + bytes > kExactBudgetPerWindow) {
        g_exact_no_budget.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    spent += bytes;
    g_exact_hashes.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Hash of the source memory (whole for small textures, strided otherwise).
// Every bound texture is hashed at least five times a second and a streaming
// one on every bind, so this reads 64-bit words: the byte-at-a-time FNV-1a it
// replaces was a third of the command processor's time during a world load.
//
// **The strided form samples 64 bytes out of every `step` and is therefore
// blind to a small change that lands in the gaps.** That is not theoretical:
// the menu glyph atlas is 1 MiB with tiling 8, so a freshly rasterised glyph
// is about nine scattered 64-byte micro-tiles, each the size of one sample.
// When none of them fell in a sampled window the surface was judged unchanged
// and never re-uploaded, and that glyph was missing from the screen for good -
// characters dropping out of menu text, the game's own included. Callers that
// need certainty pass `exact`; refresh_surface_locked() below does so on a
// slow cadence so the fast path keeps its coverage and its cost.
std::uint64_t content_hash_of(std::uint64_t base, std::size_t bytes, bool exact = false) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto* p = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(base));
    // Four independent FNV lanes. One chain is a dependent multiply per 8
    // bytes - about five cycles each - so a whole 1 MiB surface cost ~0.7 ms
    // and the hash was latency-bound, not memory-bound. Four lanes read the
    // same bytes four times as fast, which is what makes hashing a surface
    // whole affordable enough to do for real.
    std::uint64_t h0 = 1469598103934665603ull ^ bytes, h1 = h0 ^ 0x9e3779b97f4a7c15ull,
                  h2 = h0 ^ 0xc2b2ae3d27d4eb4full, h3 = h0 ^ 0x165667b19e3779f9ull;
    auto mix = [&](const std::uint8_t* q, std::size_t n) {
        constexpr std::uint64_t kP = 1099511628211ull;
        std::size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            std::uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, q + i, 8);
            std::memcpy(&v1, q + i + 8, 8);
            std::memcpy(&v2, q + i + 16, 8);
            std::memcpy(&v3, q + i + 24, 8);
            h0 = (h0 ^ v0) * kP;
            h1 = (h1 ^ v1) * kP;
            h2 = (h2 ^ v2) * kP;
            h3 = (h3 ^ v3) * kP;
        }
        for (; i + 8 <= n; i += 8) {
            std::uint64_t v;
            std::memcpy(&v, q + i, 8);
            h0 = (h0 ^ v) * kP;
        }
        for (; i < n; ++i) h0 = (h0 ^ q[i]) * kP;
    };
    if (exact || bytes <= (256u << 10)) {
        mix(p, bytes);
    } else {
        const std::size_t step = bytes / 4096;  // ~4096 samples of 64 bytes
        for (std::size_t off = 0; off + 64 <= bytes; off += step) mix(p + off, 64);
    }
    const std::uint64_t h = (h0 ^ (h1 * 1099511628211ull)) ^ ((h2 ^ (h3 * 1099511628211ull)) * 0x9e3779b97f4a7c15ull);
    g_hashes.fetch_add(1, std::memory_order_relaxed);
    g_hash_us.fetch_add(static_cast<std::uint64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count()),
                        std::memory_order_relaxed);
    return h;
}

struct WriteBack {
    std::uint64_t base;
    DevBuffer staging;
};
std::vector<WriteBack> g_writebacks;             // recorded into the current command buffer
std::vector<WriteBack> g_slot_writebacks[kSlots];  // by submission slot

// Lays out `count` mip levels of a surface as the GPU addresses them: 1D
// levels are padded to 8x8 micro tiles, 2D levels to macro tiles, and 2D
// levels smaller than one macro tile fall back to 1D tiling. Every level
// starts on a 256-byte boundary; slices of a level are contiguous.
void compute_levels(Surface& sf, std::uint32_t count, std::uint32_t block) {
    sf.levels.clear();
    std::size_t src = 0, dst = 0;
    const bool is2d = sf.tiling == 14 || sf.tiling == 10 || sf.tiling == 2 || sf.tiling == 3 || sf.tiling == 4;
    const MacroMode mm = macro_mode_for(sf.esize);
    const std::uint32_t macro_pitch = 8 * 8 * mm.aspect, macro_height = 8 * mm.bank_height * mm.banks / mm.aspect;
    // POW2_PAD: a cube's six faces take eight slices of memory per level,
    // and every level's extent is padded to a power of two before tiling
    // alignment. Stepping six faces a level read the Hunter's Dream's BC6H
    // reflection cubes' second level from two slices early: every level
    // past the first decoded as random HDR blocks, and the materials that
    // sample a rough (blurry) level lit up green in the thousands.
    const std::uint32_t mem_slices = sf.pow2pad && sf.type != 10 ? std::bit_ceil(std::max(sf.slices, 1u)) : sf.slices;
    const auto pad = [&](std::uint32_t e) { return sf.pow2pad ? std::bit_ceil(std::max(e, 1u)) : e; };
    for (std::uint32_t l = 0; l < count; ++l) {
        Surface::Level lv{};
        const std::uint32_t wt = std::max(1u, sf.width >> l), ht = std::max(1u, (sf.type == 8 || sf.type == 12) ? 1u : sf.height >> l);
        lv.w_e = (wt + block - 1) / block;
        lv.h_e = (ht + block - 1) / block;
        const std::uint32_t pw_e = pad(lv.w_e), ph_e = pad(lv.h_e);
        lv.tiling = sf.tiling;
        if (l == 0) {
            lv.pitch_e = std::max(sf.pitch_e, pw_e);
        } else if (is2d) {
            lv.pitch_e = (pw_e + macro_pitch - 1) / macro_pitch * macro_pitch;
        } else if (sf.tiling == 8) {
            lv.pitch_e = (pw_e + 7) / 8 * 8;
        } else {
            lv.pitch_e = (pw_e + 7) / 8 * 8;
        }
        if (is2d && (pw_e < macro_pitch || ph_e < macro_height)) {
            lv.tiling = 13;  // small levels are 1D tiled
            lv.pitch_e = (pw_e + 7) / 8 * 8;
        }
        std::uint32_t ph;
        if (lv.tiling == 8) {
            ph = ph_e;
        } else if (lv.tiling == 13 || lv.tiling == 19 || lv.tiling == 5 || lv.tiling == 0 || lv.tiling == 9) {
            ph = (ph_e + 7) / 8 * 8;
        } else {
            lv.pitch_e = (lv.pitch_e + macro_pitch - 1) / macro_pitch * macro_pitch;
            ph = (ph_e + macro_height - 1) / macro_height * macro_height;
        }
        lv.src_slice_bytes = static_cast<std::size_t>(lv.pitch_e) * ph * sf.esize;
        lv.src_slice_bytes = (lv.src_slice_bytes + 255) & ~static_cast<std::size_t>(255);
        lv.dst_slice_bytes = static_cast<std::size_t>(lv.w_e) * lv.h_e * sf.esize;
        lv.src_off = src;
        lv.dst_off = dst;
        const std::size_t slice_groups = lv.tiling == 19 ? (mem_slices + 3) / 4 * 4 : mem_slices;
        src += lv.src_slice_bytes * slice_groups;
        if (l >= sf.drop) dst += lv.dst_slice_bytes * sf.slices;  // a level the image leaves out is not untiled
        sf.levels.push_back(lv);
    }
    sf.total_src = src;
    sf.total_dst = dst;
    sf.src_skip = sf.drop && sf.drop < sf.levels.size() ? sf.levels[sf.drop].src_off : 0;
}

// Where texture work goes on the command processor, microseconds: creating a
// new surface's image and memory, allocating an upload's staging buffer,
// untiling into it, recording the copy, and creating views.
std::atomic<std::uint64_t> g_tex_image_us{0}, g_tex_staging_us{0}, g_tex_untile_us{0}, g_tex_record_us{0}, g_tex_view_us{0};
std::uint64_t us_since(std::chrono::steady_clock::time_point t0) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
}

// BBHOST_TEX_PROBE=0xbase: the surface at that address, as it is created
// (texture_view_uncached) and every time it is uploaded again.
std::uint64_t tex_probe_base() {
    static const std::uint64_t probe = [] {
        const char* e = std::getenv("BBHOST_TEX_PROBE");
        return e ? std::strtoull(e, nullptr, 0) : 0ull;
    }();
    return probe;
}

// An upload's CPU half - untiling the guest memory into its staging span and
// hashing the memory for the next checks. The command processor did it as it
// recorded the copy, and a streaming burst (~190 textures entering an area or
// an enemy's first appearance) was 60-110 ms of untiling and 30 ms of hashing
// on its thread: past its backlog of ten submits, which stalled the game's
// render thread and with it the main loop. Now it records the copy and hands
// this to a pool; the submission that carries the copy waits for it
// (textures_before_submit), and the hashes are taken before anything reads
// them (settle_prep). The watch is armed when the copy is recorded, before
// the read: a write in between marks the surface and it is uploaded again.
//
// On by default (BBHOST_TEX_ASYNC=0 turns it off; BBHOST_TEX_PREP_THREADS,
// default 4). First measured 2026-09-19 it shortened the area-entry stall but
// steady play looked no better, across too few runs to tell the pool from
// run-to-run variance, and it stayed off. Three alternating soak rounds on a
// frozen seed (2026-09-27), once the command processor's translations were
// gone, settled it: the stalls it removes are the streaming bursts in play -
// ~200 uploads at once, 65-96 ms of untiling - 1-3 a soak (130-165 ms each)
// without it and none with it, the area-entry stall ~400 -> ~280 ms,
// frame rate within noise.
struct TexturePrep {
    const std::uint8_t* src = nullptr;
    std::uint8_t* dst = nullptr;
    std::uint64_t base = 0;
    std::vector<Surface::Level> levels;
    std::uint32_t slices = 1, esize = 0, width = 0, height = 0, tiling = 0;
    std::size_t total_src = 0, total_dst = 0;
    std::uint32_t drop = 0;     // the surface's (Surface::drop): levels before it are not untiled
    std::size_t src_skip = 0;   // ... nor copied into src_copy, which starts at the first level untiled
    std::uint64_t content_hash = 0, exact_hash = 0;
    bool hash_only = false;     // the GPU untiles this upload; the prep only hashes the source
    // A texture known by its GX resource's identity (by_identity): nothing compares a hash of its memory, so none is
    // taken (BBHOST_TEX_IDENTITY_HASH=1 takes them, with the 1-in-64 check that reads them).
    bool no_hash = false;
    // Window imports (BBHOST_IMPORT_WINDOWS=1): the tiled bytes copied here as
    // well, the GPU untile's source in place of an import of guest memory.
    // BBHOST_TEX_DETILE=compare: the copy the GPU's untile reads, and the CPU's detile reads it too (from_copy) - one
    // snapshot of the tiled bytes for both.
    std::uint8_t* src_copy = nullptr;
    bool from_copy = false;
    // A large slice's rows split across the untile pool: an upload something waits for. Not one made ahead, which
    // has frames of lead: the prep pool's threads each detile a texture of their own.
    bool bands = true;
    bool ahead = false;         // made ahead, its copy recorded once this is done (PendingUpload::linear)
    bool identity = false;      // its surface is known by identity (by_identity): the hash census's class
    // BBHOST_TEX_DUMP: written as a DDS file once detiled (dump_dds): its name, DXGI format, block edge, layers.
    std::uint32_t dump_name = 0, dxgi = 0, block = 1, layers = 1;
    bool cube = false;
    std::atomic<int> state{0};  // 0 queued, 1 running, 2 done; changed under PrepPool's mutex
    // Stage 2d's census (prep_census::tag): where the upload came from and what the prep does.
    std::uint8_t origin = 0, kind = 0;
    // A replacement's upload (Surface::repl): its levels are read from the file into dst, nothing untiled.
    std::shared_ptr<const texture_mods::Source> repl;
};

const bool g_tex_async = [] {
    const char* e = std::getenv("BBHOST_TEX_ASYNC");
    return !(e && e[0] == '0');
}();
// The creation-ahead path (textures_create_ahead_locked) always preps off
// the calling thread: it has frames of lead time, the command processor none.
thread_local bool t_force_async = false;
std::atomic<std::uint64_t> g_prep_waits{0}, g_prep_wait_us{0}, g_prep_inline{0};
// Untiles run on the thread that binds (the command processor, when the
// upload is not created ahead or prepped off it), against the prep pool's.
std::atomic<std::uint64_t> g_tex_untile_inline_us{0}, g_tex_untile_inline{0};

// The two hashes an upload keeps (refresh_surface_locked compares them): up to
// kSampledAbove the sampled hash is already the whole surface's, and past
// kExactMaxBytes no check ever hashes the whole surface - so a second pass is
// read only between the two (and always with BBHOST_TEX_WATCH_VERIFY, which
// compares the whole-surface hash).
bool watch_verify_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_TEX_WATCH_VERIFY");
        return e && e[0] == '1';
    }();
    return on;
}
// Uploads that took their hashes, by whether their surface is known by identity (none of those by default).
std::atomic<std::uint64_t> g_upload_hashed[2] = {};
void upload_hashes(TexturePrep& p) {
    g_upload_hashed[p.identity ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    p.content_hash = content_hash_of(p.base, p.total_src);
    if (p.total_src <= kSampledAbove) p.exact_hash = p.content_hash;
    else if (p.total_src <= kExactMaxBytes || watch_verify_on()) p.exact_hash = content_hash_of(p.base, p.total_src, true);
    else p.exact_hash = 0;
}

// The DXGI_FORMAT of a texture format the game's T#s name (host/textures.cpp image_format), 0 for one DDS has none.
std::uint32_t dxgi_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 2;
    case VK_FORMAT_R32G32B32A32_UINT: return 3;
    case VK_FORMAT_R32G32B32A32_SINT: return 4;
    case VK_FORMAT_R32G32B32_SFLOAT: return 6;
    case VK_FORMAT_R32G32B32_UINT: return 7;
    case VK_FORMAT_R32G32B32_SINT: return 8;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 10;
    case VK_FORMAT_R16G16B16A16_UNORM: return 11;
    case VK_FORMAT_R16G16B16A16_UINT: return 12;
    case VK_FORMAT_R16G16B16A16_SNORM: return 13;
    case VK_FORMAT_R16G16B16A16_SINT: return 14;
    case VK_FORMAT_R32G32_SFLOAT: return 16;
    case VK_FORMAT_R32G32_UINT: return 17;
    case VK_FORMAT_R32G32_SINT: return 18;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 24;  // R10G10B10A2_UNORM: the same bits
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 26;   // R11G11B10_FLOAT: the same bits
    case VK_FORMAT_R8G8B8A8_UNORM: return 28;
    case VK_FORMAT_R8G8B8A8_SRGB: return 29;
    case VK_FORMAT_R8G8B8A8_UINT: return 30;
    case VK_FORMAT_R8G8B8A8_SNORM: return 31;
    case VK_FORMAT_R8G8B8A8_SINT: return 32;
    case VK_FORMAT_R16G16_SFLOAT: return 34;
    case VK_FORMAT_R16G16_UNORM: return 35;
    case VK_FORMAT_R16G16_UINT: return 36;
    case VK_FORMAT_R16G16_SNORM: return 37;
    case VK_FORMAT_R16G16_SINT: return 38;
    case VK_FORMAT_R32_SFLOAT: return 41;
    case VK_FORMAT_R32_UINT: return 42;
    case VK_FORMAT_R32_SINT: return 43;
    case VK_FORMAT_R8G8_UNORM: return 49;
    case VK_FORMAT_R8G8_UINT: return 50;
    case VK_FORMAT_R8G8_SNORM: return 51;
    case VK_FORMAT_R8G8_SINT: return 52;
    case VK_FORMAT_R16_SFLOAT: return 54;
    case VK_FORMAT_R16_UNORM: return 56;
    case VK_FORMAT_R16_UINT: return 57;
    case VK_FORMAT_R16_SNORM: return 58;
    case VK_FORMAT_R16_SINT: return 59;
    case VK_FORMAT_R8_UNORM: return 61;
    case VK_FORMAT_R8_UINT: return 62;
    case VK_FORMAT_R8_SNORM: return 63;
    case VK_FORMAT_R8_SINT: return 64;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return 71;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return 72;
    case VK_FORMAT_BC2_UNORM_BLOCK: return 74;
    case VK_FORMAT_BC2_SRGB_BLOCK: return 75;
    case VK_FORMAT_BC3_UNORM_BLOCK: return 77;
    case VK_FORMAT_BC3_SRGB_BLOCK: return 78;
    case VK_FORMAT_BC4_UNORM_BLOCK: return 80;
    case VK_FORMAT_BC4_SNORM_BLOCK: return 81;
    case VK_FORMAT_BC5_UNORM_BLOCK: return 83;
    case VK_FORMAT_BC5_SNORM_BLOCK: return 84;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: return 95;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: return 96;
    case VK_FORMAT_BC7_UNORM_BLOCK: return 98;
    case VK_FORMAT_BC7_SRGB_BLOCK: return 99;
    default: return 0;
    }
}

// BBHOST_TEX_DUMP=<folder>: every texture made with data that its TPF names, written once, as the CPU detiled
// it, into <folder>/<pack>/<entry>.dds (host/dds.h) - an area's textures as the game loads them, by name. On the
// thread that detiled it; the CPU's detile only (BBHOST_TEX_DETILE=cpu or compare). A debug tool, off by default.
const std::string g_tex_dump_dir = [] {
    const char* e = std::getenv("BBHOST_TEX_DUMP");
    return e && *e ? std::string(e) : std::string();
}();
std::mutex g_tex_dump_mu;
std::set<std::uint32_t> g_tex_dumped;  // the names written, under g_tex_dump_mu
std::atomic<std::uint64_t> g_tex_dump_files{0}, g_tex_dump_bytes{0}, g_tex_dump_failed{0};
std::string dump_path_part(std::string s) {
    for (char& c : s) {
        if (c == '\\' || c == ':') c = '/';
        else if (static_cast<unsigned char>(c) < 0x20 || c == '"' || c == '*' || c == '?' || c == '<' || c == '>' || c == '|') c = '_';
    }
    std::string out;  // no "..", no empty parts
    std::size_t at = 0;
    while (at <= s.size()) {
        const std::size_t end = std::min(s.find('/', at), s.size());
        const std::string part = s.substr(at, end - at);
        if (!part.empty() && part != "." && part != "..") out += (out.empty() ? "" : "/") + part;
        at = end + 1;
    }
    return out;
}
void dump_dds(const TexturePrep& p) {
    {
        std::lock_guard<std::mutex> lk(g_tex_dump_mu);
        if (!g_tex_dumped.insert(p.dump_name).second) return;
    }
    std::string pack, entry;
    if (!texture_name_of(p.dump_name, &pack, &entry) || entry.empty()) return;
    const std::uint32_t mips = static_cast<std::uint32_t>(p.levels.size()) - p.drop;
    std::vector<dds::Level> levels;
    for (std::uint32_t layer = 0; layer < p.layers; ++layer) {
        for (std::size_t l = p.drop; l < p.levels.size(); ++l) {
            const Surface::Level& lv = p.levels[l];
            levels.push_back({p.dst + lv.dst_off + layer * lv.dst_slice_bytes, lv.dst_slice_bytes});
        }
    }
    const std::vector<std::uint8_t> file = dds::file(p.dxgi, std::max(1u, p.width >> p.drop), std::max(1u, p.height >> p.drop), mips, p.layers,
                                                     p.cube, p.esize, p.block, levels);
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::path(g_tex_dump_dir) / dump_path_part(pack) / (dump_path_part(entry) + ".dds");
    std::filesystem::create_directories(path.parent_path(), ec);
    FILE* f = std::fopen(path.string().c_str(), "wb");
    const bool ok = f && std::fwrite(file.data(), 1, file.size(), f) == file.size();
    if (f) std::fclose(f);
    (ok ? g_tex_dump_files : g_tex_dump_failed).fetch_add(1, std::memory_order_relaxed);
    if (ok) g_tex_dump_bytes.fetch_add(file.size(), std::memory_order_relaxed);
}

// The CPU's detiles (BBHOST_TEX_DETILE=cpu or compare): by whether the upload was made ahead (its copy recorded once
// the detile is done) or is waited for at its submission; their bytes and microseconds, and on which threads.
std::atomic<std::uint64_t> g_detiled[2] = {}, g_detiled_bytes[2] = {}, g_detile_us[2] = {}, g_detile_us_max[2] = {};
std::atomic<std::uint64_t> g_detile_on_pool_us{0};  // of all the detiling, what the prep pool's own threads did
thread_local bool t_prep_pool_thread = false;

// A replacement's upload (Surface::repl): its levels read from the file, every layer of each level the image has, into
// the staging span in the image's level-major order - nothing untiled, nothing hashed. A file that no longer holds them
// (changed or gone since the index) leaves zeros and is used no more (texture_mods::note_failed): the surface is made
// again from the game's data at its next bind (texture_view_uncached).
std::atomic<std::uint64_t> g_repl_reads{0}, g_repl_read_bytes{0}, g_repl_read_us{0};
void run_replacement_prep(TexturePrep& p) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::size_t> off, slice;
    for (std::size_t l = p.drop; l < p.levels.size(); ++l) {
        off.push_back(p.levels[l].dst_off);
        slice.push_back(p.levels[l].dst_slice_bytes);
    }
    if (!texture_mods::read_levels(*p.repl, p.drop, p.dst, off, slice)) {
        std::memset(p.dst, 0, p.total_dst);
        texture_mods::note_failed(*p.repl);
    }
    g_repl_reads.fetch_add(1, std::memory_order_relaxed);
    g_repl_read_bytes.fetch_add(p.total_dst, std::memory_order_relaxed);
    g_repl_read_us.fetch_add(us_since(t0), std::memory_order_relaxed);
}

void run_prep(TexturePrep& p) {
    if (p.repl) {
        run_replacement_prep(p);
        return;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool untiled = true;
    // BBHOST_TEX_DETILE=compare (from_copy): the bytes both detilers read are taken once into this thread's buffer,
    // then copied to the staging the GPU's untile reads; the CPU's detile reads the buffer, not that staging - upload
    // staging is often write-combined, memory the CPU reads back at a tenth of its speed or less.
    thread_local std::vector<std::uint8_t> t_snapshot;
    const std::uint8_t* snapshot = nullptr;
    if (p.src_copy) {
        const std::size_t n = p.total_src - p.src_skip;
        if (p.from_copy && !p.hash_only) {
            if (t_snapshot.size() < n) t_snapshot.resize(n);
            std::memcpy(t_snapshot.data(), p.src + p.src_skip, n);
            std::memcpy(p.src_copy, t_snapshot.data(), n);
            snapshot = t_snapshot.data();
        } else {
            std::memcpy(p.src_copy, p.src + p.src_skip, n);
        }
    }
    if (p.hash_only) {
        if (!p.no_hash) upload_hashes(p);
        return;
    }
    // A level's tiled bytes: from the guest memory, or from the snapshot (which starts at the first level untiled).
    auto tiled = [&](std::size_t off) { return snapshot ? snapshot + (off - p.src_skip) : p.src + off; };
    for (std::size_t l = p.drop; l < p.levels.size() && untiled; ++l) {
        const Surface::Level& lv = p.levels[l];
        for (std::uint32_t sl = 0; sl < p.slices && untiled; ++sl) {
            std::uint8_t* dst = p.dst + lv.dst_off + sl * lv.dst_slice_bytes;
            untiled = lv.tiling == 19
                          ? untile_thick_slice(dst, tiled(lv.src_off + (sl / 4) * lv.src_slice_bytes * 4), lv.src_slice_bytes * 4, lv.w_e, lv.h_e,
                                               lv.pitch_e, sl & 3, p.esize)
                          : untile_slice(dst, tiled(lv.src_off + sl * lv.src_slice_bytes), lv.src_slice_bytes, lv.tiling, lv.w_e, lv.h_e,
                                         lv.pitch_e, p.esize, p.bands, sl);
        }
    }
    if (snapshot && t_snapshot.capacity() > (std::size_t{64} << 20)) std::vector<std::uint8_t>().swap(t_snapshot);  // not kept past 64 MiB
    const std::uint64_t us = us_since(t0);
    g_tex_untile_us.fetch_add(us, std::memory_order_relaxed);
    const int k = p.ahead ? 0 : 1;
    g_detiled[k].fetch_add(1, std::memory_order_relaxed);
    g_detiled_bytes[k].fetch_add(p.total_dst, std::memory_order_relaxed);
    g_detile_us[k].fetch_add(us, std::memory_order_relaxed);
    for (std::uint64_t m = g_detile_us_max[k].load(std::memory_order_relaxed);
         us > m && !g_detile_us_max[k].compare_exchange_weak(m, us, std::memory_order_relaxed);) {
    }
    if (t_prep_pool_thread) g_detile_on_pool_us.fetch_add(us, std::memory_order_relaxed);
    if (!untiled) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8)
            host_log("texture: tiling mode %u (%ux%u) is not detiled exactly here (host/detile.h: the displayable element order, a depth "
                     "mode's tile split, or a level past its memory); uploading zeros", p.tiling, p.width, p.height);
        g_unsupported.fetch_add(1);
        std::memset(p.dst, 0, p.total_dst);
    } else if (p.dump_name) {
        dump_dds(p);
    }
    if (!p.no_hash) upload_hashes(p);
}

class PrepPool {
public:
    static PrepPool& get() {
        static PrepPool pool;
        return pool;
    }
    // A prep a submission waits for (`urgent`: a bind's own upload, a re-upload) goes ahead of those made ahead, which
    // have frames of lead: an area's arrival queues hundreds of those.
    void submit(const std::shared_ptr<TexturePrep>& p, bool urgent = false) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (urgent) queue_.push_front(p);
            else queue_.push_back(p);
        }
        cv_.notify_one();
    }
    // Until p is done; a job no worker has taken yet runs here instead.
    void wait(TexturePrep& p) {
        std::unique_lock<std::mutex> lk(mu_);
        if (p.state == 2) return;
        const auto t0 = std::chrono::steady_clock::now();
        if (p.state == 0) {
            p.state = 1;
            lk.unlock();
            run_prep(p);
            lk.lock();
            p.state = 2;
            done_cv_.notify_all();
            g_prep_inline.fetch_add(1, std::memory_order_relaxed);
        } else {
            done_cv_.wait(lk, [&] { return p.state == 2; });
        }
        g_prep_waits.fetch_add(1, std::memory_order_relaxed);
        g_prep_wait_us.fetch_add(us_since(t0), std::memory_order_relaxed);
    }

private:
    PrepPool() {
        const char* e = std::getenv("BBHOST_TEX_PREP_THREADS");
        const unsigned n = e ? std::max(1u, static_cast<unsigned>(std::strtoul(e, nullptr, 10))) : 4u;
        for (unsigned i = 0; i < n; ++i) {
            std::thread([this, i] {
                char name[16];
                std::snprintf(name, sizeof(name), "bb-texprep%u", i);
                host_thread_set_name(name);
                t_prep_pool_thread = true;
                for (;;) {
                    std::shared_ptr<TexturePrep> p;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [this] { return !queue_.empty(); });
                        p = std::move(queue_.front());
                        queue_.pop_front();
                        if (p->state != 0) continue;  // a waiter ran it
                        p->state = 1;
                    }
                    run_prep(*p);
                    std::lock_guard<std::mutex> lk(mu_);
                    p->state = 2;
                    done_cv_.notify_all();
                }
            }).detach();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<std::shared_ptr<TexturePrep>> queue_;
};

// Preps the current recording's copies read; textures_before_submit() waits
// for them. Under the render lock.
// A sampled view in a format that cannot be a storage image, of an image made
// with storage use (its UNORM format can; the mutable-format flag gives the
// sRGB sibling its view): without a narrower usage the view inherits the
// image's, and a view may not carry a use its format lacks
// (VUID-VkImageViewCreateInfo-usage-02275; an sRGB view, every run, under the
// validation layer). Narrowed to sampling, which is all such a view does.
// Under g.mu, where views are made.
void narrow_sampled_view_usage(VkImageViewCreateInfo& vci, VkImageViewUsageCreateInfo& usage) {
    static std::unordered_map<int, bool> storable;  // by format: can be a storage image
    auto it = storable.find(static_cast<int>(vci.format));
    if (it == storable.end()) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g.phys, vci.format, &fp);
        it = storable.emplace(static_cast<int>(vci.format), (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0).first;
    }
    if (it->second) return;
    usage = VkImageViewUsageCreateInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    usage.pNext = vci.pNext;
    vci.pNext = &usage;
}

std::vector<std::shared_ptr<TexturePrep>> g_batch_preps;

bool prep_done(const TexturePrep& p) { return p.state.load(std::memory_order_acquire) == 2; }

// Stage 2a's census: the waits for a surface's prep that blocked, by the surface - a GX resource's first upload, its
// later one, made at its resource's creation (ahead), or memory no live GX resource owns - and the batch waits.
namespace prep_census {
enum Class : int { kGxFirst, kGxAgain, kGxAhead, kNotGx, kBatch, kClasses };
const char* const kName[kClasses] = {"a GX image's first upload", "a GX image's later upload", "a GX image made at its resource's creation",
                                     "memory no live GX resource owns", "a batch's"};
std::atomic<std::uint64_t> g_waits[kClasses] = {};
inline bool on() {
    static const bool v = gxvk::census() || [] {  // and stage 2's census (BBHOST_GXVK_IMAGES=census)
        const char* e = std::getenv("BBHOST_GXVK_IMAGES");
        return e && std::strcmp(e, "census") == 0;
    }();
    return v;
}
void blocked(Class c) {
    if (on()) g_waits[c].fetch_add(1, std::memory_order_relaxed);
}
// Stage 2d's census: every prep by where its upload came from - a bind's first upload (the command processor), made
// ahead at the GX resource's creation (the creating thread), or a re-upload - and what it does: copy the tiled bytes
// into staging for the GPU's untile (window imports), untile on the CPU, or only hash (the GPU untiles from guest
// memory); queued, and the waits that blocked - at the submission (a batch's) or at a refresh (settle_prep) - with how
// long they blocked.
enum Origin : int { kOrBind, kOrAhead, kOrAgain, kOrigins };
enum Kind : int { kKindWindowCopy, kKindCpuUntile, kKindHashOnly, kKinds };
const char* const kOriginName[kOrigins] = {"a bind's first upload", "made ahead at creation", "a re-upload"};
const char* const kKindName[kKinds] = {"copy for the GPU untile (window imports)", "CPU untile", "hash only"};
std::atomic<std::uint64_t> g_queued[kOrigins][kKinds] = {}, g_queued_bytes[kOrigins][kKinds] = {};
std::atomic<std::uint64_t> g_blocked[2][kOrigins][kKinds] = {}, g_blocked_us[2][kOrigins][kKinds] = {}, g_blocked_max_us[2] = {};
void tag(TexturePrep& p, int origin, std::size_t bytes) {
    p.origin = static_cast<std::uint8_t>(origin);
    p.kind = static_cast<std::uint8_t>(!p.hash_only ? kKindCpuUntile : p.src_copy ? kKindWindowCopy : kKindHashOnly);
    if (!on()) return;
    g_queued[p.origin][p.kind].fetch_add(1, std::memory_order_relaxed);
    g_queued_bytes[p.origin][p.kind].fetch_add(bytes, std::memory_order_relaxed);
}
// A wait at `site` (0 the submission's, 1 a refresh's) for p, timed when it blocks.
void timed_wait(TexturePrep& p, int site) {
    if (!on() || prep_done(p)) {
        PrepPool::get().wait(p);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    PrepPool::get().wait(p);
    const std::uint64_t us = us_since(t0);
    g_blocked[site][p.origin][p.kind].fetch_add(1, std::memory_order_relaxed);
    g_blocked_us[site][p.origin][p.kind].fetch_add(us, std::memory_order_relaxed);
    for (std::uint64_t m = g_blocked_max_us[site].load(std::memory_order_relaxed);
         us > m && !g_blocked_max_us[site].compare_exchange_weak(m, us, std::memory_order_relaxed);) {
    }
}
}  // namespace prep_census

// The surface's last upload, finished: its hashes are the surface's. `site`: who asks (the 2d census's settles).
namespace prep_census {
enum SettleSite : int { kSettleOther, kSettleWatchVerify, kSettleRefresh, kSettleCarry, kSettleWriteback, kSettleSites };
const char* const kSettleName[kSettleSites] = {"another", "the write watch's check", "a refresh's hash", "a carry", "a writeback"};
std::atomic<std::uint64_t> g_settle_blocked[kSettleSites] = {};
}  // namespace prep_census
void settle_prep(Surface& sf, int site = prep_census::kSettleOther) {
    if (!sf.prep) return;
    if (prep_census::on() && !prep_done(*sf.prep)) prep_census::g_settle_blocked[site].fetch_add(1, std::memory_order_relaxed);
    if (prep_census::on() && !prep_done(*sf.prep))
        prep_census::blocked(!sf.gx_registered ? prep_census::kNotGx
                             : sf.ahead       ? prep_census::kGxAhead
                             : sf.uploads > 1 ? prep_census::kGxAgain
                                              : prep_census::kGxFirst);
    prep_census::timed_wait(*sf.prep, 1);
    if (!sf.prep->no_hash) {
        sf.content_hash = sf.prep->content_hash;
        sf.exact_hash = sf.prep->exact_hash;
    }
    sf.prep.reset();
}

// BBHOST_TEX_DETILE: how an upload's tiled bytes become its image's (host/detile.h, detile::mode_from).
// cpu - the default: the prep pool detiles the guest's tiled bytes straight into the upload's
//   staging span, and the image is copied from there; a texture made ahead records that copy once the detile is done
//   (PendingUpload::linear), anything else is waited for by the submission that copies it. Every tiling mode and
//   element size goes this way: no untile scratch in video memory, no tiled bytes fetched by the GPU, no import of a
//   texture's memory to read them through. A source with a GPU write still to land on it is untiled by the GPU
//   through its import, as before (the CPU would read it too early; counted).
// gpu - as up to v0.2.40: the GPU untiles every upload it can
//   (gpu_untile.cpp), under BBHOST_GPU_UNTILE - 1 (default) where it can, 0 on the CPU always (waited for by the
//   submission), 2 both, the GPU's feeding the image and the CPU's compared with it once the command buffer retired.
//   An explicit BBHOST_GPU_UNTILE=1 or 2 asks for this mode, 0 for the CPU's, when BBHOST_TEX_DETILE is not set.
// compare - as cpu, and the GPU untiles the same tiled bytes beside it: the prep takes them into a buffer of its
//   thread's, copies that into staging for the GPU's untile (into a span of its own) and detiles the buffer, and the
//   two are compared byte for byte once the submission retired (untile_checks_run_locked); the CPU's feeds the image.
// Decided at the first upload.
detile::Mode detile_mode() {
    static const detile::Mode m = [] {
        const char* d = std::getenv("BBHOST_TEX_DETILE");
        const char* u = std::getenv("BBHOST_GPU_UNTILE");
        const detile::Mode v = detile::mode_from(d, u);
        host_log("texture: detile on the %s (%s)", v == detile::Mode::kGpu ? "GPU" : v == detile::Mode::kCompare ? "CPU, compared with the GPU's" : "CPU",
                 d && *d ? "BBHOST_TEX_DETILE"
                 : u && *u ? "BBHOST_GPU_UNTILE"
                           : "the default; BBHOST_TEX_DETILE=gpu untiles on the GPU as up to v0.2.40");
        return v;
    }();
    return m;
}
bool detile_on_cpu() { return detile_mode() != detile::Mode::kGpu; }
// BBHOST_GPU_UNTILE's level in the GPU's mode (1 unless set), 0 in the CPU's.
int gpu_untile_level() {
    static const int env = [] {
        const char* e = std::getenv("BBHOST_GPU_UNTILE");
        return e && *e ? std::atoi(e) : 1;
    }();
    return detile_on_cpu() ? 0 : env;
}
// BBHOST_UNTILE_VRAM (on unless 0): the GPU untile read the surface's tiled
// bytes where they live - guest memory, imported host memory across the
// bus, element by element in tile order - and wrote its linear result to the
// host-visible staging, which the image copy then read back across the bus.
// In a Central Yharnam warp tour the untile was 4.5-24 ms of every slow
// command buffer, the image copy of the same bytes 0.3-1.3: the render
// thread waited for the command processor, which waited for the GPU, which
// was untiling. Now the tiled bytes cross the bus once, in one copy, into
// device-local scratch; the untile works scratch to scratch and the image
// copy reads scratch.
const bool g_untile_vram = [] {
    const char* e = std::getenv("BBHOST_UNTILE_VRAM");
    return !(e && e[0] == '0');
}();
std::atomic<std::uint64_t> g_untiled_vram{0}, g_untiled_vram_bytes{0};
std::atomic<std::uint64_t> g_staged_src_pending{0};  // window imports: sources read through their import, a GPU write pending
std::atomic<std::uint64_t> g_gpu_untiled{0}, g_gpu_untiled_bytes{0}, g_gpu_untile_declined{0};

// The passes that untile `sf` on the GPU into `dst`, or false when a level
// cannot be: thick or unknown tiling (and 3D surfaces), an element size the
// shader does not copy (detile::gpu_elements_together), source bytes outside
// one imported mapping, or a linear or 1D level whose elements would reach
// past its slice (the CPU makes that surface zeros; it keeps those).
bool gpu_untile_plan(const Surface& sf, VkDeviceAddress dst, std::vector<UntileGpuPass>& passes, VkDeviceAddress src_copy = 0) {
    if (sf.type == 10 || sf.thick || (sf.base & 3)) return false;
    // src_copy: the surface's bytes copied whole to device-local memory, the
    // same layout from there (from its first level untiled: src_skip); else
    // read in place through the import.
    const VkDeviceAddress src = src_copy ? src_copy : guest_device_address(sf.base, sf.total_src);
    if (!src) return false;
    const std::size_t skip = src_copy ? sf.src_skip : 0;
    const MacroMode mm = macro_mode_for(sf.esize);
    for (std::size_t l = sf.drop; l < sf.levels.size(); ++l) {
        const Surface::Level& lv = sf.levels[l];
        const std::uint32_t together = detile::gpu_elements_together(lv.tiling, sf.esize, lv.w_e, lv.pitch_e, lv.src_off - skip, lv.dst_off,
                                                                     lv.src_slice_bytes, lv.dst_slice_bytes, sf.slices);
        if (!together) return false;
        UntileGpuPass pass;
        // (host/detile.h's modes: the other 2D modes, refused there, are not untiled here either)
        if (detile::is_linear(lv.tiling)) pass.mode = 0;
        else if (detile::is_1d_thin(lv.tiling)) pass.mode = 1;
        else if (detile::is_2d_thin(lv.tiling)) pass.mode = 2;
        else return false;
        const std::uint64_t es = sf.esize;
        if (pass.mode == 0 && lv.h_e && ((static_cast<std::uint64_t>(lv.h_e) - 1) * lv.pitch_e + lv.w_e) * es > lv.src_slice_bytes) return false;
        if (pass.mode == 1 && lv.h_e && lv.w_e) {
            const std::uint64_t tpr = (lv.pitch_e + 7) / 8;
            const std::uint64_t last_tile = static_cast<std::uint64_t>((lv.h_e - 1) / 8) * tpr + (lv.w_e - 1) / 8;
            if ((last_tile + 1) * 64 * es > lv.src_slice_bytes) return false;
        }
        pass.src = src + lv.src_off - skip;
        pass.dst = dst + lv.dst_off;
        pass.src_slice_bytes = lv.src_slice_bytes;
        pass.dst_slice_bytes = lv.dst_slice_bytes;
        pass.width_e = lv.w_e / together;
        pass.height_e = lv.h_e;
        pass.pitch_e = lv.pitch_e / together;
        pass.esize = sf.esize * together;
        pass.slices = sf.slices;
        pass.bank_height = mm.bank_height;
        pass.aspect = mm.aspect;
        pass.banks = mm.banks;
        passes.push_back(pass);
    }
    return !passes.empty();
}

void check_stale_upload(const Surface& sf);

std::atomic<std::uint64_t> g_unwatched_uploads{0};  // uploads of a GX resource's image, not write-watched (identity)
// Whether a surface is known by its GX resource's identity: on a live GX
// texture (not a buffer a T# reads as an image - the CPU writes those after
// every Map, and they keep the watch), with identity on.
bool by_identity(const Surface& sf) { return res_identity_on() && sf.gx_registered && sf.gx_type >= 2; }
// BBHOST_TEX_IDENTITY_HASH=1 (BBHOST_TEX_HASH_REGISTERED=1 too): a texture known by identity is hashed at its
// upload, and one in 64 of its refreshes compares its memory with that hash - the check that whatever changes such a
// texture comes through GX, which found no change in any gate run (2,015-5,375 checks a run). Off by default: nothing
// else reads those hashes, and they were 20-57 thousand hashes a run, 0.5-2.5 s of the prep pool's time.
const bool g_identity_hash = [] {
    const char* e = std::getenv("BBHOST_TEX_IDENTITY_HASH");
    const char* r = std::getenv("BBHOST_TEX_HASH_REGISTERED");
    return (e && e[0] == '1') || (r && r[0] == '1');
}();
bool no_identity_hash(const Surface& sf) { return by_identity(sf) && !g_identity_hash; }
// Stage 2, BBHOST_GXVK_IMAGES: 1 (the default) a GX view bound by its id takes the pipeline key's dims from its
// entry (texture_key_dims_by_id), and a GX texture's image that nothing has written since its upload binds without
// its surface's refresh while nothing could have changed it (images_static, static_changed); 0 (or census, which adds
// the census) today's lookup and refresh; 2 both ways: today's refresh and dims are what the draw gets, and where the
// entry's would have differed is counted.
const int g_images_mode = [] {
    const char* e = std::getenv("BBHOST_GXVK_IMAGES");
    if (!e || !*e) return 1;
    return *e >= '0' && *e <= '9' ? std::atoi(e) : 0;
}();
// Moves whenever something changes a surface a view entry binds without a refresh: an upload, a GX map drained
// over it, a command-processor write, a shader's, a fill's, a copy's or an upload token's write. Each such entry
// then refreshes at its next binding, so none needs to read its surface to learn that nothing happened.
std::uint32_t g_static_epoch = 1;
std::uint64_t g_static_changes = 0;  // under g.mu: the moves
void static_changed(Surface& sf) {
    if (!sf.static_fast) return;
    sf.static_fast = false;
    ++g_static_epoch;
    ++g_static_changes;
}
// An upload's GPU work: what upload_surface (or a made-ahead upload's record) planned, recorded by
// record_upload_locked.
struct UploadRecord {
    bool in_vram = false, on_gpu = false;
    Located vram_src;                  // in_vram: the tiled bytes (upload staging the prep fills, or the import)
    DevBuffer vram;                    // in_vram: the scratch span - the tiled copy, then the linear result
    VkDeviceSize vram_off = 0;
    std::uint64_t vram_src_span = 0;
    DevBuffer staging;                 // otherwise: the linear result (the GPU untile's or the CPU's)
    VkDeviceSize staging_offset = 0;
    DevBuffer cpu_copy;                // BBHOST_GPU_UNTILE=2: the CPU's untile of the same upload, compared later
    std::vector<UntileGpuPass> passes;
    // BBHOST_TEX_DETILE=compare: the CPU's detile (at `detiled`, in `staging`) feeds the image; the GPU untiles the
    // same tiled bytes (the prep's copy) into `check` (from `check_off`) by `check_passes`, and the two are compared
    // once this recording retired.
    const std::uint8_t* detiled = nullptr;
    DevBuffer check;
    VkDeviceSize check_off = 0;
    std::vector<UntileGpuPass> check_passes;
};

// BBHOST_TEX_DETILE=compare: the uploads whose CPU detile was compared with the GPU's untile of the same bytes, and those
// the GPU's could not take (thick or 3D tiling, an element size its shader does not copy, no untile pipeline, no
// staging for its result).
std::atomic<std::uint64_t> g_detile_compared{0}, g_detile_not_compared{0};
// The GPU's untile of the tiled bytes at `tiled` (a staging span's device address: the prep's copy, from the first
// level untiled) planned into a staging span of its own, beside the CPU's detile that feeds the image.
void plan_detile_check_locked(const Surface& sf, UploadRecord& u, VkDeviceAddress tiled) {
    std::vector<UntileGpuPass> passes;
    if (!untile_gpu_available_locked() || !acquire_staging_locked(u.check, sf.total_dst, u.check_off) ||
        !gpu_untile_plan(sf, u.check.address + u.check_off, passes, tiled)) {
        u.check = DevBuffer{};
        g_detile_not_compared.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    u.check_passes = std::move(passes);
    g_detile_compared.fetch_add(1, std::memory_order_relaxed);
}

// The upload recorded into the current recording: the tiled bytes across the bus into scratch, the GPU's untile,
// the copy into the image. `undefined`: the image holds nothing yet.
void record_upload_locked(Surface& sf, const UploadRecord& u, VkImageAspectFlags aspect, bool undefined) {
    const auto t_part = std::chrono::steady_clock::now();
    begin_recording_locked();
    render_end_pass_locked();
    if (u.in_vram) {
        // Whatever wrote the guest bytes on the GPU before this is done, then
        // they cross the bus once.
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        rb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
        static const std::string fetch_name = "tex-fetch";
        profile_begin_locked(&fetch_name);
        const VkBufferCopy fetch{u.vram_src.offset, u.vram_off, sf.total_src - sf.src_skip};
        vkCmdCopyBuffer(g_cmd(), u.vram_src.buffer, u.vram.buffer, 1, &fetch);
        profile_end_locked();
        VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fb, 0, nullptr, 0, nullptr);
        g_untiled_vram.fetch_add(1, std::memory_order_relaxed);
        g_untiled_vram_bytes.fetch_add(sf.total_src - sf.src_skip, std::memory_order_relaxed);
    }
    if (u.on_gpu && !u.in_vram) {
        // Read where it is, through the import: whatever wrote the guest bytes on the GPU before this is done first - a
        // copy token's copy is in a batch of transfers still open, which this closes, so that a later copy into the same
        // memory waits for the read as well.
        transfer_flush_locked();
        VkMemoryBarrier rb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        rb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
    }
    if (u.on_gpu) {
        if (u.cpu_copy.map) {
            // A compare: the GPU's span starts from zeros as the CPU's copy
            // did, so elements neither writes (past a 2D slice) agree.
            vkCmdFillBuffer(g_cmd(), u.staging.buffer, u.staging_offset, (sf.total_dst + 3) & ~std::size_t{3}, 0);
            VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            fb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fb, 0, nullptr, 0,
                                 nullptr);
            g.slots[g.slot].untile_checks.push_back(
                {static_cast<const std::uint8_t*>(u.staging.map), static_cast<const std::uint8_t*>(u.cpu_copy.map), sf.total_dst, sf.base});
        }
        // BBHOST_GPU_PROFILE: the untile and the copy as entries of their own.
        static const std::string untile_name = "tex-untile";
        profile_begin_locked(&untile_name);
        for (const UntileGpuPass& pass : u.passes) untile_gpu_record_locked(pass);
        profile_end_locked();
        VkMemoryBarrier ub{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ub.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ub.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &ub, 0, nullptr, 0, nullptr);
        g_gpu_untiled.fetch_add(1, std::memory_order_relaxed);
        g_gpu_untiled_bytes.fetch_add(sf.total_dst, std::memory_order_relaxed);
    }
    if (u.check.buffer && u.detiled) {
        // The GPU's untile of the same tiled bytes into a span of its own, from zeros (the CPU writes zeros where a
        // 2D element lies past its slice, the GPU's shader nothing), compared with the CPU's once this command buffer
        // has retired (its staging, both spans, is not reused before that).
        vkCmdFillBuffer(g_cmd(), u.check.buffer, u.check_off, (sf.total_dst + 3) & ~std::size_t{3}, 0);
        VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fb, 0, nullptr, 0, nullptr);
        static const std::string check_name = "tex-untile-check";
        profile_begin_locked(&check_name);
        for (const UntileGpuPass& pass : u.check_passes) untile_gpu_record_locked(pass);
        profile_end_locked();
        g.slots[g.slot].untile_checks.push_back({static_cast<const std::uint8_t*>(u.check.map), u.detiled, sf.total_dst, sf.base});
    }
    const std::uint32_t layers = sf.type == 10 ? 1 : sf.layers;
    const std::uint32_t nlevels = static_cast<std::uint32_t>(sf.levels.size());
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = undefined ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = sf.image;
    b.subresourceRange = {aspect, 0, nlevels - sf.drop, 0, layers};
    b.srcAccessMask = undefined ? 0 : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    std::vector<VkBufferImageCopy> regions;
    // The guest's level l into the image's l - drop, which is its size (Surface::drop).
    for (std::uint32_t l = sf.drop; l < nlevels; ++l) {
        const Surface::Level& lv = sf.levels[l];
        for (std::uint32_t sl = 0; sl < layers; ++sl) {
            VkBufferImageCopy r{};
            r.bufferOffset = (u.in_vram ? u.vram_off + u.vram_src_span : u.staging_offset) + lv.dst_off + sl * lv.dst_slice_bytes;
            r.imageSubresource = {aspect, l - sf.drop, sl, 1};
            r.imageExtent = {std::max(1u, sf.width >> l), (sf.type == 8 || sf.type == 12) ? 1u : std::max(1u, sf.height >> l),
                             sf.type == 10 ? std::max(1u, sf.depth >> l) : 1u};
            regions.push_back(r);
        }
    }
    static const std::string upload_copy_name = "tex-upload-copy";
    profile_begin_locked(&upload_copy_name);
    vkCmdCopyBufferToImage(g_cmd(), u.in_vram ? u.vram.buffer : u.staging.buffer, sf.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<std::uint32_t>(regions.size()), regions.data());
    profile_end_locked();
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    // The staging span is free for reuse once this command buffer retired.
    g_tex_record_us.fetch_add(us_since(t_part), std::memory_order_relaxed);
}

// An upload's prep: the surface's source and layout (the caller says where the untile goes, or that it only hashes).
std::shared_ptr<TexturePrep> new_prep(const Surface& sf, const std::uint8_t* src) {
    auto prep = std::make_shared<TexturePrep>();
    prep->src = src;
    prep->base = sf.base;
    prep->levels = sf.levels;
    prep->slices = sf.slices;
    prep->esize = sf.esize;
    prep->width = sf.width;
    prep->height = sf.height;
    prep->tiling = sf.tiling;
    prep->total_src = sf.total_src;
    prep->total_dst = sf.total_dst;
    prep->drop = sf.drop;
    prep->src_skip = sf.src_skip;
    prep->identity = by_identity(sf);
    prep->repl = sf.repl;
    if (!g_tex_dump_dir.empty() && sf.type != 10 && !sf.repl) {
        GxResourceInfo r;
        prep->dxgi = dxgi_format(sf.tsharp_format);
        if (prep->dxgi && gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &r) && r.memory == sf.base && r.initial_data && r.name) {
            prep->dump_name = r.name;
            prep->block = sf.block;
            prep->layers = sf.type == 10 ? 1 : sf.layers;
            prep->cube = sf.type == 11 && sf.layers % 6 == 0;
        }
    }
    return prep;
}

// What every upload leaves on its surface, recorded now or later.
std::atomic<std::uint64_t> g_copied_in_uploads{0};  // uploads of what a copy wrote into a texture's memory (Surface::copied_in)
void uploaded(Surface& sf) {
    sf.exact_at_ms = now_ms();
    sf.checked_at_ms = now_ms();
    ++sf.uploads;
    static_changed(sf);
    g_uploads.fetch_add(1);
    g_upload_bytes.fetch_add(sf.total_dst);
    if (sf.copied_in) {
        sf.copied_in = false;
        g_copied_in_uploads.fetch_add(1, std::memory_order_relaxed);
    }
}

// Stage 2d, BBHOST_GXVK_AHEAD_DEFER: 1 (the default) a texture made ahead at its GX resource's creation whose tiled
// bytes reach the GPU through upload staging (window imports) has its upload's GPU work - the copy into scratch, the
// untile and the image copy - recorded once the prep pool has copied those bytes into staging: at the first
// submission after that, or before anything uses the image (a binding, an upload token, a fill, a move, a dump), which
// waits for the copy if it is still running. Recorded at the creation, as with 0, the submission it went into waited
// for the copy: an arrival makes hundreds ahead at once, and most are never bound. 1 also drops the carry's wait for
// the upload it has just queued (carry_surface_locked takes its hashes again at once). 2 as 1, and counts every
// binding that meets an image whose upload is still to be recorded (none should).
const int g_ahead_defer = [] {
    const char* e = std::getenv("BBHOST_GXVK_AHEAD_DEFER");
    return e && *e ? std::atoi(e) : 1;
}();
// Made ahead with window imports: it may wait for its copy with its recording, and does.
thread_local bool t_defer_ok = false;

struct PendingUpload {
    std::shared_ptr<TexturePrep> prep;  // copies the tiled bytes into the span, and hashes them
    DevBuffer chunk;                    // the upload staging chunk the span is in, held (staging_hold_locked)
    VkDeviceSize offset = 0;            // the span's offset in it
    // BBHOST_TEX_DETILE=cpu or compare: the prep detiles into the span, which holds the image's levels as the copy
    // into it reads them - the record is that copy alone. Compare mode: the tiled bytes' copy follows at `tiled_at`
    // (its offset in the chunk), and the GPU untiles it beside.
    bool linear = false;
    VkDeviceSize tiled_at = 0;
    std::uint64_t base = 0;             // its surface's
    std::uint64_t made_in = 0;          // the submission it was made in (Gpu::flushes)
    bool dropped = false;               // its surface went first: the hold ends once the prep has written the span
    bool done = false;                  // recorded, or its hold ended
};
// In the order they were made; the done ones leave at the next submission's sweep (textures_record_ahead_locked).
std::vector<std::shared_ptr<PendingUpload>> g_pending_uploads;

namespace ahead_defer {
enum Site : int { kAtSubmission, kAtBind, kAtAhead, kAtUploadToken, kAtFill, kAtMove, kAtDump, kAtStore, kSites };
const char* const kSiteName[kSites] = {"a submission", "a binding",  "the creating thread", "an upload token",
                                       "a fill",       "a move",     "a dump",              "a shader's store"};
std::atomic<std::uint64_t> g_deferred{0}, g_deferred_bytes{0}, g_recorded[kSites] = {}, g_waited[kSites] = {}, g_wait_us[kSites] = {};
std::atomic<std::uint64_t> g_bound_in_made{0};  // recorded at a binding in the submission they were made in
std::atomic<std::uint64_t> g_dropped{0}, g_no_scratch{0}, g_failed{0}, g_most{0}, g_met_pending{0}, g_lost{0};
std::atomic<std::uint64_t> g_part_stops{0};  // run parts' draws (BBHOST_RUN_COMMIT) that stopped at one, recorded in order
// BBHOST_GXVK_AHEAD_DEFER=2: a binding that found its image's upload still to be recorded (`where`). A run part's
// draw that stopped (BBHOST_RUN_COMMIT) leaves it for its commit in order, which records it: not counted.
void met_pending(const Surface& sf, const char* where) {
    if (g_ahead_defer != 2 || !sf.pending || run_part_stopped()) return;
    if (g_met_pending.fetch_add(1, std::memory_order_relaxed) < 8)
        host_log("texture: made ahead 0x%llx %ux%u bound by %s with its upload still to be recorded", static_cast<unsigned long long>(sf.base),
                 sf.width, sf.height, where);
}
}  // namespace ahead_defer

// p's upload (its prep done) recorded into the current recording, through scratch as upload_surface would have.
// Without scratch (video memory down to the reserve) the untile reads the staged copy and writes upload staging (the
// layout is one the GPU untile takes: defer_upload_locked asked). False: no staging for that.
bool record_pending_upload_locked(Surface& sf, const PendingUpload& p) {
    UploadRecord u;
    if (p.linear) {
        u.staging = p.chunk;
        u.staging_offset = p.offset;
        u.detiled = static_cast<const std::uint8_t*>(p.chunk.map) + p.offset;
        if (p.tiled_at) plan_detile_check_locked(sf, u, p.chunk.address + p.tiled_at);
        record_upload_locked(sf, u, VK_IMAGE_ASPECT_COLOR_BIT, true);
        return true;
    }
    u.on_gpu = true;
    const std::size_t src_bytes = sf.total_src - sf.src_skip;  // what the span holds (from the first level untiled)
    u.vram_src_span = (src_bytes + 255) & ~std::uint64_t{255};
    if (acquire_scratch_locked(u.vram, u.vram_src_span + sf.total_dst, u.vram_off) &&
        gpu_untile_plan(sf, u.vram.address + u.vram_off + u.vram_src_span, u.passes, u.vram.address + u.vram_off)) {
        u.in_vram = true;
        u.vram_src = Located{p.chunk.buffer, p.offset, src_bytes};
    } else {
        u.passes.clear();
        ahead_defer::g_no_scratch.fetch_add(1, std::memory_order_relaxed);
        if (!acquire_staging_locked(u.staging, sf.total_dst, u.staging_offset) ||
            !gpu_untile_plan(sf, u.staging.address + u.staging_offset, u.passes, p.chunk.address + p.offset))
            return false;
    }
    record_upload_locked(sf, u, VK_IMAGE_ASPECT_COLOR_BIT, true);
    return true;
}

// Before anything uses sf's image: its made-ahead upload recorded, its copy waited for if still running (`site`).
void record_pending_locked(Surface& sf, int site) {
    if (!sf.pending) return;
    const std::shared_ptr<PendingUpload> p = std::move(sf.pending);
    sf.pending.reset();
    if (!prep_done(*p->prep)) {
        const auto t0 = std::chrono::steady_clock::now();
        prep_census::blocked(prep_census::kGxAhead);
        prep_census::timed_wait(*p->prep, 1);
        ahead_defer::g_waited[site].fetch_add(1, std::memory_order_relaxed);
        ahead_defer::g_wait_us[site].fetch_add(us_since(t0), std::memory_order_relaxed);
    }
    const bool recorded = record_pending_upload_locked(sf, *p);
    staging_hold_end_locked(p->chunk, recorded);
    p->done = true;
    if (!recorded) {
        // No staging for the untile's result: the image would stay UNDEFINED, so the surface fails, as an upload with
        // no staging does (a replacement's file is left out: the game's texture next, texture_view_uncached).
        if (sf.repl) texture_mods::exclude(*sf.repl, "no staging for its upload");
        sf.failed = true;
        if (ahead_defer::g_failed.fetch_add(1, std::memory_order_relaxed) < 4)
            host_log("texture: made ahead 0x%llx %ux%u: no upload staging to record its upload in; the surface fails",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height);
        return;
    }
    ahead_defer::g_recorded[site].fetch_add(1, std::memory_order_relaxed);
    if (site == ahead_defer::kAtBind && p->made_in == g.flushes) ahead_defer::g_bound_in_made.fetch_add(1, std::memory_order_relaxed);
}

// p's surface goes (erased, or a new upload replaces this one) with it never recorded: its staging goes back once
// the prep is done writing it.
void drop_pending_locked(PendingUpload& p) {
    if (p.done || p.dropped) return;
    p.dropped = true;
    ahead_defer::g_dropped.fetch_add(1, std::memory_order_relaxed);
    if (!prep_done(*p.prep)) return;  // the sweep ends the hold
    staging_hold_end_locked(p.chunk, false);
    p.done = true;
}

// Made ahead with window imports (upload_surface): the tiled bytes copied into upload staging by the prep pool, and
// the upload's GPU work recorded once that is done. False: not here (upload_surface goes on as before).
bool defer_upload_locked(Surface& sf, const std::uint8_t* src) {
    std::vector<UntileGpuPass> probe;
    if (!gpu_untile_plan(sf, 256, probe, 256)) return false;  // a layout the GPU untile takes (the addresses come later)
    DevBuffer span;
    VkDeviceSize offset = 0;
    if (!acquire_staging_locked(span, sf.total_src - sf.src_skip, offset)) return false;
    auto p = std::make_shared<PendingUpload>();
    p->chunk = staging_hold_locked(span.buffer);
    if (!p->chunk.buffer) return false;  // (the span goes with this recording, unused)
    p->offset = offset;
    p->base = sf.base;
    p->made_in = g.flushes;
    std::shared_ptr<TexturePrep> prep = new_prep(sf, src);
    prep->src_copy = static_cast<std::uint8_t*>(span.map);
    prep->hash_only = true;
    prep->no_hash = !sf.hashed;
    prep_census::tag(*prep, prep_census::kOrAhead, sf.total_src);
    PrepPool::get().submit(prep);
    sf.prep = prep;
    p->prep = std::move(prep);
    sf.pending = p;
    g_pending_uploads.push_back(std::move(p));
    ahead_defer::g_deferred.fetch_add(1, std::memory_order_relaxed);
    ahead_defer::g_deferred_bytes.fetch_add(sf.total_src - sf.src_skip, std::memory_order_relaxed);
    if (g_pending_uploads.size() > ahead_defer::g_most.load(std::memory_order_relaxed))
        ahead_defer::g_most.store(g_pending_uploads.size(), std::memory_order_relaxed);
    return true;
}

// BBHOST_TEX_DETILE=cpu or compare: a texture made ahead takes a staging span of its image's size, held until
// its record (as defer_upload_locked's), and the prep pool detiles the guest's tiled bytes straight into it; the
// upload's GPU work - one copy into the image - is recorded once that is done, at the next submission
// (textures_record_ahead_locked) or before anything uses the image (record_pending_locked), which waits for it.
// Compare mode: the span holds the tiled bytes' copy after the image's levels, the prep detiles that copy, and the
// record has the GPU untile it beside. False: no staging for it (upload_surface goes on, waited for at the submission).
std::atomic<std::uint64_t> g_detile_deferred{0}, g_detile_deferred_bytes{0}, g_detile_pending_gpu{0}, g_detile_at_once{0};
std::atomic<std::uint64_t> g_detile_read_early{0};  // ... of them read by the CPU all the same, before the write: uploaded again
std::atomic<int> g_detile_pending_logged{0};
// BBHOST_TEX_WRITE_WAIT (on unless 0): an upload with a GPU write still to land on its own bytes waits for that write's
// submission and is detiled on the CPU, and such a texture is not made ahead (upload_surface, textures_create_ahead_locked);
// 0: the GPU untiles it through its import after the write, as up to v0.2.41 (the pages' answer, not the exact one).
const bool g_tex_write_wait = [] {
    const char* e = std::getenv("BBHOST_TEX_WRITE_WAIT");
    return !(e && e[0] == '0');
}();
// Uploads that waited for a GPU write over their own bytes to land before the CPU detiled them (upload_surface), by
// whether a loading screen was up (1) or not (0): how many, the time waited in all and the longest.
std::atomic<std::uint64_t> g_detile_waited[2] = {}, g_detile_wait_us[2] = {}, g_detile_wait_us_max[2] = {};
std::atomic<std::uint64_t> g_detile_page_only{0};  // ... and those whose pages alone had a write (a neighbour's): not waited for
std::atomic<int> g_detile_wait_logged{0};
// BBHOST_TEST_UPLOAD_WAIT=<n> (a test): every n-th upload a bind makes takes the wait above as if a GPU write were
// still to land on it in the recording under way - submitted in the middle of its draw, waited for, then detiled -
// so that path runs where no write ever asks for it. Counted apart.
const std::uint64_t g_test_upload_wait = [] {
    const char* e = std::getenv("BBHOST_TEST_UPLOAD_WAIT");
    return e ? std::strtoull(e, nullptr, 10) : 0ull;
}();
std::atomic<std::uint64_t> g_test_uploads_seen{0}, g_test_upload_waits{0}, g_test_upload_waits_carried{0};
// A carried surface's upload (carry_surface_locked, its levels the old image had not) under way on this thread: with
// BBHOST_TEST_UPLOAD_WAIT it always takes the test's wait, the path where an old image is copied from after it.
thread_local bool t_carry_upload = false;
bool no_identity_hash(const Surface& sf);
bool defer_detile_locked(Surface& sf, const std::uint8_t* src, bool compare) {
    const std::size_t linear = (sf.total_dst + 255) & ~std::size_t{255};
    const std::size_t tiled = compare ? sf.total_src - sf.src_skip : 0;
    DevBuffer span;
    VkDeviceSize offset = 0;
    if (!acquire_staging_locked(span, linear + tiled, offset)) return false;
    auto p = std::make_shared<PendingUpload>();
    p->chunk = staging_hold_locked(span.buffer);
    if (!p->chunk.buffer) return false;  // (the span goes with this recording, unused)
    p->offset = offset;
    p->linear = true;
    p->tiled_at = compare ? offset + linear : 0;
    p->base = sf.base;
    p->made_in = g.flushes;
    std::shared_ptr<TexturePrep> prep = new_prep(sf, src);
    prep->dst = static_cast<std::uint8_t*>(span.map);
    if (compare) {
        prep->src_copy = static_cast<std::uint8_t*>(span.map) + linear;
        prep->from_copy = true;
    }
    prep->no_hash = no_identity_hash(sf);
    prep->bands = false;
    prep->ahead = true;
    prep_census::tag(*prep, prep_census::kOrAhead, sf.total_src);
    PrepPool::get().submit(prep);
    sf.prep = prep;
    p->prep = std::move(prep);
    sf.pending = p;
    g_pending_uploads.push_back(std::move(p));
    ahead_defer::g_deferred.fetch_add(1, std::memory_order_relaxed);
    ahead_defer::g_deferred_bytes.fetch_add(sf.total_dst, std::memory_order_relaxed);
    g_detile_deferred.fetch_add(1, std::memory_order_relaxed);
    g_detile_deferred_bytes.fetch_add(sf.total_dst, std::memory_order_relaxed);
    if (g_pending_uploads.size() > ahead_defer::g_most.load(std::memory_order_relaxed))
        ahead_defer::g_most.store(g_pending_uploads.size(), std::memory_order_relaxed);
    return true;
}

// A texture made over a drawn render target's memory - the same base, size
// and format, one level and layer: its pixels are in the target's image, not
// in the guest memory underneath (nothing is written back), so an upload
// reads what was there before the target was drawn - the black or stale
// textures after a resolution change, a reload or a resource made again over
// the same memory (the "STALE?" lines; an RTX 3060 at 3440x1440 logged 21 in
// two flips). Such a texture is seeded by a copy of the target's image on
// the GPU instead, and counts as GPU-written from then on (its memory is not
// what it holds). BBHOST_SEED_FROM_TARGET=0: uploaded from memory as before.
void surface_written(Surface& sf);
std::atomic<std::uint64_t> g_seeded_from_target{0};
bool seed_from_target_locked(Surface& sf, bool first) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_SEED_FROM_TARGET");
        return !(e && e[0] == '0');
    }();
    if (!on || !sf.image || !sf.total_src || sf.drop || sf.block != 1 || sf.levels.size() != 1 || sf.layers != 1 || sf.depth != 1)
        return false;
    const RtImage* found = rt_overlapping_locked(sf.base, sf.total_src);
    if (!found || found->depth || !found->image || found->base != sf.base || found->width != sf.width || found->height != sf.height)
        return false;
    if (found->format != sf.format && unorm_sibling(found->format) != sf.format) return false;
    RtImage& r = const_cast<RtImage&>(*found);  // g_rts' own entry, under g.mu
    begin_recording_locked();
    render_end_pass_locked();
    if (r.view_clear) view_clear_apply_locked(r, kVcwCopy);  // owed clears first
    rt_set_layout_locked(r, VK_IMAGE_LAYOUT_GENERAL);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.oldLayout = first ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
    ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = sf.image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    ib.srcAccessMask = first ? 0 : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 1, &ib);
    VkImageCopy c{};
    c.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.dstSubresource = c.srcSubresource;
    c.extent = {sf.width, sf.height, 1};
    vkCmdCopyImage(g_cmd(), r.image, VK_IMAGE_LAYOUT_GENERAL, sf.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    sf.content_hash = content_hash_of(sf.base, sf.total_src);
    sf.exact_hash = content_hash_of(sf.base, sf.total_src, true);
    sf.hashed = true;
    sf.gpu_written = true;
    surface_written(sf);
    uploaded(sf);
    const std::uint64_t n = g_seeded_from_target.fetch_add(1, std::memory_order_relaxed);
    if (n < 8 || (n & (n - 1)) == 0)
        host_log("texture: 0x%llx %ux%u vkformat %d seeded from the render target drawn there, not its stale memory (%llu so far; "
                 "BBHOST_SEED_FROM_TARGET=0 uploads it)",
                 static_cast<unsigned long long>(sf.base), sf.width, sf.height, static_cast<int>(sf.format),
                 static_cast<unsigned long long>(n + 1));
    return true;
}

// BBHOST_TEX_DETILE=cpu or compare: the upload detiled on the CPU into staging and copied into the image from there.
// Made ahead, its copy is recorded once the detile is done (defer_detile_locked); otherwise it is recorded now and the
// detile runs on the prep pool, waited for by the submission that copies it (textures_before_submit) - or here, with
// the prep pool off (BBHOST_TEX_ASYNC=0).
bool detile_upload_locked(Surface& sf, const std::uint8_t* src, VkImageAspectFlags aspect, bool undefined, bool first, bool deferrable) {
    const bool compare = detile_mode() == detile::Mode::kCompare && !sf.repl;
    const auto t_part = std::chrono::steady_clock::now();
    if (deferrable && g_ahead_defer && first && t_force_async && defer_detile_locked(sf, src, compare)) {
        g_tex_staging_us.fetch_add(us_since(t_part), std::memory_order_relaxed);
        uploaded(sf);
        return true;
    }
    const std::size_t linear = (sf.total_dst + 255) & ~std::size_t{255};
    const std::size_t tiled = compare ? sf.total_src - sf.src_skip : 0;
    DevBuffer staging;
    VkDeviceSize staging_offset = 0;
    if (!acquire_staging_locked(staging, linear + tiled, staging_offset)) return false;
    g_tex_staging_us.fetch_add(us_since(t_part), std::memory_order_relaxed);
    g_detile_at_once.fetch_add(1, std::memory_order_relaxed);
    std::shared_ptr<TexturePrep> prep = new_prep(sf, src);
    prep->dst = static_cast<std::uint8_t*>(staging.map);
    if (compare) {
        prep->src_copy = static_cast<std::uint8_t*>(staging.map) + linear;
        prep->from_copy = true;
    }
    prep->no_hash = !sf.hashed;
    if (g_tex_async || t_force_async) {
        prep_census::tag(*prep, t_force_async ? prep_census::kOrAhead : first ? prep_census::kOrBind : prep_census::kOrAgain, sf.total_src);
        PrepPool::get().submit(prep, !t_force_async);
        g_batch_preps.push_back(prep);  // the copy below reads its span: the submission waits for it
        sf.prep = prep;
    } else {
        const auto t_inline = std::chrono::steady_clock::now();
        run_prep(*prep);
        g_tex_untile_inline_us.fetch_add(us_since(t_inline), std::memory_order_relaxed);
        g_tex_untile_inline.fetch_add(1, std::memory_order_relaxed);
        sf.content_hash = prep->content_hash;
        sf.exact_hash = prep->exact_hash;
    }
    UploadRecord u;
    u.staging = staging;
    u.staging_offset = staging_offset;
    u.detiled = static_cast<const std::uint8_t*>(staging.map);
    if (compare) plan_detile_check_locked(sf, u, staging.address + staging_offset + linear);
    record_upload_locked(sf, u, aspect, undefined);
    uploaded(sf);
    return true;
}

bool upload_surface(Surface& sf, VkImageAspectFlags aspect, bool first, bool deferrable = false) {
    // An earlier upload still being prepared fills its own staging span (the
    // submission waits for it); its hashes are superseded by this one's.
    sf.prep.reset();
    // A made-ahead upload never recorded is superseded too: the image still holds nothing.
    bool undefined = first;
    if (sf.pending) {
        drop_pending_locked(*sf.pending);
        sf.pending.reset();
        undefined = true;
    }
    if (!hle_kernel_va_mapped(sf.base, sf.total_src)) return false;
    // A replacement from the mods folder: its levels come from the file, on the prep pool as a CPU detile's would
    // (run_replacement_prep), into the same staging and copy. Nothing of the guest memory is watched or hashed.
    if (sf.repl) {
        sf.watched = false;
        sf.hashed = false;
        return detile_upload_locked(sf, nullptr, aspect, undefined, first, deferrable);
    }
    if (sf.width >= 16 && sf.height >= 16) {
        tex_event(sf.base, sf.total_src, "upload 0x%llx %ux%u vkformat %d %zu level(s)%s%s", static_cast<unsigned long long>(sf.base), sf.width,
                  sf.height, static_cast<int>(sf.format), sf.levels.size(), first ? " (new)" : "",
                  sf.gpu_written ? " OVER GPU-WRITTEN" : "");
    }
    if (aspect == VK_IMAGE_ASPECT_COLOR_BIT && seed_from_target_locked(sf, undefined)) return true;
    check_stale_upload(sf);
    // Watch before reading: a write after this faults and marks the surface,
    // and one before it is in what is read below (core/write_watch.h).
    // A GX resource's image is not watched (res_identity_on): what changes it
    // comes through GX - its creation (a new generation, a surface of its own),
    // upload and copy tokens and shader writes (into the image), the command
    // processor's writes (cp_dirty) - and a 12-place tour's every watched
    // re-upload of one but the 10 a GX write explained found its memory as it
    // was (5,200, from the game's copies releasing the pages around theirs).
    sf.watch.owner = kWatchOwnerTexture;
    // The census (BBHOST_TEX_NODATA=census) watches a texture made without data all the same: a CPU write to it
    // that no GX call explains is what not uploading it would lose (census_upload names the writers).
    sf.watched = !sf.gpu_written && (!by_identity(sf) || (sf.nodata && gx_nodata_census())) && write_watch_enabled() &&
                 now_ms() >= sf.watch_pause_until_ms && hle_kernel_write_watch(sf.base, sf.total_src, sf.watch);
    if (!sf.watched && !sf.gpu_written && by_identity(sf)) g_unwatched_uploads.fetch_add(1, std::memory_order_relaxed);
    if (!first && sf.base == tex_probe_base()) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 24) {
            std::uint64_t head[4] = {};
            std::memcpy(head, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(sf.base)), sizeof(head));
            host_log("texture probe: 0x%llx uploaded again (upload %u, flip %llu); first %016llx %016llx %016llx %016llx",
                     static_cast<unsigned long long>(sf.base), sf.uploads + 1,
                     static_cast<unsigned long long>(hle_video_flip_count()), static_cast<unsigned long long>(head[0]),
                     static_cast<unsigned long long>(head[1]), static_cast<unsigned long long>(head[2]),
                     static_cast<unsigned long long>(head[3]));
        }
    }
    // A texture over a GX buffer kept as a device-local twin (BBHOST_GX_TWINS=1;
    // not seen in the census): the twin is copied back and let go, so guest
    // memory serves the buffer from here on - this upload still reads what
    // the CPU sees now, counted.
    if (twins_on() && twin_covers_locked(sf.base, sf.total_src)) twins_release_locked(sf.base, sf.total_src, 1);
    const auto* src = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(sf.base));
    // A texture known by identity takes no hashes (no_identity_hash); every path below keeps to it.
    sf.hashed = !no_identity_hash(sf);
    // BBHOST_TEX_DETILE=cpu or compare (detile_mode): detiled on the CPU, straight into staging. A source with a GPU
    // write still to land on its own bytes - a copy into its memory the GPU has not run yet (a target copied into a
    // texture made without data, at a load), which the CPU would read too early - first waits for that write's
    // submission, submitted now if it is the recording under way; one whose pages alone hold a write (a neighbour's:
    // the exact table, host/vertex_recorded.h) waits for nothing. Counted and timed by whether a loading screen was up.
    // BBHOST_TEX_WRITE_WAIT=0: the GPU untiles such a source through its import, after the write, as up to v0.2.41.
    // The checks (BBHOST_UNTILE_CHECK) and the probe (BBHOST_TEX_PROBE) keep their own way below, on the CPU.
    int gpu_untile = gpu_untile_level();
    const bool untile_vram = g_untile_vram && !detile_on_cpu();
    const bool writes_pending = gpu_writes_pending_locked(sf.base, sf.total_src);
    if (detile_on_cpu() && !g_untile_check && sf.base != tex_probe_base() && g_tex_write_wait) {
        if (!writes_pending) {
            if (g_test_upload_wait && !t_force_async &&
                (t_carry_upload || g_test_uploads_seen.fetch_add(1, std::memory_order_relaxed) % g_test_upload_wait == 0)) {
                const std::uint64_t serial = g.flushes;  // as if a write were still to land in the recording under way
                submit_in_draw_locked();
                wait_submission_locked(serial);
                g_test_upload_waits.fetch_add(1, std::memory_order_relaxed);
                if (t_carry_upload && g_test_upload_waits_carried.fetch_add(1, std::memory_order_relaxed) < 4) {
                    host_log("texture: BBHOST_TEST_UPLOAD_WAIT: carried surface 0x%llx %ux%u (%zu levels) took the wait in its upload, its old "
                             "image copied from after it in the next recording (flip %llu)", static_cast<unsigned long long>(sf.base), sf.width,
                             sf.height, sf.levels.size(), static_cast<unsigned long long>(hle_video_flip_count()));
                }
            }
            return detile_upload_locked(sf, src, aspect, undefined, first, deferrable);
        }
        std::uint64_t serial = 0;
        if (!gpu_writes_exact_pending_locked(sf.base, sf.total_src, nullptr, nullptr, &serial)) {
            g_detile_page_only.fetch_add(1, std::memory_order_relaxed);
            return detile_upload_locked(sf, src, aspect, undefined, first, deferrable);
        }
        if (t_force_async) {
            // Made ahead anyway (a region's upload made it): read now, and uploaded again at its next bind in another
            // recording, until one finds the write landed (as the GPU's untile's refusals were).
            sf.gx_dirty = true;
            sf.cp_dirty = true;  // (the next upload is that write's: census_upload)
            sf.cp_dirty_serial = g.flushes;
            g_detile_read_early.fetch_add(1, std::memory_order_relaxed);
            return detile_upload_locked(sf, src, aspect, undefined, first, deferrable);
        }
        const bool loading = loading_screen_now();
        const std::uint64_t behind = serial >= g.completed_submits ? serial + 1 - g.completed_submits : 0;
        const auto t0 = std::chrono::steady_clock::now();
        // The write is in the recording under way: submitted now, in the middle of the draw whose bind asked for the
        // upload - none of the sweeps that might take what it has resolved (submit_in_draw_locked).
        if (serial >= g.flushes) submit_in_draw_locked();
        wait_submission_locked(serial);
        const std::uint64_t us = us_since(t0);
        g_detile_pending_gpu.fetch_add(1, std::memory_order_relaxed);
        g_detile_waited[loading].fetch_add(1, std::memory_order_relaxed);
        g_detile_wait_us[loading].fetch_add(us, std::memory_order_relaxed);
        for (std::uint64_t m = g_detile_wait_us_max[loading].load(std::memory_order_relaxed);
             us > m && !g_detile_wait_us_max[loading].compare_exchange_weak(m, us, std::memory_order_relaxed);) {
        }
        if (g_detile_wait_logged.fetch_add(1, std::memory_order_relaxed) < (loading ? 8 : 24)) {
            GxResourceInfo r;
            const bool gx = gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &r);
            host_log("texture: 0x%llx %ux%u vkformat %d (%zu KiB, %s, %s) had a GPU write still to land on its bytes (%llu submissions "
                     "behind): detiled on the CPU after %.2f ms waiting for it, %s (flip %llu)",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height, static_cast<int>(sf.format), sf.total_src >> 10,
                     first ? "a bind's first upload" : "uploaded again",
                     !gx ? "no GX resource" : r.initial_data ? "made with data" : "made without data", static_cast<unsigned long long>(behind),
                     us / 1000.0, loading ? "at a loading screen" : "IN PLAY", static_cast<unsigned long long>(hle_video_flip_count()));
        }
        return detile_upload_locked(sf, src, aspect, undefined, first, deferrable);
    }
    if (detile_on_cpu() && !g_untile_check && sf.base != tex_probe_base()) {  // BBHOST_TEX_WRITE_WAIT=0
        if (!writes_pending) return detile_upload_locked(sf, src, aspect, undefined, first, deferrable);
        g_detile_pending_gpu.fetch_add(1, std::memory_order_relaxed);
        if (g_detile_pending_logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            GxResourceInfo r;
            const bool gx = gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &r);
            host_log("texture: 0x%llx %ux%u vkformat %d (%zu KiB, %s, %s) has a GPU write still to land on its memory: the GPU reads it "
                     "after that, through its import (BBHOST_TEX_WRITE_WAIT=0)", static_cast<unsigned long long>(sf.base), sf.width,
                     sf.height, static_cast<int>(sf.format), sf.total_src >> 10, t_force_async ? "made ahead" : first ? "a bind's first upload" : "uploaded again",
                     !gx ? "no GX resource" : r.initial_data ? "made with data" : "made without data");
        }
        gpu_untile = 1;
    }
    DevBuffer staging;
    auto t_part = std::chrono::steady_clock::now();
    VkDeviceSize staging_offset = 0;
    // The device-local route (g_untile_vram): the guest bytes as a copy
    // source, and one scratch span holding the tiled copy then the linear
    // result. Taken only where the GPU untile would run anyway.
    Located vram_src;
    DevBuffer vram;
    VkDeviceSize vram_off = 0;
    // The tiled bytes the image's levels come from: all of them, or from the
    // first a reduced texture keeps (Surface::src_skip).
    const std::size_t src_bytes = sf.total_src - sf.src_skip;
    const std::uint64_t vram_src_span = (src_bytes + 255) & ~std::uint64_t{255};
    std::vector<UntileGpuPass> passes;
    bool in_vram = false;
    // Window imports (BBHOST_IMPORT_WINDOWS=1): the tiled bytes reach the GPU
    // through upload staging, copied by the prep pass (which reads them for
    // its hashes anyway; the submission waits for it), not through an import
    // of guest memory; without the device-local route the CPU untiles. Not
    // while a GPU write is still to land on them (a copy-back the GPU has not
    // run yet): the CPU's copy would miss it, where the import is read after
    // it in queue order - such a source goes through its import as before.
    const bool staged_src = !imports_whole() && !writes_pending;
    if (!imports_whole() && !staged_src) g_staged_src_pending.fetch_add(1, std::memory_order_relaxed);
    DevBuffer src_stage;
    VkDeviceSize src_stage_off = 0;
    const ImportSite site("a texture's source");
    if (deferrable && g_ahead_defer && first && t_force_async && staged_src && gpu_untile == 1 && untile_vram && !g_untile_check &&
        sf.base != tex_probe_base() && untile_gpu_available_locked() && defer_upload_locked(sf, src)) {
        g_tex_staging_us.fetch_add(us_since(t_part), std::memory_order_relaxed);
        uploaded(sf);
        return true;
    }
    if (gpu_untile == 1 && untile_vram && !g_untile_check && sf.base != tex_probe_base() && untile_gpu_available_locked() &&
        (staged_src || guest_device_address(sf.base, sf.total_src))) {
        if (staged_src) {
            vram_src = acquire_staging_locked(src_stage, src_bytes, src_stage_off) ? Located{src_stage.buffer, src_stage_off, src_bytes}
                                                                                   : Located{};
        } else {
            vram_src = locate(sf.base + sf.src_skip, src_bytes);
        }
        if (vram_src.buffer && vram_src.avail >= src_bytes && acquire_scratch_locked(vram, vram_src_span + sf.total_dst, vram_off)) {
            in_vram = gpu_untile_plan(sf, vram.address + vram_off + vram_src_span, passes, vram.address + vram_off);
            if (!in_vram) passes.clear();
        }
    }
    if (!in_vram && !acquire_staging_locked(staging, sf.total_dst, staging_offset)) return false;
    g_tex_staging_us.fetch_add(us_since(t_part), std::memory_order_relaxed);
    std::shared_ptr<TexturePrep> prep = new_prep(sf, src);
    prep->dst = static_cast<std::uint8_t*>(staging.map);  // null on the device-local route: the prep only hashes
    if (in_vram && staged_src) prep->src_copy = static_cast<std::uint8_t*>(src_stage.map);  // (the map is the placement's own)
    // On the GPU where it can: the prep only hashes the source, off this
    // thread, and nothing waits for it before the submission - unless it
    // also copies the source into staging (window imports).
    const bool on_gpu = in_vram || (!staged_src && gpu_untile && !g_untile_check && sf.base != tex_probe_base() &&
                                    untile_gpu_available_locked() && gpu_untile_plan(sf, staging.address + staging_offset, passes));
    if (gpu_untile && !on_gpu) g_gpu_untile_declined.fetch_add(1, std::memory_order_relaxed);
    // A write still to land that the GPU's untile cannot follow (a tiling or an element size it does not take): the CPU reads
    // the memory now, as it was before the write. It is uploaded again at its next bind in another recording, until one
    // finds the write landed.
    if (writes_pending && !on_gpu) {
        sf.gx_dirty = true;
        sf.cp_dirty = true;  // (the next upload is that write's: census_upload)
        sf.cp_dirty_serial = g.flushes;
        g_detile_read_early.fetch_add(1, std::memory_order_relaxed);
    }
    DevBuffer cpu_copy;  // BBHOST_GPU_UNTILE=2: the CPU's untile of the same upload, compared later
    if (on_gpu && gpu_untile == 2) {
        VkDeviceSize cpu_offset = 0;
        if (acquire_staging_locked(cpu_copy, sf.total_dst, cpu_offset)) {
            std::memset(cpu_copy.map, 0, sf.total_dst);
            prep->dst = static_cast<std::uint8_t*>(cpu_copy.map);
            run_prep(*prep);  // untiles into the copy and hashes
            sf.content_hash = prep->content_hash;
            sf.exact_hash = prep->exact_hash;
        } else {
            cpu_copy = DevBuffer{};
        }
    }
    prep->no_hash = !sf.hashed;
    if (on_gpu) {
        // Only hashing, and no hash to take: nothing for the prep to do.
        if (!cpu_copy.map && !(prep->no_hash && !prep->src_copy)) {
            prep->hash_only = true;
            prep_census::tag(*prep, t_force_async ? prep_census::kOrAhead : first ? prep_census::kOrBind : prep_census::kOrAgain, sf.total_src);
            PrepPool::get().submit(prep);
            if (prep->src_copy) g_batch_preps.push_back(prep);  // the staged source is read by this submission
            sf.prep = prep;
        }
    } else
    // The checks compare two snapshots of the memory; the probe reads it
    // here: both as the command processor always did.
    if ((g_tex_async || t_force_async) && !g_untile_check && sf.base != tex_probe_base()) {
        prep_census::tag(*prep, t_force_async ? prep_census::kOrAhead : first ? prep_census::kOrBind : prep_census::kOrAgain, sf.total_src);
        PrepPool::get().submit(prep);
        g_batch_preps.push_back(prep);
        sf.prep = prep;
    } else {
        const auto t_inline = std::chrono::steady_clock::now();
        run_prep(*prep);
        g_tex_untile_inline_us.fetch_add(us_since(t_inline), std::memory_order_relaxed);
        g_tex_untile_inline.fetch_add(1, std::memory_order_relaxed);
        sf.content_hash = prep->content_hash;
        sf.exact_hash = prep->exact_hash;
    }
    UploadRecord u;
    u.in_vram = in_vram;
    u.on_gpu = on_gpu;
    u.vram_src = vram_src;
    u.vram = vram;
    u.vram_off = vram_off;
    u.vram_src_span = vram_src_span;
    u.staging = staging;
    u.staging_offset = staging_offset;
    u.cpu_copy = cpu_copy;
    u.passes = std::move(passes);
    record_upload_locked(sf, u, aspect, undefined);
    uploaded(sf);
    return true;
}
std::map<std::uint64_t, Surface> g_surfaces;        // by base VA

// texture_view() is called for every image binding of every stage of every
// draw - 6.1M times in a 1800-flip run - and each call decodes the T# and then
// walks g_rts, g_snapshots (twice: the T# base and the V# base) and g_surfaces
// before hashing a view key and walking sf.views. The descriptors repeat: the
// whole run used about a thousand distinct ones, so a memo on the descriptor
// words answers 100% of the calls after the first.
//
// What the memo may *not* skip is the part of texture_view() that is not a
// function of the T#: the surface's content check, which re-uploads a texture
// the game streamed into. The entry keeps the surface so a hit still runs it.
// A render-target alias has no surface and needs no check.
//
// Anything that could change what a descriptor resolves to - a view or image
// destroyed, a surface replaced, a render target created or dropped - bumps
// g_view_epoch, and the memo drops everything it holds.
struct ViewMemoEntry {
    std::uint64_t key;    // hash of the descriptor words and flags; 0 if unused
    std::uint64_t epoch;  // live only while this is the current g_view_epoch
    VkImageView view;
    Surface* sf;  // the surface to keep fresh, or null for a render-target alias
    std::uint32_t w[8];
    std::uint32_t dim;
    std::uint8_t flags;
    bool arrayed;
    bool dims_ok;
};
// Open-addressed and power-of-two so a lookup is a mask and a linear probe over
// a flat array: an unordered_map costs a prime modulo and a node pointer-chase,
// which was most of what the memo saved. The epoch stamp means invalidation
// writes nothing - a stale entry simply reads as a free slot.
constexpr std::size_t kViewMemoSlots = 4096;  // a world run keeps about a thousand descriptors live
constexpr int kViewMemoProbes = 8;
std::vector<ViewMemoEntry> g_view_memo(kViewMemoSlots);
// The entries that name a render target's view (exchange_target_memos_locked).
id_views::TargetPlaces<kViewMemoSlots> g_view_memo_targets;
// A T#'s first two words read as an address.
inline std::uint64_t words_vbase(const std::uint32_t* w) {
    return static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32);
}
Surface* g_last_view_surface = nullptr;

// Stage 2a's census (BBHOST_GXVK_CENSUS=1, gxvk::census()): what stage 2's view handles would take. Every image
// binding the command processor resolves (render.cpp prefetch_stage_images), by how its view was found - by its
// shader-resource view's id, or from its T#'s words in a GX draw or in another (the middleware's, the engine's) - and
// by what its surface is: a GX resource's image nobody wrote after its upload, one a shader, a copy or an upload token
// wrote (a target, a UAV, a texture copied into), one the CPU rewrote (uploaded again), memory no live GX resource
// owns, a target's image or a snapshot (no texture surface), or no view at all; with the distinct surfaces of each.
// And every surface refresh by the way it ended: what a handle to an image nobody writes would skip.
namespace img_census {
// (Asked at the first use: gxvk_census.cpp's flags are another file's static.) BBHOST_GXVK_IMAGES=census asks for it
// too, with stage 2's classes (s2 below) beside 2a's.
inline bool images_census() {
    static const bool v = [] {
        const char* e = std::getenv("BBHOST_GXVK_IMAGES");
        return e && std::strcmp(e, "census") == 0;
    }();
    return v;
}
inline bool on() {
    static const bool v = gxvk::census() || images_census();
    return v;
}
enum Class : int { kImmutable, kGpuWritten, kCpuRewritten, kNotGx, kNoSurface, kNoView, kClasses };
const char* const kClassName[kClasses] = {"a GX image nobody wrote after its upload", "a GX image a shader, a copy or an upload wrote",
                                          "a GX image the CPU rewrote", "memory no live GX resource owns",
                                          "a target's image or a snapshot", "no view"};
const char* const kSourceName[3] = {"by the shader-resource view's id", "from the T# in a GX draw", "from the T# in another draw"};
std::atomic<std::uint64_t> g_bindings[3][kClasses] = {};
std::atomic<std::uint64_t> g_ahead[3] = {};  // of the bindings with a surface: one made at its resource's creation
std::set<const void*> g_seen[3][kClasses];  // under g.mu: the distinct surfaces (views for kNoSurface)
const Surface* g_last = nullptr;                // under g.mu: the surface the last view lookup found
enum Refresh : int { kRefStamp, kRefGxDirty, kRefWatchUpload, kRefSchedule, kRefIdentityWritten, kRefIdentitySkipped, kRefRest, kRefreshes };
const char* const kRefreshName[kRefreshes] = {"already this recording", "GX mapped it: uploaded", "the write watch saw a write: uploaded",
                                              "checked too recently", "by identity, written by the GPU: skipped",
                                              "registered and watched: skipped", "hashed or uploaded"};
std::atomic<std::uint64_t> g_refresh[kRefreshes] = {};
// Stage 2's census (BBHOST_GXVK_IMAGES=census): each image binding by what stage 2 would bind it from - a GX texture
// made with initial data (its content known at creation), a GX render or depth target (sampled), a GX texture the
// GPU wrote (a UAV's, a copy's destination), another GX texture (filled after creation, by uploads), the middleware's
// or the engine's T# (no GX view), or nothing GX made - and by whether the view itself was seen made (bound by its id).
enum S2 : int { kS2Initial, kS2Target, kS2Gpu, kS2Other, kS2Middleware, kS2NotSeen, kS2Classes };
const char* const kS2Name[kS2Classes] = {"a GX texture made with initial data", "a GX render or depth target (its texture, or the target's image through its view)", "a GX texture the GPU wrote",
                                         "another GX texture", "the middleware's or the engine's T#", "nothing GX made"};
std::atomic<std::uint64_t> g_s2[kS2Classes] = {}, g_s2_by_id[kS2Classes] = {};
std::atomic<std::uint64_t> g_s2_targets[2][2] = {};  // [colour, depth][by a GX view seen made, by address]
std::atomic<std::uint64_t> g_s2_target_memo[2][2] = {};  // [colour, depth][by a GX view seen made, by address]: the slot memo answered
inline void refreshed(Refresh r) {
    if (on()) g_refresh[r].fetch_add(1, std::memory_order_relaxed);
}
}  // namespace img_census
// Set by texture_view_uncached when its view must be resolved again at every
// bind (a render target's region copy, rt_region_view): the memos skip it.
bool g_last_view_no_memo = false;
// Every caller of texture_view() is already serialised by the render lock (it
// mutates g_surfaces), so these need not be atomic.
std::uint64_t g_view_memo_hits = 0, g_view_memo_misses = 0, g_view_memo_evictions = 0, g_view_memo_mismatch = 0;
// 0 off, 1 on, 2 verify (resolve both ways and report any disagreement).
const int g_view_memo_mode = [] {
    const char* e = std::getenv("BBHOST_VIEW_MEMO");
    if (!e) return 1;
    if (*e == 'v') return 2;
    return std::atoi(e) ? 1 : 0;
}();
// The dirty walk (mark_surfaces_dirty_locked) takes g_surfaces from
// kLargeSurfaceSrc below a write, and the surfaces larger than that from this
// short map, from the largest one's size below it. With one bound for all, a
// single big surface widened every write's window for good: ~5,000 surfaces,
// ~50,000 fills and copies a second, and the walk was 6% of the command
// processor.
constexpr std::size_t kLargeSurfaceSrc = 4u << 20;
std::map<std::uint64_t, Surface*> g_large_surfaces;  // by base; Surface nodes in g_surfaces never move
std::size_t g_max_large_src = 0;
// Before either walk, a count of the surfaces over each 64 KiB page: most of
// those writes are GX's dynamic-buffer write-backs and constant-buffer fills,
// nowhere near a texture, and a write none of whose pages has a surface skips
// the walks (2.2% of the command processor, 2026-09-27). The counts go in
// 4 GiB blocks, allocated when a surface first lands in one; a surface past
// the last block turns the check off.
constexpr unsigned kOccupancyShift = 16;
constexpr std::uint64_t kOccupancyBlocks = 1024;  // 4 TiB of guest addresses
std::unique_ptr<std::uint32_t[]> g_occupancy[kOccupancyBlocks];
bool g_occupancy_off = false;
std::uint64_t g_dirty_walks = 0, g_dirty_walks_skipped = 0;
void occupancy_add(const Surface& sf, std::uint32_t delta) {
    if (!sf.total_src) return;
    const std::uint64_t last = (sf.base + sf.total_src - 1) >> kOccupancyShift;
    for (std::uint64_t p = sf.base >> kOccupancyShift; p <= last; ++p) {
        if ((p >> 16) >= kOccupancyBlocks) {
            g_occupancy_off = true;
            return;
        }
        std::unique_ptr<std::uint32_t[]>& block = g_occupancy[p >> 16];
        if (!block) block = std::make_unique<std::uint32_t[]>(std::size_t{1} << 16);
        block[p & 0xffff] += delta;
    }
}
bool surface_pages(std::uint64_t va, std::uint64_t end) {
    if (g_occupancy_off) return true;
    const std::uint64_t last = (end - 1) >> kOccupancyShift;
    for (std::uint64_t p = va >> kOccupancyShift; p <= last; ++p) {
        if ((p >> 16) >= kOccupancyBlocks) return true;
        const std::unique_ptr<std::uint32_t[]>& block = g_occupancy[p >> 16];
        if (block && block[p & 0xffff]) return true;
    }
    return false;
}
void surface_written(Surface& sf) {
    sf.written_flip = hle_video_flip_count();
    sf.written_ms = now_ms();
    sf.written_seq = hle_gnm_cp_job_seq();
    sf.written_gen = 0;  // a write of unknown owner (an upload token sets its own after)
}
// Surfaces whose image is in host memory for want of video memory
// (textures_return_from_host_locked looks for them only while there are any).
std::uint64_t g_host_surfaces = 0;
bool surface_in_host(const Surface& sf) { return sf.image && !image_memory_in_vram(sf.memory); }
void note_surface_added(Surface& sf) {
    surface_written(sf);
    if (surface_in_host(sf)) ++g_host_surfaces;
    occupancy_add(sf, 1);
    if (sf.total_src <= kLargeSurfaceSrc) return;
    g_large_surfaces[sf.base] = &sf;
    g_max_large_src = std::max(g_max_large_src, sf.total_src);
}
void note_surface_erased(const Surface& sf) {
    if (sf.pending) drop_pending_locked(*sf.pending);
    if (sf.repl && sf.image) texture_mods::note_made(*sf.repl, sf.memory.size, sf.repl_game_bytes, false);
    if (surface_in_host(sf) && g_host_surfaces) --g_host_surfaces;
    occupancy_add(sf, ~0u);
    g_large_surfaces.erase(sf.base);
}

// The stale-read check. A drawn render target or a surface a shader or copy
// token wrote (gpu_written) holds bits the guest memory underneath does not -
// nothing is written back (surface_queue_writeback). A surface uploaded from
// that memory therefore reads what was there before the GPU wrote it: another
// view of a mip chain or layer the GPU built, memory a target was drawn into
// and then read as a texture at another address or format. Each such upload is
// counted, the first ones logged, and every one goes into the F12 history -
// the pattern behind the blood layers' noise and, likely, the new-character
// cutscenes' magenta. BBHOST_STALE_LOG=N logs N (default 40).
std::atomic<std::uint64_t> g_stale_over_rt{0}, g_stale_over_surface{0};
const int g_stale_log = [] {
    const char* e = std::getenv("BBHOST_STALE_LOG");
    return e && *e ? std::atoi(e) : 40;
}();
std::atomic<int> g_stale_logged{0};

std::atomic<std::uint64_t> g_stale_newer{0};  // uploads over a GPU writer's memory that hold newer bytes than it wrote: not stale
// Whether an upload over memory a GPU writer (a drawn target, a GPU-written texture) holds bits for reads bytes put
// there after that writer's - not a stale read. The writer's GX resource gone (freed before this upload): the texture
// on no GX resource (whatever owns the memory now wrote it after the free) or a GX resource made later than the
// writer's, with data or mapped since. The writer's resource live: the texture's own resource not reaching into it
// (our size of the writer overshoots its allocation). A GX texture made without data, or a writer of no known resource
// (writer_gen 0), is always counted: such an upload reads the memory as the writer left it.
bool stale_newer(std::uint64_t lo, std::uint64_t writer_base, std::uint64_t writer_gen, std::uint64_t writer_flip = 0) {
    if (!writer_gen) return false;
    GxResourceInfo mine, writer;
    const bool gx = gx_resource_at(lo, 1, &mine);  // the resource the texture starts in (its layout can reach past it)
    if (gx && !mine.initial_data && !mine.write_seq) return false;
    const bool live = gx_resource_at(writer_base, 1, &writer) && writer.gen == writer_gen;
    if (!live) return !gx || writer_gen < mine.gen;
    // A GPU write from before the texture's resource was made (writer_flip, a GPU-written texture's last write): its
    // bytes were an allocation's that the resource replaced - a heap laid out again, as YEBIS's is at every load.
    if (gx && writer_flip && mine.created_flip > writer_flip) return true;
    return gx && (mine.memory + mine.bytes <= writer.memory || writer.memory + writer.bytes <= mine.memory);
}
// The texture's class and the writer's resource, for the STALE? lines.
std::string stale_classes(std::uint64_t lo, std::uint64_t writer_base, std::uint64_t writer_gen) {
    GxResourceInfo mine, writer;
    const bool gx = gx_resource_at(lo, 1, &mine);
    const bool live = writer_gen && gx_resource_at(writer_base, 1, &writer) && writer.gen == writer_gen;
    char buf[256];
    std::snprintf(buf, sizeof buf, "the texture %s, generation %llu made at flip %llu; the writer's resource generation %llu, %s",
                  !gx ? "on no GX resource" : mine.initial_data ? "made with data" : mine.write_seq ? "made without data, mapped since" : "made without data",
                  static_cast<unsigned long long>(gx ? mine.gen : 0), static_cast<unsigned long long>(gx ? mine.created_flip : 0),
                  static_cast<unsigned long long>(writer_gen), live ? "live" : "gone or none");
    return buf;
}
void check_stale_upload(const Surface& sf) {
    if (!sf.total_src) return;
    const std::uint64_t lo = sf.base, hi = sf.base + sf.total_src;
    if (const RtImage* r = rt_overlapping_locked(lo, sf.total_src)) {
        if (stale_newer(lo, r->base, r->gx_gen)) {
            g_stale_newer.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        g_stale_over_rt.fetch_add(1, std::memory_order_relaxed);
        tex_event(lo, sf.total_src, "STALE? upload 0x%llx %ux%u vkformat %d from memory render target 0x%llx %ux%u format %d holds (drawn, never written back)",
                  static_cast<unsigned long long>(lo), sf.width, sf.height, static_cast<int>(sf.format), static_cast<unsigned long long>(r->base),
                  r->width, r->height, static_cast<int>(r->format));
        if (g_stale_logged.fetch_add(1, std::memory_order_relaxed) < g_stale_log) {
            host_log("texture: STALE? 0x%llx %ux%u vkformat %d uploaded from memory render target 0x%llx %ux%u format %d was drawn into (flip %llu; %s)",
                     static_cast<unsigned long long>(lo), sf.width, sf.height, static_cast<int>(sf.format), static_cast<unsigned long long>(r->base),
                     r->width, r->height, static_cast<int>(r->format), static_cast<unsigned long long>(hle_video_flip_count()),
                     stale_classes(lo, r->base, r->gx_gen).c_str());
        }
        return;
    }
    const Surface* owner = nullptr;
    auto consider = [&](const Surface& o) {
        if (&o == &sf || owner || !o.gpu_written || o.failed || !o.total_src) return;
        if (o.base < hi && o.base + o.total_src > lo) owner = &o;
    };
    for (auto it = g_surfaces.lower_bound(hi); it != g_surfaces.begin() && !owner;) {
        --it;
        if (it->first + kLargeSurfaceSrc <= lo) break;
        consider(it->second);
    }
    for (auto it = g_large_surfaces.lower_bound(hi); it != g_large_surfaces.begin() && !owner;) {
        --it;
        if (it->first + g_max_large_src <= lo) break;
        consider(*it->second);
    }
    if (!owner) return;
    const std::uint64_t owner_base = owner->gx_memory ? owner->gx_memory : owner->base;
    if (stale_newer(lo, owner_base, owner->gx_registered ? owner->gx_gen : 0, owner->written_flip)) {
        g_stale_newer.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_stale_over_surface.fetch_add(1, std::memory_order_relaxed);
    tex_event(lo, sf.total_src, "STALE? upload 0x%llx %ux%u vkformat %d from memory GPU-written texture 0x%llx %ux%u vkformat %d holds",
              static_cast<unsigned long long>(lo), sf.width, sf.height, static_cast<int>(sf.format), static_cast<unsigned long long>(owner->base),
              owner->width, owner->height, static_cast<int>(owner->format));
    if (g_stale_logged.fetch_add(1, std::memory_order_relaxed) < g_stale_log) {
        // Where the writer's bytes fall in this texture's layout: the level and its range, and the two layouts.
        int lvl = -1;
        for (std::size_t l = 0; l < sf.levels.size(); ++l) {
            const std::size_t a = sf.levels[l].src_off, b = a + sf.levels[l].src_slice_bytes * std::max<std::uint32_t>(1, sf.slices);
            if (owner->base >= lo + a && owner->base < lo + b) lvl = static_cast<int>(l);
        }
        host_log("texture: STALE? 0x%llx %ux%u vkformat %d uploaded from memory GPU-written texture 0x%llx %ux%u vkformat %d holds (flip %llu; %s; "
                 "the texture: tiling %u, %zu levels, pitch %u, %zu bytes, the writer's first byte in its level %d; the writer: tiling %u, "
                 "%zu levels, %zu bytes, written at flip %llu (this texture's last write flip %llu, GPU-written %d); its resource [0x%llx, +0x%llx))",
                 static_cast<unsigned long long>(lo), sf.width, sf.height, static_cast<int>(sf.format), static_cast<unsigned long long>(owner->base),
                 owner->width, owner->height, static_cast<int>(owner->format), static_cast<unsigned long long>(hle_video_flip_count()),
                 stale_classes(lo, owner_base, owner->gx_registered ? owner->gx_gen : 0).c_str(), sf.tiling, sf.levels.size(), sf.pitch_e,
                 sf.total_src, lvl, owner->tiling, owner->levels.size(), owner->total_src, static_cast<unsigned long long>(owner->written_flip),
                 static_cast<unsigned long long>(sf.written_flip), sf.gpu_written ? 1 : 0, static_cast<unsigned long long>(owner->gx_memory),
                 static_cast<unsigned long long>(owner->gx_bytes));
    }
}


// Whether an image of this (UNORM) format may be viewed as sRGB later, so it
// is created mutable whichever view asks first.
bool has_srgb_sibling(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC7_UNORM_BLOCK:
        return true;
    default: return false;
    }
}
// ---- Replacements from the mods folder (engine/texture_mods.h) ----
// A replacement file's DXGI format as the image's: UNORM where it has an sRGB form, which a view takes as the T# asks.
VkFormat repl_vk_format(std::uint32_t dxgi) {
    switch (dxgi) {
    case 70: case 71: case 72: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case 73: case 74: case 75: return VK_FORMAT_BC2_UNORM_BLOCK;
    case 76: case 77: case 78: return VK_FORMAT_BC3_UNORM_BLOCK;
    case 79: case 80: return VK_FORMAT_BC4_UNORM_BLOCK;
    case 81: return VK_FORMAT_BC4_SNORM_BLOCK;
    case 82: case 83: return VK_FORMAT_BC5_UNORM_BLOCK;
    case 84: return VK_FORMAT_BC5_SNORM_BLOCK;
    case 94: case 95: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case 96: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case 97: case 98: case 99: return VK_FORMAT_BC7_UNORM_BLOCK;
    case 28: case 29: return VK_FORMAT_R8G8B8A8_UNORM;
    case 87: case 91: return VK_FORMAT_B8G8R8A8_UNORM;
    default: return VK_FORMAT_UNDEFINED;
    }
}
std::atomic<std::uint64_t> g_repl_made{0}, g_repl_refused{0}, g_repl_dropped{0};
// The file replacing the texture the game made at `base` (by its TPF entry's name), for an image of T# type `type`; null
// when none, or when it is not a texture a file may replace: not made with data from a TPF, one the GPU writes (a
// target, depth or unordered-access view), of another kind than the file (a cube, an array, a 2D texture), or in a
// format the GPU cannot sample (each logged once a file; `refused`: its id).
std::shared_ptr<const texture_mods::Source> replacement_for_locked(std::uint64_t base, std::size_t bytes, std::uint32_t type,
                                                                   std::uint32_t game_layers, std::uint32_t* refused) {
    GxResourceInfo r;
    if (!gx_resource_at(base, std::max<std::size_t>(bytes, 1), &r) || r.memory != base || !r.initial_data || !r.name) return nullptr;
    std::shared_ptr<const texture_mods::Source> src = texture_mods::source_for(r.name);
    if (!src || src->failed.load(std::memory_order_relaxed)) return nullptr;
    const gpu::dds::Info& i = src->info;
    const char* why = nullptr;
    if (r.bind & 0xe0) {
        why = "the GPU writes that texture (a target, depth or unordered-access view)";
    } else if (type != 9 && type != 11 && type != 13) {
        why = "the game's is not a 2D texture, an array of them or a cube";
    } else if (type == 11 ? !i.cube || i.layers != game_layers : (i.cube || (type == 9 && i.layers != 1))) {
        why = "the file is another kind of texture than the game's (a cube, an array or a 2D texture, or another number of cubes)";
    } else {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g.phys, repl_vk_format(i.dxgi), &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((fp.optimalTilingFeatures & need) != need) why = "its format is one this GPU cannot sample";
    }
    if (why) {
        static std::set<std::uint32_t> told;  // under g.mu
        if (told.size() < 256 && told.insert(src->id).second)
            host_log("texture mods: %s not used for %s: %s", src->shown.c_str(), texture_name_text(r.name).c_str(), why);
        g_repl_refused.fetch_add(1, std::memory_order_relaxed);
        *refused = src->id;
        return nullptr;
    }
    // The first few by name: what a player putting a pack together looks for.
    static std::uint32_t logged = 0;  // under g.mu
    if (logged < 32 && ++logged)
        host_log("texture mods: %s replaces %s (DXGI %u, %ux%u, %u levels)%s", src->shown.c_str(), texture_name_text(r.name).c_str(),
                 i.dxgi, i.width, i.height, i.levels, logged == 32 ? "; the rest not named" : "");
    return src;
}
std::unordered_map<std::uint64_t, VkSampler> g_samplers;  // by S# hash
// Sampled views of render targets: base -> (swizzle, view type, layer range) -> view.
std::map<std::uint64_t, std::map<std::uint64_t, VkImageView>> g_rt_views;
std::uint64_t g_view_epoch = 1;
// How every sampled view and sampler handed to a draw was created, so a draw
// capture records what was bound rather than re-deriving it from the T#/S#.
std::unordered_map<VkImageView, ViewRecord> g_view_records;
std::unordered_map<VkSampler, VkSamplerCreateInfo> g_sampler_records;

void note_view(VkImageView view, VkImage image, VkImageCreateInfo image_info, VkImageViewCreateInfo view_info,
               std::uint64_t base, bool render_target) {
    image_info.pNext = nullptr;
    image_info.queueFamilyIndexCount = 0;
    image_info.pQueueFamilyIndices = nullptr;
    view_info.pNext = nullptr;
    g_view_records[view] = ViewRecord{image, image_info, view_info, base, render_target};
}

VkImageViewType view_type(std::uint32_t type, bool& arrayed, bool& cube) {
    arrayed = false;
    cube = false;
    switch (type) {
    case 8: return VK_IMAGE_VIEW_TYPE_1D;
    case 9: return VK_IMAGE_VIEW_TYPE_2D;
    case 10: return VK_IMAGE_VIEW_TYPE_3D;
    // A cube T# is six faces per cube, sampled by face id as array layers
    // (translate.cpp image_for); a Vulkan cube view would take a direction.
    case 11: cube = true; arrayed = true; return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case 12: arrayed = true; return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case 13: arrayed = true; return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

}  // namespace
// (In BBHOST_TEX_DETILE=gpu's mode an upload is untiled by the GPU from its import, a read nothing notes: no copy is made
// on the command processor under it.)
bool tex_write_wait_on() { return g_tex_write_wait && detile_on_cpu(); }

std::uint32_t tsharp_dim(std::uint32_t type, bool& arrayed) {
    bool cube;
    const VkImageViewType vt = view_type(type, arrayed, cube);
    if (cube) {  // tells the translator the T# is a cube; it binds a 2D array of faces
        arrayed = false;
        return 3;
    }
    switch (vt) {
    case VK_IMAGE_VIEW_TYPE_1D: case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return 0;
    case VK_IMAGE_VIEW_TYPE_3D: return 2;
    default: return 1;
    }
}

std::uint32_t tsharp_kind(const std::uint32_t* w) {
    switch (image_format((w[1] >> 20) & 0x3f, (w[1] >> 26) & 0xf).format) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
        return 1;
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
        return 2;
    default:
        return 0;
    }
}

bool tsharp_sample_as_2d(std::uint32_t type, std::uint32_t base_array, std::uint32_t last_array,
                         bool shader_arrayed) {
    // shadPS4 Image::GetViewType(is_array): Color2DArray + !DA → Color2D.
    // ImageType: 9 Color2D, 13 Color2DArray, 14 Color2DMsaa, 15 Color2DMsaaArray.
    if (type == 9 || type == 14 || type == 15) return true;
    if (type != 13) return false;
    if (!shader_arrayed) return true;
    return last_array <= base_array;
}

// Sampled view of a render target (colour or depth) for aliasing.
// `first_layer` / `layer_count` pick the slices of a layered target; `arrayed`
// makes a 2D-array view (a cube's faces, an array T#).
//
// A T# with an integer format reads the target's bytes as integers, and the
// view is in that format: the characters' blood is copied from a UNORM
// target into its sRGB texture by a shader that loads and stores through
// R8G8B8A8_UINT T#s, a byte-for-byte copy. Through the target's own UNORM
// view the load returned 67/255 as a float, whose bits the integer store
// clamped to 255 - every bloodied texel came out full red and blue.
VkImageView rt_copied_view(RtImage& rt, const std::uint32_t* w, std::uint32_t width, std::uint32_t height);  // below
std::atomic<std::uint64_t> g_rt_unlisted_reads{0};

VkImageView render_target_view(RtImage& r, const std::uint32_t* tsharp, std::uint32_t first_layer, std::uint32_t layer_count,
                               bool arrayed, std::uint32_t level_count = 1) {
    if (r.view_clear) view_clear_apply_locked(r, kVcwTexture);  // about to be sampled: a clear owed to it goes first (render.cpp lazy clears)
    first_layer = std::min(first_layer, r.layers - 1);
    layer_count = std::max(1u, std::min(layer_count, r.layers - first_layer));
    VkFormat format = r.format;
    if (!r.depth && r.mutable_format && tsharp_kind(tsharp) != 0) {
        const VkFormat as = image_format((tsharp[1] >> 20) & 0x3f, (tsharp[1] >> 26) & 0xf).format;
        if (format_bytes_per_pixel(as) == format_bytes_per_pixel(r.format)) format = as;
        if (r.format_listed && format != r.format) {
            // Outside the formats the target was made for (its compression
            // would be read wrongly): a copy of it, in an image of its own.
            VkFormat listed[5];
            const std::uint32_t n = rt_view_formats(r.format, listed);
            bool in = false;
            for (std::uint32_t i = 0; i < n; ++i) in |= listed[i] == format;
            if (!in) {
                g_rt_unlisted_reads.fetch_add(1, std::memory_order_relaxed);
                static std::atomic<int> logs{0};
                if (logs.fetch_add(1) < 16) {
                    host_log("texture: render target 0x%llx (format %d %ux%u) read as format %d, outside its view list: through a copy",
                             static_cast<unsigned long long>(r.base), static_cast<int>(r.format), r.width, r.height, static_cast<int>(format));
                }
                if (r.layers == 1 && first_layer == 0 && !arrayed) {
                    if (VkImageView v = rt_copied_view(r, tsharp, r.width, r.height)) return v;
                }
            }
        }
    }
    const std::uint64_t key = (tsharp[3] & 0xfff) | (static_cast<std::uint64_t>(first_layer) << 12) |
                              (static_cast<std::uint64_t>(layer_count) << 24) | (static_cast<std::uint64_t>(level_count - 1) << 36) |
                              (arrayed ? 1ull << 40 : 0) | (static_cast<std::uint64_t>(format) << 41);
    auto& views = g_rt_views[r.base];
    if (auto it = views.find(key); it != views.end()) return it->second;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = r.image;
    vci.viewType = arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    // BGRA by the view's format: an R8G8B8A8_UINT view of a BGRA target
    // presents memory byte 0 as .r, which is what DST_SEL names.
    // A Native+ chain target (RGBA16F) holds its channels as the game's 8-bit image of it would
    // present them: DST_SEL names memory components in that image's order (RtImage::guest).
    const VkFormat order = r.guest != VK_FORMAT_UNDEFINED && format == r.format ? r.guest : format;
    const bool bgra = order == VK_FORMAT_B8G8R8A8_UNORM || order == VK_FORMAT_B8G8R8A8_SRGB || order == VK_FORMAT_B8G8R8A8_UINT ||
                      order == VK_FORMAT_B8G8R8A8_SNORM;
    auto sel = [&](std::uint32_t v) {
        // DST_SEL names a memory component; a BGRA image already presents
        // memory byte 0 as .b and byte 2 as .r.
        if (bgra && v == 4) v = 6;
        else if (bgra && v == 6) v = 4;
        return swizzle(v);
    };
    vci.components = {sel(tsharp[3] & 7), sel((tsharp[3] >> 3) & 7), sel((tsharp[3] >> 6) & 7), sel((tsharp[3] >> 9) & 7)};
    vci.subresourceRange = {static_cast<VkImageAspectFlags>(r.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0,
                            level_count, first_layer, layer_count};
    if (r.depth) vci.components = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE};
    VkImageViewUsageCreateInfo narrowed{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    if (!r.depth) narrow_sampled_view_usage(vci, narrowed);
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(g.device, &vci, nullptr, &view) != VK_SUCCESS) return VK_NULL_HANDLE;
    views[key] = view;
    if (r.managed_layout) note_managed_view(view, r.base);  // its descriptors name the read-only layout (render.cpp)
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = r.format;
    ici.extent = {r.width, r.height, 1};
    ici.mipLevels = level_count;
    ici.arrayLayers = r.layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (r.depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    note_view(view, r.image, ici, vci, r.base, true);
    return view;
}

// The write watch's side of refresh_surface_locked (core/write_watch.h).
constexpr std::uint32_t kWatchPagesPerSecond = 2048;  // ~2k faults, a few ms of a thread
constexpr std::uint64_t kWatchPauseMs = 3000;
std::atomic<std::uint64_t> g_watch_uploads{0}, g_watch_sooner_ms{0}, g_watch_missed{0}, g_watch_paused{0};

// The census: what explains each upload. A surface's memory belongs
// to a GX resource (engine/gx_resources.h) or not; a re-upload is explained
// when GX wrote the resource since the last upload (a creation with initial
// data, a Map), when the command processor did (a fill or copy dispatch, the
// dirty mark), or by nothing the hooks saw - the writers the content hashes
// exist for. Zero unexplained over a walk is what lets the hashes go for
// registered resources.
std::atomic<std::uint64_t> g_census_new_registered{0}, g_census_new_registered_nodata{0}, g_census_new_unregistered{0};
std::atomic<std::uint64_t> g_census_gx{0}, g_census_cp{0}, g_census_unexplained{0}, g_census_unregistered{0};
// Unexplained re-uploads of registered surfaces by what noticed them: the
// write watch, or a hash (sampled, or the whole-surface one) - the hashes'
// catches are what removing them for registered surfaces would lose.
std::atomic<std::uint64_t> g_census_unexplained_watch{0}, g_census_unexplained_hash{0}, g_census_unexplained_exact{0};
// Re-uploads asked for because the memory was unmapped (the watch reports a
// forgotten page as written): not a write, and the upload cannot read it.
std::atomic<std::uint64_t> g_census_unmapped{0};

void census_upload(Surface& sf, const char* why) {
    if (why && !hle_kernel_va_mapped(sf.base, sf.total_src)) {
        g_census_unmapped.fetch_add(1, std::memory_order_relaxed);
        sf.gx_seq = 0;
        sf.gx_registered = false;
        sf.gx_gen = 0;
        sf.gx_type = 0;
        sf.cp_dirty = false;
        return;
    }
    GxResourceInfo r;
    const bool registered = gx_resource_at(sf.base, sf.total_src, &r);
    if (!why) {
        if (!registered) g_census_new_unregistered.fetch_add(1, std::memory_order_relaxed);
        else if (r.initial_data) g_census_new_registered.fetch_add(1, std::memory_order_relaxed);
        else g_census_new_registered_nodata.fetch_add(1, std::memory_order_relaxed);
    } else if (!registered) {
        g_census_unregistered.fetch_add(1, std::memory_order_relaxed);
    } else if (r.write_seq > sf.gx_seq) {
        g_census_gx.fetch_add(1, std::memory_order_relaxed);
    } else if (sf.cp_dirty) {
        g_census_cp.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (why[0] == 'w') g_census_unexplained_watch.fetch_add(1, std::memory_order_relaxed);
        else if (why[0] == 'c') g_census_unexplained_hash.fetch_add(1, std::memory_order_relaxed);
        else g_census_unexplained_exact.fetch_add(1, std::memory_order_relaxed);
        if (g_census_unexplained.fetch_add(1, std::memory_order_relaxed) < 12) {
            // The guest addresses among the recorded frames (host ones are the
            // HLE memcpy and its thunk), as Binary Ninja shows them.
            std::uint64_t pcs[24];
            const int n = write_watch_recent_faults(sf.base, sf.total_src, pcs, 24);
            std::string who;
            for (int i = 0; i < n; ++i) {
                if (pcs[i] > 0x100000000000ull) continue;
                const std::uint64_t bn = gx_guest_to_bn(pcs[i]);
                if (bn < 0x400000 || bn > 0x6000000) continue;
                char buf[32];
                std::snprintf(buf, sizeof(buf), " 0x%llx", static_cast<unsigned long long>(bn));
                who += buf;
            }
            std::uint64_t first = 0, last = 0;
            const int faults = write_watch_recent_fault_span(sf.base, sf.total_src, &first, &last);
            const std::uint64_t now_seq = write_watch_fault_seq();
            host_log("texture: census: 0x%llx %ux%u (%zu KiB) re-uploaded (%s) at flip %llu with no GX write seen: resource id %u type %u "
                     "usage %u [0x%llx, +0x%x) created at flip %llu%s; writers%s (%d faults in the ring, %llu to %llu faults ago; last upload %u)",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.total_src / 1024, why,
                     static_cast<unsigned long long>(hle_video_flip_count()), r.id, r.type, r.usage, static_cast<unsigned long long>(r.memory),
                     r.bytes, static_cast<unsigned long long>(r.created_flip), r.initial_data ? ", with data" : "", who.empty() ? " unknown" : who.c_str(),
                     faults, static_cast<unsigned long long>(faults ? now_seq - last : 0), static_cast<unsigned long long>(faults ? now_seq - first : 0),
                     sf.uploads);
        }
    }
    sf.gx_seq = registered ? r.write_seq : 0;
    sf.gx_registered = registered;
    sf.gx_gen = registered ? r.gen : 0;
    sf.gx_type = registered ? r.type : 0;
    sf.gx_memory = registered ? r.memory : 0;
    sf.gx_bytes = registered ? r.bytes : 0;
    sf.cp_dirty = false;
}

thread_local constinit const char* t_resolve_kind = nullptr;

// BBHOST_RES_IDENTITY=0: images are kept and retired by guest address
// alone, as before (the resource's generation is still recorded).
bool res_identity_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_RES_IDENTITY");
        return !(e && e[0] == '0');
    }();
    return on;
}

// The content checks refresh_surface_locked makes, by the kind of surface:
// on a GX resource [0] the 1-in-64 check of a watched one, [1] shader- or
// copy-written, [2] written by the command processor since its upload, [3]
// not watched; on none [4] shader-written, [5] watched, [6] not watched.
std::atomic<std::uint64_t> g_hash_class_n[7] = {}, g_hash_class_us[7] = {};

// BBHOST_TEX_WATCH_VERIFY=1: before a re-upload the write watch asked for,
// whether the surface's memory really changed since its last upload - its
// whole-surface hash against the one taken then - by [registered][changed].
// A watch reads a page as written when anything stamped it: a fault, a
// release before a copy (the game's memcpy, a read(2)) or a remap, over the
// page whatever part of it the copy wrote.
const bool g_watch_verify = watch_verify_on();
std::atomic<std::uint64_t> g_watch_verify_n[2][2] = {};

// New surfaces on no GX resource, by why and by what resolved them first
// (t_resolve_kind), with their bytes; the first ones logged. Under g.mu.
struct UnregCount {
    std::uint64_t n = 0, bytes = 0;
};
std::map<std::pair<std::string, std::string>, UnregCount> g_unreg_new;
int g_unreg_logged = 0;
const char* unregistered_why(const Surface& sf, GxResourceInfo* r) {
    if (!gx_resource_overlapping(sf.base, std::max<std::size_t>(sf.total_src, 1), r)) return "no GX resource";
    if (r->type == 1) return "in a GX buffer";
    if (r->memory <= sf.base && sf.base < r->memory + r->bytes) return "past its texture's end";
    return "across resources";
}
void census_unregistered_new(const Surface& sf, std::uint32_t dfmt, std::uint32_t nfmt) {
    GxResourceInfo r;
    const char* why = unregistered_why(sf, &r);
    const char* kind = t_force_async ? "made ahead" : t_resolve_kind ? t_resolve_kind : "other";
    UnregCount& c = g_unreg_new[{why, kind}];
    ++c.n;
    c.bytes += sf.total_src;
    if (g_unreg_logged++ < 40) {
        host_log("texture: census: new surface 0x%llx %ux%u x%u dfmt %u nfmt %u type %u tiling %u (%zu KiB) on no GX resource: %s, first resolved by "
                 "%s%s (resource id %u type %u [0x%llx, +0x%x)) at flip %llu",
                 static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.slices, dfmt, nfmt, sf.type, sf.tiling, sf.total_src / 1024,
                 why, kind, std::strcmp(why, "no GX resource") ? "" : " -", r.id, r.type, static_cast<unsigned long long>(r.memory), r.bytes,
                 static_cast<unsigned long long>(hle_video_flip_count()));
    }
}

// A surface on a registered GX resource that is watched
// is not hashed. Over two soaks every change to one was noticed by the write
// watch (93 and 186) or explained by a GX creation over the same memory, and
// the sampled and whole-surface hashes caught none - they cost 2.6 s of
// command-processor time a walk for the surfaces they were hashing. One in
// 64 refreshes of such a surface still hashes it, as the check that this
// stays true (g_census_check_hashed / g_census_check_missed).
// BBHOST_TEX_HASH_REGISTERED=1 hashes them all again.
const bool g_hash_registered = [] {
    const char* e = std::getenv("BBHOST_TEX_HASH_REGISTERED");
    return e && e[0] == '1';
}();
std::atomic<std::uint64_t> g_census_hash_skipped{0}, g_census_check_hashed{0}, g_census_check_missed{0}, g_census_hash_skipped_written{0},
    g_cp_dirty_settled{0};
// Refreshes of a texture known by identity with no hashes skipped without a check, and those the command processor
// wrote since (cp_dirty), uploaded again with no hash to compare.
std::atomic<std::uint64_t> g_census_hash_skipped_identity{0}, g_unhashed_cp_uploads{0}, g_copied_in_marks{0};
std::atomic<std::uint64_t> g_ahead_used{0}, g_ahead_replaced{0}, g_ahead_bind_before_prep{0};

// Textures a bind made itself - on the binding thread, the command processor's
// side - rather than finding one made ahead (the exit report): those held back
// from ahead creation (the reserve or the caches' budget), those evicted or
// drained since they were made, and the rest (no GX resource made them, or
// made ahead was off). What a cache's budget costs shows here: each is an
// image made and an upload queued where a bind would have found one ready.
// Under the renderer's lock; the reasons map is bounded (cleared when full,
// its later binds then counted with the rest).
namespace {
enum BindReason : std::uint8_t { kBindHeld = 1, kBindGone = 2 };
std::unordered_map<std::uint64_t, std::uint8_t> g_bind_reason;
std::uint64_t g_bind_made = 0, g_bind_made_bytes = 0, g_bind_made_held = 0, g_bind_made_gone = 0, g_bind_reason_cleared = 0;
void note_bind_reason_locked(std::uint64_t base, std::uint8_t why) {
    if (g_bind_reason.size() >= (1u << 18)) {
        g_bind_reason.clear();
        ++g_bind_reason_cleared;
    }
    g_bind_reason[base] = why;
}
}  // namespace

// Keeps a surface in step with the guest memory behind it. Split out of
// texture_view() so a memo hit runs it too: it is the one part of resolving a
// T# that is not a function of the descriptor.
// BBHOST_REFRESH_ONCE=0: check a surface on every bind, as before. The check
// (write-watch pages, then a content hash when due) is per texture per draw,
// and a streaming surface marked hot is hashed on every one of them: a
// texture bound thirty times in a frame was hashed thirty times. Once per
// command buffer catches the same CPU writes, a few milliseconds later at
// most, and CP writes still land at once through the dirty mark.
const bool g_refresh_once = [] {
    const char* e = std::getenv("BBHOST_REFRESH_ONCE");
    return !e || e[0] != '0';
}();

// The clock Surface::used_ms is stamped from at a bind the view memos
// answer: read once a submission (textures_before_submit), so a bind pays a
// store, not a clock read.
std::uint64_t g_coarse_ms = 0;

void drain_gx_writes_locked();
std::atomic<bool>& gx_writes_pending();
// BBHOST_RUN_COMMIT: GX's texture notices drained at a run's fork, as the next
// refresh in order would drain them: a surface GX mapped since its refresh in
// this recording is refreshed again in order (its part's draw stops there),
// not taken as fresh by a part, which drains nothing.
void textures_drain_gx_writes_locked() {
    if (gx_writes_pending().load(std::memory_order_acquire)) drain_gx_writes_locked();
}
void refresh_surface_locked(Surface& sf) {
    // Stage 4b.1b's list mode: a surface bound other than by its view's id is
    // refreshed in order (the splice asks only views by id).
    if (t_run_draw && t_run_draw->list) {
        run_part_stop(kRunStopRefresh);
        return;
    }
    // A made-ahead upload still to be recorded (BBHOST_GXVK_AHEAD_DEFER) is
    // recorded before the image is used, in order: a run part's draw stops
    // there, as at a refresh's own upload (a local stop - only draws that
    // sample the image read what it records, and they stop there too).
    if (sf.pending) {
        if (run_part_stop(kRunStopRefresh)) {
            ahead_defer::g_part_stops.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        record_pending_locked(sf, t_force_async ? ahead_defer::kAtAhead : ahead_defer::kAtBind);
    }
    // A run part's draw (BBHOST_RUN_COMMIT): the notices were drained at its
    // fork (textures_drain_gx_writes_locked), and a surface not refreshed in
    // this recording yet is refreshed in order - its upload lands before the
    // draw's packet.
    const bool part = run_part();
    if (!part && gx_writes_pending().load(std::memory_order_acquire)) drain_gx_writes_locked();
    if (g_refresh_once) {
        const std::uint64_t stamp = g.record_serial + 1;  // 0 stays "never"
        if (sf.refreshed_serial == stamp) {
            img_census::refreshed(img_census::kRefStamp);
            return;
        }
        if (run_part_stop(kRunStopRefresh)) return;
        sf.refreshed_serial = stamp;
    } else if (run_part_stop(kRunStopRefresh)) {
        return;
    }
    sf.used_ms = g_coarse_ms;
    // A replacement from the mods folder: the file feeds it, not the memory - nothing written there is uploaded (a new
    // texture over that memory is a new resource, and makes a surface of its own).
    if (sf.repl) {
        sf.gx_dirty = false;
        return;
    }
    if (sf.gx_dirty) {
        sf.gx_dirty = false;
        img_census::refreshed(img_census::kRefGxDirty);
        census_upload(sf, "GX write");  // a Map, or a copy into its memory (mark_surfaces_dirty_locked)
        upload_surface(sf, VK_IMAGE_ASPECT_COLOR_BIT, false);
        return;
    }
    // A write the watch saw: upload now, whatever the hash schedule below
    // says. That schedule backs off to 2 s for a surface that sits still, so
    // a glyph drawn into a menu atlas that had been idle took up to that long
    // to appear.
    if (sf.watched && !sf.gpu_written) {
        if (const std::uint32_t pages = write_watch_dirty(sf.base, sf.total_src, sf.watch)) {
            const std::uint64_t now = now_ms();
            if (now - sf.watch_window_ms >= 1000) {
                sf.watch_window_ms = now;
                sf.watch_window_pages = 0;
            }
            sf.watch_window_pages += pages;
            if (sf.watch_window_pages > kWatchPagesPerSecond) {
                sf.watch_pause_until_ms = now + kWatchPauseMs;
                g_watch_paused.fetch_add(1, std::memory_order_relaxed);
                static std::atomic<int> logs{0};
                if (logs.fetch_add(1) < 6) {
                    host_log("texture: 0x%llx %ux%u is rewritten too often to watch (%u pages in a second); "
                             "hashing it instead for %llu ms",
                             static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.watch_window_pages,
                             static_cast<unsigned long long>(kWatchPauseMs));
                }
            }
            // When the hashes would next have looked, for the report.
            const std::uint64_t due =
                sf.hot ? 0u : std::min<std::uint32_t>(2000u, 200u << std::min<std::uint32_t>(sf.unchanged / 10, 4u));
            const std::uint64_t waited = now - sf.checked_at_ms;
            const std::uint64_t sooner = due > waited ? due - waited : 0;
            g_watch_sooner_ms.fetch_add(sooner, std::memory_order_relaxed);
            g_watch_uploads.fetch_add(1, std::memory_order_relaxed);
            if (g_watch_verify && hle_kernel_va_mapped(sf.base, sf.total_src)) {
                settle_prep(sf, prep_census::kSettleWatchVerify);
                const bool changed = content_hash_of(sf.base, sf.total_src, true) != sf.exact_hash;
                g_watch_verify_n[sf.gx_registered ? 1 : 0][changed ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
            }
            img_census::refreshed(img_census::kRefWatchUpload);
            census_upload(sf, "write watch");
            upload_surface(sf, VK_IMAGE_ASPECT_COLOR_BIT, false);
            sf.unchanged = 0;
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 12) {
                host_log("texture: 0x%llx %ux%u written (%u pages) - uploaded on this bind, %llu ms before a hash "
                         "was due (upload %u)",
                         static_cast<unsigned long long>(sf.base), sf.width, sf.height, pages,
                         static_cast<unsigned long long>(sooner), sf.uploads);
            }
            return;
        }
    }
    // A watched surface's CPU writes arrive through the watch, at once; the
    // hashes are its backstop for writes the watch cannot see (the command
    // processor's, other mappings'), so being hot - recently written - does
    // not put it on the every-bind cadence the way it does an unwatched one.
    // The glyph atlas is the case: written every frame in menus, watched, and
    // hashed whole on every check, ~3% of the command processor.
    const bool hot = sf.hot && !((sf.watched || by_identity(sf)) && !sf.gpu_written);
    if (now_ms() - sf.checked_at_ms <
        (hot ? 0u : std::min<std::uint32_t>(2000u, 200u << std::min<std::uint32_t>(sf.unchanged / 10, 4u)))) {
        img_census::refreshed(img_census::kRefSchedule);
        return;
    }
    bool check_only = false;
    // Not while the command processor or the GPU has written the memory
    // since the last upload (cp_dirty, from mark_surfaces_dirty_locked): the
    // write watch sees only the CPU. The opening movie's frames reach its
    // luma and chroma textures by copy tokens, and a registered chroma plane
    // skipped its checks and stayed at the zeros it was first uploaded with -
    // the whole movie green.
    // By identity, a GX resource's image that a shader, a copy or an upload
    // token wrote holds what its memory does not: nothing in the memory is a
    // change to it (a resource made there later has its own surface), and
    // hashing that memory - the surfaces a tour hashed most, 15,165 checks and
    // 3.2 s of the command processor - looked for nothing.
    if (!g_hash_registered && by_identity(sf) && sf.gpu_written && !sf.cp_dirty) {
        img_census::refreshed(img_census::kRefIdentityWritten);
        g_census_hash_skipped_written.fetch_add(1, std::memory_order_relaxed);
        sf.checked_at_ms = now_ms();
        ++sf.unchanged;
        if (sf.hot) --sf.hot;
        return;
    }
    if (!g_hash_registered && sf.gx_registered && (sf.watched || by_identity(sf)) && !sf.gpu_written && !sf.cp_dirty) {
        // Known by identity without its hashes (no_identity_hash): skipped every time, the 1-in-64 check with them.
        if (!sf.hashed || g_census_hash_skipped.fetch_add(1, std::memory_order_relaxed) % 64 != 63) {
            if (!sf.hashed) g_census_hash_skipped_identity.fetch_add(1, std::memory_order_relaxed);
            img_census::refreshed(img_census::kRefIdentitySkipped);
            sf.checked_at_ms = now_ms();
            ++sf.unchanged;
            if (sf.hot) --sf.hot;
            return;
        }
        check_only = true;
        g_census_check_hashed.fetch_add(1, std::memory_order_relaxed);
    }
    img_census::refreshed(img_census::kRefRest);
    // A surface that keeps hashing the same backs off - 200 ms, doubling
    // every ten unchanged checks, up to 2 s. Rehashing every bound texture
    // five times a second was a third of the command processor in the
    // world (~100k hashes per 300 flips); new and changing surfaces stay
    // on the short interval.
    // Streamed textures land after their first use: re-upload when the
    // guest memory changed since the last upload. Hashing every bound
    // texture is not free, so a surface that has been sitting still is only
    // checked five times a second - but one that keeps changing (a movie
    // frame, an atlas the game streams into) is checked on every bind.
    // Throttling those to 5 Hz was why cutscenes played at a few frames a
    // second while every other counter said 30.
    sf.checked_at_ms = now_ms();
    if (!hle_kernel_va_mapped(sf.base, sf.total_src)) {
        ++sf.unchanged;
        if (sf.hot) --sf.hot;
        return;
    }
    // Uploaded so recently that its prep has not finished: nothing to check
    // against yet, and waiting for it here serialized a surface rewritten
    // every frame back onto the command processor.
    if (sf.prep && !prep_done(*sf.prep)) return;
    settle_prep(sf, prep_census::kSettleRefresh);
    // The census of what is hashed: which kind of surface each check is for.
    const int hash_class = !sf.gx_registered ? (sf.gpu_written ? 4 : sf.watched ? 5 : 6)
                           : sf.gpu_written    ? 1
                           : sf.cp_dirty       ? 2
                           : !sf.watched       ? 3
                                               : 0;
    const auto t_hash = std::chrono::steady_clock::now();
    // No hash taken at its upload (known by identity, no_identity_hash): the command processor's write is uploaded.
    bool changed = !sf.hashed || content_hash_of(sf.base, sf.total_src) != sf.content_hash;
    if (!sf.hashed) g_unhashed_cp_uploads.fetch_add(1, std::memory_order_relaxed);
    // What the sampled hash cannot see: a change small enough to fall between
    // its samples (see content_hash_of). Nothing else would ever notice it, so
    // the whole surface is hashed on a slow cadence and compared against its
    // own recorded value. A miss then costs a fraction of a second rather than
    // being permanent - which is what a glyph vanishing from a menu was.
    //
    // Only surfaces the sampled hash is actually blind to (over its 256 KiB
    // whole-hash threshold) and small enough to read cheaply, at most one pass
    // per kExactMs each, under a global byte budget so a world load streaming
    // hundreds of them cannot turn this into the cost the sampling removed.
    bool exact_caught = false;
    if (!changed && g_exact_enabled && sf.total_src > kExactMaxBytes) {
        // Recorded rather than silently skipped: this is the set the fix does
        // not cover, and "it still happens in some menus" is what a growing
        // count here looks like.
        g_exact_too_big.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 6) {
            host_log("texture: 0x%llx is %zu KiB, too big for a whole-surface check; it keeps the sampled hash only",
                     static_cast<unsigned long long>(sf.base), sf.total_src / 1024);
        }
    }
    const std::uint64_t exact_every = hot ? kExactHotMs : kExactColdMs;
    bool whole_matched = !changed && sf.total_src <= kSampledAbove;  // the sampled hash read it whole
    if (!changed && g_exact_enabled && sf.total_src > kSampledAbove && sf.total_src <= kExactMaxBytes &&
        now_ms() - sf.exact_at_ms >= exact_every && exact_budget_take(sf.total_src)) {
        sf.exact_at_ms = now_ms();
        const std::uint64_t h = content_hash_of(sf.base, sf.total_src, true);
        if (h != sf.exact_hash) {
            changed = exact_caught = true;
            g_exact_catches.fetch_add(1, std::memory_order_relaxed);
        } else {
            whole_matched = true;
        }
    }
    // A GX texture's memory the command processor wrote, found whole as it
    // was uploaded once the GPU has run the submission that wrote it (its
    // copies land when that runs, not when they are recorded): in step again,
    // so it is not hashed at every check until the next write over it (the
    // 1-in-64 check takes it from here).
    if (whole_matched && sf.cp_dirty && by_identity(sf) && g.completed_submits > sf.cp_dirty_serial) {
        sf.cp_dirty = false;
        g_cp_dirty_settled.fetch_add(1, std::memory_order_relaxed);
    }
    g_hash_class_n[hash_class].fetch_add(1, std::memory_order_relaxed);
    g_hash_class_us[hash_class].fetch_add(us_since(t_hash), std::memory_order_relaxed);
    if (changed && check_only) g_census_check_missed.fetch_add(1, std::memory_order_relaxed);
    if (changed) {
        // On a watched surface this is a write that did not fault: through
        // another mapping of the same memory, or by the command processor.
        if (sf.watched) {
            g_watch_missed.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 8) {
                host_log("texture: 0x%llx %ux%u changed under its write watch - the hashes caught it",
                         static_cast<unsigned long long>(sf.base), sf.width, sf.height);
            }
        }
        census_upload(sf, exact_caught ? "whole-surface hash" : "content hash");
        upload_surface(sf, VK_IMAGE_ASPECT_COLOR_BIT, false);
        sf.hot = 30;  // about a second of frames before backing off again
        sf.unchanged = 0;
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 12) {
            host_log("texture: re-uploaded 0x%llx %ux%u after its memory changed%s (upload %u)",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height,
                     exact_caught ? " - the sampled hash had missed it" : "", sf.uploads);
        }
    } else {
        ++sf.unchanged;
        if (sf.hot) --sf.hot;
    }
}

// Returns the image view for a T#, uploading the texture when needed.
// A shader-written surface seen again through another format with the same
// block size and the same block grid keeps its pixels. The debug font is the
// case that found it: its loader stores the 17 pages of a BC1 512x512 array
// with a compute shader, through an R16G16B16A16_UINT 128x128 view of the same
// memory, and the glyph draw then samples it as BC1. The GPU image is the only
// copy of what the shader stored (surface_queue_writeback leaves guest memory
// alone), so replacing the surface by re-uploading the memory underneath
// uploaded the zeros that were there before the shader ran, and every glyph
// sampled nothing. The new image gets the old one's texels instead, block for
// block - Vulkan copies between an uncompressed and a compressed format whose
// texel size is the block size. shadPS4 handles a compressed view of an
// uncompressed image with the same block size the same way.
//
// The same holds when the new surface only has more mip levels. A shader that
// fills a mip chain one level at a time names levels 0..0, then 1..1, and so
// on: each T# asks for one more level than the surface has, so each replaced
// it. Carrying only a surface with no more levels than the old one uploaded the
// memory underneath every time instead, and every level stored before was lost
// - the characters' 512x512 blood masks came out as whatever that memory held
// before, rainbow noise on everyone a hit bloodied. Now the levels both images
// have are carried, and the ones the old image never had come from memory.
std::atomic<std::uint64_t> g_surface_carries{0};

bool carry_surface_locked(Surface& dst, const Surface& src) {
    if (!src.gpu_written || src.drop || dst.drop || src.block != 1 || src.esize != dst.esize || src.type == 10 || dst.type == 10 || src.thick ||
        dst.thick || dst.levels.empty() || src.levels.empty() || dst.info.arrayLayers > src.info.arrayLayers) {
        return false;
    }
    const std::size_t nlevels = std::min(dst.levels.size(), src.levels.size());
    for (std::size_t l = 0; l < nlevels; ++l) {
        if (src.levels[l].w_e != dst.levels[l].w_e || src.levels[l].h_e != dst.levels[l].h_e) return false;
    }
    // Levels the old image does not have: from memory first, then the rest on top.
    const bool partial = dst.levels.size() > nlevels;
    static const bool no_partial = [] { const char* e = std::getenv("BBHOST_CARRY_LEVELS"); return e && *e == '0'; }();
    if (partial && no_partial) return false;
    if (partial) {
        t_carry_upload = true;
        const bool uploaded = upload_surface(dst, VK_IMAGE_ASPECT_COLOR_BIT, true);
        t_carry_upload = false;
        if (!uploaded) return false;
    }
    begin_recording_locked();
    render_end_pass_locked();
    auto barrier = [](VkImage img, VkImageLayout from, VkAccessFlags src_access, VkAccessFlags dst_access) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = from;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                             1, &b);
    };
    barrier(src.image, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (partial) {
        barrier(dst.image, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    } else {
        barrier(dst.image, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    std::vector<VkImageCopy> regions;
    for (std::uint32_t l = 0; l < nlevels; ++l) {
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, dst.info.arrayLayers};
        r.dstSubresource = r.srcSubresource;
        // In the source's texels, which (block 1) are the destination's blocks.
        r.extent = {src.levels[l].w_e, src.levels[l].h_e, 1};
        regions.push_back(r);
    }
    vkCmdCopyImage(g_cmd(), src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                   static_cast<std::uint32_t>(regions.size()), regions.data());
    barrier(dst.image, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    // The memory underneath is what it was; only a change to it from here on
    // is a new upload. Its hashes are taken again here, so the prep the
    // partial upload queued is not waited for (BBHOST_GXVK_AHEAD_DEFER=0: it
    // was): a staging span it fills is still waited for by the submission.
    if (g_ahead_defer) {
        dst.prep.reset();
    } else {
        settle_prep(dst, prep_census::kSettleCarry);
    }
    dst.content_hash = content_hash_of(dst.base, dst.total_src);
    dst.exact_hash = content_hash_of(dst.base, dst.total_src, true);
    dst.hashed = true;
    dst.exact_at_ms = now_ms();
    dst.checked_at_ms = now_ms();
    dst.gpu_written = true;
    static_changed(dst);
    if (g_surface_carries.fetch_add(1) < 16) {
        host_log("texture: 0x%llx seen again (%ux%u x%u, block %u, %zu levels) keeps the texels a shader stored "
                 "through the old view (%ux%u, %zu levels)",
                 static_cast<unsigned long long>(dst.base), dst.width, dst.height, dst.info.arrayLayers, dst.block,
                 dst.levels.size(), src.width, src.height, src.levels.size());
    }
    return true;
}

// A T# smaller than the render target it names samples the target's top-left
// width x height, as the hardware addresses it: the game draws a smaller
// level into memory it allocated for a larger one and reads it back through a
// T# of the smaller size. The new-character cutscenes allocate the glare
// pyramid's levels at their size (a 392x331 base) and the game's own pyramid
// (314x265) reuses them: a view of the whole image stretched the rest - pixels
// left from the cutscene - over each level, the error compounded down the
// pyramid, and the frame went magenta until a reload.
// So the region is copied into an image of the T#'s size and that is sampled.
// The target is drawn again every frame and such a T# is bound a handful of
// times a frame, so the copy is made at every bind (the memos skip the view).
// BBHOST_RT_REGIONS=0: the whole image, as before.
struct RtRegion {
    RtImage img;             // not in g_rts; img.base is a key of its own for g_rt_views
    VkImage source = VK_NULL_HANDLE;  // the target image it was made for
};
std::map<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t, int>, RtRegion> g_rt_regions;
std::atomic<std::uint64_t> g_rt_region_copies{0}, g_rt_region_packets{0}, g_rt_smaller_than_tsharp{0}, g_rt_reused_as_texture{0};

void drop_rt_region(RtRegion& reg) {
    invalidate_rt_views(reg.img.base);
    defer_destroy_view(reg.img.view);
    defer_destroy_image(reg.img.image, reg.img.memory);
}

void textures_drop_rt_regions_locked(std::uint64_t base) {
    for (auto it = g_rt_regions.lower_bound(std::make_tuple(base, 0u, 0u, std::numeric_limits<int>::min()));
         it != g_rt_regions.end() && std::get<0>(it->first) == base;) {
        drop_rt_region(it->second);
        it = g_rt_regions.erase(it);
    }
}

VkImageView rt_region_view(RtImage& rt, const std::uint32_t* w, std::uint32_t width, std::uint32_t height) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_RT_REGIONS");
        return !(e && e[0] == '0');
    }();
    if (!on || rt.depth || rt.layers != 1 || width > rt.width || height > rt.height || (width == rt.width && height == rt.height)) {
        return VK_NULL_HANDLE;
    }
    return rt_copied_view(rt, w, width, height);
}

void record_region_copy(VkCommandBuffer cmd, VkImage src, VkImage dst, std::uint32_t width, std::uint32_t height, bool dst_initialised) {
    const auto barrier = [cmd](VkImage img, VkImageLayout from, VkAccessFlags src_access, VkAccessFlags dst_access) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = from;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };
    barrier(src, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(dst, dst_initialised ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = r.srcSubresource;
    r.extent = {width, height, 1};
    vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    barrier(dst, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// The target's top-left width x height copied into an image of its own, made
// at every bind, and the T#'s view of that (rt_region_view; a format the
// target's view list leaves out, render_target_view).
VkImageView rt_copied_view(RtImage& rt, const std::uint32_t* w, std::uint32_t width, std::uint32_t height) {
    if (rt.view_clear) view_clear_apply_locked(rt, kVcwTexture);
    const auto key = std::make_tuple(rt.base, width, height, static_cast<int>(rt.format));
    auto it = g_rt_regions.find(key);
    if (it != g_rt_regions.end() && it->second.source != rt.image) {
        drop_rt_region(it->second);
        g_rt_regions.erase(it);
        it = g_rt_regions.end();
    }
    if (it == g_rt_regions.end()) {
        if (g_rt_regions.size() > 256) {  // targets come and go with areas; the regions follow them out
            for (auto& [k, old] : g_rt_regions) drop_rt_region(old);
            g_rt_regions.clear();
        }
        RtRegion nr;
        nr.source = rt.image;
        nr.img.base = (rt.base ^ (0x5ull << 60)) + (static_cast<std::uint64_t>(width) << 44) + (static_cast<std::uint64_t>(height) << 32);
        nr.img.format = rt.format;
        nr.img.width = width;
        nr.img.height = height;
        nr.img.layers = 1;
        nr.img.depth = false;
        nr.img.mutable_format = rt.mutable_format;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = rt.mutable_format ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = rt.format;
        ici.extent = {width, height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(g.device, &ici, nullptr, &nr.img.image) != VK_SUCCESS) return VK_NULL_HANDLE;
        vk_name_image(nr.img.image, "target's region", rt.base, ici);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, nr.img.image, &req);
        if (!image_memory_alloc(req, nr.img.memory, true)) {
            vkDestroyImage(g.device, nr.img.image, nullptr);
            return VK_NULL_HANDLE;
        }
        vkBindImageMemory(g.device, nr.img.image, nr.img.memory.memory, nr.img.memory.offset);
        it = g_rt_regions.emplace(key, nr).first;
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 16) {
            host_log("texture: T# %ux%u over render target 0x%llx %ux%u format %d samples its top-left region (copied at every bind)", width,
                     height, static_cast<unsigned long long>(rt.base), rt.width, rt.height, static_cast<int>(rt.format));
        }
    }
    RtRegion& reg = it->second;
    if (copy_census::on()) copy_census::region_bind(rt, width, height, !reg.img.initialised);
    begin_recording_locked();
    // Into the draw's packet, started for it now, with the pass end before it:
    // recorded in place, the copy waited for the recorder to finish the draws
    // before it (~11 copies a frame on a Steam Deck at 960x600, 2.5% of its
    // command processor). BBHOST_REGION_COPY_PACKETS=0: in place.
    static const bool packets = [] {
        const char* e = std::getenv("BBHOST_REGION_COPY_PACKETS");
        return !(e && e[0] == '0');
    }();
    DrawCmds* open = packets ? draw_packet_early_locked() : nullptr;
    render_end_pass_locked();
    const bool initialised = reg.img.initialised;
    reg.img.initialised = true;
    if (open && open->copy_region(rt.image, reg.img.image, width, height, initialised)) {
        g_rt_region_packets.fetch_add(1, std::memory_order_relaxed);
    } else {
        // BBHOST_GPU_PROFILE: the region copy as an entry of its own (recorded in place there).
        static std::map<std::string, std::string> names;  // under g.mu
        if (g.profile) {
            char key[64];
            std::snprintf(key, sizeof(key), "region-copy-%ux%u-f%d", width, height, static_cast<int>(rt.format));
            profile_begin_locked(&names.emplace(key, key).first->second);
        }
        record_region_copy(g_cmd(), rt.image, reg.img.image, width, height, initialised);
        if (g.profile) profile_end_locked();
    }
    g_rt_region_copies.fetch_add(1, std::memory_order_relaxed);
    g_last_view_no_memo = true;
    return render_target_view(reg.img, w, 0, 1, false);
}

// A T# that starts where a mip level of a shader-written surface starts reads
// that level as the hardware does: its top-left width x height, from the
// memory the shader stored into. The GPU image is the only copy of what the
// shader stored (surface_queue_writeback), so uploading the memory under the
// T# read what was there before. The tone map's exposure is this: a compute
// shader (baad65ce) reduces the scene's luminance into level 5 of a 256x1
// chain at 0x157169d00, and the tone map and the YEBIS composite read the
// result through a 1x1 T# at that level's address (0x15716db00) - which read
// stale memory every frame, so the exposure never followed the scene. The
// level is copied into an image of the T#'s size at every bind, as a render
// target's region is (rt_region_view). BBHOST_LEVEL_ALIAS=0: memory, as before.
struct LevelAlias {
    RtImage img;                      // not in g_rts; img.base is a key of its own for g_rt_views
    VkImage source = VK_NULL_HANDLE;  // the surface image it was made for
};
std::map<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t, std::uint32_t, int>, LevelAlias> g_level_aliases;
std::atomic<std::uint64_t> g_level_alias_copies{0};

VkImageView level_alias_view(std::uint64_t base, const std::uint32_t* w, VkFormat image_fmt, VkFormat view_fmt, std::uint32_t esize,
                             std::uint32_t block, std::uint32_t tiling, std::uint32_t width, std::uint32_t height) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_LEVEL_ALIAS");
        return !(e && e[0] == '0');
    }();
    if (!on || block != 1) return VK_NULL_HANDLE;
    const Surface* owner = nullptr;
    std::uint32_t level = 0;
    auto consider = [&](const Surface& o) {
        if (owner || !o.gpu_written || o.drop || o.failed || !o.image || o.thick || o.block != 1 || o.esize != esize || o.type == 10 ||
            o.base >= base || o.base + o.total_src <= base) {
            return;
        }
        for (std::uint32_t l = 1; l < o.levels.size(); ++l) {
            if (o.base + o.levels[l].src_off != base) continue;
            if (o.levels[l].tiling != tiling || width > std::max(1u, o.width >> l) || height > std::max(1u, o.height >> l)) return;
            owner = &o;
            level = l;
            return;
        }
    };
    for (auto it = g_surfaces.lower_bound(base); it != g_surfaces.begin() && !owner;) {
        --it;
        if (it->first + kLargeSurfaceSrc <= base) break;
        consider(it->second);
    }
    for (auto it = g_large_surfaces.lower_bound(base); it != g_large_surfaces.begin() && !owner;) {
        --it;
        if (it->first + g_max_large_src <= base) break;
        consider(*it->second);
    }
    if (!owner) return VK_NULL_HANDLE;
    const auto key = std::make_tuple(owner->base, level, width, height, static_cast<int>(image_fmt));
    auto it = g_level_aliases.find(key);
    if (it != g_level_aliases.end() && it->second.source != owner->image) {
        invalidate_rt_views(it->second.img.base);
        defer_destroy_view(it->second.img.view);
        defer_destroy_image(it->second.img.image, it->second.img.memory);
        g_level_aliases.erase(it);
        it = g_level_aliases.end();
    }
    if (it == g_level_aliases.end()) {
        LevelAlias na;
        na.source = owner->image;
        na.img.base = (base ^ (0x6ull << 60)) + (static_cast<std::uint64_t>(width) << 44) + (static_cast<std::uint64_t>(height) << 32);
        na.img.format = image_fmt;
        na.img.width = width;
        na.img.height = height;
        na.img.layers = 1;
        na.img.depth = false;
        na.img.mutable_format = image_fmt != view_fmt || has_srgb_sibling(image_fmt);
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = na.img.mutable_format ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = image_fmt;
        ici.extent = {width, height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(g.device, &ici, nullptr, &na.img.image) != VK_SUCCESS) return VK_NULL_HANDLE;
        vk_name_image(na.img.image, "target's bytes as another format", base, ici);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, na.img.image, &req);
        if (!image_memory_alloc(req, na.img.memory, true)) {
            vkDestroyImage(g.device, na.img.image, nullptr);
            return VK_NULL_HANDLE;
        }
        vkBindImageMemory(g.device, na.img.image, na.img.memory.memory, na.img.memory.offset);
        it = g_level_aliases.emplace(key, na).first;
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 16) {
            host_log("texture: T# %ux%u at 0x%llx reads level %u of shader-written 0x%llx %ux%u (copied at every bind)", width, height,
                     static_cast<unsigned long long>(base), level, static_cast<unsigned long long>(owner->base), owner->width,
                     owner->height);
        }
        tex_event(base, static_cast<std::uint64_t>(width) * height * esize, "level alias 0x%llx %ux%u: level %u of shader-written 0x%llx %ux%u",
                  static_cast<unsigned long long>(base), width, height, level, static_cast<unsigned long long>(owner->base), owner->width,
                  owner->height);
    }
    LevelAlias& la = it->second;
    begin_recording_locked();
    render_end_pass_locked();
    auto barrier = [](VkImage img, std::uint32_t mip, VkImageLayout from, VkAccessFlags src_access, VkAccessFlags dst_access) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = from;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1};
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };
    barrier(owner->image, level, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    barrier(la.img.image, 0, la.img.initialised ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_ACCESS_SHADER_READ_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    la.img.initialised = true;
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
    r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {width, height, 1};
    vkCmdCopyImage(g_cmd(), owner->image, VK_IMAGE_LAYOUT_GENERAL, la.img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    barrier(la.img.image, 0, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    g_level_alias_copies.fetch_add(1, std::memory_order_relaxed);
    g_last_view_no_memo = true;
    return render_target_view(la.img, w, 0, 1, false);
}

// A T# of several levels over a render target whose smaller levels the game
// drew as targets of their own, each at its level's address: the reflections'
// blur pyramid (0x16b3b0000 960x540, then 480x270 at +0x800000, 240x135 at
// +0xa00000, ... down to 1x1), which the scene's composite samples by the
// surface's roughness. Bound as the 960x540 target alone (one level), every
// roughness read the sharp ray march, and rough floors sparkled with the
// reflected embers where the console shows a soft glow. The levels are found
// above the target in memory, each exactly half the last (rounded down, not
// below 1), and copied into the levels of one image; the view spans as many as
// were found. BBHOST_RT_MIP_CHAIN=0: the target's one level.
//
// Copied when a level was written since the last copy (RtImage::last_write),
// once a frame for that pyramid. It was copied at every bind, and with
// reflections on every forward-drawn model binds it - each leaf off a bush the
// player hits, 300 of them at once in the Hunter's Dream: the pass ended, the
// GPU drained twice round nine or ten copies and the pass begun again for each
// one, 8.5 -> 21 ms a frame on an RTX 5070 Ti (#290).
// BBHOST_RT_MIP_CHAIN_REUSE=0: at every bind, as before; =2 (a test): one way
// and the other, 32 flips each, for a profile to compare.
//
// Two levels a copy is never kept for. One the draw at hand draws into: its
// write is numbered at the draw's target lookup, before its textures are bound
// and long before it is recorded, so the copy made for it holds the texels from
// before that write under the write's own number. And one whose copy from
// another target was left unmade (BBHOST_COPY_ELIDE): it gets that copy first,
// or the chain would hold what the level held before it.
struct RtMipChain {
    RtImage img;                         // not in g_rts; img.base is a key of its own for g_rt_views
    std::vector<VkImage> sources;        // the targets it was made from, level by level
    std::vector<std::uint64_t> written;  // each one's last write as it was copied (0: never the same again)
};
std::map<std::tuple<std::uint64_t, std::uint32_t, int>, RtMipChain> g_rt_mip_chains;
std::atomic<std::uint64_t> g_rt_mip_chain_copies{0}, g_rt_mip_chain_kept{0};  // binds that copied, and that found the copy good
std::atomic<std::uint64_t> g_rt_mip_chain_own{0}, g_rt_mip_chain_unmade{0};    // levels the binding draw writes; levels whose copy was made first

VkImageView rt_mip_chain_view(RtImage& rt, const std::uint32_t* w, std::uint32_t levels) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_RT_MIP_CHAIN");
        return !(e && e[0] == '0');
    }();
    if (!on || levels < 2 || rt.depth || rt.layers != 1) return VK_NULL_HANDLE;
    // The levels drawn as targets: each above the last, within four times the
    // top level's bytes of it (the pyramid's allocation, tiling's padding too).
    std::vector<RtImage*> found{&rt};
    const std::uint64_t limit = rt.base + 4ull * rt.width * rt.height * std::max<std::uint32_t>(format_bytes_per_pixel(rt.format), 1);
    for (std::uint32_t l = 1; l < levels; ++l) {
        const std::uint32_t lw = std::max(1u, rt.width >> l), lh = std::max(1u, rt.height >> l);
        RtImage* next = nullptr;
        for (std::uint64_t at = found.back()->base; (next = next_render_target_locked(at, limit));) {
            if (next->width == lw && next->height == lh) break;
            at = next->base;
        }
        if (!next || next->depth || next->layers != 1 || next->format != rt.format || !next->initialised) break;
        found.push_back(next);
    }
    if (found.size() < 2) return VK_NULL_HANDLE;
    const std::uint32_t n = static_cast<std::uint32_t>(found.size());
    for (RtImage* f : found) {
        if (!copy_elide_live()) break;
        if (!copy_elide_hides(f->base)) continue;
        copy_elide_touch_locked(f->base, copy_elide::kReadOther);
        g_rt_mip_chain_unmade.fetch_add(1, std::memory_order_relaxed);
    }
    const auto key = std::make_tuple(rt.base, n, static_cast<int>(rt.format));
    auto it = g_rt_mip_chains.find(key);
    if (it != g_rt_mip_chains.end()) {
        bool same = it->second.sources.size() == n;
        for (std::uint32_t l = 0; same && l < n; ++l) same = it->second.sources[l] == found[l]->image;
        if (!same) {
            invalidate_rt_views(it->second.img.base);
            defer_destroy_image(it->second.img.image, it->second.img.memory);
            g_rt_mip_chains.erase(it);
            it = g_rt_mip_chains.end();
        }
    }
    if (it == g_rt_mip_chains.end()) {
        RtMipChain nc;
        for (RtImage* f : found) nc.sources.push_back(f->image);
        nc.img.base = (rt.base ^ (0x7ull << 60)) + (static_cast<std::uint64_t>(n) << 44);
        nc.img.format = rt.format;
        nc.img.width = rt.width;
        nc.img.height = rt.height;
        nc.img.layers = 1;
        nc.img.depth = false;
        nc.img.mutable_format = rt.mutable_format;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = rt.mutable_format ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = rt.format;
        ici.extent = {rt.width, rt.height, 1};
        ici.mipLevels = n;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(g.device, &ici, nullptr, &nc.img.image) != VK_SUCCESS) return VK_NULL_HANDLE;
        vk_name_image(nc.img.image, "targets as levels", rt.base, ici);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, nc.img.image, &req);
        if (!image_memory_alloc(req, nc.img.memory, true)) {
            vkDestroyImage(g.device, nc.img.image, nullptr);
            return VK_NULL_HANDLE;
        }
        vkBindImageMemory(g.device, nc.img.image, nc.img.memory.memory, nc.img.memory.offset);
        it = g_rt_mip_chains.emplace(key, nc).first;
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 16) {
            host_log("texture: T# of %u levels over render target 0x%llx %ux%u format %d samples %u levels drawn as targets (copied when one was drawn)",
                     levels, static_cast<unsigned long long>(rt.base), rt.width, rt.height, static_cast<int>(rt.format), n);
        }
    }
    RtMipChain& mc = it->second;
    static const int reuse = [] {
        const char* e = std::getenv("BBHOST_RT_MIP_CHAIN_REUSE");
        return e && *e ? std::atoi(e) : 1;
    }();
    const bool keep = reuse == 1 || (reuse == 2 && ((hle_video_flip_count() >> 5) & 1));
    bool good = keep && mc.img.initialised && mc.written.size() == n;
    for (std::uint32_t l = 0; l < n; ++l) {
        if (found[l]->view_clear) {
            view_clear_apply_locked(*found[l], kVcwTexture);
            good = false;
        }
        good = good && mc.written[l] == found[l]->last_write;
    }
    if (good) {
        g_rt_mip_chain_kept.fetch_add(1, std::memory_order_relaxed);
        g_last_view_no_memo = true;  // (a level drawn later is asked about at the next bind)
        return render_target_view(mc.img, w, 0, 1, false, n);
    }
    mc.written.resize(n);
    const std::uint64_t before_draw = render_writes_before_draw_locked();
    for (std::uint32_t l = 0; l < n; ++l) {
        const bool own = found[l]->last_write > before_draw;  // written by the draw that binds it (or since it: copied again then)
        mc.written[l] = own ? 0 : found[l]->last_write;
        if (own) g_rt_mip_chain_own.fetch_add(1, std::memory_order_relaxed);
    }
    begin_recording_locked();
    render_end_pass_locked();
    std::vector<VkImageMemoryBarrier> pre;
    for (RtImage* f : found) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = f->image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre.push_back(b);
    }
    VkImageMemoryBarrier dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    dst.oldLayout = mc.img.initialised ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
    dst.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    dst.srcQueueFamilyIndex = dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    dst.image = mc.img.image;
    dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, n, 0, 1};
    dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre.push_back(dst);
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<std::uint32_t>(pre.size()), pre.data());
    mc.img.initialised = true;
    for (std::uint32_t l = 0; l < n; ++l) {
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
        r.extent = {std::max(1u, rt.width >> l), std::max(1u, rt.height >> l), 1};
        vkCmdCopyImage(g_cmd(), found[l]->image, VK_IMAGE_LAYOUT_GENERAL, mc.img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    dst.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    dst.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    dst.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &dst);
    g_rt_mip_chain_copies.fetch_add(1, std::memory_order_relaxed);
    g_last_view_no_memo = true;
    return render_target_view(mc.img, w, 0, 1, false, n);
}

// Whether the target `rt` at `addr` is generation `gen`'s image: 0 already
// (or no generation to go by), 1 taken now, -1 another resource's. Taken when
// something drew into it after that resource was made - a draw that names no
// view (YEBIS's, the wrapper's) leaves a re-created resource's target with
// its predecessor's generation, though it draws for the memory's live
// resource - or when that resource was made over it without data (the memory
// carries over on the console; gx_successor_gen's rule). Made with texels of
// its own and not drawn into since, the resource is its surface.
std::atomic<std::uint64_t> g_alias_taken{0}, g_alias_other_gen{0};  // binds: taken, not aliased
int target_taken_by(RtImage& rt, std::uint64_t addr, std::uint64_t gen) {
    if (!gen || !copy_by_resource_on() || static_cast<std::uint32_t>(rt.gx_gen) == static_cast<std::uint32_t>(gen)) return 0;
    GxResourceInfo live;
    if (!gx_resource_at(addr, 1, &live) || static_cast<std::uint32_t>(live.gen) != static_cast<std::uint32_t>(gen)) return -1;
    if (live.initial_data && rt.written_seq <= live.created_submit) return -1;
    rt.gx_gen = live.gen;
    rt.dead_ms = rt.dead_after = rt.dead_memory = 0;
    return 1;
}

// Texture quality (Graphics > Texture quality, HostSettings::texture_quality):
// how many of a texture's top levels its image leaves out, its own smaller
// levels - already in its memory - in their place: 0 at High (1.0x), 1 at
// Medium (0.5x: a 1024x2048 texture is 512x1024, a quarter of the video
// memory), 2 at Low (0.25x), 3 at Lowest (0.125x).
// By the folder the texture was loaded from (engine/texture_origin.h): the
// areas' (map/) and the armour's and weapons' (parts/) every 2D texture and
// array with the levels to spare, whatever its format and size; the effects'
// (sfx/) the same by SFX texture quality; the menus', the colour grading
// tables and the areas' baked lighting and shadows (gi_env: *_gi_*) never;
// the rest (chr/, obj/, decals, what no file names) only block-compressed and never below kQualityFloor texels on the longer side -
// what a shader reads texel by texel there (lookup tables, atlases) is
// uncompressed or a single level. None made as something the GPU draws or
// stores into (a GX resource bound as a target, depth or UAV; a T# bound for
// stores; one in g_full_size). Nor cubes: the reflection probes are read at a
// level the surface's roughness picks, and one without its first level would
// make every reflection a level blurrier.
// BBHOST_TEXTURE_QUALITY=1.0|0.5|0.25|0.125 wins over the setting, and
// BBHOST_SFX_TEXTURE_QUALITY over SFX texture quality.
namespace {
constexpr std::uint32_t kQualityFloor = 256;
std::uint32_t g_quality_drop = 0;  // the setting's, under g.mu (textures_follow_quality_locked)
std::uint32_t g_sfx_quality_drop = 0;  // SFX texture quality's
std::uint64_t g_quality_surfaces = 0, g_quality_saved = 0, g_quality_full = 0;  // made reduced, the untiled bytes they left out; made full size again

int quality_forced(const char* name) {
    const char* e = std::getenv(name);
    if (!e || !*e) return -1;
    const double scale = std::strtod(e, nullptr);
    return scale <= 0.125 ? 3 : scale <= 0.25 ? 2 : scale <= 0.5 ? 1 : 0;
}
std::uint32_t quality_wanted() {
    static const int forced = quality_forced("BBHOST_TEXTURE_QUALITY");
    return static_cast<std::uint32_t>(forced >= 0 ? forced : std::clamp(host_settings_ref().texture_quality, 0, 3));
}
std::uint32_t sfx_quality_wanted() {
    static const int forced = quality_forced("BBHOST_SFX_TEXTURE_QUALITY");
    return static_cast<std::uint32_t>(forced >= 0 ? forced : std::clamp(host_settings_ref().sfx_texture_quality, 0, 3));
}

// The resources (by memory, with their generation) whose texture is made at
// full size for as long as they live, whatever the setting: one the GPU
// writes - an upload token's rows, a copy into it - or one copied from at a
// level its reduced image left out. The memory holds what the full image is
// made from, once; the writes then land on that image.
std::unordered_map<std::uint64_t, std::uint64_t> g_full_size;

std::uint64_t resource_gen_at(std::uint64_t base) {
    GxResourceInfo r;
    return gx_resource_at(base, 1, &r) ? r.gen : 0;
}

std::uint32_t quality_drop(std::uint64_t base, std::uint32_t block, std::uint32_t type, std::uint32_t tiling, std::uint32_t width,
                           std::uint32_t height, std::uint32_t nlevels, bool storage) {
    if ((!g_quality_drop && !g_sfx_quality_drop) || storage || tiling == 19 || (type != 9 && type != 13) || nlevels < 2) return 0;
    GxResourceInfo r;
    const bool registered = gx_resource_at(base, 1, &r);
    if (registered && (r.bind & 0xe0) != 0) return 0;
    std::uint32_t want = g_quality_drop, floor = kQualityFloor;
    switch (registered ? r.origin : kOriginUnknown) {
        case kOriginMap:
        case kOriginParts: floor = 1; break;
        case kOriginSfx:
            want = g_sfx_quality_drop;
            floor = 1;
            break;
        case kOriginMenu:
        case kOriginGrading:
        case kOriginLighting: return 0;
        default:
            if (block != 4) return 0;
            break;
    }
    const std::uint32_t d = texture_quality::levels_dropped(want, width, height, nlevels, floor);
    if (!d) return 0;
    if (const auto f = g_full_size.find(base); f != g_full_size.end() && f->second == (registered ? r.gen : 0)) return 0;
    return d;
}

// The texture at `base` made at full size from here on (g_full_size): its
// next lookup makes it again so if its image is a reduced one.
void texture_full_size_locked(std::uint64_t base) {
    if (!g_quality_drop && !g_sfx_quality_drop) {
        // Nothing is made reduced now; one made before the setting changed
        // goes at its next lookup anyway.
        auto it = g_surfaces.find(base);
        if (it == g_surfaces.end() || !it->second.drop) return;
    }
    g_full_size[base] = resource_gen_at(base);
}

// The setting followed, at each submission and before the first texture is
// made. A change lets go of every texture whose image is not the size the
// setting gives it now - its video memory with it, the cached ones too - and
// moves the view epoch, so each is made again from its memory at its next
// use (texture_view_uncached), as eviction leaves one. One the GPU wrote
// keeps its image.
bool g_quality_started = false;
void textures_follow_quality_locked() {
    const std::uint32_t want = quality_wanted(), sfx = sfx_quality_wanted();
    if (g_quality_started && want == g_quality_drop && sfx == g_sfx_quality_drop) return;
    static const char* const kName[] = {"High (1.0x)", "Medium (0.5x)", "Low (0.25x)", "Lowest (0.125x)"};
    const std::uint32_t was = g_quality_drop, sfx_was = g_sfx_quality_drop;
    g_quality_drop = want;
    g_sfx_quality_drop = sfx;
    if (!g_quality_started) {
        g_quality_started = true;
        if (want || sfx) host_log("texture: texture quality %s, SFX %s", kName[want], kName[sfx]);
        return;
    }
    std::uint64_t n = 0, freed = 0;
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();) {
        Surface& sf = it->second;
        if (!sf.image || sf.failed || sf.gpu_written || sf.copied_mips ||
            quality_drop(sf.base, sf.block, sf.type, sf.tiling, sf.width, sf.height, static_cast<std::uint32_t>(sf.levels.size()), false) == sf.drop) {
            ++it;
            continue;
        }
        ++n;
        freed += sf.memory.size;
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
    }
    host_log("texture: texture quality %s (was %s), SFX %s (was %s): %llu textures let go (%llu MiB), each made again at its next use", kName[want],
             kName[was], kName[sfx], kName[sfx_was],
             static_cast<unsigned long long>(n), static_cast<unsigned long long>(freed >> 20));
    bump_view_epoch();
}

}  // namespace

// `expect_gen`: the generation of the resource the binding names (its
// shader-resource view's, gx_view_gen_by_id), or 0: a surface found at the
// base that is another generation's image, while the registry says the
// memory is a newer resource's, is replaced like one of another shape - the
// memory's previous owner's image is never handed to the resource after it.
std::atomic<std::uint64_t> g_view_other_gen{0}, g_view_other_gen_kept{0}, g_view_other_gen_adopted{0};
void take_pending_fill_locked(const Surface& sf);  // below, beside textures_fill_surfaces_locked
void take_pending_updates_locked(const Surface& sf);  // below, after take_pending_fill_locked
// BBHOST_TEX_NODATA: the first content of a new surface made for a GX texture created without data and not
// mapped since (a target, a texture a shader or a copy fills, YEBIS's glare levels).
// skip (the default) - no upload: its memory holds nothing of the texture's (D3D11's meaning: undefined until
//   written), and an upload read whatever lay there - an older target's pixels (the "STALE?" uploads), another
//   resource's bytes. A target drawn at its base, size and format seeds it, as for any upload (seed_from_target_locked);
//   otherwise its image is cleared to zero - a transfer clear, or zeros copied in for a block-compressed format.
// upload - uploaded from its memory, as up to v0.2.40.
// census - uploaded as up to v0.2.40, and what skip would change counted: its memory at the first upload against what
//   it held as the texture was made (the registry hashed it then): unchanged, written through GX's Map since, or
//   written otherwise, the first of those logged; and it is write-watched, so that a CPU write no GX call explains is
//   uploaded and named (census_upload) later on too.
enum NodataMode : int { kNodataSkip, kNodataUpload, kNodataCensus };
const int g_nodata = [] {
    const char* e = std::getenv("BBHOST_TEX_NODATA");
    if (gx_nodata_census()) return static_cast<int>(kNodataCensus);
    return static_cast<int>(e && (!std::strcmp(e, "upload") || !std::strcmp(e, "0")) ? kNodataUpload : kNodataSkip);
}();
// New surfaces of textures made without data: [0] in all, [1] mapped since (uploaded), [2] seeded from a target drawn
// there, [3] cleared, [4] zeros copied in (compressed), [5] over a drawn target's memory (an upload would have been
// "STALE?"); the census's: [6] memory as made, [7] written through GX since, [8] written otherwise, [9] not hashed as made.
std::atomic<std::uint64_t> g_nodata_n[11] = {};  // [10]: made with their resource's pending fill's colour
std::atomic<int> g_nodata_logged{0};

// A new surface's image cleared to `rgba` (zero_new_surface_locked's zero, or its resource's pending fill's colour): a
// format a clear takes (float_clearable).
void clear_new_surface_locked(Surface& sf, const float rgba[4]) {
    begin_recording_locked();
    render_end_pass_locked();
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = sf.image;
    b.subresourceRange = range;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkClearColorValue v{};
    const bool bgra = sf.format == VK_FORMAT_B8G8R8A8_UNORM;
    v.float32[0] = bgra ? rgba[2] : rgba[0];
    v.float32[1] = rgba[1];
    v.float32[2] = bgra ? rgba[0] : rgba[2];
    v.float32[3] = rgba[3];
    rec().clear_color_image(sf.image, VK_IMAGE_LAYOUT_GENERAL, v, 1, &range);
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void zero_new_surface_locked(Surface& sf) {
    begin_recording_locked();
    render_end_pass_locked();
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    if (sf.block == 1) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = sf.image;
        b.subresourceRange = range;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        const VkClearColorValue zero{};
        rec().clear_color_image(sf.image, VK_IMAGE_LAYOUT_GENERAL, zero, 1, &range);
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        g_nodata_n[3].fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // A compressed format cannot be cleared: a span of zero blocks copied in (no CPU work: the GPU fills it).
    UploadRecord u;
    if (!acquire_staging_locked(u.staging, sf.total_dst, u.staging_offset)) {
        sf.failed = true;
        return;
    }
    vkCmdFillBuffer(g_cmd(), u.staging.buffer, u.staging_offset, (sf.total_dst + 3) & ~std::size_t{3}, 0);
    VkMemoryBarrier fb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    fb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &fb, 0, nullptr, 0, nullptr);
    record_upload_locked(sf, u, VK_IMAGE_ASPECT_COLOR_BIT, true);
    g_nodata_n[4].fetch_add(1, std::memory_order_relaxed);
}

// The 2D-thin census: new surfaces in a 2D thin tiling whose level 0 is wider or taller than one macro tile - where
// the 2D address (detile::tiled2d_offset, shaders/untile.comp) takes a whole macro tile's bytes as the stride between
// macro tiles and the bank from the coordinates whole, so past the first macro tile its elements land past the slice
// and come out black - by whether a GX texture made with data (its texels the file's), and the first logged by name.
std::atomic<std::uint64_t> g_2d_new[3] = {}, g_2d_multi[3] = {};  // [made with data, made without, other]
std::atomic<int> g_2d_logged{0};
void census_2d_locked(const Surface& sf) {
    if (!detile::is_2d_thin(sf.tiling) || sf.levels.empty()) return;
    GxResourceInfo r;
    const bool gx = gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &r) && r.memory == sf.base;
    const int k = !gx ? 2 : r.initial_data ? 0 : 1;
    g_2d_new[k].fetch_add(1, std::memory_order_relaxed);
    const MacroMode mm = macro_mode_for(sf.esize);
    const Surface::Level& l0 = sf.levels[0];
    if (!detile::is_2d_thin(l0.tiling) || (l0.pitch_e <= 8u * 8 * mm.aspect && l0.h_e <= 8 * mm.bank_height * mm.banks / mm.aspect)) return;
    g_2d_multi[k].fetch_add(1, std::memory_order_relaxed);
    if (k == 0 && g_2d_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
        host_log("texture: census: 2D thin over more than one macro tile, made with data: 0x%llx %ux%u x%u vkformat %d tiling %u pitch %u (%s)",
                 static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.layers, static_cast<int>(sf.format), sf.tiling, l0.pitch_e,
                 r.name ? texture_name_text(r.name).c_str() : "no name");
    }
}

bool fill_at_make_on();  // (BBHOST_FILL_AT_MAKE, beside take_pending_fill_locked below)
bool float_clearable(VkFormat f);  // (below, beside textures_fill_surfaces_locked)
// True: the surface's first content is made here (no upload); false: upload_surface uploads it.
bool nodata_first_content_locked(Surface& sf) {
    if (!by_identity(sf) || g_nodata == kNodataUpload || !sf.total_src) return false;
    GxResourceInfo r;
    if (!gx_resource_at(sf.base, sf.total_src, &r) || r.memory != sf.base || r.initial_data || r.gen != sf.gx_gen || r.type < 2) return false;
    g_nodata_n[0].fetch_add(1, std::memory_order_relaxed);
    const RtImage* over = rt_overlapping_locked(sf.base, sf.total_src);
    if (over) g_nodata_n[5].fetch_add(1, std::memory_order_relaxed);
    // The fill its resource was cleared with, which met no image (host/fill_pending.h), its last write: the image is made
    // with the fill's colour. Not uploaded from the memory the fill never wrote - noted as a GPU write over it all the
    // same, so the upload would have waited for it - nor cleared again by take_pending_fill_locked once it is in the
    // cache. A format a clear does not take keeps the upload and that clear after it.
    float rgba[4];
    if (g_nodata != kNodataCensus && fill_at_make_on() && sf.block == 1 && float_clearable(sf.format) && sf.image &&
        render_pending_fill_for_locked(sf.base, sf.total_src, r.gen, r.write_seq, rgba)) {
        clear_new_surface_locked(sf, rgba);
        sf.nodata = true;
        sf.made_with_fill = true;
        sf.gpu_written = true;  // the image is the storage from here, as a fill over a texture makes it (textures_fill_surfaces_locked)
        sf.watched = false;
        sf.hashed = false;
        sf.exact_at_ms = sf.checked_at_ms = now_ms();
        g_nodata_n[10].fetch_add(1, std::memory_order_relaxed);
        tex_event(sf.base, sf.total_src, "made without data 0x%llx %ux%u vkformat %d: made with its pending fill's colour %g %g %g %g, not uploaded",
                  static_cast<unsigned long long>(sf.base), sf.width, sf.height, static_cast<int>(sf.format), rgba[0], rgba[1], rgba[2], rgba[3]);
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("texture: 0x%llx %ux%u vkformat %d made without data after the fill its GX resource was cleared with: made with the "
                     "fill's colour %g %g %g %g, not uploaded", static_cast<unsigned long long>(sf.base), sf.width, sf.height,
                     static_cast<int>(sf.format), rgba[0], rgba[1], rgba[2], rgba[3]);
        }
        return true;
    }
    // A Map or a copy wrote its memory since, or a copy is still to land on it: that is its content.
    if (gx_written::first_content_from_memory(r.write_seq, gpu_writes_pending_locked(sf.base, sf.total_src))) {
        g_nodata_n[1].fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    sf.nodata = true;
    if (g_nodata == kNodataCensus) {
        const std::uint64_t now = gx_memory_hash(r.memory, r.bytes);
        const int k = !r.nodata_hash ? 9 : now == r.nodata_hash ? 6 : 8;
        g_nodata_n[k].fetch_add(1, std::memory_order_relaxed);
        if (k == 8 && g_nodata_logged.fetch_add(1, std::memory_order_relaxed) < 24) {
            // What it holds now: its first and middle words (a clear's value, or another resource's bytes).
            std::uint32_t head[4] = {}, mid[4] = {};
            std::memcpy(head, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(r.memory)), sizeof(head));
            if (r.bytes >= 2 * sizeof(mid))
                std::memcpy(mid, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(r.memory + r.bytes / 2)), sizeof(mid));
            host_log("texture: census: made without data, written before its first upload with no GX call: 0x%llx %ux%u x%u vkformat %d (resource "
                     "%u [0x%llx, +0x%x), bind flags 0x%x, usage %u, made at flip %llu, now %llu)%s; it holds %08x %08x %08x %08x ... %08x %08x %08x %08x",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.layers, static_cast<int>(sf.format), r.id,
                     static_cast<unsigned long long>(r.memory), r.bytes, r.bind, r.usage, static_cast<unsigned long long>(r.created_flip),
                     static_cast<unsigned long long>(hle_video_flip_count()), over ? "; a drawn target's memory" : "", head[0], head[1], head[2],
                     head[3], mid[0], mid[1], mid[2], mid[3]);
        }
        return false;  // uploaded as before
    }
    if (seed_from_target_locked(sf, true)) {
        g_nodata_n[2].fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    zero_new_surface_locked(sf);
    if (sf.failed) return false;
    sf.hashed = false;
    sf.exact_at_ms = sf.checked_at_ms = now_ms();
    tex_event(sf.base, sf.total_src, "made without data 0x%llx %ux%u vkformat %d: cleared, not uploaded", static_cast<unsigned long long>(sf.base),
              sf.width, sf.height, static_cast<int>(sf.format));
    return true;
}

// The surface `sf` (described from its T#: `game_fmt`, the T#'s own `tsharp_fmt`, `game_levels`) made from the file
// instead: the file's size, levels, layers and format, sRGB as the T# asks, its levels in the image's level-major order
// for the upload, the quality drop by the same rule on its own chain. The T#'s description is kept for the check that
// the memory still holds that texture, and the game's image's bytes for the video-memory report.
void make_replacement(Surface& sf, std::shared_ptr<const texture_mods::Source> src, VkFormat game_fmt, VkFormat tsharp_fmt,
                      std::uint32_t game_levels) {
    const gpu::dds::Info& i = src->info;
    sf.repl_game_format = game_fmt;
    sf.repl_game_width = sf.width;
    sf.repl_game_height = sf.height;
    sf.repl_game_layers = sf.layers;
    sf.repl_game_levels = game_levels;
    sf.repl_game_bytes = sf.total_dst;  // the game's image: its levels after the quality drop
    const VkFormat f = repl_vk_format(i.dxgi);
    sf.format = f;
    sf.tsharp_format = tex_formats::repl_view_format(tsharp_fmt, f);  // sRGB where the making T# is (each bind views its own)
    sf.width = i.width;
    sf.height = i.height;
    sf.depth = 1;
    sf.layers = i.layers;
    sf.slices = i.layers;
    sf.esize = i.block_bytes;
    sf.block = i.block;
    sf.width_e = (i.width + i.block - 1) / i.block;
    sf.height_e = (i.height + i.block - 1) / i.block;
    sf.pitch_e = sf.width_e;
    sf.thick = false;
    sf.pow2pad = false;
    sf.drop = quality_drop(sf.base, i.block, sf.type, sf.tiling, i.width, i.height, i.levels, false);
    sf.levels.clear();
    std::size_t dst = 0;
    for (std::uint32_t l = 0; l < i.levels; ++l) {
        Surface::Level lv{};
        lv.w_e = (std::max(1u, i.width >> l) + i.block - 1) / i.block;
        lv.h_e = (std::max(1u, i.height >> l) + i.block - 1) / i.block;
        lv.pitch_e = lv.w_e;
        lv.tiling = sf.tiling;
        lv.dst_slice_bytes = static_cast<std::size_t>(lv.w_e) * lv.h_e * i.block_bytes;  // dds::level_bytes
        lv.dst_off = dst;
        if (l >= sf.drop) dst += lv.dst_slice_bytes * i.layers;
        sf.levels.push_back(lv);
    }
    sf.total_dst = dst;
    sf.src_skip = 0;
    sf.slice_dst_bytes = sf.levels[0].dst_slice_bytes;
    sf.repl = std::move(src);
    g_repl_made.fetch_add(1, std::memory_order_relaxed);
}

// A replaced surface (Surface::repl) that something is about to read or write in the game's terms - a copy, a GX
// update: the replacement goes, for good (its file is left out from then on, logged once), and the next lookup makes
// the game's texture. True when there was one.
bool unreplace_locked(std::uint64_t base, const char* why) {
    auto it = g_surfaces.find(base);
    if (it == g_surfaces.end() || !it->second.repl) return false;
    Surface& sf = it->second;
    texture_mods::exclude(*sf.repl, why);
    g_repl_dropped.fetch_add(1, std::memory_order_relaxed);
    for (auto& v : sf.views) defer_destroy_view(v.second);
    if (sf.image) defer_destroy_image(sf.image, sf.memory);
    if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
    note_surface_erased(sf);
    g_surfaces.erase(it);
    bump_view_epoch();
    return true;
}

VkImageView texture_view_uncached(const std::uint32_t* w, bool storage, bool& dims_ok, std::uint32_t& dim, bool& arrayed,
                         bool shader_arrayed, bool r128, std::uint64_t expect_gen = 0) {
    dims_ok = true;
    std::uint64_t base = tsharp_base(w);
    std::uint32_t dfmt = (w[1] >> 20) & 0x3f, nfmt = (w[1] >> 26) & 0xf;
    std::uint32_t width = (w[2] & 0x3fff) + 1, height = ((w[2] >> 14) & 0x3fff) + 1;
    std::uint32_t type = (w[3] >> 28) & 0xf, tiling = (w[3] >> 20) & 0x1f;
    std::uint32_t base_level = (w[3] >> 12) & 0xf, last_level = (w[3] >> 16) & 0xf;
    std::uint32_t depth = (w[4] & 0x1fff) + 1, pitch = ((w[4] >> 13) & 0x3fff) + 1;
    std::uint32_t base_array = w[5] & 0x1fff, last_array = (w[5] >> 13) & 0x1fff;
    const std::uint64_t vbase = static_cast<std::uint64_t>(w[0]) | (static_cast<std::uint64_t>(w[1] & 0xff) << 32);
    // Alias before the V# rewrite: YEBIS samples its HDR targets as type 13/14
    // (and sometimes a V# whose byte address is the colour target). Requiring
    // type==9 uploaded 2D-thin guest memory instead, which is why 0x158010000
    // had black macrotile columns while 0x16ab40000 was a clean clinic.
    auto alias_rt = [&](std::uint64_t addr) -> VkImageView {
        RtImage* rt = find_render_target(addr);
        // A copy into this target left unmade (BBHOST_COPY_ELIDE, render.cpp): its
        // source, unchanged since the copy, holds the texels the target would.
        // The target answers for its identity below; the source's image is the
        // one bound (one of its shape and format), and the view is not
        // remembered - once the copy is made or forgotten the target binds as
        // itself again.
        RtImage* const elided = rt && !storage && copy_elide_live() ? copy_elide_source_locked(*rt) : nullptr;
        if (!rt || (!rt->initialised && !elided) || storage) return VK_NULL_HANDLE;
        RtImage* const own = rt;  // the target itself: its smaller levels lie above it, not above the source
        // By identity: a target that is another resource's image (a dead one's
        // waiting out the idle time) is the bound resource's only if that was
        // made over it without data (target_taken_by); made with texels of
        // its own, those are read (its surface), not the old target's pixels.
        if (const int taken = target_taken_by(*rt, addr, expect_gen)) {
            if (taken < 0) {
                g_alias_other_gen.fetch_add(1, std::memory_order_relaxed);
                return VK_NULL_HANDLE;
            }
            g_alias_taken.fetch_add(1, std::memory_order_relaxed);
        }
        if (elided) {
            g_last_view_no_memo = true;
            rt = elided;
        }
        // A cube T# over its target samples the faces as layers (the render
        // target is layered when the game draws faces through CB_COLOR*_VIEW);
        // an arrayed T# samples its slice range.
        if (type == 11) {
            dim = 1;
            arrayed = true;
            static std::set<std::uint64_t> logged;
            if (logged.size() < 16 && logged.insert(addr).second) {
                host_log("texture: cube T# at 0x%llx samples %u of %u layers of its render target (%ux%u)",
                         static_cast<unsigned long long>(addr), std::min(rt->layers, 6 * depth), rt->layers, rt->width, rt->height);
            }
            return render_target_view(*rt, w, 0, 6 * depth, true);
        }
        if ((type == 12 || type == 13) && shader_arrayed && last_array > base_array && rt->layers > 1) {
            dim = 1;
            arrayed = true;
            return render_target_view(*rt, w, base_array, last_array - base_array + 1, true);
        }
        const bool as_2d = tsharp_sample_as_2d(type, base_array, last_array, shader_arrayed) ||
                           ((type & 8u) == 0 && !r128 && !rt->depth && rt->width > 1 && rt->height > 1);
        if (!as_2d) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 12) {
                host_log("texture: RT 0x%llx not aliased (type %u array %u..%u storage %d %ux%u)",
                         static_cast<unsigned long long>(addr), type, base_array, last_array, storage ? 1 : 0, rt->width,
                         rt->height);
            }
            return VK_NULL_HANDLE;
        }
        dim = 1;
        arrayed = false;
        if (type != 9) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 16) {
                host_log("texture: aliased RT 0x%llx as 2D (T# type %u tiling %u %ux%u)",
                         static_cast<unsigned long long>(addr), type, tiling, rt->width, rt->height);
            }
        }
        if (VkImageView v = rt_region_view(*rt, w, width, height)) return v;
        if (base_level == 0 && last_level > 0 && width == rt->width && height == rt->height) {
            if (VkImageView v = rt_mip_chain_view(*own, w, last_level + 1)) return v;
        }
        if (width > rt->width || height > rt->height) {
            // Memory a target was drawn into and the game has since given to a
            // texture of the T#'s size (the registry's live resource there):
            // the texture, not the old target (a 1024x1024 texture read a
            // 256x256 blood layer's target).
            std::uint32_t live[8];
            if (gx_resource_tsharp(addr, live) && (live[2] & 0x0fffffff) == (w[2] & 0x0fffffff)) {
                g_rt_reused_as_texture.fetch_add(1, std::memory_order_relaxed);
                return VK_NULL_HANDLE;
            }
            // The target is smaller than the T# that reads it: what the game
            // drew past its edge was clipped away (a size learned for another
            // target at this address), and the sample stretches what is left.
            g_rt_smaller_than_tsharp.fetch_add(1, std::memory_order_relaxed);
            static std::set<std::uint64_t> logged;
            if (logged.size() < 24 && logged.insert(addr ^ (static_cast<std::uint64_t>(width) << 40) ^ (static_cast<std::uint64_t>(height) << 52)).second) {
                host_log("texture: T# %ux%u samples render target 0x%llx of only %ux%u (drawn past its edge, clipped)", width, height,
                         static_cast<unsigned long long>(addr), rt->width, rt->height);
            }
        }
        return render_target_view(*rt, w, rt->layers > 1 ? base_array : 0, 1, false);  // one slice (BASE_ARRAY)
    };
    if (VkImageView v = alias_rt(base)) return v;
    if (vbase && vbase != base) {
        if (VkImageView v = alias_rt(vbase)) return v;
    }
    // MIMG r128: 4-dword V# sampled as an image. shadPS4 binds these as
    // formatted buffers. Upload a linear 1D of NUM_RECORDS texels at the byte
    // address, exact size, no 8x8 tile pad.
    // Without r128, type&8==0 is an invalid T# (Image::Valid is type&8).
    // YEBIS 7d668276 puts a 257-record V# in an 8-dword slot (logged as
    // 258x1 type 2); treating that as 1D compiled the 2D sample as Dim1D
    // and fed a LUT into a blur. shadPS4 substitutes Image::Null.
    if (!r128 && (type & 8u) == 0) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 16) {
            host_log("texture: T# type %u at 0x%llx is not a valid image (r128=0, V# at 0x%llx)", type,
                     static_cast<unsigned long long>(base), static_cast<unsigned long long>(vbase));
        }
        g_unsupported.fetch_add(1);
        return VK_NULL_HANDLE;
    }
    if (r128) {
        const std::uint32_t stride = (w[1] >> 16) & 0x3fff;
        const std::uint32_t records = w[2];
        const std::size_t bytes = stride ? static_cast<std::size_t>(stride) * records : records;
        if (!vbase || bytes == 0 || bytes > (16u << 20) || !hle_kernel_va_mapped(vbase, 16)) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 8) {
                host_log("texture: descriptor at 0x%llx is not a T# (type %u); V# unusable",
                         static_cast<unsigned long long>(base), type);
            }
            g_unsupported.fetch_add(1);
            return VK_NULL_HANDLE;
        }
        base = vbase;
        type = 8;
        tiling = 8;
        height = 1;
        depth = 1;
        base_level = 0;
        last_level = 0;
        base_array = 0;
        last_array = 0;
        dfmt = (w[3] >> 15) & 0xf;
        nfmt = (w[3] >> 12) & 7;
        const FormatInfo probe = image_format(dfmt, nfmt);
        std::uint32_t es = stride ? stride : (probe.bytes_per_element ? probe.bytes_per_element : 4u);
        if (probe.format == VK_FORMAT_UNDEFINED || (stride && probe.bytes_per_element != stride)) {
            if (es == 16) {
                dfmt = 14;
                nfmt = 7;
            } else if (es == 8) {
                dfmt = 11;
                nfmt = 7;
            } else if (es == 4) {
                dfmt = 4;
                nfmt = 7;
            } else if (es == 2) {
                dfmt = 2;
                nfmt = 0;
            } else {
                dfmt = 1;
                nfmt = 0;
                es = 1;
            }
        }
        width = stride ? records : static_cast<std::uint32_t>(bytes / es);
        if (width == 0) width = 1;
        pitch = width;
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 12) {
            host_log("texture: V# at 0x%llx %u records stride %u as linear 1D %ux1 (%zu bytes)",
                     static_cast<unsigned long long>(vbase), records, stride, width, bytes);
        }
    }
    const bool flat_2d = tsharp_sample_as_2d(type, base_array, last_array, shader_arrayed);
    dim = flat_2d ? 1u : tsharp_dim(type, arrayed);
    if (flat_2d) arrayed = false;
    if (type == 11) {  // bound as the 2D array of faces the translator declares for a cube
        dim = 1;
        arrayed = true;
    }
    const FormatInfo fi = image_format(dfmt, nfmt);
    bool cube = false;
    // view_type(13) sets arrayed=true and would undo the flatten: that is
    // a040875f "want dim 1, got dim 1 array" on a type-13 T# whose LAST_ARRAY
    // is 0 (a Color2D view of layer 0; DEPTH=6 is the resource, not the view).
    VkImageViewType vt;
    std::uint32_t layers;
    if (flat_2d) {
        vt = VK_IMAGE_VIEW_TYPE_2D;
        // The view is one layer, but the image is the whole array: views of
        // different layers must be different layers. With a one-layer image
        // they were all layer 0, so a loader writing an array a layer at a
        // time (the debug font: 17 compute stores, one per layer) left only
        // its last layer, and two views of one array replaced each other's
        // surface on every alternation.
        layers = type == 13 ? std::max(depth, last_array + 1) : 1;
        if (type != 9) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 16) {
                host_log("texture: flattened T# type %u at 0x%llx to 2D %ux%u (array %u..%u depth %u da %d)", type,
                         static_cast<unsigned long long>(base), width, height, base_array, last_array, depth,
                         shader_arrayed ? 1 : 0);
            }
        }
    } else {
        vt = view_type(type, arrayed, cube);
        layers = (type == 12 || type == 13) ? std::max(depth, last_array >= base_array ? last_array - base_array + 1 : 1u)
                                            : cube ? 6 * depth : 1;  // DEPTH counts whole cubes
    }
    const std::uint32_t slices = type == 10 ? depth : layers;
    if (fi.format == VK_FORMAT_UNDEFINED || width == 0 || height == 0 || slices == 0 || base == 0) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8) host_log("texture: unsupported T# dfmt=%u nfmt=%u type=%u %ux%u", dfmt, nfmt, type, width, height);
        g_unsupported.fetch_add(1);
        return VK_NULL_HANDLE;
    }
    // Formats whose reading differs from ours on hardware, not yet handled
    // (shadPS4 facts): 11_11_10 swaps red and blue relative to 10_11_11,
    // and a 32-bit UNORM T# reads as value / (2^32 - 1), not the raw bits.
    if (dfmt == 7 || (nfmt == 0 && (dfmt == 4 || dfmt == 11 || dfmt == 13 || dfmt == 14))) {
        static std::set<std::uint32_t> logged;
        if (logged.size() < 8 && logged.insert(dfmt | (nfmt << 8)).second) {
            host_log("texture: T# dfmt %u nfmt %u at 0x%llx (%ux%u) reads differently on hardware (%s)", dfmt, nfmt,
                     static_cast<unsigned long long>(base), width, height,
                     dfmt == 7 ? "11_11_10: red and blue swapped" : "32-bit UNORM: normalized, not raw");
        }
    }
    const VkFormat image_fmt = unorm_sibling(fi.format);
    const VkFormat view_fmt = storage ? image_fmt : fi.format;
    if (!storage && !r128 && type == 9 && flat_2d && base_level == 0 && last_level == 0) {
        if (VkImageView v = level_alias_view(base, w, image_fmt, fi.format, fi.bytes_per_element, fi.block, tiling, width, height)) return v;
    }
    auto it = g_surfaces.find(base);
    Surface replaced;  // what this lookup replaces, for carry_surface_locked
    // The replaced image and its views go behind the recording that last reads them: queued as this lookup ends - after
    // the new surface is made and a carry has copied from it - however it ends. An upload in between may submit in the
    // middle of its draw (upload_surface, a GPU write waited for), and the destruction queued before it would have gone
    // out with that recording while the carry's copy from the old image is in the next.
    struct DeferReplaced {
        Surface* s = nullptr;
        ~DeferReplaced() {
            if (!s) return;
            for (auto& v : s->views) defer_destroy_view(v.second);
            if (s->image) defer_destroy_image(s->image, s->memory);
        }
    } defer_replaced;
    bool have_replaced = false;
    bool replaced_other_gen = false;  // ... and it was another resource's image: nothing of it is carried
    if (it != g_surfaces.end()) {
        Surface& sf = it->second;
        if (sf.failed) return VK_NULL_HANDLE;
        record_pending_locked(sf, t_force_async ? ahead_defer::kAtAhead : ahead_defer::kAtBind);
        if (sf.failed) return VK_NULL_HANDLE;
        const std::uint32_t want_levels = (type == 10 || tiling == 19) ? 1u : std::min<std::uint32_t>(last_level + 1, 16u);
        bool other_gen = false;
        if (res_identity_on() && expect_gen && sf.gx_gen && sf.gx_gen != expect_gen) {
            // The view names another resource than the image's. Which is the
            // memory's now: a view of a resource since destroyed keeps the
            // image (no ping-pong between an old view and the new resource's).
            GxResourceInfo live;
            other_gen = gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &live) && live.gen != sf.gx_gen;
            if (other_gen && sf.written_seq > live.created_submit && (!sf.written_gen || sf.written_gen == live.gen)) {
                // Written (an upload or copy token, a shader) by a submission
                // made after the memory's resource was created: its image now.
                sf.gx_gen = live.gen;
                other_gen = false;
                g_view_other_gen_adopted.fetch_add(1, std::memory_order_relaxed);
            } else {
                (other_gen ? g_view_other_gen : g_view_other_gen_kept).fetch_add(1, std::memory_order_relaxed);
            }
            if (other_gen) {
                tex_event(base, sf.total_src, "replace 0x%llx: the image is generation %llu's, the memory generation %llu's (a view of %llu bound)",
                          static_cast<unsigned long long>(base), static_cast<unsigned long long>(sf.gx_gen), static_cast<unsigned long long>(live.gen),
                          static_cast<unsigned long long>(expect_gen));
            }
        }
        // Texture quality: the levels its image would leave out now, at the
        // levels it has (a view of fewer binds it as it is); one the GPU wrote
        // keeps its image.
        const std::uint32_t want_drop =
            sf.gpu_written || (!g_quality_drop && !sf.drop)
                ? sf.drop
                : sf.repl ? quality_drop(base, sf.block, type, tiling, sf.width, sf.height, static_cast<std::uint32_t>(sf.levels.size()), false)
                          : quality_drop(base, fi.block, type, tiling, width, height,
                                         std::max<std::uint32_t>(want_levels, static_cast<std::uint32_t>(sf.levels.size())), storage);
        // A replacement from the mods folder (Surface::repl) is compared with what the game's texture was, not with the
        // file's image. A shader's store into it, or a file that could not be read when it was made, brings the game's back.
        bool repl_gone = false;
        if (sf.repl && (storage || sf.repl->failed.load(std::memory_order_relaxed))) {
            if (storage) texture_mods::exclude(*sf.repl, "a shader stores into that texture");
            g_repl_dropped.fetch_add(1, std::memory_order_relaxed);
            repl_gone = true;
        }
        const bool changed = sf.repl ? sf.repl_game_format != image_fmt || sf.repl_game_width != width || sf.repl_game_height != height ||
                                           sf.type != type || sf.repl_game_layers != layers || sf.repl_game_levels < want_levels
                                     : sf.format != image_fmt || sf.width != width || sf.height != height || sf.type != type ||
                                           sf.layers != layers || sf.levels.size() < want_levels;
        if (other_gen || repl_gone || changed || sf.drop != want_drop) {
            // Memory re-used for a different image: replace the surface. The
            // old image stays alive until the current submission retires, so
            // this costs nothing - idling the device here was most of a world
            // load's GPU wait, at a couple of thousand replacements a minute.
            g_surface_replacements.fetch_add(1);
            if (sf.ahead && !sf.ahead_used) {
                if (g_ahead_replaced.fetch_add(1, std::memory_order_relaxed) < 8) {
                    host_log("texture: ahead surface 0x%llx (vkformat %d %ux%u type %u layers %u %zu levels) replaced at its first bind by vkformat %d "
                             "%ux%u type %u layers %u %u levels",
                             static_cast<unsigned long long>(base), static_cast<int>(sf.format), sf.width, sf.height, sf.type, sf.layers,
                             sf.levels.size(), static_cast<int>(image_fmt), width, height, type, layers, want_levels);
                }
            }
            tex_event(base, sf.total_src, "replace 0x%llx: was vkformat %d %ux%u %zu level(s)%s, now vkformat %d %ux%u %u level(s) (T# dfmt %u "
                      "type %u levels %u..%u%s)%s",
                      static_cast<unsigned long long>(base), static_cast<int>(sf.format), sf.width, sf.height, sf.levels.size(),
                      sf.gpu_written ? " gpu-written" : "", static_cast<int>(image_fmt), width, height, want_levels, dfmt, type,
                      base_level, last_level, storage ? " storage" : "", sf.drop != want_drop ? ", texture quality" : "");
            replaced = sf;  // its image lives until the recording that last reads it retires (defer_replaced)
            have_replaced = true;
            replaced_other_gen = other_gen;
            defer_replaced.s = &replaced;
            bump_view_epoch();
            note_surface_erased(it->second);
            g_surfaces.erase(it);
            it = g_surfaces.end();
        }
    }
    if (it == g_surfaces.end()) {
        Surface sf;
        sf.base = base;
        sf.format = image_fmt;
        sf.tsharp_format = fi.format;
        sf.width = width;
        sf.height = height;
        sf.depth = type == 10 ? depth : 1;
        sf.layers = layers;
        sf.type = type;
        sf.tiling = tiling;
        sf.width_e = (width + fi.block - 1) / fi.block;
        sf.height_e = (height + fi.block - 1) / fi.block;
        sf.pitch_e = std::max(sf.width_e, (pitch + fi.block - 1) / fi.block);
        sf.esize = fi.bytes_per_element;
        sf.block = fi.block;
        sf.slices = slices;
        sf.thick = tiling == 19;
        sf.pow2pad = ((w[3] >> 25) & 1) != 0;
        // 3D textures: level 0 only for now.
        const std::uint32_t nlevels = (type == 10 || tiling == 19) ? 1u : std::min<std::uint32_t>(last_level + 1, 16u);
        // Texture quality: the top levels its image leaves out - none where it
        // takes the texels the GPU wrote into the image it replaces.
        if (!g_quality_started) textures_follow_quality_locked();
        sf.drop = have_replaced && replaced.gpu_written ? 0 : quality_drop(base, fi.block, type, tiling, width, height, nlevels, storage);
        compute_levels(sf, nlevels, fi.block);
        sf.slice_src_bytes = sf.levels[0].src_slice_bytes;
        sf.slice_dst_bytes = sf.levels[0].dst_slice_bytes;
        if (!hle_kernel_va_mapped(base, sf.total_src)) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 8) host_log("texture: T# at 0x%llx (%zu bytes) not mapped", static_cast<unsigned long long>(base), sf.total_src);
            return VK_NULL_HANDLE;
        }
        // A replacement from the mods folder (engine/texture_mods.h): the image made from the file in place of the T#'s.
        if (texture_mods::on() && !storage && !(have_replaced && replaced.gpu_written)) {
            if (auto src = replacement_for_locked(base, sf.total_src, type, layers, &sf.repl_refused))
                make_replacement(sf, std::move(src), image_fmt, fi.format, nlevels);
        }
        const VkFormat make_fmt = sf.repl ? sf.format : image_fmt, sampled_fmt = sf.repl ? sf.tsharp_format : fi.format;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = (make_fmt != sampled_fmt || has_srgb_sibling(make_fmt)) ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        ici.imageType = type == 10 ? VK_IMAGE_TYPE_3D : (type == 8 || type == 12) ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
        ici.format = make_fmt;
        ici.extent = {std::max(1u, sf.width >> sf.drop), (type == 8 || type == 12) ? 1u : std::max(1u, sf.height >> sf.drop), type == 10 ? depth : 1u};
        ici.mipLevels = static_cast<std::uint32_t>(sf.levels.size()) - sf.drop;
        ici.arrayLayers = type == 10 ? 1 : sf.layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g.phys, make_fmt, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ici.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        const auto t_image = std::chrono::steady_clock::now();
        // A replacement whose image cannot be made (here, or for no memory or staging below): its file is left out, and
        // the failed surface goes at the next submission (textures_follow_mods_locked) - the game's texture is made at
        // the bind after, not a texture missing for good.
        if (vkCreateImage(g.device, &ici, nullptr, &sf.image) != VK_SUCCESS) {
            host_log("texture: image creation failed (format %d %ux%u)", make_fmt, sf.width, sf.height);
            if (sf.repl) texture_mods::exclude(*sf.repl, "its image could not be made");
            sf.failed = true;
            note_surface_added(g_surfaces[base] = sf);
            return VK_NULL_HANDLE;
        }
        vk_name_image(sf.image, storage ? "surface a shader writes" : "texture", base, ici);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, sf.image, &req);
        // A texture the GPU writes - its resource bound as a render target,
        // depth or unordered-access view (D3D11's bind flags 0x20, 0x40,
        // 0x80), or the GPU-written one it replaces - lives as long as an
        // area's targets do: in their blocks (image_memory_alloc's cls).
        int cls = kHeapTextures;
        {
            GxResourceInfo r;
            if ((have_replaced && replaced.gpu_written) ||
                (gx_resource_at(base, std::max<std::size_t>(sf.total_src, 1), &r) && (r.bind & 0xe0) != 0))
                cls = kHeapTargets;
        }
        if (!image_memory_alloc(req, sf.memory, true, cls)) {
            vkDestroyImage(g.device, sf.image, nullptr);
            sf.image = VK_NULL_HANDLE;
            if (sf.repl) texture_mods::exclude(*sf.repl, "no video memory for its image");
            sf.failed = true;
            note_surface_added(g_surfaces[base] = sf);
            return VK_NULL_HANDLE;
        }
        vkBindImageMemory(g.device, sf.image, sf.memory.memory, sf.memory.offset);
        g_tex_image_us.fetch_add(us_since(t_image), std::memory_order_relaxed);
        if (sf.repl) texture_mods::note_made(*sf.repl, sf.memory.size, sf.repl_game_bytes, true);
        sf.info = ici;
        census_upload(sf, nullptr);  // first: whether it is a GX resource's decides how it is watched
        const bool carried = have_replaced && !replaced_other_gen && !sf.repl && !replaced.repl && carry_surface_locked(sf, replaced);
        if (have_replaced && replaced.gpu_written) {
            tex_event(base, sf.total_src, "  0x%llx: the GPU-written texels were %s (%zu of %zu levels)",
                      static_cast<unsigned long long>(base), carried ? "carried over" : "LOST - uploaded from guest memory instead",
                      std::min(sf.levels.size(), replaced.levels.size()), sf.levels.size());
        }
        if (!sf.gx_registered) census_unregistered_new(sf, dfmt, nfmt);
        census_2d_locked(sf);
        // A GX texture made without data gets no upload (nodata_first_content_locked).
        if (!carried && !nodata_first_content_locked(sf) && !upload_surface(sf, VK_IMAGE_ASPECT_COLOR_BIT, true, t_defer_ok)) {
            if (sf.repl) texture_mods::exclude(*sf.repl, "no staging for its upload");
            sf.failed = true;
            note_surface_added(g_surfaces[base] = sf);
            return VK_NULL_HANDLE;
        }
        // BBHOST_TEX_PROBE=0xbase: every surface created at that address, with
        // what the guest memory it was uploaded from held.
        const std::uint64_t probe = tex_probe_base();
        if (probe && base == probe) {
            const auto* g8 = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(base));
            std::size_t nonzero = 0;
            for (std::size_t i = 0; i < sf.slice_src_bytes; ++i) nonzero += g8[i] != 0;
            std::uint64_t head[4] = {};
            std::memcpy(head, g8, sizeof(head));
            host_log("texture probe: 0x%llx %ux%u x%u dfmt=%u nfmt=%u tiling=%u type=%u; layer 0 is %zu bytes, %zu non-zero; "
                     "first %016llx %016llx %016llx %016llx",
                     static_cast<unsigned long long>(base), width, height, slices, dfmt, nfmt, tiling, type, sf.slice_src_bytes,
                     nonzero, static_cast<unsigned long long>(head[0]), static_cast<unsigned long long>(head[1]),
                     static_cast<unsigned long long>(head[2]), static_cast<unsigned long long>(head[3]));
        }
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 40 && width > 1) {
            host_log("texture: uploaded 0x%llx %ux%ux%u dfmt=%u nfmt=%u tiling=%u type=%u (%zu KiB)", static_cast<unsigned long long>(base),
                     width, height, slices, dfmt, nfmt, tiling, type, sf.slice_dst_bytes * slices / 1024);
        }
        if (sf.drop) {
            ++g_quality_surfaces;
            for (std::uint32_t l = 0; l < sf.drop; ++l) g_quality_saved += sf.levels[l].dst_slice_bytes * sf.slices;
            static int quality_logs = 0;
            if (quality_logs++ < 8) {
                host_log("texture: 0x%llx %ux%u x%u dfmt=%u %zu levels made at %ux%u, %zu levels (texture quality)", static_cast<unsigned long long>(base),
                         width, height, slices, dfmt, sf.levels.size(), ici.extent.width, ici.extent.height, sf.levels.size() - sf.drop);
            }
        } else if (have_replaced && replaced.drop) {
            ++g_quality_full;
        }
        it = g_surfaces.emplace(base, sf).first;
        note_surface_added(it->second);
        if (!carried && !it->second.repl) {  // (a replacement's texels are the file's)
            take_pending_fill_locked(it->second);
            take_pending_updates_locked(it->second);
        }
        if (!t_force_async) {
            ++g_bind_made;
            g_bind_made_bytes += it->second.memory.size;
            if (auto r = g_bind_reason.find(base); r != g_bind_reason.end()) {
                ++(r->second == kBindHeld ? g_bind_made_held : g_bind_made_gone);
                g_bind_reason.erase(r);
            }
        }
        ++g_tiling_hist[tiling];
        if (sf.base < 0x157010000ull && sf.base + sf.total_src > 0x15700c000ull) {
            host_log("texture: surface 0x%llx %ux%u type=%u tiling=%u src=%zu overlaps 0x15700c000-0x157010000 (end 0x%llx)",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.type, sf.tiling, sf.total_src,
                     static_cast<unsigned long long>(sf.base + sf.total_src));
        } else if (sf.base >= 0x155400000ull && sf.base < 0x165400000ull) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 24) {
                host_log("texture: GFX-heap surface 0x%llx %ux%u type=%u tiling=%u src=%zu (end 0x%llx)",
                         static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.type, sf.tiling, sf.total_src,
                         static_cast<unsigned long long>(sf.base + sf.total_src));
            }
        }
    } else {
        refresh_surface_locked(it->second);
    }
    Surface& sf = it->second;
    g_last_view_surface = &sf;
    if (!t_force_async) ahead_defer::met_pending(sf, "a lookup");
    if (!t_force_async || !sf.used_ms) sf.used_ms = now_ms();
    if (sf.ahead && !sf.ahead_used && !t_force_async) {
        sf.ahead_used = true;
        g_ahead_used.fetch_add(1, std::memory_order_relaxed);
        if (sf.prep && !prep_done(*sf.prep)) g_ahead_bind_before_prep.fetch_add(1, std::memory_order_relaxed);
    }
    // A replacement's views: its own format, sRGB as this bind's T# asks (one texture viewed both ways gets both views).
    const VkFormat vfmt = sf.repl && !storage ? tex_formats::repl_view_format(fi.format, sf.format) : view_fmt;
    // Array views start at BASE_ARRAY; the surface holds every slice.
    const std::uint32_t view_first = (type == 12 || type == 13) ? std::min(base_array, sf.layers - 1) : 0;
    const std::uint32_t view_layers = flat_2d ? 1u : type == 10 ? 1u : (type == 12 || type == 13) ? std::max(1u, std::min(sf.layers - view_first, last_array >= base_array ? last_array - base_array + 1 : 1u)) : sf.layers;
    std::uint64_t vkey = fnv1a(&vfmt, sizeof(vfmt));
    const std::uint32_t swz = storage ? 0xfffu : (w[3] & 0xfff);
    vkey = fnv1a(&swz, 4, vkey);
    vkey = fnv1a(&storage, 1, vkey);
    vkey = fnv1a(&view_first, 4, vkey);
    vkey = fnv1a(&view_layers, 4, vkey);
    const std::uint32_t nlv = static_cast<std::uint32_t>(sf.levels.size());
    std::uint32_t view_base_level = std::min(base_level, nlv - 1);
    std::uint32_t view_levels = storage ? 1u : std::max(1u, std::min(nlv - view_base_level, last_level >= base_level ? last_level - base_level + 1 : 1u));
    // A replacement's chain is the file's: a view to the end of the game's chain views to the end of the file's.
    if (sf.repl && !storage && last_level + 1 >= sf.repl_game_levels) view_levels = nlv - view_base_level;
    if (sf.drop) {  // in the image's levels (Surface::drop)
        const texture_quality::Levels in_image = texture_quality::view_levels(view_base_level, view_levels, sf.drop);
        view_base_level = in_image.base;
        view_levels = in_image.count;
    }
    vkey = fnv1a(&view_base_level, 4, vkey);
    vkey = fnv1a(&view_levels, 4, vkey);
    auto vit = sf.views.find(vkey);
    if (vit != sf.views.end()) return vit->second;
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = sf.image;
    vci.viewType = vt;
    vci.format = vfmt;
    if (!storage) vci.components = {swizzle(w[3] & 7), swizzle((w[3] >> 3) & 7), swizzle((w[3] >> 6) & 7), swizzle((w[3] >> 9) & 7)};
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, view_base_level, view_levels, view_first, view_layers};
    VkImageViewUsageCreateInfo narrowed{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    if (!storage) narrow_sampled_view_usage(vci, narrowed);
    VkImageView view = VK_NULL_HANDLE;
    const auto t_view = std::chrono::steady_clock::now();
    if (vkCreateImageView(g.device, &vci, nullptr, &view) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_tex_view_us.fetch_add(us_since(t_view), std::memory_order_relaxed);
    sf.views[vkey] = view;
    note_view(view, sf.image, sf.info, vci, sf.base, false);
    return view;
}

// Who moved the epoch, by return address (BBHOST_EPOCH_SITES=1): every bump
// empties both view memos, so a bump every frame costs every binding a resolve.
namespace {
struct EpochSite { void* site; std::uint64_t n; };
EpochSite g_epoch_sites[16];
const bool g_epoch_sites_on = [] { const char* e = std::getenv("BBHOST_EPOCH_SITES"); return e && e[0] == '1'; }();
}
__attribute__((noinline)) void bump_view_epoch() {
    {
        cache_rw::Write cw(cache_rw::kViews);  // stage 4b.1a's readers see the entries go
        ++g_view_epoch;
    }
    if (!g_epoch_sites_on) return;
    void* site = __builtin_return_address(0);
    for (EpochSite& e : g_epoch_sites) {
        if (e.site == site || !e.site) { e.site = site; ++e.n; return; }
    }
}
std::string view_epoch_sites_report() {
    if (!g_epoch_sites_on) return std::string();
    std::string out = "texture: view epoch bumps by site:";
    char buf[64];
    for (const EpochSite& e : g_epoch_sites) {
        if (!e.site) break;
#if !defined(_WIN32)
        Dl_info info{};
        const std::uintptr_t off = dladdr(e.site, &info) && info.dli_fbase
                                       ? reinterpret_cast<std::uintptr_t>(e.site) - reinterpret_cast<std::uintptr_t>(info.dli_fbase)
                                       : reinterpret_cast<std::uintptr_t>(e.site);
#else
        const std::uintptr_t off = reinterpret_cast<std::uintptr_t>(e.site);  // the address: no dladdr
#endif
        std::snprintf(buf, sizeof(buf), " +0x%llx:%llu", static_cast<unsigned long long>(off), static_cast<unsigned long long>(e.n));
        out += buf;
    }
    return out;
}
std::uint64_t view_epoch() { return g_view_epoch; }

// The memo in front of texture_view_uncached(). See ViewMemoEntry above for
// what it may and may not skip.
VkImageView texture_view(const std::uint32_t* w, bool storage, bool& dims_ok, std::uint32_t& dim, bool& arrayed,
                         bool shader_arrayed, bool r128) {
    if (t_run_draw && t_run_draw->list) {  // stage 4b.1b's list mode: views by their GX id only (the splice asks those)
        g_list_image_stops[0].fetch_add(1, std::memory_order_relaxed);
        run_part_stop(kRunStopImages);
        return VK_NULL_HANDLE;
    }
    if (!g_view_memo_mode) {
        const VkImageView v = texture_view_uncached(w, storage, dims_ok, dim, arrayed, shader_arrayed, r128);
        if (img_census::on()) img_census::g_last = g_last_view_surface;
        return v;
    }
    const int nw = r128 ? 4 : 8;
    const std::uint8_t flags = static_cast<std::uint8_t>((storage ? 1 : 0) | (shader_arrayed ? 2 : 0) | (r128 ? 4 : 0));
    std::uint64_t key = fnv1a(w, static_cast<std::size_t>(nw) * 4);
    key = fnv1a(&flags, 1, key) | 1;
    std::size_t idx = key & (kViewMemoSlots - 1);
    ViewMemoEntry* free_slot = nullptr;
    for (int probe = 0; probe < kViewMemoProbes; ++probe, idx = (idx + 1) & (kViewMemoSlots - 1)) {
        ViewMemoEntry& e = g_view_memo[idx];
        if (e.epoch != g_view_epoch) {
            if (!free_slot) free_slot = &e;
            continue;
        }
        // The hash is verified against the words, so a collision costs a
        // resolve rather than the wrong texture.
        if (e.key != key || e.flags != flags || std::memcmp(e.w, w, static_cast<std::size_t>(nw) * 4) != 0) continue;
        // A target a copy left unmade into (BBHOST_COPY_ELIDE) binds its source's image
        // until the copy is made: resolved again, and not remembered.
        if (!e.sf && copy_elide_live() && copy_elide_hides_tsharp(w)) break;
        if (e.sf) {
            refresh_surface_locked(*e.sf);
            ahead_defer::met_pending(*e.sf, "the words' memo");
        }
        if (img_census::on()) img_census::g_last = e.sf;
        if (!run_part()) ++g_view_memo_hits;
        if (g_view_memo_mode == 2) {
            bool real_ok = true;
            std::uint32_t real_dim = 0;
            bool real_arrayed = false;
            const VkImageView real = texture_view_uncached(w, storage, real_ok, real_dim, real_arrayed, shader_arrayed, r128);
            if (real != e.view || real_dim != e.dim || real_arrayed != e.arrayed || real_ok != e.dims_ok) {
                ++g_view_memo_mismatch;
                static std::atomic<int> logs{0};
                if (logs.fetch_add(1) < 16) {
                    host_log("texture: view memo disagreed for T# at 0x%llx (memo dim %u arrayed %d, resolved dim %u arrayed %d, %s view)",
                             static_cast<unsigned long long>(tsharp_base(w)), e.dim, e.arrayed ? 1 : 0, real_dim,
                             real_arrayed ? 1 : 0, real == e.view ? "same" : "a different");
                }
                dims_ok = real_ok;
                dim = real_dim;
                arrayed = real_arrayed;
                return real;
            }
        }
        dims_ok = e.dims_ok;
        dim = e.dim;
        arrayed = e.arrayed;
        return e.view;
    }
    if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order (BBHOST_RUN_COMMIT)
    g_last_view_surface = nullptr;
    g_last_view_no_memo = false;
    const VkImageView view = texture_view_uncached(w, storage, dims_ok, dim, arrayed, shader_arrayed, r128);
    if (img_census::on()) img_census::g_last = g_last_view_surface;
    ++g_view_memo_misses;
    if (g_last_view_no_memo) return view;
    // Only a descriptor that resolved is remembered. A T# whose memory is not
    // mapped yet, or whose surface failed to upload, has to be tried again:
    // the game streams the texture in later, and a remembered null would never
    // come back.
    if (view == VK_NULL_HANDLE) return view;
    if (!free_slot) {
        free_slot = &g_view_memo[key & (kViewMemoSlots - 1)];
        ++g_view_memo_evictions;
    }
    free_slot->key = key;
    free_slot->epoch = g_view_epoch;
    free_slot->view = view;
    free_slot->sf = g_last_view_surface;
    free_slot->dim = dim;
    free_slot->flags = flags;
    free_slot->arrayed = arrayed;
    free_slot->dims_ok = dims_ok;
    std::memcpy(free_slot->w, w, static_cast<std::size_t>(nw) * 4);
    if (nw < 8) std::memset(free_slot->w + nw, 0, (8 - nw) * 4);
    if (!free_slot->sf) g_view_memo_targets.note(static_cast<std::size_t>(free_slot - g_view_memo.data()));
    return view;
}

// The memo keyed by a shader-resource view's id. Two places an
// id (host/id_view_table.h); an entry lives while the view epoch it was made in is current, like the
// words memo's. A miss resolves through the words (texture_view_uncached),
// which also names the surface to keep fresh.
// Stage 2 (BBHOST_GXVK_IMAGES=1) makes the entry the view's handle: one line that also carries the pipeline key's
// dims for its bindings (decoded once), and, for a GX texture's image nothing has written since its upload
// (images_static), lets a binding skip the surface's refresh while g_static_epoch stands and the coarse clock is
// before recheck_ms - the entry and two globals instead of the surface's cold lines. The refresh still runs every
// kStaticRecheckMs, which keeps its hash schedule and the eviction's clock (Surface::used_ms) going.
constexpr std::uint32_t kNoKeyDim = ~0u;
constexpr std::uint32_t kStaticRecheckMs = 200;
struct alignas(64) IdViewEntry {
    std::uint32_t id = 0;
    std::uint8_t flags = 0;
    bool arrayed = false, dims_ok = false;
    bool fast = false;  // stage 2: refreshes skipped while static_epoch and recheck_ms hold
    std::uint32_t epoch = 0;  // g_view_epoch's low 32 bits
    // The recording its surface was last kept fresh in (record_serial + 1, low 32 bits):
    // under BBHOST_REFRESH_ONCE a surface is checked once a recording, and the
    // Surface itself is a cold line to read just to learn that it was.
    std::uint32_t refreshed = 0;
    VkImageView view = VK_NULL_HANDLE;
    Surface* sf = nullptr;
    std::uint32_t dim = 0;
    // Stage 2: the pipeline key's dims for a binding of these flags that is not a depth compare (image_dim_of: the dim
    // with the texel kind << 8, arrayed in bit 31); kNoKeyDim until a key has decoded them.
    std::uint32_t key_dim = kNoKeyDim;
    std::uint32_t static_epoch = 0, recheck_ms = 0;
    // Stage 2, bindless: the view's slot in the global set, taken when the entry is made (0: none); it lives as long
    // as the view, and the view as long as the entry's epoch.
    std::uint32_t slot = 0;
    // BBHOST_TEX_FORGET=compare: its view was exchanged (exchange_target_memos_locked) and is resolved at its next binding.
    bool check = false;
    // Stage 2: the T#'s base (tsharp_base), for what a draw does with its images' addresses (the recent-draw ring, the
    // owed clears' overlap) without decoding the words again; 0 until the entry is made under stage 2.
    std::uint64_t base = 0;
};
static_assert(sizeof(IdViewEntry) == 64, "an entry is one line");
IdViewEntry g_id_views[id_views::kPlaces];
id_views::TargetPlaces<id_views::kPlaces> g_id_view_targets;  // those of render targets (exchange_target_memos_locked)
// The pool's readers' copy of each entry's key and view (its draws' views), written with the entry under
// cache_rw's lock and nowhere else: the command processor writes an entry's own line at every refresh (refreshed,
// fast, static_epoch, recheck_ms, key_dim), and a reader on that line took it from the command processor's cache
// each time.
struct alignas(64) IdViewPub {
    std::uint32_t id = 0, epoch = 0;
    VkImageView view = VK_NULL_HANDLE;
    // The view before, the frame this one was published in, and whether a target's two take turns (id_views::follow_turns).
    VkImageView alt = VK_NULL_HANDLE;
    std::uint32_t alt_slot = 0, frame = 0;
    // What a pool's draw takes of the entry as it was made (the entry itself may hold another id by then).
    std::uint64_t base = 0;
    std::uint64_t made = 0;  // its publication's number (the older way is published over)
    std::uint32_t dim = 0, slot = 0;
    std::uint8_t flags = 0;
    bool target = false;  // no texture surface (a render target's view)
    bool dims_ok = false, arrayed = false;
    bool turns = false;
};
static_assert(sizeof(IdViewPub) == 64, "a publication is one line");
// Two ways a set, as many as the places of the entries that share its bits:
// with one, two views whose ids shared it took turns in it - each time the
// other was published, a pool's draw of the first found another view there
// and was refused ('images'). Written under the readers' lock, exclusive.
constexpr std::size_t kIdViewWays = 2;
constexpr std::size_t kIdViewSets = id_views::kPlaces / kIdViewWays;
IdViewPub g_id_views_pub[kIdViewSets][kIdViewWays];
std::uint64_t g_id_views_pub_made = 0;  // (the command processor's)
std::atomic<std::uint32_t> g_cp_frame{0};  // the frame the command processor is in, by the number its draws carry (GxDrawObjects::call_frame)
std::atomic<std::uint64_t> g_id_views_alt{0};  // a pool's draws that took the view before
// The way that holds `id`'s publication, or null.
inline const IdViewPub* id_view_pub(std::uint32_t id) {
    const IdViewPub* const ways = g_id_views_pub[id & (kIdViewSets - 1)];
    for (std::size_t k = 0; k < kIdViewWays; ++k) {
        if (ways[k].id == id) return &ways[k];
    }
    return nullptr;
}
// The command processor publishes entry `e` (its id's set): into the way that holds its id, else the older.
void id_view_publish(const IdViewPub& e) {
    IdViewPub* const ways = g_id_views_pub[e.id & (kIdViewSets - 1)];
    IdViewPub* to = &ways[0];
    for (std::size_t k = 0; k < kIdViewWays; ++k) {
        if (ways[k].id == e.id) {
            to = &ways[k];
            break;
        }
        if (ways[k].made < to->made) to = &ways[k];
    }
    *to = e;
    to->made = ++g_id_views_pub_made;
}
std::uint64_t g_id_view_hits = 0, g_id_view_misses = 0;
// BBHOST_TEX_FORGET and its counts (exchange_target_memos_locked), under g.mu.
const int g_forget_mode = [] {
    const char* e = std::getenv("BBHOST_TEX_FORGET");
    return !e || !*e ? 0 : std::strcmp(e, "walk") == 0 ? 1 : std::strcmp(e, "compare") == 0 ? 2 : 0;
}();
std::uint64_t g_forget_checked = 0, g_forget_missed = 0;
std::uint64_t g_exchanged = 0, g_exchange_forgotten = 0;        // entries given the other image's view, or forgotten
std::uint64_t g_exchange_checked = 0, g_exchange_differed = 0;  // compare: exchanged ones resolved again at a binding
// Stage 2's counts (under g.mu): bindings that skipped the refresh; refreshes run, by why the skip did not apply;
// compare mode's refreshes the skip would have left out (and of them the hash backstop's catches, which a skip only
// delays to the next recheck), and entries whose surface is not their view's resource's image by generation.
std::uint64_t g_images_skips = 0, g_images_not_static = 0, g_images_epoch = 0, g_images_due = 0, g_images_pending = 0;
std::uint64_t g_images_missed = 0, g_images_backstop = 0, g_images_wrong_gen = 0, g_images_compared = 0;

// Stage 2: a surface whose refresh a view entry may skip while nothing that counts changes it - a GX texture's image
// by identity (not hashed, not watched) that no shader, fill, copy, upload token, command-processor write or GX map
// has touched since its upload. refresh_surface_locked has nothing to do for it but its hash schedule.
bool images_static(const Surface& sf) {
    return by_identity(sf) && !g_hash_registered && sf.image && !sf.failed && !sf.watched && !sf.gpu_written && !sf.cp_dirty &&
           !sf.copied_mips && !sf.gx_dirty && !sf.pending;
}
// After the entry's surface was refreshed: whether its bindings skip the refresh from here.
void images_settle(IdViewEntry& e) {
    e.fast = e.sf && images_static(*e.sf);
    if (!e.fast) return;
    e.sf->static_fast = true;
    e.static_epoch = g_static_epoch;
    e.recheck_ms = static_cast<std::uint32_t>(g_coarse_ms) + kStaticRecheckMs;
}
// The entry's surface refreshed as today's binding would, under stage 2: `skip` is whether the entry would have
// skipped it. Compare mode refreshes anyway and counts what the skip would have missed.
void images_refresh(IdViewEntry& e, bool skip) {
    Surface& sf = *e.sf;
    if (!skip) {
        ++(!e.fast ? g_images_not_static
           : e.static_epoch != g_static_epoch ? g_images_epoch
           : gx_writes_pending().load(std::memory_order_relaxed) ? g_images_pending
                                                                  : g_images_due);
        refresh_surface_locked(sf);
        images_settle(e);
        return;
    }
    // Compare (=2): today's refresh runs; a skip is wrong where it found work - an upload, a write, a new image. A GX
    // map told since the skip was decided (another thread's) is the next binding's to drain, not a miss.
    if (gx_writes_pending().load(std::memory_order_acquire)) {
        ++g_images_pending;
        refresh_surface_locked(sf);
        images_settle(e);
        return;
    }
    ++g_images_compared;
    const std::uint32_t uploads = sf.uploads;
    const VkImage image = sf.image;
    const std::uint64_t backstop = g_census_check_missed.load(std::memory_order_relaxed);
    refresh_surface_locked(sf);
    if (sf.uploads != uploads || sf.image != image || !images_static(sf)) {
        if (g_census_check_missed.load(std::memory_order_relaxed) != backstop) {
            ++g_images_backstop;
        } else if (g_images_missed++ < 8) {
            host_log("texture: stage 2: a refresh skipped for 0x%llx %ux%u would have missed %s", static_cast<unsigned long long>(sf.base),
                     sf.width, sf.height, sf.uploads != uploads ? "an upload" : sf.image != image ? "a new image" : "a write");
        }
    }
    images_settle(e);
}

// BBHOST_TEX_FORGET=compare: the first binding of an entry whose view was exchanged resolves it as if it had been
// forgotten; a view that differs is counted (and the entry forgotten, so the draw gets the right one).
void exchange_check_locked(IdViewEntry& e, const std::uint32_t* w, bool storage, bool shader_arrayed, bool r128) {
    if (run_part() || (t_run_draw && t_run_draw->list)) return;  // (the command processor's own bindings)
    e.check = false;
    if (e.epoch != static_cast<std::uint32_t>(g_view_epoch)) return;
    bool dims_ok = true, arrayed = false;
    std::uint32_t dim = 0;
    const VkImageView now = texture_view_uncached(w, storage, dims_ok, dim, arrayed, shader_arrayed, r128, gx_view_gen_by_id(e.id));
    ++g_exchange_checked;
    if (now == e.view && dims_ok == e.dims_ok && dim == e.dim && arrayed == e.arrayed) return;
    if (g_exchange_differed++ < 8) {
        host_log("texture: view %u of 0x%llx, exchanged with its target's image, resolves to another (dim %u/%u, arrayed %d/%d)", e.id,
                 static_cast<unsigned long long>(e.base), e.dim, dim, e.arrayed ? 1 : 0, arrayed ? 1 : 0);
    }
    e.epoch = 0;
}

VkImageView texture_view_by_id(std::uint32_t id, const std::uint32_t* w, bool storage, bool& dims_ok, std::uint32_t& dim, bool& arrayed,
                               bool shader_arrayed, bool r128, std::uint32_t* slot, std::uint64_t* base) {
    const std::uint8_t flags = static_cast<std::uint8_t>((storage ? 1 : 0) | (shader_arrayed ? 2 : 0) | (r128 ? 4 : 0));
    if (t_run_draw && t_run_draw->list) [[unlikely]] {
        // Stage 4b.1b's list mode, under the readers' lock (out of line: the
        // pool's draws only): the entry as it was made (its view, dims, surface
        // and slot are written only with the lock held), its refresh asked at
        // the splice (texture_view_splice_ok). An entry the view epoch has
        // moved past since it was refreshed still names its view: the splice
        // binds the commit only where the entry holds that view at the epoch of
        // its place (texture_view_splice_ok), and a set that held a view let go
        // is dropped from the cache first. Whether a copy left unmade hides the
        // image (BBHOST_COPY_ELIDE) is the splice's to say too: the ledger is
        // the command processor's, and says nothing of a draw's place ahead of it.
        return [&]() __attribute__((noinline)) {
            const IdViewPub* const pub = id_view_pub(id);
            VkImageView found = pub && pub->flags == flags ? pub->view : VK_NULL_HANDLE;
            std::uint32_t at = pub ? pub->slot : 0;
            // (One of two targets that exchange their images once a frame, and this draw's place comes after the next
            // exchange: the other view.)
            if (found && id_views::takes_alt(*pub, t_run_draw->list->call_frame)) [[unlikely]] {
                found = pub->alt;
                at = pub->alt_slot;
                g_id_views_alt.fetch_add(1, std::memory_order_relaxed);
            }
            if (!found) {
                g_list_image_stops[1].fetch_add(1, std::memory_order_relaxed);
                // (BBHOST_GXVK_LISTS_TIMES: why - none published in its slot, other views' there, or its own with other
                // flags.)
                if (gxvk_lists::times()) {
                    const IdViewPub* const ways = g_id_views_pub[id & (kIdViewSets - 1)];
                    const int why = pub ? 2 : ways[0].id || ways[1].id ? 1 : 0;
                    g_list_view_stop_why[why].fetch_add(1, std::memory_order_relaxed);
                }
                run_part_stop(kRunStopImages);
                return VkImageView{VK_NULL_HANDLE};
            }
            t_run_draw->list->note_view(id, flags, found, pub->target, w);
            if (slot) *slot = at;
            if (base) *base = pub->base;
            dims_ok = pub->dims_ok;
            dim = pub->dim;
            arrayed = pub->arrayed;
            return found;
        }();
    }
    IdViewEntry& e = id_views::find(g_id_views, id);
    // A target a copy left unmade into (BBHOST_COPY_ELIDE) binds its source's image until the copy is made: resolved
    // again (by its T#'s base, which stage 2's entries keep), and not remembered.
    const bool elided = e.id == id && !e.sf && copy_elide_live() && (g_images_mode ? copy_elide_hides(e.base) : copy_elide_hides_tsharp(w));
    if (e.check && e.id == id && !elided) [[unlikely]] exchange_check_locked(e, w, storage, shader_arrayed, r128);
    if (e.id == id && e.epoch == static_cast<std::uint32_t>(g_view_epoch) && e.flags == flags && !elided) {
        // Stage 2: an image nothing has changed since the entry last refreshed its surface binds as it is. Compare
        // mode leaves the recheck out (it refreshes anyway), so every refresh a skip stands in for is checked.
        const bool skip = e.fast && e.static_epoch == g_static_epoch &&
                          (g_images_mode == 2 || static_cast<std::int32_t>(static_cast<std::uint32_t>(g_coarse_ms) - e.recheck_ms) < 0) &&
                          !gx_writes_pending().load(std::memory_order_acquire);
        const bool part = run_part();  // BBHOST_RUN_COMMIT: a run part's draw writes no entry and no count
        if (t_run_draw && t_run_draw->list) {
            // Stage 4b.1b's list mode: its refresh is asked at its splice, in
            // the recording it lands in (texture_view_splice_ok).
            t_run_draw->list->note_view(id, flags, e.view, true, w);
        } else if (skip && g_images_mode == 1) {
            if (!part) ++g_images_skips;
        } else {
            const std::uint32_t stamp = static_cast<std::uint32_t>(g.record_serial + 1);
            if (e.sf && (!g_refresh_once || e.refreshed != stamp)) {
                if (run_part_stop(kRunStopRefresh)) return VK_NULL_HANDLE;  // refreshed in order
                if (g_images_mode) {
                    images_refresh(e, skip);
                } else {
                    refresh_surface_locked(*e.sf);
                }
                e.refreshed = stamp;
            }
        }
        if (e.sf) ahead_defer::met_pending(*e.sf, "its view's entry");
        if (g_images_mode == 2 && e.sf && e.sf->gx_registered) {
            // The handle names its view's image: the surface is the resource's the view was made over, by generation.
            const std::uint64_t gen = gx_view_gen_by_id(id);
            if (gen && e.sf->gx_gen && e.sf->gx_gen != gen && g_images_wrong_gen++ < 8) {
                host_log("texture: stage 2: view %u's entry binds 0x%llx of generation %llu, the view's resource is generation %llu", id,
                         static_cast<unsigned long long>(e.sf->base), static_cast<unsigned long long>(e.sf->gx_gen),
                         static_cast<unsigned long long>(gen));
            }
        }
        if (img_census::on()) img_census::g_last = e.sf;
        if (slot) *slot = e.slot;
        if (base) *base = e.base;
        if (!part) ++g_id_view_hits;
        dims_ok = e.dims_ok;
        dim = e.dim;
        arrayed = e.arrayed;
        return e.view;
    }
    if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order (BBHOST_RUN_COMMIT)
    ++g_id_view_misses;
    if (slot) *slot = 0;
    if (base) *base = 0;
    g_last_view_surface = nullptr;
    g_last_view_no_memo = false;
    const VkImageView view = texture_view_uncached(w, storage, dims_ok, dim, arrayed, shader_arrayed, r128, gx_view_gen_by_id(id));
    if (img_census::on()) img_census::g_last = g_last_view_surface;
    // As the words memo: only a view that resolved is remembered - a texture
    // not streamed in yet has to be tried again (and a region copy is made
    // again at every bind).
    if (view != VK_NULL_HANDLE && !g_last_view_no_memo) {
        cache_rw::Write cw(cache_rw::kViews);  // stage 4b.1a's readers see the entry whole
        // (Its entry, or the place it gets: not always the one looked at above.)
        IdViewEntry& e = id_views::place(g_id_views, id, static_cast<std::uint32_t>(g_view_epoch));
        e = IdViewEntry{};
        e.id = id;
        e.flags = flags;
        e.arrayed = arrayed;
        e.dims_ok = dims_ok;
        e.epoch = static_cast<std::uint32_t>(g_view_epoch);
        e.view = view;
        e.sf = g_last_view_surface;
        e.dim = dim;
        e.refreshed = static_cast<std::uint32_t>(g.record_serial + 1);
        // The lookup has just brought the surface up to date (uploaded it, or refreshed it on its way).
        if (g_images_mode) {
            images_settle(e);
            if (g.bindless) e.slot = bindless_view_slot_locked(view, storage);
            e.base = tsharp_base(w);
        }
        if (!e.sf) g_id_view_targets.note(static_cast<std::size_t>(&e - g_id_views));
        if (cache_rw::g_readers.load(std::memory_order_relaxed)) {
            IdViewPub pub;
            pub.id = e.id;
            pub.epoch = e.epoch;
            pub.view = e.view;
            pub.flags = e.flags;
            pub.target = !e.sf;
            pub.dims_ok = e.dims_ok;
            pub.arrayed = e.arrayed;
            pub.dim = e.dim;
            pub.slot = e.slot;
            pub.base = e.base;
            pub.frame = g_cp_frame.load(std::memory_order_relaxed);
            if (pub.target) {
                const IdViewPub* const was = id_view_pub(id);
                id_views::follow_turns(pub, was && was->target && was->flags == flags ? was : nullptr);
            }
            id_view_publish(pub);
        }
        if (slot) *slot = e.slot;
        if (base) *base = e.base;
    }
    return view;
}

void texture_view_splice_prefetch(std::uint32_t id) {
    const IdViewEntry& e = id_views::find(g_id_views, id);
    if (e.sf) __builtin_prefetch(&e.sf->pending);
}

std::atomic<std::uint64_t> g_splice_view_why[kSpliceViewWhys] = {};
std::atomic<std::uint64_t> g_splice_view_again[2] = {};
bool texture_view_splice_ok(std::uint32_t id, std::uint8_t flags, VkImageView view) {
    IdViewEntry& e = id_views::find(g_id_views, id);
    const auto no = [](int why) {
        g_splice_view_why[why].fetch_add(1, std::memory_order_relaxed);
        return false;
    };
    if (e.id != id || e.flags != flags) return no(kSpliceViewGone);
    if (e.epoch != static_cast<std::uint32_t>(g_view_epoch)) return no(kSpliceViewEpoch);
    if (e.view != view) return no(kSpliceViewOther);
    if (e.check) return no(kSpliceViewGone);  // BBHOST_TEX_FORGET=compare: resolved again (texture_view_splice_again)
    // A pending copy's destination has its source's image bound until the copy is made: in order. (Without stage 2 an
    // entry keeps no base: any target's, then.)
    if (!e.sf && copy_elide_live() && (!g_images_mode || copy_elide_hides(e.base))) return no(kSpliceViewElided);
    if (e.sf && e.sf->pending) return no(kSpliceViewPending);  // a made-ahead upload to record first
    const bool skip = e.fast && e.static_epoch == g_static_epoch &&
                      (g_images_mode == 2 || static_cast<std::int32_t>(static_cast<std::uint32_t>(g_coarse_ms) - e.recheck_ms) < 0) &&
                      !gx_writes_pending().load(std::memory_order_acquire);
    if (skip && g_images_mode == 1) {
        ++g_images_skips;
        return true;
    }
    // Its refresh in this recording, made here as texture_view_by_id makes it
    // in order: the gate's checks, an upload into the recording's uploads
    // (before its draws), its stamp.
    const std::uint32_t stamp = static_cast<std::uint32_t>(g.record_serial + 1);
    if (e.sf && (!g_refresh_once || e.refreshed != stamp)) {
        if (g_images_mode) {
            images_refresh(e, skip);
        } else {
            refresh_surface_locked(*e.sf);
        }
        e.refreshed = stamp;
        if (e.view != view || e.id != id) return no(kSpliceViewRemade);  // (remade by its refresh: in order)
    }
    if (e.sf) ahead_defer::met_pending(*e.sf, "its view's entry");
    ++g_id_view_hits;
    return true;
}

bool texture_view_splice_again(std::uint32_t id, std::uint8_t flags, VkImageView view, const std::uint32_t* w) {
    if (!w || (!w[0] && !w[1])) return false;  // (no words noted)
    bool dims_ok = false, arrayed = false;
    std::uint32_t dim = 0;
    const VkImageView now = texture_view_by_id(id, w, (flags & 1) != 0, dims_ok, dim, arrayed, (flags & 2) != 0, (flags & 4) != 0, nullptr, nullptr);
    g_splice_view_again[now == view ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
    return now == view;
}

bool texture_key_dims_by_id(std::uint32_t id, std::uint8_t flags, bool depth, std::uint32_t& dim, bool& arrayed) {
    if (t_run_draw && t_run_draw->list) return false;  // stage 4b.1b: key_dim is written without the readers' lock
    const IdViewEntry& e = id_views::find(g_id_views, id);
    if (e.id != id || e.epoch != static_cast<std::uint32_t>(g_view_epoch) || e.flags != flags || e.key_dim == kNoKeyDim) return false;
    dim = e.key_dim & (depth ? 0xffu : 0x7fffffffu);  // a depth compare's has no texel kind (image_dim_of)
    arrayed = (e.key_dim >> 31) != 0;
    return true;
}

void texture_key_dims_note(std::uint32_t id, std::uint8_t flags, std::uint32_t dim, bool arrayed) {
    if (t_run_draw && t_run_draw->list) return;  // (the command processor's to note)
    IdViewEntry& e = id_views::find(g_id_views, id);
    if (e.id == id && e.epoch == static_cast<std::uint32_t>(g_view_epoch) && e.flags == flags) e.key_dim = (dim & 0x7fffffffu) | (arrayed ? 0x80000000u : 0u);
}

int textures_images_mode() { return g_images_mode; }

void textures_frame_recorded(std::uint32_t next) { g_cp_frame.store(next, std::memory_order_relaxed); }
std::uint32_t textures_frame() { return g_cp_frame.load(std::memory_order_relaxed); }

void texture_view_by_id_prefetch(std::uint32_t id) { __builtin_prefetch(&g_id_views[id_views::own_place(id)]); }

void textures_census_binding(int source, VkImageView view) {
    using namespace img_census;
    if (!on() || source < 0 || source > 2) return;
    const Surface* sf = view ? g_last : nullptr;
    if (images_census()) {
        S2 c2 = kS2NotSeen;
        if (source == 2) {
            c2 = kS2Middleware;
        } else if (!sf) {
            // Bound by a GX view's id with no texture surface behind it: the view's image is a target's (or a
            // snapshot of one), which a GX resource made too.
            if (source == 0 && view) c2 = kS2Target;
        } else if (sf->gx_registered) {
            GxResourceInfo info;
            const bool known = gx_resource_at(sf->gx_memory, 1, &info) && info.gen == sf->gx_gen;
            c2 = known && (info.bind & 0x60) ? kS2Target  // D3D11's render-target (0x20) and depth-stencil (0x40) binds
                 : sf->gpu_written || sf->cp_dirty || sf->copied_mips ? kS2Gpu
                 : known && info.initial_data ? kS2Initial
                                              : kS2Other;
        }
        g_s2[c2].fetch_add(1, std::memory_order_relaxed);
        if (source == 0) g_s2_by_id[c2].fetch_add(1, std::memory_order_relaxed);
    }
    const Class c = !view                                             ? kNoView
                    : !sf                                             ? kNoSurface
                    : !sf->gx_registered                              ? kNotGx
                    : sf->gpu_written || sf->cp_dirty || sf->copied_mips ? kGpuWritten
                    : sf->uploads > 1                                 ? kCpuRewritten
                                                                      : kImmutable;
    g_bindings[source][c].fetch_add(1, std::memory_order_relaxed);
    if (sf && sf->ahead) g_ahead[source].fetch_add(1, std::memory_order_relaxed);
    if (view) g_seen[source][c].insert(sf ? static_cast<const void*>(sf) : static_cast<const void*>(view));
    g_last = nullptr;
}

void textures_census_report() {
    using namespace img_census;
    if (!on()) return;
    for (int s = 0; s < 3; ++s) {
        std::uint64_t total = 0;
        for (int c = 0; c < kClasses; ++c) total += g_bindings[s][c].load();
        std::string by;
        for (int c = 0; c < kClasses; ++c) {
            char b[160];
            const std::uint64_t n = g_bindings[s][c].load();
            std::snprintf(b, sizeof b, "%s%s %llu (%.1f%%, %zu distinct)", c ? "; " : "", kClassName[c], static_cast<unsigned long long>(n),
                          total ? 100.0 * static_cast<double>(n) / static_cast<double>(total) : 0.0, g_seen[s][c].size());
            by += b;
        }
        host_log("gxvk census: image bindings %s %llu (of them on an image made at its resource's creation %llu): %s", kSourceName[s],
                 static_cast<unsigned long long>(total), static_cast<unsigned long long>(g_ahead[s].load()), by.c_str());
    }
    std::string rf;
    for (int r = 0; r < kRefreshes; ++r) {
        char b[96];
        std::snprintf(b, sizeof b, "%s%s %llu", r ? ", " : "", kRefreshName[r], static_cast<unsigned long long>(g_refresh[r].load()));
        rf += b;
    }
    host_log("gxvk census: surface refreshes by how they ended: %s", rf.c_str());
    std::string pw;
    for (int c = 0; c < prep_census::kClasses; ++c) {
        char b[96];
        std::snprintf(b, sizeof b, "%s%s %llu", c ? ", " : "", prep_census::kName[c], static_cast<unsigned long long>(prep_census::g_waits[c].load()));
        pw += b;
    }
    host_log("gxvk census: texture prep waits that blocked, by surface: %s", pw.c_str());
    {
        using namespace prep_census;
        std::string q, b;
        for (int o = 0; o < kOrigins; ++o) {
            for (int k = 0; k < kKinds; ++k) {
                char t[200];
                if (const std::uint64_t n = g_queued[o][k].load()) {
                    std::snprintf(t, sizeof t, "%s%s, %s %llu (%llu MiB)", q.empty() ? "" : "; ", kOriginName[o], kKindName[k],
                                  static_cast<unsigned long long>(n), static_cast<unsigned long long>(g_queued_bytes[o][k].load() >> 20));
                    q += t;
                }
                for (int site = 0; site < 2; ++site) {
                    if (const std::uint64_t n = g_blocked[site][o][k].load()) {
                        std::snprintf(t, sizeof t, "%s%s: %s, %s %llu (%.1f ms)", b.empty() ? "" : "; ", site ? "a refresh" : "the submission",
                                      kOriginName[o], kKindName[k], static_cast<unsigned long long>(n),
                                      static_cast<double>(g_blocked_us[site][o][k].load()) / 1000.0);
                        b += t;
                    }
                }
            }
        }
        host_log("gxvk census: texture preps queued by where their upload came from and what they do: %s", q.empty() ? "none" : q.c_str());
        std::string st;
        for (int k = 0; k < kSettleSites; ++k) {
            char t[96];
            std::snprintf(t, sizeof t, "%s%s %llu", k ? ", " : "", kSettleName[k], static_cast<unsigned long long>(g_settle_blocked[k].load()));
            st += t;
        }
        host_log("gxvk census: settles that blocked on a prep, by who asked: %s", st.c_str());
        host_log("gxvk census: texture prep waits that blocked, by where they waited, the upload's origin and the prep's kind: %s (the longest "
                 "at the submission %.1f ms, at a refresh %.1f ms)", b.empty() ? "none" : b.c_str(),
                 static_cast<double>(g_blocked_max_us[0].load()) / 1000.0, static_cast<double>(g_blocked_max_us[1].load()) / 1000.0);
    }
    if (images_census()) {
        std::uint64_t total = 0, by_id = 0, gx = 0;
        for (int c = 0; c < kS2Classes; ++c) total += g_s2[c].load(), by_id += g_s2_by_id[c].load();
        for (int c = kS2Initial; c <= kS2Other; ++c) gx += g_s2[c].load();
        std::string by;
        for (int c = 0; c < kS2Classes; ++c) {
            char b[200];
            std::snprintf(b, sizeof b, "%s%s %llu (%.1f%%; by a view seen made %llu)", c ? "; " : "", kS2Name[c],
                          static_cast<unsigned long long>(g_s2[c].load()), total ? 100.0 * static_cast<double>(g_s2[c].load()) / static_cast<double>(total) : 0.0,
                          static_cast<unsigned long long>(g_s2_by_id[c].load()));
            by += b;
        }
        const std::uint64_t tc_gx = g_s2_targets[0][0].load(), tc_addr = g_s2_targets[0][1].load(), td_gx = g_s2_targets[1][0].load(),
                            td_addr = g_s2_targets[1][1].load();
        const std::uint64_t targets = tc_gx + tc_addr + td_gx + td_addr;
        std::uint64_t gx_by_id = 0;
        for (int c = kS2Initial; c <= kS2Other; ++c) gx_by_id += g_s2_by_id[c].load();
        host_log("render: stage 2 census (BBHOST_GXVK_IMAGES=census): image bindings %llu: %s", static_cast<unsigned long long>(total), by.c_str());
        host_log("render: stage 2 census: targets bound %llu - colour through a GX render-target view seen made %llu, by address %llu; depth "
                 "through a GX depth-stencil view seen made %llu, by address %llu; image bindings and targets from GX objects seen created "
                 "%.1f%% (views seen made and GX resources %.1f%% of the bindings, %.1f%% counting only views bound by their id; targets "
                 "through a GX view %.1f%%)",
                 static_cast<unsigned long long>(targets), static_cast<unsigned long long>(tc_gx), static_cast<unsigned long long>(tc_addr),
                 static_cast<unsigned long long>(td_gx), static_cast<unsigned long long>(td_addr),
                 total + targets ? 100.0 * static_cast<double>(gx_by_id + tc_gx + td_gx) / static_cast<double>(total + targets) : 0.0,
                 total ? 100.0 * static_cast<double>(gx) / static_cast<double>(total) : 0.0,
                 total ? 100.0 * static_cast<double>(gx_by_id) / static_cast<double>(total) : 0.0,
                 targets ? 100.0 * static_cast<double>(tc_gx + td_gx) / static_cast<double>(targets) : 0.0);
        host_log("render: stage 2 census: targets the slot memo answered - colour through a GX view %llu, by address %llu; depth through a "
                 "GX view %llu, by address %llu",
                 static_cast<unsigned long long>(g_s2_target_memo[0][0].load()), static_cast<unsigned long long>(g_s2_target_memo[0][1].load()),
                 static_cast<unsigned long long>(g_s2_target_memo[1][0].load()), static_cast<unsigned long long>(g_s2_target_memo[1][1].load()));
    }
}
// Stage 2's census: a target the draw binds - colour (0) or depth (1) - whether a GX view seen made names it, and
// whether target_image's slot memo answered (a miss is the lookup by address a handle would replace).
void textures_census_target(int depth, bool gx_view, bool memo_hit) {
    if (!img_census::images_census()) return;
    img_census::g_s2_targets[depth ? 1 : 0][gx_view ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
    if (memo_hit) img_census::g_s2_target_memo[depth ? 1 : 0][gx_view ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
}

std::string texture_view_by_id_report() {
    char buf[640];
    std::snprintf(buf, sizeof(buf), "views found by their shader-resource view's id %llu, resolved from the T# for a new id %llu",
                  static_cast<unsigned long long>(g_id_view_hits), static_cast<unsigned long long>(g_id_view_misses));
    std::string s = buf;
    if (g_exchanged || g_exchange_forgotten) {
        s += "; entries given the other view as two targets exchanged their images " + std::to_string(g_exchanged) + " (forgotten " +
             std::to_string(g_exchange_forgotten) + ")";
    }
    if (const std::uint64_t alt = g_id_views_alt.load(std::memory_order_relaxed)) {
        s += "; a pool's draws given the other of two views that take turns " + std::to_string(alt);
    }
    if (g_images_mode) {
        std::snprintf(buf, sizeof(buf), "; stage 2 (BBHOST_GXVK_IMAGES=%d): bindings that skipped their surface's refresh %llu; refreshes run "
                      "%llu for an image not static, %llu after the static epoch moved (%llu moves), %llu due again, %llu with a GX map pending",
                      g_images_mode, static_cast<unsigned long long>(g_images_skips), static_cast<unsigned long long>(g_images_not_static),
                      static_cast<unsigned long long>(g_images_epoch), static_cast<unsigned long long>(g_static_changes),
                      static_cast<unsigned long long>(g_images_due), static_cast<unsigned long long>(g_images_pending));
        s += buf;
        if (g_images_mode == 2) {
            std::snprintf(buf, sizeof(buf), "; compare: skips checked %llu, a refresh would have missed %llu (the hash backstop's catches "
                          "%llu, delayed to the next recheck), entries on another generation's image %llu",
                          static_cast<unsigned long long>(g_images_compared), static_cast<unsigned long long>(g_images_missed),
                          static_cast<unsigned long long>(g_images_backstop), static_cast<unsigned long long>(g_images_wrong_gen));
            s += buf;
        }
    }
    return s;
}

bool sampler_fixes_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_SAMPLER_FIXES");
        return !(e && e[0] == '0');
    }();
    return on;
}

std::atomic<std::uint64_t> g_list_image_stops[3] = {};  // stage 4b.1b's list mode: by words, a view by id not found, a sampler
std::atomic<std::uint64_t> g_list_view_stop_why[3] = {};  // and the views by id not found: none, another view, other flags
VkSampler sampler_for(const std::uint32_t* s, bool compare) {
    if (t_run_draw && t_run_draw->list) {  // stage 4b.1b's list mode: the reader path (made in order)
        const VkSampler found = sampler_find(s, compare);
        if (!found) {
            g_list_image_stops[2].fetch_add(1, std::memory_order_relaxed);
            run_part_stop(kRunStopImages);
        }
        return found;
    }
    // The last sampler made for these words, in front of the map (samplers
    // are never destroyed).
    struct Memo {
        std::uint32_t w[4];
        bool compare;
        VkSampler sampler = VK_NULL_HANDLE;
    };
    static Memo memo[64];  // under g.mu
    Memo& m = memo[(s[0] ^ (s[1] * 31u) ^ (s[2] * 17u) ^ (s[3] * 7u) ^ (compare ? 1u : 0u)) & 63];
    if (m.sampler && m.compare == compare && std::memcmp(m.w, s, 16) == 0) return m.sampler;
    std::uint64_t key = fnv1a(s, 16);
    key = fnv1a(&compare, 1, key);
    auto it = g_samplers.find(key);
    if (it != g_samplers.end()) {
        if (run_part()) return it->second;  // a run part's draw writes no memo (BBHOST_RUN_COMMIT)
        std::memcpy(m.w, s, 16);
        m.compare = compare;
        m.sampler = it->second;
        return it->second;
    }
    if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order
    // BBHOST_SAMPLER_FIXES: mirror-once only where the device enabled it.
    const bool fixes = sampler_fixes_on();
    auto address = [fixes](std::uint32_t c) {
        switch (c & 7) {
        case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 2: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 3: return !fixes || g.mirror_clamp ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 4: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        }
    };
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = address(s[0] & 7);
    sci.addressModeV = address((s[0] >> 3) & 7);
    sci.addressModeW = address((s[0] >> 6) & 7);
    const std::uint32_t aniso = (s[0] >> 9) & 7;
    const std::uint32_t mag = (s[2] >> 20) & 3, min = (s[2] >> 22) & 3, mip = (s[2] >> 26) & 3;
    sci.magFilter = (mag & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = (min & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = mip == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.anisotropyEnable = (mag >= 2 || min >= 2) && aniso ? VK_TRUE : VK_FALSE;
    // MAX_ANISO_RATIO goes past what the device supports (up to 128 here
    // against a limit of 16), so clamp instead of failing sampler creation.
    sci.maxAnisotropy = std::min(static_cast<float>(1u << aniso), g.max_anisotropy);
    sci.minLod = static_cast<float>(s[1] & 0xfff) / 256.0f;
    sci.maxLod = static_cast<float>((s[1] >> 12) & 0xfff) / 256.0f;
    if (mip == 0) sci.maxLod = 0.25f;
    std::int32_t bias = static_cast<std::int32_t>(s[2] & 0x3fff);
    if (bias & 0x2000) bias -= 0x4000;
    sci.mipLodBias = static_cast<float>(bias) / 256.0f;
    if (fixes) {
        // Vulkan's limits on the LOD state (GCN takes any): the bias within
        // maxSamplerLodBias, and maxLod not below minLod - a sampler without
        // mipmaps (maxLod 0.25 above) whose MIN_LOD is past it keeps its base
        // level, as GCN's MIP_FILTER none does.
        sci.mipLodBias = std::clamp(sci.mipLodBias, -g.max_lod_bias, g.max_lod_bias);
        if (sci.maxLod < sci.minLod) sci.minLod = sci.maxLod;
    }
    // The comparison only applies to samplers the shader uses with
    // image_sample_c* (Vulkan needs compareEnable for Dref ops and forbids it
    // for plain sampling); DEPTH_COMPARE_FUNC gives the function.
    const std::uint32_t cmp = (s[0] >> 12) & 7;
    static const VkCompareOp ops[8] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_LESS_OR_EQUAL,
                                       VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};
    sci.compareEnable = compare ? VK_TRUE : VK_FALSE;
    sci.compareOp = ops[cmp];
    sci.borderColor = ((s[3] >> 30) & 3) == 2 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : ((s[3] >> 30) & 3) == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    sci.unnormalizedCoordinates = VK_FALSE;
    if ((s[0] >> 15) & 1) {
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8) {
            host_log("texture: S# force_unnormalized (bit 15); translator converts texel coordinates");
        }
    }
    VkSampler out = VK_NULL_HANDLE;
    if (vkCreateSampler(g.device, &sci, nullptr, &out) != VK_SUCCESS) {
        sci.anisotropyEnable = VK_FALSE;
        sci.compareEnable = VK_FALSE;
        vkCreateSampler(g.device, &sci, nullptr, &out);
    }
    {
        cache_rw::Write cw(cache_rw::kSamplers);  // stage 4b.1a's readers see it whole
        g_samplers[key] = out;
    }
    if (out) g_sampler_records[out] = sci;
    return out;
}

VkSampler sampler_with_lod_bias(VkSampler base, float bias) {
    if (!base || bias == 0.0f) return base;
    // By the sampler and the bias in 1/256ths (the S#'s own steps). Read by a
    // run part's draw, written in order (under g.mu).
    static std::map<std::pair<VkSampler, std::int32_t>, VkSampler> biased;
    const auto key = std::make_pair(base, static_cast<std::int32_t>(bias * 256.0f + (bias < 0.0f ? -0.5f : 0.5f)));
    if (const auto it = biased.find(key); it != biased.end()) return it->second;
    if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order
    const auto rec = g_sampler_records.find(base);
    VkSampler out = base;
    // Only a sampler with mipmaps: the bias picks among them, and a lookup
    // table or a screen-space target has none to pick.
    if (rec != g_sampler_records.end() && rec->second.maxLod > 0.25f) {
        VkSamplerCreateInfo sci = rec->second;
        sci.mipLodBias = std::clamp(sci.mipLodBias + bias, -g.max_lod_bias, g.max_lod_bias);
        if (vkCreateSampler(g.device, &sci, nullptr, &out) == VK_SUCCESS)
            g_sampler_records[out] = sci;
        else
            out = base;
    }
    biased[key] = out;
    return out;
}

VkSampler sampler_anisotropic(VkSampler base, int level) {
    if (!base || level < 2) return base;
    // The answer for this thread's last few, in front of the map (samplers
    // are never destroyed, so an entry never goes stale).
    struct Memo {
        VkSampler base = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
        int level = 0;
    };
    static thread_local Memo memo[64];
    Memo& m = memo[(reinterpret_cast<std::uintptr_t>(base) >> 4) & 63];
    if (m.base == base && m.level == level) return m.out;
    // Read by a run part's draw, written in order.
    static std::map<std::pair<VkSampler, int>, VkSampler> made;
    const auto key = std::make_pair(base, level);
    VkSampler out = base;
    if (const auto it = made.find(key); it != made.end()) {
        out = it->second;
    } else {
        if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order
        const auto rec = g_sampler_records.find(base);
        const float want = std::min(static_cast<float>(level), g.max_anisotropy);
        // A texture's: filtered smoothly, with mipmaps to blend, no depth
        // comparison - not a target read texel for texel or a lookup table.
        if (rec != g_sampler_records.end() && !rec->second.compareEnable && rec->second.minFilter == VK_FILTER_LINEAR &&
            rec->second.maxLod > 0.25f && !(rec->second.anisotropyEnable && rec->second.maxAnisotropy >= want) && want > 1.0f) {
            VkSamplerCreateInfo sci = rec->second;
            sci.anisotropyEnable = VK_TRUE;
            sci.maxAnisotropy = want;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;  // trilinear under it, as anisotropic filtering wants
            if (vkCreateSampler(g.device, &sci, nullptr, &out) == VK_SUCCESS)
                g_sampler_records[out] = sci;
            else
                out = base;
        }
        cache_rw::Write cw(cache_rw::kSamplers);
        made[key] = out;
    }
    m.base = base;
    m.out = out;
    m.level = level;
    return out;
}

namespace {
// sampler_nearest and sampler_linear: `base` with its texel filter changed,
// each its own memo and map (a template's statics are per instance).
template <bool kLinear>
VkSampler sampler_filtered(VkSampler base) {
    if (!base) return base;
    // The answer for this thread's last few, in front of the map (samplers
    // are never destroyed, so an entry never goes stale).
    struct Memo {
        VkSampler base = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
    };
    static thread_local Memo memo[64];
    Memo& m = memo[(reinterpret_cast<std::uintptr_t>(base) >> 4) & 63];
    if (m.base == base) return m.out;
    // Read by a run part's draw and by stage 4b.1b's list mode (under
    // cache_rw's shared lock), written in order.
    static std::map<VkSampler, VkSampler> made;
    VkSampler out = base;
    if (const auto it = made.find(base); it != made.end()) {
        out = it->second;
    } else {
        if (t_run_draw && t_run_draw->list) g_list_image_stops[2].fetch_add(1, std::memory_order_relaxed);
        if (run_part_stop(kRunStopImages)) return VK_NULL_HANDLE;  // made in order
        const auto rec = g_sampler_records.find(base);
        // A depth comparison (the shadows' PCF) keeps its filter: nearest
        // would take the hardware's four-sample blend away.
        if (rec != g_sampler_records.end() && !rec->second.compareEnable) {
            const VkSamplerCreateInfo& was = rec->second;
            const bool change = kLinear ? was.magFilter != VK_FILTER_LINEAR || was.minFilter != VK_FILTER_LINEAR
                                        : was.magFilter != VK_FILTER_NEAREST || was.minFilter != VK_FILTER_NEAREST ||
                                              was.mipmapMode != VK_SAMPLER_MIPMAP_MODE_NEAREST || was.anisotropyEnable;
            if (change) {
                VkSamplerCreateInfo sci = was;
                if (kLinear) {
                    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;  // the mip mode and anisotropy as they were
                } else {
                    sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
                    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    sci.anisotropyEnable = VK_FALSE;
                    sci.maxAnisotropy = 1.0f;
                }
                if (vkCreateSampler(g.device, &sci, nullptr, &out) == VK_SUCCESS)
                    g_sampler_records[out] = sci;
                else
                    out = base;
            }
        }
        cache_rw::Write cw(cache_rw::kSamplers);  // stage 4b.1b's readers see it whole
        made[base] = out;
    }
    m.base = base;
    m.out = out;
    return out;
}
}  // namespace

VkSampler sampler_nearest(VkSampler base) { return sampler_filtered<false>(base); }
VkSampler sampler_linear(VkSampler base) { return sampler_filtered<true>(base); }

// The reader path (under cache_rw's shared lock: a pool thread's list-mode
// draw): the sampler made for these words, null when it is not made yet.
VkSampler sampler_find(const std::uint32_t* s, bool compare) {
    std::uint64_t key = fnv1a(s, 16);
    key = fnv1a(&compare, 1, key);
    const auto it = g_samplers.find(key);
    return it == g_samplers.end() ? VK_NULL_HANDLE : it->second;
}

// After a storage-image dispatch the VkImage is the source of truth. Tiling
// it back into guest memory writes the GFX heap the Dantelion allocator
// lives in: a 1920x1080 with 2D-thin pad, or any pitch taken from the next
// descriptor, overruns into neighbouring headers (free_ then dies on
// 0x9f828d6f918a8c6f). shadPS4 marks the image GPU-dirty
// (InvalidateMemoryFromGPU) and does not memcpy it into CPU memory.
void surface_queue_writeback(std::uint64_t base) {
    auto it = g_surfaces.find(base);
    if (it == g_surfaces.end() || it->second.failed || it->second.thick) return;
    ahead_defer::met_pending(it->second, "a shader's store");  // its binding recorded the upload first
    record_pending_locked(it->second, ahead_defer::kAtStore);
    it->second.gpu_written = true;
    static_changed(it->second);
    surface_written(it->second);
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 16) {
        const Surface& sf = it->second;
        host_log("texture: skip guest writeback of 0x%llx %ux%u (%zu src bytes); GPU image is the storage",
                 static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.total_src);
    }
}

// A texture created ahead of its first bind, from the T# GX
// built for it. Resolved the way a bind resolves it (so the first bind finds
// the surface, its upload already queued to the prep pool).
std::atomic<std::uint64_t> g_ahead_surfaces{0}, g_ahead_already{0}, g_ahead_failed{0}, g_ahead_held{0};
std::atomic<std::uint64_t> g_ahead_write_pending{0};  // not made ahead: a GPU write still to land on the resource's bytes

// While video memory is down to the reserve and a block (where the image heap
// may no longer grow for textures, and the eviction looks for room), none is
// made ahead: 62-64% of those are never bound, and each would take video
// memory a bound texture wants - or go to host memory for nothing. The same
// over the caches' budget (BBHOST_CACHE_BUDGET_MB, an integrated GPU's: no
// reserve applies there) once the world has settled - an area being entered
// makes its textures ahead as ever. The first bind makes it, as before ahead
// creation.
// BBHOST_AHEAD_HOLD=0: always made.
// Replacements from the mods folder made ahead each hold a staging span of their whole size until a prep thread has read
// the file (TexturePrep::repl, in g_pending_uploads until recorded): past this many bytes of them held, no more is made
// ahead - a pack of 4K textures entering an area held hundreds at ~22 MB each, on a slow disk long enough to matter.
constexpr std::uint64_t kReplAheadHeldMax = 512ull << 20;
std::atomic<std::uint64_t> g_repl_ahead_held{0}, g_repl_ahead_held_most{0};
std::uint64_t repl_ahead_staging_locked() {
    std::uint64_t n = 0;
    for (const std::shared_ptr<PendingUpload>& p : g_pending_uploads)
        if (!p->done && !p->dropped && p->prep && p->prep->repl) n += p->prep->total_dst;
    if (n > g_repl_ahead_held_most.load(std::memory_order_relaxed)) g_repl_ahead_held_most.store(n, std::memory_order_relaxed);
    return n;
}
bool ahead_held_back() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_AHEAD_HOLD");
        return !(e && e[0] == '0');
    }();
    if (!on) return false;
    if (vram_within_reserve(256ull << 20) || cache_budget_pressing(256ull << 20)) return true;
    if (texture_mods::on() && repl_ahead_staging_locked() > kReplAheadHeldMax) {
        g_repl_ahead_held.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::atomic<std::uint64_t> g_ahead_replaced_gen{0}, g_ahead_adopted{0};

bool textures_create_ahead_locked(const std::uint32_t* w, std::uint64_t gen, bool deferrable) {
    const std::uint64_t base = tsharp_base(w);
    // A GPU write still to land on the resource's own bytes (a copy into its memory the GPU has not run): the thread
    // that makes textures ahead does not wait for it with the renderer's lock held - its first bind makes it, by when
    // the write has most likely landed (else that bind's upload waits for it: upload_surface).
    if (GxResourceInfo r; g_tex_write_wait && gx_resource_at(base, 1, &r) && r.memory == base &&
                          gpu_writes_exact_pending_locked(base, std::max<std::uint64_t>(r.bytes, 1))) {
        g_ahead_write_pending.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (auto old = g_surfaces.find(base); old != g_surfaces.end()) {
        // Another resource's image (the memory's previous owner, whose
        // destruction may not have retired it yet): this resource gets its
        // own, from the data it was just created with, and the old one goes
        // behind the submissions that may still read it.
        if (!res_identity_on() || !gen || !old->second.gx_gen || old->second.gx_gen == gen) {
            g_ahead_already.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        Surface& sf = old->second;
        // Written by a submission made after this resource was created - its
        // upload tokens, which carry the data it was created with, reached
        // the image before this job did: the image is this resource's.
        GxResourceInfo live;
        if (sf.written_seq && gx_resource_at(base, 1, &live) && live.gen == gen && sf.written_seq > live.created_submit &&
            (!sf.written_gen || sf.written_gen == gen)) {
            sf.gx_gen = gen;
            g_ahead_adopted.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        tex_event(base, sf.total_src, "replace 0x%llx: generation %llu's image, made ahead for generation %llu", static_cast<unsigned long long>(base),
                  static_cast<unsigned long long>(sf.gx_gen), static_cast<unsigned long long>(gen));
        for (auto& v : sf.views) defer_destroy_view(v.second);
        if (sf.image) defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        g_surfaces.erase(old);
        bump_view_epoch();
        g_ahead_replaced_gen.fetch_add(1, std::memory_order_relaxed);
    }
    if (ahead_held_back()) {
        if (g_ahead_held.fetch_add(1, std::memory_order_relaxed) == 0)
            host_log("texture: %s: textures are made at their first bind, not ahead, until there is room",
                     vram_within_reserve(256ull << 20)          ? "video memory is down to the reserve"
                     : cache_budget_pressing(256ull << 20)      ? "the video memory we hold is over the caches' budget"
                                                                : "the replacement files made ahead hold 512 MiB of staging still to read");
        note_bind_reason_locked(base, kBindHeld);
        return false;
    }
    bool dims_ok = true, arrayed = false;
    std::uint32_t dim = 0;
    t_force_async = true;
    t_defer_ok = deferrable;
    const VkImageView v = texture_view_uncached(w, false, dims_ok, dim, arrayed, false, false);
    t_force_async = false;
    t_defer_ok = false;
    auto it = g_surfaces.find(base);
    if (v == VK_NULL_HANDLE || it == g_surfaces.end() || it->second.failed) {
        g_ahead_failed.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    it->second.ahead = true;
    g_ahead_surfaces.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// A fill over a sampled texture's memory where no render target is (the
// pending branch of render_handle_fill_locked). The guest's fill wrote that
// memory on the GPU and the texture then read it; here the fill reached no
// image and the memory under the texture was never written, so the texture
// kept what it was first uploaded with - Cainhurst's 960x540 R16G16F
// reflection-offset map, cleared every frame, held +-65504 and NaN and the
// floors' reflections broke into blocks. So each texture the fill covers
// whole is cleared to the fill's colour, as a target would be, and is
// GPU-written from then on: the image is the storage, nothing re-uploads it
// from the memory the fill never reached. Formats a float clear colour
// suits only; block-compressed and integer ones are left (and counted).
std::atomic<std::uint64_t> g_fill_surfaces{0}, g_fill_surfaces_skipped{0}, g_fill_made_after{0};
bool float_clearable(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_B5G6R5_UNORM_PACK16:
            return true;
        default:
            return false;
    }
}
int textures_wait_preps_over_locked(std::uint64_t va, std::uint64_t bytes) {
    if (!bytes || !surface_pages(va, va + bytes)) return 0;
    int waited = 0;
    const auto settle = [&](const std::shared_ptr<TexturePrep>& p) {
        if (!p || prep_done(*p)) return;
        prep_census::timed_wait(*p, 0);
        ++waited;
    };
    const std::uint64_t end = va + bytes;
    const std::uint64_t first = va > kLargeSurfaceSrc ? va - kLargeSurfaceSrc : 0;
    for (auto kv = g_surfaces.lower_bound(first); kv != g_surfaces.end() && kv->first < end; ++kv) {
        Surface& sf = kv->second;
        if (sf.total_src > kLargeSurfaceSrc || !sf.total_src || sf.base + sf.total_src <= va) continue;  // (the large ones below)
        settle(sf.prep);
        if (sf.pending) settle(sf.pending->prep);
    }
    const std::uint64_t large_first = va > g_max_large_src ? va - g_max_large_src : 0;
    for (auto kv = g_large_surfaces.lower_bound(large_first); kv != g_large_surfaces.end() && kv->first < end; ++kv) {
        Surface& sf = *kv->second;
        if (sf.base + sf.total_src <= va) continue;
        settle(sf.prep);
        if (sf.pending) settle(sf.pending->prep);
    }
    return waited;
}
int textures_fill_surfaces_locked(std::uint64_t va, std::size_t bytes, const float rgba[4]) {
    if (!bytes || !surface_pages(va, va + bytes)) return 0;
    int cleared = 0;
    const std::uint64_t end = va + bytes;
    for (auto kv = g_surfaces.lower_bound(va); kv != g_surfaces.end() && kv->first < end; ++kv) {
        Surface& sf = kv->second;
        if (sf.failed || !sf.image || !sf.total_src || sf.base + sf.total_src > end) continue;
        if (sf.block != 1 || !float_clearable(sf.format)) {
            g_fill_surfaces_skipped.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        record_pending_locked(sf, ahead_defer::kAtFill);
        if (sf.failed) continue;
        begin_recording_locked();
        render_end_pass_locked();
        VkClearColorValue v{};
        const bool bgra = sf.format == VK_FORMAT_B8G8R8A8_UNORM;
        v.float32[0] = bgra ? rgba[2] : rgba[0];
        v.float32[1] = rgba[1];
        v.float32[2] = bgra ? rgba[0] : rgba[2];
        v.float32[3] = rgba[3];
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = sf.image;
        b.subresourceRange = range;
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        rec().clear_color_image(sf.image, VK_IMAGE_LAYOUT_GENERAL, v, 1, &range);
        surface_written(sf);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        static_changed(sf);
        if (!sf.gpu_written) {
            sf.gpu_written = true;
            sf.watched = false;
            tex_event(sf.base, sf.total_src, "fill over texture 0x%llx %ux%u: cleared, the image is the storage from here",
                      static_cast<unsigned long long>(sf.base), sf.width, sf.height);
        }
        ++cleared;
        g_fill_surfaces.fetch_add(1, std::memory_order_relaxed);
    }
    return cleared;
}

// A texture made after the fill its GX resource was cleared with, which met
// no image (host/fill_pending.h): it was just uploaded from memory that fill
// never wrote - the water's interaction height maps, from an area visited
// before - so it takes the fill's colour now, as the console's fill left its
// memory, and is the storage from here (textures_fill_surfaces_locked).
// BBHOST_FILL_AT_MAKE=0: as uploaded.
const bool g_fill_at_make = [] {
    const char* e = std::getenv("BBHOST_FILL_AT_MAKE");
    return !(e && e[0] == '0');
}();
bool fill_at_make_on() { return g_fill_at_make; }
void take_pending_fill_locked(const Surface& sf) {
    if (!g_fill_at_make || !sf.total_src || sf.made_with_fill) return;  // (one made with the fill's colour has it)
    GxResourceInfo r;
    if (!gx_resource_at(sf.base, 1, &r) || r.memory != sf.base || r.type < 2) return;
    float rgba[4];
    if (!render_pending_fill_for_locked(sf.base, sf.total_src, r.gen, r.write_seq, rgba)) return;
    if (textures_fill_surfaces_locked(sf.base, sf.total_src, rgba) <= 0) return;
    g_fill_made_after.fetch_add(1, std::memory_order_relaxed);
    tex_event(sf.base, sf.total_src, "texture 0x%llx %ux%u made after its fill (which met no image): cleared to %g %g %g %g",
              static_cast<unsigned long long>(sf.base), sf.width, sf.height, rgba[0], rgba[1], rgba[2], rgba[3]);
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1, std::memory_order_relaxed) < 8) {
        host_log("texture: 0x%llx %ux%u made after the fill its GX resource was cleared with, which met no image: cleared to %g %g %g %g, "
                 "not the memory the fill never wrote",
                 static_cast<unsigned long long>(sf.base), sf.width, sf.height, rgba[0], rgba[1], rgba[2], rgba[3]);
    }
}

// YEBIS's texture updates, kept until their texture is made
// (host/tex_update.h): queued by the game's thread (textures_yebis_update),
// taken under the renderer's lock by the texture made for them. A texture
// made before its update came - the update of a texture in use, which YEBIS
// does not make - keeps today's path.
// BBHOST_YEBIS_UPDATE_AT_MAKE=0: none kept (gx_resources.cpp tells the cache
// of the update as of a Map instead).
const bool g_update_at_make = [] {
    const char* e = std::getenv("BBHOST_YEBIS_UPDATE_AT_MAKE");
    return !(e && e[0] == '0');
}();
std::mutex g_tex_updates_mu;
std::deque<TexUpdate> g_tex_updates;  // under g_tex_updates_mu, in the order they came
std::size_t g_tex_update_bytes = 0;   // their texels', under g_tex_updates_mu
std::atomic<std::uint64_t> g_tex_updates_kept{0}, g_tex_updates_taken{0}, g_tex_updates_refused{0}, g_tex_updates_dropped{0};
// No texture made for these yet after this many: the oldest go (a resource
// destroyed before it was ever bound is let go with its retirement).
constexpr std::size_t kTexUpdatesMax = 4096, kTexUpdateBytesMax = 64u << 20;
bool textures_yebis_update(TexUpdate&& u) {
    if (!g_update_at_make || !u.gen || !u.memory) return false;
    std::lock_guard<std::mutex> lk(g_tex_updates_mu);
    g_tex_update_bytes += u.rows.size();
    g_tex_updates.push_back(std::move(u));
    while (g_tex_updates.size() > kTexUpdatesMax || g_tex_update_bytes > kTexUpdateBytesMax) {
        g_tex_update_bytes -= g_tex_updates.front().rows.size();
        g_tex_updates.pop_front();
        g_tex_updates_dropped.fetch_add(1, std::memory_order_relaxed);
    }
    g_tex_updates_kept.fetch_add(1, std::memory_order_relaxed);
    return true;
}
// A resource retired (textures_retire): its updates no texture took go.
void drop_tex_updates(std::uint64_t gen) {
    if (!gen) return;
    std::lock_guard<std::mutex> lk(g_tex_updates_mu);
    for (auto it = g_tex_updates.begin(); it != g_tex_updates.end();) {
        if (it->gen != gen) {
            ++it;
            continue;
        }
        g_tex_update_bytes -= it->rows.size();
        it = g_tex_updates.erase(it);
    }
}
// A texture just made from its memory takes its resource's updates, in the
// order they came, as rows into its image (the upload token's path): the
// texels the game gave YEBIS, not the memory its lost copies never reached.
void take_pending_updates_locked(const Surface& sf) {
    if (!g_update_at_make || !sf.total_src || sf.block != 1 || sf.drop || sf.repl) return;
    GxResourceInfo r;
    if (!gx_resource_at(sf.base, 1, &r) || r.memory != sf.base || r.type < 2) return;
    const std::uint64_t base = sf.base;
    const std::uint32_t layers = sf.type == 10 ? 1 : sf.layers, levels = static_cast<std::uint32_t>(sf.levels.size());
    // Its resource's updates of the levels and layers this image has; one of a level it lacks (a T# of fewer levels
    // made it) stays for an image of the whole chain made later.
    std::vector<TexUpdate> mine;
    {
        std::lock_guard<std::mutex> lk(g_tex_updates_mu);
        if (g_tex_updates.empty()) return;
        for (auto it = g_tex_updates.begin(); it != g_tex_updates.end();) {
            if (it->gen != r.gen || it->memory != base || it->mip >= levels || it->slice >= layers) {
                ++it;
                continue;
            }
            g_tex_update_bytes -= it->rows.size();
            mine.push_back(std::move(*it));
            it = g_tex_updates.erase(it);
        }
    }
    const std::uint32_t width = sf.width, height = sf.height, esize = sf.esize;
    for (const TexUpdate& u : mine) {
        // (`sf` may move as the upload's lookups run: what the rule reads was copied above.)
        const std::uint32_t mw = std::max(1u, width >> std::min(u.mip, 31u)), mh = std::max(1u, height >> std::min(u.mip, 31u));
        if (!tex_update_takes(u, base, r.gen, levels, layers, mw, mh, esize)) {
            g_tex_updates_refused.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const std::vector<std::uint8_t> rows = tex_update_packed(u, esize);
        if (!textures_upload_region_locked(base, nullptr, 0, u.mip, u.slice, u.x, u.y, u.w, u.h, rows.data(), rows.size(), u.w * esize)) {
            g_tex_updates_refused.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        g_tex_updates_taken.fetch_add(1, std::memory_order_relaxed);
        // Written by the update's own submission (TexUpdate::submitted), not the one making the texture now: a texture
        // its resource's death retires (and the next resource at its memory does not adopt) as it would the copy's image.
        if (const auto me = g_surfaces.find(base); me != g_surfaces.end()) me->second.written_seq = u.submitted + 1;
        tex_event(base, sf.total_src, "texture 0x%llx made after its resource's update: took the update's %ux%u texels at %u,%u of mip %u layer %u",
                  static_cast<unsigned long long>(base), u.w, u.h, u.x, u.y, u.mip, u.slice);
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            host_log("texture: 0x%llx %ux%u made after its YEBIS update (generation %llu): took the update's %ux%u texels of mip %u layer %u, "
                     "not the memory its copy had not reached",
                     static_cast<unsigned long long>(base), width, height, static_cast<unsigned long long>(r.gen), u.w, u.h, u.mip, u.slice);
        }
    }
}

// A subresource region from an upload token, copied into the
// image. The guest's path tiled the rows into its memory with a compute
// dispatch and the cache re-untiled them at the next bind; here the image
// takes the rows directly and is marked GPU-written, so nothing re-uploads
// it from the memory the rows never reached.
std::atomic<std::uint64_t> g_region_uploads{0}, g_region_bytes{0}, g_region_created{0}, g_region_no_surface{0}, g_region_out_of_range{0},
    g_region_other_gen{0};

bool textures_upload_region_locked(std::uint64_t base, const std::uint32_t* tsharp, std::uint64_t gen, std::uint32_t mip, std::uint32_t layer, std::uint32_t x,
                                   std::uint32_t y, std::uint32_t w, std::uint32_t h, const void* data, std::size_t bytes, std::uint32_t row_bytes) {
    const ResolveKind resolve_kind("upload token");
    // Rows into a texture a file replaces are the game's texture's, in its format and size: the game's texture is
    // made again and takes them (and the file is left out from now on), as a copy into it does.
    if (texture_mods::on()) unreplace_locked(base, "an update writes that texture");
    auto it = g_surfaces.find(base);
    // The surface is another resource's image (a dead one's, not yet retired,
    // or one made before this resource over the same memory): writing the
    // rows into it would leave this resource the old texels wherever the rows
    // do not reach, and the old one's adopted later (written_seq). Replace it
    // with this resource's, made from its T#. BBHOST_UPLOAD_GEN=0: the old way.
    static const bool by_gen = [] {
        const char* e = std::getenv("BBHOST_UPLOAD_GEN");
        return !e || e[0] != '0';
    }();
    if (by_gen && gen && tsharp && it != g_surfaces.end() && it->second.gx_gen && it->second.gx_gen != gen && res_identity_on()) {
        Surface& old = it->second;
        tex_event(base, old.total_src, "upload token 0x%llx: the image is generation %llu's, the rows generation %llu's: replaced",
                  static_cast<unsigned long long>(base), static_cast<unsigned long long>(old.gx_gen), static_cast<unsigned long long>(gen));
        bump_view_epoch();
        for (auto& v : old.views) defer_destroy_view(v.second);
        defer_destroy_image(old.image, old.memory);
        note_surface_erased(old);
        g_surfaces.erase(it);
        it = g_surfaces.end();
        g_region_other_gen.fetch_add(1, std::memory_order_relaxed);
    }
    // Texture quality: the rows land on a texture at full size, made so for
    // good (texture_full_size_locked); a reduced one is made again from its
    // memory first.
    if (it == g_surfaces.end() || it->second.drop) texture_full_size_locked(base);
    if (it != g_surfaces.end() && it->second.drop && tsharp) {
        bool dims_ok = true, arrayed = false;
        std::uint32_t dim = 0;
        texture_view_uncached(tsharp, false, dims_ok, dim, arrayed, false, false);
        it = g_surfaces.find(base);
    }
    if (it == g_surfaces.end() && tsharp) {
        if (textures_create_ahead_locked(tsharp, gen)) g_region_created.fetch_add(1, std::memory_order_relaxed);
        it = g_surfaces.find(base);
    }
    if (const std::uint64_t probe = tex_probe_base(); probe && base == probe) {
        std::uint64_t head[2] = {};
        std::memcpy(head, data, std::min<std::size_t>(bytes, sizeof(head)));
        host_log("texture probe: 0x%llx upload token mip %u layer %u %ux%u at %u,%u (%zu bytes, rows of %u): %s; first %016llx %016llx (flip %llu)",
                 static_cast<unsigned long long>(base), mip, layer, w, h, x, y, bytes, row_bytes,
                 it == g_surfaces.end() ? "no surface" : it->second.failed ? "failed surface" : "into the surface",
                 static_cast<unsigned long long>(head[0]), static_cast<unsigned long long>(head[1]),
                 static_cast<unsigned long long>(hle_video_flip_count()));
    }
    if (it == g_surfaces.end() || it->second.failed || !it->second.image) {
        g_region_no_surface.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    Surface& sf = it->second;
    record_pending_locked(sf, ahead_defer::kAtUploadToken);
    if (sf.failed) return false;
    const std::uint32_t layers = sf.type == 10 ? 1 : sf.layers;
    const std::uint32_t mw = std::max(1u, sf.width >> mip), mh = std::max(1u, sf.height >> mip);
    // (Still reduced: no T# to make it again at full size from.)
    if (sf.drop || mip >= sf.levels.size() || layer >= layers || !w || !h || x + w > mw || y + h > mh || (x % sf.block) || (y % sf.block) ||
        (w % sf.block && x + w != mw) || (h % sf.block && y + h != mh)) {
        g_region_out_of_range.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::uint32_t wb = (w + sf.block - 1) / sf.block, hb = (h + sf.block - 1) / sf.block;
    if (row_bytes != wb * sf.esize || bytes < static_cast<std::size_t>(row_bytes) * hb) {
        g_region_out_of_range.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    DevBuffer staging;
    VkDeviceSize staging_offset = 0;
    if (!acquire_staging_locked(staging, bytes, staging_offset)) return false;
    std::memcpy(staging.map, data, bytes);
    begin_recording_locked();
    render_end_pass_locked();
    const VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = sf.image;
    b.subresourceRange = {aspect, mip, 1, layer, 1};
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy r{};
    r.bufferOffset = staging_offset;
    r.imageSubresource = {aspect, mip, layer, 1};
    r.imageOffset = {static_cast<std::int32_t>(x), static_cast<std::int32_t>(y), 0};
    r.imageExtent = {w, h, 1};
    rec().copy_buffer_to_image(staging.buffer, sf.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    surface_written(sf);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    static_changed(sf);
    if (gen) sf.gx_gen = sf.written_gen = gen;  // the rows are this resource's: so is the image
    if (!sf.gpu_written) {
        sf.gpu_written = true;
        sf.watched = false;
        tex_event(sf.base, sf.total_src, "upload token 0x%llx %ux%u: the image is the storage from here", static_cast<unsigned long long>(sf.base), sf.width,
                  sf.height);
    }
    g_region_uploads.fetch_add(1, std::memory_order_relaxed);
    g_region_bytes.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

// A texture-to-texture copy from a copy-image token. Both sides
// resolve as a bind would (texture_view_uncached: the surface made or
// refreshed, or a render target aliased), then vkCmdCopyImage between them;
// the destination surface is GPU-written from here.
std::atomic<std::uint64_t> g_image_copies{0}, g_image_copy_texels{0}, g_image_copy_no_src{0}, g_image_copy_no_dst{0},
    g_image_copy_format{0}, g_image_copy_range{0}, g_image_copy_rt_src{0}, g_image_copy_rt_dst{0};

struct CopySide {
    VkImage image = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint32_t width = 0, height = 0, levels = 1, layers = 1, block = 1;
    std::uint32_t drop = 0;  // the surface's (Surface::drop): its level l is the image's l - drop
    std::size_t esize = 0;
    Surface* surface = nullptr;
    RtImage* rt = nullptr;
};

// A copy-image token's side by its resource's identity (GpuImageCopy::
// src_gen / dst_gen, 0: not known): a target at its memory that is another
// resource's - a dead one's still waiting out the idle time - is that
// resource's image only if the side's resource was made over it without data
// (on the console the memory carries over: it takes the target, as
// gx_successor_gen does); made with texels of its own, the side is its
// surface. [0] its own target, [1] its own surface or one made for it, [2] a
// dead resource's target taken, [3] another resource's target not used, [4]
// no generation known.
std::atomic<std::uint64_t> g_copy_side_by[5] = {};
bool copy_side_locked(const std::uint32_t* w, CopySide& out, std::uint64_t gen = 0) {
    const std::uint64_t base = tsharp_base(w);
    RtImage* rt = find_render_target(base);
    if (rt && rt->initialised && gen && copy_by_resource_on() && static_cast<std::uint32_t>(rt->gx_gen) != static_cast<std::uint32_t>(gen)) {
        if (target_taken_by(*rt, base, gen) > 0) {
            g_copy_side_by[2].fetch_add(1, std::memory_order_relaxed);
        } else {
            rt = nullptr;
            g_copy_side_by[3].fetch_add(1, std::memory_order_relaxed);
        }
    } else if (rt && rt->initialised) {
        g_copy_side_by[gen ? 0 : 4].fetch_add(1, std::memory_order_relaxed);
    } else {
        g_copy_side_by[gen ? 1 : 4].fetch_add(1, std::memory_order_relaxed);
    }
    if (rt && rt->initialised) {
        out.image = rt->image;
        out.format = rt->format;
        out.width = rt->width;
        out.height = rt->height;
        out.layers = rt->layers;
        out.esize = format_bytes_per_pixel(rt->format);
        out.rt = rt;
        return true;
    }
    bool dims_ok = true, arrayed = false;
    std::uint32_t dim = 0;
    if (texture_mods::on()) unreplace_locked(base, "a copy reads or writes that texture");  // in the game's texture's terms
    const VkImageView v = texture_view_uncached(w, false, dims_ok, dim, arrayed, false, false, copy_by_resource_on() ? gen : 0);
    auto it = g_surfaces.find(base);
    if (v == VK_NULL_HANDLE || it == g_surfaces.end() || it->second.failed || !it->second.image) return false;
    Surface& sf = it->second;
    out.image = sf.image;
    out.format = sf.format;
    out.width = sf.width;
    out.height = sf.height;
    out.levels = static_cast<std::uint32_t>(sf.levels.size());
    out.layers = sf.type == 10 ? 1 : sf.layers;
    out.block = sf.block;
    out.drop = sf.drop;
    out.esize = sf.esize;
    out.surface = &sf;
    return true;
}

// A colour target created where a shader stored a texture of the same size
// and texel size takes that texture's texels: on the console they are the
// same memory. The game clears its post-processing targets with a compute
// fill (9a9cf8a9) at the start of a scene, before any draw has made them
// render targets here, so the fills went to cached textures, and the targets
// created a moment later by the first draws started as whatever the image
// heap held: 72 of them across the two scene changes of the new-character
// cutscenes. BBHOST_RT_FROM_SURFACE=0: as before.
std::atomic<std::uint64_t> g_rt_from_surface{0};

bool textures_carry_into_target_locked(std::uint64_t base, std::uint32_t width, std::uint32_t height, std::size_t bytes_per_pixel,
                                       VkImage target) {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_RT_FROM_SURFACE");
        return !(e && e[0] == '0');
    }();
    if (!on) return false;
    auto it = g_surfaces.find(base);
    if (it == g_surfaces.end()) return false;
    const Surface& sf = it->second;
    if (!sf.gpu_written || sf.drop || sf.failed || !sf.image || sf.block != 1 || sf.esize != bytes_per_pixel || sf.width != width ||
        sf.height != height || sf.type == 10 || sf.thick) {
        return false;
    }
    begin_recording_locked();
    render_end_pass_locked();
    // The target's barriers cover all of it: the caller counts it initialised,
    // so a layer or level left UNDEFINED here would stay so while it is used
    // as GENERAL (BBHOST_LAYOUT_FIXES=0: its first layer and level, as before).
    const bool whole = render_layout_fixes();
    auto barrier = [whole](VkImage img, VkImageLayout from, VkAccessFlags src_access, VkAccessFlags dst_access, bool all = false) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = from;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = all && whole ? VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}
                                          : VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = src_access;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    };
    barrier(sf.image, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_ACCESS_TRANSFER_WRITE_BIT, true);
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = r.srcSubresource;
    r.extent = {width, height, 1};
    vkCmdCopyImage(g_cmd(), sf.image, VK_IMAGE_LAYOUT_GENERAL, target, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    // Transfers too: the game's clear of the new target (a fill) can come next.
    barrier(target, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            true);
    tex_event(base, sf.total_src, "render target 0x%llx %ux%u takes the texels a shader stored there", static_cast<unsigned long long>(base),
              width, height);
    if (g_rt_from_surface.fetch_add(1, std::memory_order_relaxed) < 12) {
        host_log("texture: render target 0x%llx %ux%u created over a shader-written texture of its size; its texels carried",
                 static_cast<unsigned long long>(base), width, height);
    }
    return true;
}

bool textures_copy_image_region_locked(const GpuImageCopy& c) {
    const ResolveKind resolve_kind("copy token");
    CopySide src, dst;
    if (tex_probe_base() && (tsharp_base(c.dst_tsharp) == tex_probe_base() || tsharp_base(c.src_tsharp) == tex_probe_base())) {
        host_log("texture probe: copy token 0x%llx mip %u layer %u -> 0x%llx mip %u layer %u, %ux%u (flip %llu)",
                 static_cast<unsigned long long>(tsharp_base(c.src_tsharp)), c.src_mip, c.src_layer,
                 static_cast<unsigned long long>(tsharp_base(c.dst_tsharp)), c.dst_mip, c.dst_layer, c.w, c.h,
                 static_cast<unsigned long long>(hle_video_flip_count()));
    }
    // A refused token is a copy that did not happen (the game's method did
    // not run either): the destination's history says so, for F12.
    const auto refused = [&](const char* why) {
        if (Surface* sf = dst.surface) {
            tex_event(sf->base, sf->total_src, "copy token into 0x%llx mip %u layer %u (%ux%u at %u,%u) from 0x%llx mip %u layer %u REFUSED: %s",
                      static_cast<unsigned long long>(sf->base), c.dst_mip, c.dst_layer, c.w, c.h, c.dst_x, c.dst_y,
                      static_cast<unsigned long long>(tsharp_base(c.src_tsharp)), c.src_mip, c.src_layer, why);
        }
    };
    // Copies left unmade (BBHOST_COPY_ELIDE): a source that is one's destination is
    // made first, and a destination that is one's source or destination too.
    if (copy_elide_live()) {
        copy_elide_touch_locked(tsharp_base(c.src_tsharp), copy_elide::kReadOther);
        copy_elide_touch_locked(tsharp_base(c.dst_tsharp), copy_elide::kWrite);
    }
    // Texture quality: the copy lands on a texture at full size, made so for
    // good (texture_full_size_locked), and a source whose reduced image left
    // out the level it is copied from is made again at full size from its
    // memory, which holds that level; from a level it has, the copy reads
    // that level's place in the image (CopySide::drop).
    texture_full_size_locked(tsharp_base(c.dst_tsharp));
    if (!copy_side_locked(c.src_tsharp, src, c.src_gen)) {
        g_image_copy_no_src.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (src.drop > c.src_mip) {
        texture_full_size_locked(tsharp_base(c.src_tsharp));
        if (!copy_side_locked(c.src_tsharp, src, c.src_gen)) {
            g_image_copy_no_src.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    if (!copy_side_locked(c.dst_tsharp, dst, c.dst_gen)) {
        g_image_copy_no_dst.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (src.drop > c.src_mip || dst.drop) {  // (not made again: a reduced image the GPU wrote, which keeps its size)
        g_image_copy_range.fetch_add(1, std::memory_order_relaxed);
        refused("a reduced texture (texture quality)");
        return false;
    }
    // vkCmdCopyImage wants size-compatible formats: the same one, or the same
    // bytes per texel with no compression on either side. A Native+ chain
    // target (RGBA16F, RtImage::guest) and an 8-bit image hold the same thing:
    // blitted (converted) between them; the destination target joins the chain.
    bool blit = false;
    if (src.format != dst.format && (src.esize != dst.esize || src.block != 1 || dst.block != 1)) {
        const bool chain = (src.rt && src.rt->guest != VK_FORMAT_UNDEFINED) || (dst.rt && dst.rt->guest != VK_FORMAT_UNDEFINED);
        if (!chain || src.block != 1 || dst.block != 1) {
            g_image_copy_format.fetch_add(1, std::memory_order_relaxed);
            refused("formats");
            return false;
        }
        blit = true;
    }
    if (src.rt && src.rt->guest != VK_FORMAT_UNDEFINED && dst.rt && !dst.rt->depth && dst.rt->guest == VK_FORMAT_UNDEFINED &&
        nativeplus::note_copy(tsharp_base(c.src_tsharp), dst.rt->base, dst.rt->width, dst.rt->height, dst.rt->format)) {
        render_targets_changed_locked();  // its lookups answer again: RGBA16F from the next one
    }
    const std::uint32_t sw = std::max(1u, src.width >> c.src_mip), sh = std::max(1u, src.height >> c.src_mip);
    const std::uint32_t dw = std::max(1u, dst.width >> c.dst_mip), dh = std::max(1u, dst.height >> c.dst_mip);
    if (!c.w || !c.h || c.src_mip >= src.levels || c.dst_mip >= dst.levels || c.src_layer >= src.layers || c.dst_layer >= dst.layers ||
        c.src_x + c.w > sw || c.src_y + c.h > sh || c.dst_x + c.w > dw || c.dst_y + c.h > dh) {
        g_image_copy_range.fetch_add(1, std::memory_order_relaxed);
        const char* why = !c.w || !c.h                                       ? "an empty region"
                          : c.src_mip >= src.levels || c.src_layer >= src.layers ? "source mip or layer out of range"
                          : c.src_x + c.w > sw || c.src_y + c.h > sh         ? "source region out of range"
                                                                             : "destination mip, layer or region out of range";
        // Each source, destination and reason once (32 lines at most). The
        // first eight refusals used to be the only ones logged, and those are
        // the first frame's cube faces (copied before anything drew them, no
        // loss), so every later refusal went by without a word.
        static std::set<std::tuple<std::uint64_t, std::uint64_t, const char*>> seen;  // under g.mu
        if (seen.size() < 32 && seen.emplace(tsharp_base(c.src_tsharp), tsharp_base(c.dst_tsharp), why).second) {
            host_log("texture: copy token refused (%s): src 0x%llx %ux%u levels %u layers %u%s mip %u layer %u at %u,%u; dst 0x%llx %ux%u levels %u "
                     "layers %u%s mip %u layer %u at %u,%u; %ux%u; flip %llu",
                     why, static_cast<unsigned long long>(tsharp_base(c.src_tsharp)), src.width, src.height, src.levels, src.layers,
                     src.rt ? " (render target)" : "", c.src_mip, c.src_layer, c.src_x, c.src_y,
                     static_cast<unsigned long long>(tsharp_base(c.dst_tsharp)), dst.width, dst.height, dst.levels, dst.layers,
                     dst.rt ? " (render target)" : "", c.dst_mip, c.dst_layer, c.dst_x, c.dst_y, c.w, c.h,
                     static_cast<unsigned long long>(hle_video_flip_count()));
        }
        refused(why);
        return false;
    }
    if (src.rt && src.rt->view_clear) view_clear_apply_locked(*src.rt, kVcwCopy);  // owed clears first (render.cpp lazy clears)
    if (dst.rt && dst.rt->view_clear) view_clear_apply_locked(*dst.rt, kVcwCopy);
    const copy_census::Quiet census_quiet;
    if (copy_census::on()) {
        const copy_census::Side a{tsharp_base(c.src_tsharp), src.rt ? rt_size_bytes(*src.rt) : std::uint64_t{src.width} * src.height * src.esize, src.width,
                                  src.height, static_cast<int>(src.format)};
        const copy_census::Side b{tsharp_base(c.dst_tsharp), dst.rt ? rt_size_bytes(*dst.rt) : std::uint64_t{dst.width} * dst.height * dst.esize, dst.width,
                                  dst.height, static_cast<int>(dst.format)};
        std::uint32_t flags = src.rt ? copy_census::kSrcImage : 0;
        if (c.dst_x == 0 && c.dst_y == 0 && c.w == dst.width && c.h == dst.height && c.dst_mip == 0 && dst.levels <= 1 && dst.layers <= 1) {
            flags |= copy_census::kWhole;
        }
        if (src.width == dst.width && src.height == dst.height) flags |= copy_census::kSameSize;
        if (src.format == dst.format) flags |= copy_census::kSameFormat;
        copy_census::copy(copy_census::kImageRegion, a, b, "copy-image token", flags);
    }
    if (src.rt) g_image_copy_rt_src.fetch_add(1, std::memory_order_relaxed);
    if (dst.rt) {
        g_image_copy_rt_dst.fetch_add(1, std::memory_order_relaxed);
        dst.rt->fill_last = false;  // written: a fill is no longer its last write
    }
    begin_recording_locked();
    render_end_pass_locked();
    // Depth layouts (render.cpp): a depth target is copied in GENERAL, as every image here.
    if (src.rt) rt_set_layout_locked(*src.rt, VK_IMAGE_LAYOUT_GENERAL);
    if (dst.rt) rt_set_layout_locked(*dst.rt, VK_IMAGE_LAYOUT_GENERAL);
    // The barriers and the copy as the stream's ops (host/recorder.cpp): recorded in place, each copy token drained
    // the recorder - 13 a flip at Old Yharnam and Central Yharnam. BBHOST_STREAM_COPY_TOKEN=0: in place, as before.
    static const bool as_ops = [] {
        const char* e = std::getenv("BBHOST_STREAM_COPY_TOKEN");
        return !(e && e[0] == '0');
    }();
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (as_ops) rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    else vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    const VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCopy r{};
    r.srcSubresource = {aspect, c.src_mip - src.drop, c.src_layer, 1};
    r.srcOffset = {static_cast<std::int32_t>(c.src_x), static_cast<std::int32_t>(c.src_y), 0};
    r.dstSubresource = {aspect, c.dst_mip, c.dst_layer, 1};
    r.dstOffset = {static_cast<std::int32_t>(c.dst_x), static_cast<std::int32_t>(c.dst_y), 0};
    r.extent = {c.w, c.h, 1};
    static std::map<std::string, std::string> profile_names;  // under g.mu: BBHOST_GPU_PROFILE's entry for the copy
    if (g.profile) {
        char key[64];
        std::snprintf(key, sizeof(key), "img-copy-%ux%u-f%d", c.w, c.h, static_cast<int>(dst.format));
        profile_begin_locked(&profile_names.emplace(key, key).first->second);
    }
    if (as_ops) {
        if (blit) rec().blit_image(src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        else rec().copy_image(src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else if (blit) {
        record_blit_regions(g_cmd(), src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    } else {
        vkCmdCopyImage(g_cmd(), src.image, VK_IMAGE_LAYOUT_GENERAL, dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    if (g.profile) profile_end_locked();
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    if (as_ops) rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    else vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (dst.surface) {
        surface_written(*dst.surface);
        static_changed(*dst.surface);
    }
    if (dst.surface && !dst.surface->gpu_written) {
        dst.surface->gpu_written = true;
        dst.surface->watched = false;
        tex_event(dst.surface->base, dst.surface->total_src, "copy token into 0x%llx %ux%u: the image is the storage from here",
                  static_cast<unsigned long long>(dst.surface->base), dst.surface->width, dst.surface->height);
    }
    if (dst.surface && c.dst_layer == 0 && c.dst_mip < 32 && !(dst.surface->copied_mips & (1u << c.dst_mip))) {
        dst.surface->copied_mips |= 1u << c.dst_mip;
        tex_event(dst.surface->base, dst.surface->total_src, "copy token into 0x%llx mip %u (%ux%u at %u,%u) from %s 0x%llx mip %u layer %u",
                  static_cast<unsigned long long>(dst.surface->base), c.dst_mip, c.w, c.h, c.dst_x, c.dst_y,
                  src.rt ? "render target" : "texture", static_cast<unsigned long long>(tsharp_base(c.src_tsharp)), c.src_mip, c.src_layer);
    }
    g_image_copies.fetch_add(1, std::memory_order_relaxed);
    g_image_copy_texels.fetch_add(static_cast<std::uint64_t>(c.w) * c.h, std::memory_order_relaxed);
    return true;
}

// A GX texture copied whole as memory (CopyResource reaches the command
// processor as a byte copy, gx_trace.cpp native_copy) whose source's image
// holds what its memory does not - a surface a shader or a copy wrote: the
// source resource's image (its generation's) is copied image to image into
// the destination resource's - its target if the host draws into one, else
// its surface, made for its generation if need be - instead of copying the
// stale memory under it. 1: copied; 0: not this case (the caller copies a
// target's image or the memory, as before); `why` says which of the counted
// reasons when 0.
std::atomic<std::uint64_t> g_res_copies[8] = {};
const char* const kResCopyName[8] = {"copied image to image", "no source image of its generation", "source not written by the GPU",
                                     "no destination resource", "no destination image", "shapes differ", "formats differ", "no renderer"};
bool render_layout_fixes() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_LAYOUT_FIXES");
        return !(e && e[0] == '0');
    }();
    return on;
}
std::atomic<std::uint64_t> g_layout_fixed[4] = {};

int textures_copy_resource_locked(std::uint64_t src, std::uint64_t src_gen, std::uint64_t dst, std::uint64_t dst_gen) {
    const auto out = [](int why) {
        g_res_copies[why].fetch_add(1, std::memory_order_relaxed);
        return why == 0 ? 1 : 0;
    };
    auto si = g_surfaces.find(src);
    if (si == g_surfaces.end() || si->second.failed || !si->second.image || si->second.gx_gen != src_gen) return out(1);
    Surface& from = si->second;
    if (!from.gpu_written) return out(2);
    if (!dst_gen) return out(3);
    if (from.drop) return out(5);  // (a reduced image the GPU wrote, which keeps its size: never made so)
    VkImage to_image = VK_NULL_HANDLE;
    VkFormat to_format = VK_FORMAT_UNDEFINED;
    std::uint32_t to_w = 0, to_h = 0, to_levels = 1, to_layers = 1;
    Surface* to_surface = nullptr;
    RtImage* to_rt = nullptr;
    // Copies left unmade (BBHOST_COPY_ELIDE): a target this writes that is one's source
    // or destination has it made first (the copy below can still be refused).
    if (copy_elide_live()) copy_elide_touch_locked(dst, copy_elide::kWrite);
    if (RtImage* rt = find_render_target(dst);
        rt && rt->image && !rt->depth &&
        (static_cast<std::uint32_t>(rt->gx_gen) == static_cast<std::uint32_t>(dst_gen) || target_taken_by(*rt, dst, dst_gen) > 0)) {
        to_rt = rt;
        to_image = rt->image;
        to_format = rt->format;
        to_w = rt->width;
        to_h = rt->height;
        to_layers = rt->layers;
    } else {
        std::uint32_t t[8];
        if (!gx_resource_tsharp(dst, t)) return out(3);
        bool dims_ok = true, arrayed = false;
        std::uint32_t dim = 0;
        texture_full_size_locked(dst);  // texture quality: what the GPU writes is at full size, for good
        if (texture_mods::on()) unreplace_locked(dst, "a copy writes that texture");
        texture_view_uncached(t, false, dims_ok, dim, arrayed, false, false, dst_gen);
        auto di = g_surfaces.find(dst);
        if (di == g_surfaces.end() || di->second.failed || !di->second.image || di->second.gx_gen != dst_gen) return out(4);
        if (di->second.drop) return out(5);
        to_surface = &di->second;
        to_image = to_surface->image;
        to_format = to_surface->format;
        to_w = to_surface->width;
        to_h = to_surface->height;
        to_levels = static_cast<std::uint32_t>(to_surface->levels.size());
        to_layers = to_surface->type == 10 ? 1 : to_surface->layers;
    }
    if (to_w != from.width || to_h != from.height) return out(5);
    // vkCmdCopyImage between size-compatible formats: the same, or the same
    // bytes per texel with no compression on either side.
    if (to_format != from.format) {
        const std::size_t to_esize = to_rt ? format_bytes_per_pixel(to_rt->format) : to_surface->esize;
        if (to_esize != from.esize || from.block != 1 || (to_surface && to_surface->block != 1)) return out(6);
    } else if (to_rt && from.block != 1) {
        return out(6);
    }
    if (to_rt && to_rt->view_clear) view_clear_apply_locked(*to_rt, kVcwCopy);  // its owed clear first, as any copy into a target
    const std::uint32_t levels = std::min<std::uint32_t>(to_levels, static_cast<std::uint32_t>(std::max<std::size_t>(from.levels.size(), 1)));
    const std::uint32_t layers = std::min(to_layers, from.type == 10 ? 1u : from.layers);
    const copy_census::Quiet census_quiet;
    if (copy_census::on()) {
        const copy_census::Side a{src, std::uint64_t{from.width} * from.height * std::max<std::size_t>(from.esize, 1), from.width, from.height,
                                  static_cast<int>(from.format)};
        const copy_census::Side b{dst, to_rt ? rt_size_bytes(*to_rt) : std::uint64_t{to_w} * to_h * std::max<std::size_t>(to_surface->esize, 1), to_w,
                                  to_h, static_cast<int>(to_format)};
        copy_census::copy(copy_census::kResource, a, b, to_rt ? "resource copy into a target" : "resource copy",
                          copy_census::kWhole | copy_census::kSameSize | (to_format == from.format ? copy_census::kSameFormat : 0u));
    }
    begin_recording_locked();
    render_end_pass_locked();
    if (to_rt && !to_rt->initialised && render_layout_fixes()) {
        // A target nothing has made GENERAL yet (BBHOST_RT_ZERO=0, or grown
        // from one that held nothing): all of it, before the copy uses it in
        // that layout (render.cpp ensure_initialised), or its untouched levels
        // and layers would stay UNDEFINED once it counts as initialised.
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = to_rt->image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
        g_layout_fixed[0].fetch_add(1, std::memory_order_relaxed);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    std::vector<VkImageCopy> regions;
    for (std::uint32_t l = 0; l < levels; ++l) {
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, layers};
        r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, layers};
        r.extent = {std::max(1u, from.width >> l), std::max(1u, from.height >> l), 1};
        regions.push_back(r);
    }
    static std::map<std::string, std::string> profile_names;  // under g.mu: BBHOST_GPU_PROFILE's entry for the copy
    if (g.profile) {
        char key[64];
        std::snprintf(key, sizeof(key), "res-copy-%ux%u-f%d", from.width, from.height, static_cast<int>(to_format));
        profile_begin_locked(&profile_names.emplace(key, key).first->second);
    }
    vkCmdCopyImage(g_cmd(), from.image, VK_IMAGE_LAYOUT_GENERAL, to_image, VK_IMAGE_LAYOUT_GENERAL, static_cast<std::uint32_t>(regions.size()),
                   regions.data());
    if (g.profile) profile_end_locked();
    {
        // The first of each source and destination pair, to know what moves this way.
        static std::set<std::pair<std::uint64_t, std::uint64_t>> seen;  // under g.mu
        if (seen.size() < 24 && seen.emplace(src, dst).second)
            host_log("texture: resource copy 0x%llx -> 0x%llx at flip %llu: %ux%u format %d, %u level(s) %u layer(s), into its %s (generation %llu "
                     "-> %llu)",
                     static_cast<unsigned long long>(src), static_cast<unsigned long long>(dst), static_cast<unsigned long long>(hle_video_flip_count()),
                     from.width, from.height, static_cast<int>(from.format), levels, layers, to_rt ? "target" : "surface",
                     static_cast<unsigned long long>(src_gen), static_cast<unsigned long long>(dst_gen));
    }
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (to_rt) {
        to_rt->initialised = true;
        to_rt->fill_last = false;
        tex_event(dst, static_cast<std::uint64_t>(to_w) * to_h * 4, "resource copy into target 0x%llx %ux%u from texture 0x%llx (generation %llu): image to image",
                  static_cast<unsigned long long>(dst), to_w, to_h, static_cast<unsigned long long>(src), static_cast<unsigned long long>(src_gen));
    } else {
        surface_written(*to_surface);
        static_changed(*to_surface);
        if (!to_surface->gpu_written) {
            to_surface->gpu_written = true;
            to_surface->watched = false;
        }
        tex_event(dst, to_surface->total_src, "resource copy into 0x%llx %ux%u from 0x%llx (generation %llu): image to image, %u level(s), %u layer(s)",
                  static_cast<unsigned long long>(dst), to_w, to_h, static_cast<unsigned long long>(src), static_cast<unsigned long long>(src_gen),
                  levels, layers);
    }
    return out(0);
}

std::string textures_resource_copy_report() {
    std::string s;
    for (int k = 0; k < 8; ++k) {
        char b[96];
        std::snprintf(b, sizeof(b), "%s%s %llu", k ? ", " : "", kResCopyName[k], static_cast<unsigned long long>(g_res_copies[k].load()));
        s += b;
    }
    return s;
}

// Surfaces of a resource whose memory is gone: retired once the command
// processor has retired everything submitted when the resource died, unless
// a live resource has taken the memory since (its surface is then the new
// one's, refreshed by the usual path).
// The copies made of the levels of the surface at `base` (level_alias_view).
void drop_level_aliases_locked(std::uint64_t base) {
    for (auto la = g_level_aliases.lower_bound(std::make_tuple(base, 0u, 0u, 0u, std::numeric_limits<int>::min()));
         la != g_level_aliases.end() && std::get<0>(la->first) == base;) {
        invalidate_rt_views(la->second.img.base);
        defer_destroy_view(la->second.img.view);
        defer_destroy_image(la->second.img.image, la->second.img.memory);
        la = g_level_aliases.erase(la);
    }
}

struct RetireEntry {
    std::uint64_t base;
    std::size_t bytes;
    std::uint64_t after;
    std::uint64_t gen;  // the resource that died (GxResourceInfo::gen); 0: whatever no live resource covers
    bool rebuild;       // it died in a size change's rebuild (textures_rebuild_window)
};
std::mutex g_retire_mu;
// Set while a resolution or render-size change makes the game's targets
// again (host_gpu_targets_rebuild): the resources that die meanwhile are the
// old size's.
std::atomic<bool> g_targets_rebuild{false};
std::vector<RetireEntry> g_retire_pending;  // under g_retire_mu
std::atomic<std::uint64_t> g_retired_surfaces{0}, g_retired_bytes{0}, g_retire_kept_live{0}, g_retire_kept_other_gen{0},
    g_retired_by_gen{0}, g_retired_by_gen_live{0}, g_retire_kept_written{0}, g_retire_taken_next{0};

std::uint64_t gx_successor_gen(std::uint64_t dead_memory, std::uint64_t image_base, std::size_t image_bytes) {
    GxResourceInfo live;
    if (gx_resource_at(dead_memory, 1, &live) && live.memory == dead_memory && live.type >= 2 && !live.initial_data) return live.gen;
    if (gx_resource_at(image_base, std::max<std::size_t>(image_bytes, 1), &live) && live.type >= 2 && !live.initial_data) return live.gen;
    return 0;
}

// Every image made from [lo, hi) goes now (host/gpu.h host_gpu_forget_region:
// a region given back whole, nothing new made in it yet). Retired the usual
// way they would wait for the work in flight and then find the next YEBIS's
// resources over the memory and stay - a shader-written image the next
// resource takes - overlapping that YEBIS's own textures ("STALE? ... a
// GPU-written texture holds").
std::uint64_t textures_forget_region_locked(std::uint64_t lo, std::uint64_t hi) {
    std::uint64_t n = 0;
    for (auto it = g_surfaces.lower_bound(lo); it != g_surfaces.end() && it->first < hi;) {
        Surface& sf = it->second;
        drop_level_aliases_locked(sf.base);
        for (auto& v : sf.views) defer_destroy_view(v.second);
        if (sf.image) defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(it->second);
        it = g_surfaces.erase(it);
        ++n;
    }
    if (n) bump_view_epoch();
    return n;
}

void textures_retire(std::uint64_t base, std::size_t bytes, std::uint64_t after_submitted, std::uint64_t gen) {
    const bool rebuild = g_targets_rebuild.load(std::memory_order_relaxed);
    drop_tex_updates(gen);  // updates no texture took (host/tex_update.h)
    std::lock_guard<std::mutex> lk(g_retire_mu);
    g_retire_pending.push_back({base, bytes, after_submitted, gen, rebuild});
}

void textures_rebuild_window(bool on) { g_targets_rebuild.store(on, std::memory_order_relaxed); }

// Textures GX mapped for the CPU to write (none has been, in any run so far):
// their surfaces go dirty, drained under the renderer's lock before a surface
// is next kept fresh.
std::vector<std::pair<std::uint64_t, std::size_t>> g_gx_writes;  // under g_retire_mu
std::atomic<bool> g_gx_writes_pending{false};
std::atomic<std::uint64_t> g_gx_written_surfaces{0};
std::atomic<bool>& gx_writes_pending() { return g_gx_writes_pending; }

void textures_gx_written(std::uint64_t base, std::size_t bytes) {
    std::lock_guard<std::mutex> lk(g_retire_mu);
    g_gx_writes.emplace_back(base, bytes);
    g_gx_writes_pending.store(true, std::memory_order_release);
}

void drain_gx_writes_locked() {
    std::vector<std::pair<std::uint64_t, std::size_t>> writes;
    {
        std::lock_guard<std::mutex> lk(g_retire_mu);
        writes.swap(g_gx_writes);
        g_gx_writes_pending.store(false, std::memory_order_relaxed);
    }
    for (const auto& [base, bytes] : writes) {
        for (auto it = g_surfaces.lower_bound(base > kLargeSurfaceSrc ? base - kLargeSurfaceSrc : 0); it != g_surfaces.end() && it->first < base + bytes;
             ++it) {
            Surface& sf = it->second;
            if (!sf.total_src || sf.base + sf.total_src <= base) continue;
            sf.gx_dirty = true;
            sf.refreshed_serial = 0;
            static_changed(sf);
            g_gx_written_surfaces.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void retire_surfaces_locked() {
    std::vector<RetireEntry> due;
    {
        std::lock_guard<std::mutex> lk(g_retire_mu);
        if (g_retire_pending.empty()) return;
        const std::uint64_t retired = hle_gnm_retired_total();
        auto keep = std::remove_if(g_retire_pending.begin(), g_retire_pending.end(), [&](const RetireEntry& e) {
            if (e.after > retired) return false;
            due.push_back(e);
            return true;
        });
        g_retire_pending.erase(keep, g_retire_pending.end());
    }
    bool any = false;
    for (const RetireEntry& e : due) {
        if (res_identity_on() && e.gen) render_retire_generation_locked(e.base, e.bytes, e.gen, e.after, e.rebuild);
        for (auto it = g_surfaces.lower_bound(e.base); it != g_surfaces.end() && it->first < e.base + e.bytes;) {
            Surface& sf = it->second;
            // By identity: the dead resource's image goes, whatever has taken
            // its memory since - a resource made there later has its own (made
            // ahead, or at its first bind) - unless only the image holds its
            // texels and a texture made over the memory without data takes it
            // (below); the image of another generation stays. A surface with
            // no generation (on no resource at its last upload) goes when no
            // live resource covers it and nothing wrote it after the resource
            // died.
            if (res_identity_on() && e.gen && sf.gx_gen) {
                if (sf.gx_gen != e.gen) {
                    g_retire_kept_other_gen.fetch_add(1, std::memory_order_relaxed);
                    ++it;
                    continue;
                }
                if (sf.written_seq > e.after && sf.written_gen != e.gen) {
                    // Written by a submission made after the resource died:
                    // the image is a newer owner's now (a resource made over the
                    // memory and drawn into before this ran).
                    GxResourceInfo now;
                    sf.gx_gen = gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &now) ? now.gen : 0;
                    g_retire_kept_written.fetch_add(1, std::memory_order_relaxed);
                    ++it;
                    continue;
                }
                // A shader-written image (its texels are not in memory) goes to
                // a texture the game made over the memory without data (an
                // area's UAV textures, made again at a load), as the address
                // rule kept it for whatever resource covered it: retired, it
                // would be made again from memory that never had those texels.
                // One made with data gets its own surface (made ahead).
                if (sf.gpu_written) {
                    if (const std::uint64_t next = gx_successor_gen(e.base, sf.base, std::max<std::size_t>(sf.total_src, 1))) {
                        sf.gx_gen = next;
                        g_retire_taken_next.fetch_add(1, std::memory_order_relaxed);
                        ++it;
                        continue;
                    }
                }
                g_retired_by_gen.fetch_add(1, std::memory_order_relaxed);
                if (gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), nullptr)) g_retired_by_gen_live.fetch_add(1, std::memory_order_relaxed);
            } else if (sf.written_seq > e.after) {
                // Written by a submission made after the resource died, as
                // above: the image is the memory's newer owner's, whether or not
                // the registry knows that owner. A shader's texels are nowhere
                // else, and retired, the next bind made the surface again from
                // memory that never had them - the Hunter's Dream's colour
                // grading table (16x256, e2c27f0c), written in the submission
                // after a graphics change freed the old table at its address
                // and read from that stale memory every frame after: the Dream
                // black or dim until a restart.
                g_retire_kept_written.fetch_add(1, std::memory_order_relaxed);
                ++it;
                continue;
            } else if (gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), nullptr)) {
                g_retire_kept_live.fetch_add(1, std::memory_order_relaxed);
                ++it;
                continue;
            }
            g_retired_surfaces.fetch_add(1, std::memory_order_relaxed);
            g_retired_bytes.fetch_add(sf.total_dst, std::memory_order_relaxed);
            drop_level_aliases_locked(sf.base);  // copies of its levels, keyed by its base
            for (auto& v : sf.views) defer_destroy_view(v.second);
            if (sf.image) defer_destroy_image(sf.image, sf.memory);
            if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
            note_surface_erased(it->second);
            it = g_surfaces.erase(it);
            any = true;
        }
    }
    if (any) bump_view_epoch();
}

void textures_record_ahead_locked() {
    if (g_pending_uploads.empty()) return;
    for (const std::shared_ptr<PendingUpload>& sp : g_pending_uploads) {
        PendingUpload& p = *sp;
        if (p.done || !prep_done(*p.prep)) continue;
        if (p.dropped) {
            staging_hold_end_locked(p.chunk, false);
            p.done = true;
            continue;
        }
        auto it = g_surfaces.find(p.base);
        if (it != g_surfaces.end() && it->second.pending == sp) {
            record_pending_locked(it->second, ahead_defer::kAtSubmission);
            continue;
        }
        // Its surface lost it without a drop: nothing records it, and the hold ends.
        if (ahead_defer::g_lost.fetch_add(1, std::memory_order_relaxed) < 4)
            host_log("texture: made ahead 0x%llx: its upload still to be recorded, but its surface no longer has it",
                     static_cast<unsigned long long>(p.base));
        staging_hold_end_locked(p.chunk, false);
        p.done = true;
    }
    g_pending_uploads.erase(std::remove_if(g_pending_uploads.begin(), g_pending_uploads.end(),
                                           [](const std::shared_ptr<PendingUpload>& p) { return p->done; }),
                            g_pending_uploads.end());
}

// The mods folder's files changed while the game runs (texture_mods::epoch, its watcher): every image made from a file the
// index no longer has as it was - changed, removed, left out - and every texture of a name that has a file now goes, and
// the next bind makes it again, from the new file or from the game's data - but not one made with that same file
// refused for it (another kind of texture, a format the GPU cannot sample). One relaxed load while nothing changed.
std::atomic<std::uint64_t> g_mods_followed{0};
void textures_follow_mods_locked() {
    static std::uint64_t seen = 0;
    const std::uint64_t e = texture_mods::epoch();
    if (e == seen) return;
    seen = e;
    std::size_t gone = 0;
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();) {
        Surface& sf = it->second;
        bool go = false;
        if (sf.repl) {
            go = !texture_mods::current(*sf.repl);
        } else if (texture_mods::on() && sf.image && !sf.gpu_written && !sf.failed) {
            GxResourceInfo r;
            if (gx_resource_at(sf.base, std::max<std::size_t>(sf.total_src, 1), &r) && r.memory == sf.base && r.initial_data && r.name &&
                (r.bind & 0xe0) == 0) {
                const std::shared_ptr<const texture_mods::Source> src = texture_mods::source_for(r.name);
                go = src && src->id != sf.repl_refused;
            }
        }
        if (!go) {
            ++it;
            continue;
        }
        for (auto& v : sf.views) defer_destroy_view(v.second);
        if (sf.image) defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
        ++gone;
    }
    if (!gone) return;
    bump_view_epoch();
    g_mods_followed.fetch_add(gone, std::memory_order_relaxed);
    host_log("texture mods: %zu textures made again at their next bind (their files changed, or were indexed after they were made)", gone);
}

void textures_before_submit(bool in_draw) {
    g_coarse_ms = now_ms();
    if (!in_draw) {
        textures_follow_quality_locked();
        textures_follow_mods_locked();
    }
    for (const std::shared_ptr<TexturePrep>& p : g_batch_preps) {
        if (prep_census::on() && !prep_done(*p)) prep_census::blocked(prep_census::kBatch);
        prep_census::timed_wait(*p, 0);
    }
    g_batch_preps.clear();
    // In the middle of a draw (submit_in_draw_locked) nothing more: the draw holds views it resolved, and the surfaces
    // under them may be the very ones a retirement, sweep, eviction or drain would take.
    if (in_draw) return;
    retire_surfaces_locked();
    image_reuse_sweep_locked();
    evict_cold_surfaces_locked();
    drain_texture_blocks_locked();
    textures_return_from_host_locked();
}

// BBHOST_VRAM_EVICT_S=<s> (20; 0: never, as before; on with the reserve):
// when video memory is down to the reserve - the image heap may not grow, so
// a new texture would go to host memory - and the heap's blocks have less
// than 256 MiB free for the textures to come, textures no bind has looked up
// for <s> seconds go, up to that room and 256 MiB a second: those made ahead
// at their resource's creation and never bound first, then the oldest. The
// next bind makes one again from the guest memory that holds its texels.
// Never one a shader or a copy wrote (its image holds what guest memory does
// not). On a 6 GB card the made-ahead textures alone were 0.16-0.59 GiB.
// Over the caches' budget (BBHOST_CACHE_BUDGET_MB; no reserve applies on an
// integrated GPU) the same textures go, as much as the video memory we hold
// is over it and 256 MiB a second at most: the room they leave is what the
// drain then empties blocks with, which the keeper gives back. Those a bind
// used and has not looked up for 20 s go at any time; those made ahead and
// never bound only once the world has settled (world_settled), so the area
// being entered keeps what it made ahead.
std::uint64_t g_evicted_surfaces = 0, g_evicted_bytes = 0, g_evicted_ahead = 0, g_evicted_budget = 0;

void evict_cold_surfaces_locked() {
    static const std::uint64_t idle_ms = [] {
        const char* e = std::getenv("BBHOST_VRAM_EVICT_S");
        return (e && *e ? std::strtoull(e, nullptr, 10) : 20ull) * 1000;
    }();
    if (!idle_ms || (!vram_reserve_bytes() && !cache_budget_bytes())) return;
    static std::uint64_t last_ms = 0;
    const std::uint64_t now = now_ms();
    if (now - last_ms < 1000) return;
    last_ms = now;
    constexpr std::uint64_t kWant = 256ull << 20;
    std::uint64_t target = 0;
    bool budget = false;
    if (vram_within_reserve(kWant)) {
        const std::uint64_t free_in_blocks = image_heap_vram_free_locked(kHeapTextures);
        if (free_in_blocks >= kWant) return;
        target = kWant - free_in_blocks;
    } else if (const std::uint64_t over = cache_budget_excess()) {
        target = std::min(over, kWant);
        budget = true;
    } else {
        return;
    }
    struct Cold {
        bool used;  // false: made ahead and never bound - these go first
        std::uint64_t used_ms, base;
        bool operator<(const Cold& o) const { return used != o.used ? !used : used_ms < o.used_ms; }
    };
    const bool ahead_too = !budget || world_settled();
    std::vector<Cold> cold;
    for (const auto& [base, sf] : g_surfaces) {
        if (!sf.image || sf.failed || sf.gpu_written || sf.copied_mips || surface_in_host(sf)) continue;
        if (!sf.used_ms || now - sf.used_ms < idle_ms) continue;
        const bool used = !(sf.ahead && !sf.ahead_used);
        if (!used && !ahead_too) continue;
        cold.push_back({used, sf.used_ms, base});
    }
    if (cold.empty()) return;
    std::sort(cold.begin(), cold.end());
    std::uint64_t freed = 0, n = 0;
    for (const Cold& c : cold) {
        if (freed >= target) break;
        auto it = g_surfaces.find(c.base);
        if (it == g_surfaces.end()) continue;
        Surface& sf = it->second;
        freed += sf.memory.size;
        ++n;
        if (!c.used) ++g_evicted_ahead;
        note_bind_reason_locked(c.base, kBindGone);
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        g_surfaces.erase(it);
    }
    if (!n) return;
    bump_view_epoch();
    g_evicted_surfaces += n;
    g_evicted_bytes += freed;
    if (budget) g_evicted_budget += n;
    static int logs = 0;
    if (logs++ < 12)
        host_log("texture: %s: %llu textures not bound for %llu s evicted (%llu MiB; %llu so far, %llu MiB, "
                 "%llu of them made ahead and never bound)",
                 budget ? "the video memory we hold is over the caches' budget" : "video memory down to the reserve",
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(idle_ms / 1000),
                 static_cast<unsigned long long>(freed >> 20), static_cast<unsigned long long>(g_evicted_surfaces),
                 static_cast<unsigned long long>(g_evicted_bytes >> 20), static_cast<unsigned long long>(g_evicted_ahead));
}

// The textures' blocks drain (BBHOST_HEAP_DRAIN, on unless 0, with the
// image heap's classes): a block goes back to the memory keeper only once
// nothing is left in it, and the textures an area leaves behind keep most
// blocks a little used. In play, once a second, while the textures' blocks
// hold more than a block and a half of free room between them, the textures
// in the one with the least in use (half of it at most) go - those no bind
// has looked up for 2 s at once, the others 16 MiB a turn, since a texture
// a draw still binds is made again at its next bind, in a fuller block. A
// block holding a surface the GPU wrote (its image holds what guest memory
// does not) is left as it is. The emptied block is the keeper's to give
// back, as any empty one. While the mirrors' live share is refused room
// (a card with little video memory, where every mirror page the image heap
// holds idle sends vertex reads across the bus), half a block of free room
// is enough, a block with up to 192 MiB in use is drained, 32 MiB a turn -
// the lean thresholds (host/apu_memory.h), which a lean image heap
// (BBHOST_HEAP_LEAN) and the video memory we hold over the caches' budget
// (BBHOST_CACHE_BUDGET_MB) take too.
std::uint64_t g_drained_blocks = 0, g_drained_surfaces = 0, g_drained_bytes = 0, g_drain_skipped = 0;

// What keeps a textures' block from draining is a surface whose image holds
// what guest memory does not - one a shader or a copy wrote after it was made
// as a texture (one known to be GPU-written at its making goes in the
// targets' blocks already). On an RTX 4070 under the lean thresholds the
// drain refused 255 times for 53 of them, under 1 MiB together. With the lean
// thresholds in force (BBHOST_HEAP_LEAN or the caches' budget, the world
// settled) such a block's few - 32 MiB at most - move: the drain names the
// block, and the flush, while its recording is open, makes each surface's
// image again in room the targets' blocks already have (never a new block)
// and copies its pixels across, after everything the recording wrote them
// with, as the targets' drain moves targets (render.cpp). At the drain's next
// turn the block holds only what can be made again and empties.
// BBHOST_HEAP_RELOCATE=0: such a block is left as it is.
namespace {
int g_relocate_block = -1;  // the textures' block whose pinned surfaces move at the next flush
// Named under the copies' pressure (BBHOST_HEAP_DRAIN_FINISH): a surface no hole takes may get video memory of its own.
bool g_relocate_pressed = false;
std::uint64_t g_relocate_named = 0, g_relocated = 0, g_relocated_bytes = 0, g_relocate_no_room = 0, g_relocate_busy = 0, g_relocated_own = 0;
bool relocate_on() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_HEAP_RELOCATE");
        return !(e && e[0] == '0');
    }();
    return on;
}

// `sf`'s image made again, as it was made, in room the blocks of class `cls`
// have (a GPU-written surface the targets' blocks; a texture the compaction
// copies its own blocks, then the targets' holes), and its pixels copied there
// in the open recording; the old image and views go behind the submissions
// that may still read them.
bool relocate_surface_locked(Surface& sf, int cls = kHeapTargets, bool own = false) {
    record_pending_locked(sf, ahead_defer::kAtMove);
    if (sf.failed) return false;
    VkImageCreateInfo ici = sf.info;
    ici.pNext = nullptr;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(g.device, &ici, nullptr, &img) != VK_SUCCESS) return false;
    vk_name_image(img, "moved texture", sf.base, ici);
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, img, &req);
    ImageMemory mem;
    // `own`: video memory of its own (a drained block's last few, BBHOST_HEAP_DRAIN_FINISH).
    if (own ? !image_memory_own_vram_locked(req, mem) : !image_memory_place_existing_locked(req, mem, cls)) {
        vkDestroyImage(g.device, img, nullptr);
        return false;
    }
    if (vkBindImageMemory(g.device, img, mem.memory, mem.offset) != VK_SUCCESS) {
        defer_destroy_image(img, mem);
        return false;
    }
    begin_recording_locked();
    render_end_pass_locked();
    VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    for (VkImageMemoryBarrier& x : b) {
        x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    b[0].image = sf.image;
    b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b[1].image = img;
    b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b[1].srcAccessMask = 0;
    b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);
    std::vector<VkImageCopy> regions;
    const bool three_d = ici.imageType == VK_IMAGE_TYPE_3D;
    for (std::uint32_t l = 0; l < ici.mipLevels; ++l) {
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, ici.arrayLayers};
        r.dstSubresource = r.srcSubresource;
        r.extent = {std::max(1u, ici.extent.width >> l), std::max(1u, ici.extent.height >> l), three_d ? std::max(1u, ici.extent.depth >> l) : 1u};
        regions.push_back(r);
    }
    rec().copy_image(sf.image, VK_IMAGE_LAYOUT_GENERAL, img, VK_IMAGE_LAYOUT_GENERAL, static_cast<std::uint32_t>(regions.size()), regions.data());
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    rec().pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    for (auto& v : sf.views) defer_destroy_view(v.second);
    sf.views.clear();
    defer_destroy_image(sf.image, sf.memory);
    sf.image = img;
    sf.memory = mem;
    if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
    bump_view_epoch();
    return true;
}
}  // namespace

// The flush's part (gpu.cpp, beside the targets' drain): the named block's
// pinned surfaces moved, 32 MiB of them at most.
void textures_relocate_pinned_locked() {
    if (g_relocate_block < 0) return;
    const int block = g_relocate_block;
    const bool pressed = g_relocate_pressed;
    g_relocate_block = -1;
    g_relocate_pressed = false;
    std::uint64_t moved = 0, n = 0;
    for (auto& [base, sf] : g_surfaces) {
        if (!sf.image || sf.memory.block != block || surface_in_host(sf) || !(sf.gpu_written || sf.copied_mips)) continue;
        if (sf.failed || (sf.prep && !prep_done(*sf.prep))) {
            ++g_relocate_busy;
            continue;
        }
        if (moved >= (32ull << 20)) break;
        const std::uint64_t bytes = sf.memory.size;
        if (!relocate_surface_locked(sf)) {
            // Under the copies' pressure (BBHOST_HEAP_DRAIN_FINISH) one of a
            // block's last few that no hole takes: video memory of its own.
            if (pressed && heap_drain::leftover_own(true, image_heap_block_used_locked(block), bytes, vram_headroom()) &&
                relocate_surface_locked(sf, kHeapTargets, true)) {
                ++g_relocated_own;
                moved += bytes;
                ++n;
                continue;
            }
            ++g_relocate_no_room;
            break;
        }
        moved += bytes;
        ++n;
    }
    g_relocated += n;
    g_relocated_bytes += moved;
    static int logs = 0;
    if (n && logs++ < 8)
        host_log("texture: %llu surface(s) the GPU wrote (%llu KiB) moved out of image heap block %d into the targets' room, "
                 "so it can drain (BBHOST_HEAP_RELOCATE=0 leaves them)",
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(moved >> 10), block);
}

void drain_texture_blocks_locked() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_HEAP_DRAIN");
        return !(e && e[0] == '0');
    }();
    if (!on || !image_heap_classes_on() || loading_screen_now() || heap_compact_on()) return;  // the compaction empties these blocks where on
    static std::uint64_t last_ms = 0;
    const std::uint64_t now = now_ms();
    if (now - last_ms < 1000) return;
    last_ms = now;
    static std::uint64_t refusals_seen = 0;
    const std::uint64_t refusals = shadow_room_refusals_locked();
    const bool pressed = refusals != refusals_seen;
    refusals_seen = refusals;
    constexpr std::uint64_t kHotMs = 2000;
    // The lean thresholds once the world has settled (the area being entered
    // keeps its textures until then).
    const bool lean = world_settled() && (heap_lean_on() || cache_over_budget());
    const apu_memory::DrainLimits lim = apu_memory::drain_limits(pressed || lean);
    const std::uint64_t holes_at = lim.holes_at, most_used = lim.most_used, hot_per_turn = lim.hot_per_turn;
    std::vector<int> skip;
    for (int tries = 0; tries < 4; ++tries) {
        std::uint64_t holes = 0, used = 0;
        const int block = image_heap_drain_candidate_locked(&holes, &used, skip);
        if (block < 0 || holes < holes_at || used > most_used) return;
        // What the block holds, and whether all of it can be made again.
        std::vector<std::uint64_t> bases;
        bool pinned = false, failed = false;
        std::uint64_t pinned_bytes = 0;
        for (const auto& [base, sf] : g_surfaces) {
            if (!sf.image || sf.memory.block != block || surface_in_host(sf)) continue;
            if (sf.gpu_written || sf.copied_mips || sf.failed) {
                pinned = true;
                failed |= sf.failed;
                pinned_bytes += sf.memory.size;
                continue;
            }
            bases.push_back(base);
        }
        bool other = false;  // copies of targets' regions and level aliases are made again at their next bind too
        for (const auto& [key, reg] : g_rt_regions) other |= reg.img.image && reg.img.memory.block == block;
        for (const auto& [key, al] : g_level_aliases) other |= al.img.image && al.img.memory.block == block;
        if (pinned) {
            // Under the lean thresholds a few such surfaces move at the next
            // flush (textures_relocate_pinned_locked); the block drains after.
            if (lean && relocate_on() && !failed && pinned_bytes <= (32ull << 20) && g_relocate_block < 0) {
                g_relocate_block = block;
                ++g_relocate_named;
            }
            ++g_drain_skipped;
            skip.push_back(block);
            continue;
        }
        std::uint64_t hot = 0, n = 0, bytes = 0;
        for (const std::uint64_t base : bases) {
            auto it = g_surfaces.find(base);
            if (it == g_surfaces.end()) continue;
            Surface& sf = it->second;
            const bool recent = sf.used_ms && now - sf.used_ms < kHotMs;
            if (recent && hot >= hot_per_turn) continue;
            if (recent) hot += sf.memory.size;
            bytes += sf.memory.size;
            ++n;
            note_bind_reason_locked(base, kBindGone);
            for (auto& v : sf.views) defer_destroy_view(v.second);
            defer_destroy_image(sf.image, sf.memory);
            if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
            note_surface_erased(sf);
            g_surfaces.erase(it);
        }
        if (other) {
            for (auto it = g_rt_regions.begin(); it != g_rt_regions.end();) {
                if (it->second.img.image && it->second.img.memory.block == block) {
                    bytes += it->second.img.memory.size;
                    drop_rt_region(it->second);
                    it = g_rt_regions.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = g_level_aliases.begin(); it != g_level_aliases.end();) {
                if (it->second.img.image && it->second.img.memory.block == block) {
                    bytes += it->second.img.memory.size;
                    invalidate_rt_views(it->second.img.base);
                    defer_destroy_view(it->second.img.view);
                    defer_destroy_image(it->second.img.image, it->second.img.memory);
                    it = g_level_aliases.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (!bytes) return;
        bump_view_epoch();
        g_drained_surfaces += n;
        g_drained_bytes += bytes;
        if (bytes >= used) ++g_drained_blocks;
        static int logs = 0;
        if (logs++ < 12)
            host_log("texture: the textures' image heap blocks hold %llu MiB of free room: %llu textures (%llu MiB, %llu MiB of them bound "
                     "in the last 2 s) out of the block with the least in use (%llu MiB), made again at their next bind (BBHOST_HEAP_DRAIN=0 "
                     "keeps them)",
                     static_cast<unsigned long long>(holes >> 20), static_cast<unsigned long long>(n), static_cast<unsigned long long>(bytes >> 20),
                     static_cast<unsigned long long>(hot >> 20), static_cast<unsigned long long>(used >> 20));
        return;
    }
}

bool textures_relocate_block_locked(int block, bool pressed) {
    if (!relocate_on() || block < 0 || (g_relocate_block >= 0 && g_relocate_block != block)) return false;
    std::uint64_t pinned = 0;
    for (const auto& [base, sf] : g_surfaces) {
        if (!sf.image || sf.memory.block != block || surface_in_host(sf) || !(sf.gpu_written || sf.copied_mips || sf.failed)) continue;
        if (sf.failed) return false;  // made by no copy: it cannot move
        pinned += sf.memory.size;
    }
    // (BBHOST_HEAP_DRAIN_FINISH: under the copies' pressure however many, a flush's 32 MiB at a time.)
    if (pinned > heap_drain::relocate_most(pressed)) return false;
    if (g_relocate_block != block) ++g_relocate_named;
    g_relocate_block = block;
    g_relocate_pressed = pressed;
    return true;
}

std::uint64_t textures_relocated_count_locked() { return g_relocated; }

bool textures_block_pinned_locked(int block) {
    for (const auto& [base, sf] : g_surfaces) {
        if (sf.image && sf.memory.block == block && !surface_in_host(sf) && (sf.gpu_written || sf.copied_mips || sf.failed)) return true;
    }
    return false;
}

std::uint64_t textures_drop_block_locked(int block) {
    std::uint64_t bytes = 0;
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();) {
        Surface& sf = it->second;
        if (!sf.image || sf.memory.block != block || surface_in_host(sf) || sf.gpu_written || sf.copied_mips || sf.failed) {
            ++it;
            continue;
        }
        bytes += sf.memory.size;
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
    }
    for (auto it = g_rt_regions.begin(); it != g_rt_regions.end();) {
        if (it->second.img.image && it->second.img.memory.block == block) {
            bytes += it->second.img.memory.size;
            drop_rt_region(it->second);
            it = g_rt_regions.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_level_aliases.begin(); it != g_level_aliases.end();) {
        if (it->second.img.image && it->second.img.memory.block == block) {
            bytes += it->second.img.memory.size;
            invalidate_rt_views(it->second.img.base);
            defer_destroy_view(it->second.img.view);
            defer_destroy_image(it->second.img.image, it->second.img.memory);
            it = g_level_aliases.erase(it);
        } else {
            ++it;
        }
    }
    if (bytes) bump_view_epoch();
    return bytes;
}

namespace {
bool format_is_depth(VkFormat f) { return f >= VK_FORMAT_D16_UNORM && f <= VK_FORMAT_D32_SFLOAT_S8_UINT; }
// Its image holds what guest memory does not: a shader or a copy wrote it.
bool gpu_content(const Surface& sf) { return sf.gpu_written || sf.copied_mips; }
// A surface the compaction copies rather than lets go: one with GPU content,
// or a texture a bind looked up in the last `hot_ms` (not one made ahead and
// never bound). A depth-format one is not copied (relocate_surface_locked
// copies colour): one a bind looked up is let go, one with GPU content pins
// its block.
bool compact_copies(const Surface& sf, std::uint64_t now, std::uint64_t hot_ms) {
    if (gpu_content(sf)) return true;
    if (sf.ahead && !sf.ahead_used) return false;
    return sf.used_ms && now - sf.used_ms < hot_ms && !format_is_depth(sf.info.format);
}
bool compact_pins(const Surface& sf) { return sf.failed || (gpu_content(sf) && format_is_depth(sf.info.format)); }
}  // namespace

void textures_compact_items_locked(std::vector<std::vector<heap_compact::Item>>& items, std::vector<bool>& pinned, std::uint64_t hot_ms) {
    const std::uint64_t now = now_ms();
    for (const auto& [base, sf] : g_surfaces) {
        if (!sf.image || sf.memory.block < 0 || surface_in_host(sf)) continue;
        const std::size_t k = static_cast<std::size_t>(sf.memory.block);
        if (k >= items.size()) continue;
        if (compact_pins(sf)) {
            pinned[k] = true;
            continue;
        }
        if (compact_copies(sf, now, hot_ms))
            items[k].push_back({sf.memory.size, gpu_content(sf) ? heap_place::kTargets : heap_place::kTextures});
    }
}

bool textures_compact_turn_locked(int block, std::uint64_t hot_ms, std::int64_t& credit, std::size_t& copied_this_turn, CompactTextureTurn& out) {
    const std::uint64_t now = now_ms();
    // What needs no copy goes, as the textures' drain lets it go: made again
    // at its next bind, if one comes.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> copy;  // (bytes, base)
    bool gone = false;
    for (auto it = g_surfaces.begin(); it != g_surfaces.end();) {
        Surface& sf = it->second;
        if (!sf.image || sf.memory.block != block || surface_in_host(sf) || compact_pins(sf)) {
            ++it;
            continue;
        }
        if (compact_copies(sf, now, hot_ms)) {
            copy.push_back({sf.memory.size, it->first});
            ++it;
            continue;
        }
        ++out.let_go;
        out.let_go_bytes += sf.memory.size;
        note_bind_reason_locked(it->first, kBindGone);
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
        gone = true;
    }
    for (auto it = g_rt_regions.begin(); it != g_rt_regions.end();) {
        if (it->second.img.image && it->second.img.memory.block == block) {
            ++out.let_go;
            out.let_go_bytes += it->second.img.memory.size;
            drop_rt_region(it->second);
            it = g_rt_regions.erase(it);
            gone = true;
        } else {
            ++it;
        }
    }
    for (auto it = g_level_aliases.begin(); it != g_level_aliases.end();) {
        if (it->second.img.image && it->second.img.memory.block == block) {
            ++out.let_go;
            out.let_go_bytes += it->second.img.memory.size;
            invalidate_rt_views(it->second.img.base);
            defer_destroy_view(it->second.img.view);
            defer_destroy_image(it->second.img.image, it->second.img.memory);
            it = g_level_aliases.erase(it);
            gone = true;
        } else {
            ++it;
        }
    }
    if (gone) bump_view_epoch();
    // Then the copies, largest first, while the turn's credit lasts.
    std::stable_sort(copy.begin(), copy.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [bytes, base] : copy) {
        if (!heap_compact::may_copy(credit, copied_this_turn)) break;
        auto it = g_surfaces.find(base);
        if (it == g_surfaces.end()) continue;
        Surface& sf = it->second;
        if (sf.prep && !prep_done(*sf.prep)) {  // still uploading: the next turn
            ++out.busy;
            continue;
        }
        if (!relocate_surface_locked(sf, gpu_content(sf) ? kHeapTargets : kHeapTextures)) return false;
        credit -= static_cast<std::int64_t>(bytes);
        ++copied_this_turn;
        ++out.copied;
        out.copied_bytes += bytes;
    }
    return true;
}

void textures_drain_counts(std::uint64_t out[4]) {
    out[0] = g_drained_blocks;
    out[1] = g_drained_surfaces;
    out[2] = g_drained_bytes;
    out[3] = g_drain_skipped;
}

std::string textures_relocate_report() {
    if (!g_relocate_named) return {};
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "; image heap blocks named for their GPU-written surfaces to move %llu: moved %llu (%llu KiB; %llu of them into video "
                  "memory of their own), no room for one %llu, one still uploading or failed %llu",
                  static_cast<unsigned long long>(g_relocate_named), static_cast<unsigned long long>(g_relocated),
                  static_cast<unsigned long long>(g_relocated_bytes >> 10), static_cast<unsigned long long>(g_relocated_own),
                  static_cast<unsigned long long>(g_relocate_no_room), static_cast<unsigned long long>(g_relocate_busy));
    return buf;
}

// Textures a shortage (or the reserve) put in host memory come back once
// video memory has room again: the surface goes as a retired one does, and its
// next bind makes it again - in video memory now - from the guest memory that
// holds its texels. Never one a shader or a copy wrote (its image holds what
// guest memory does not). Once a second, 64 MiB a turn at most, with 512 MiB
// to spare above the reserve so what comes back does not push other textures
// out again.
std::uint64_t g_returned_surfaces = 0, g_returned_bytes = 0;

void textures_return_from_host_locked() {
    if (!g_host_surfaces || !vram_return_on()) return;
    static std::uint64_t last_ms = 0;
    const std::uint64_t now = now_ms();
    if (now - last_ms < 1000) return;
    last_ms = now;
    const std::int64_t room = vram_headroom() - static_cast<std::int64_t>(vram_reserve_bytes() + (512ull << 20));
    if (room <= 0) return;
    std::uint64_t budget = std::min<std::uint64_t>(static_cast<std::uint64_t>(room), 64ull << 20);
    bool any = false;
    for (auto it = g_surfaces.begin(); it != g_surfaces.end() && budget;) {
        Surface& sf = it->second;
        if (!surface_in_host(sf) || sf.failed || sf.gpu_written || sf.copied_mips || sf.memory.size > budget) {
            ++it;
            continue;
        }
        budget -= sf.memory.size;
        ++g_returned_surfaces;
        g_returned_bytes += sf.memory.size;
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
        any = true;
    }
    if (any) bump_view_epoch();
}

// What the textures hold, for the video memory report (video_memory_report,
// gpu.cpp), by the classes the cold eviction and the return use: a surface a
// shader or a copy wrote (never evicted: its image holds what guest memory
// does not), one made ahead at its resource's creation and never bound, one
// no bind has looked up for 20 s (the cold eviction's default), and the rest;
// the copies made of targets' regions and of single levels; what a shortage
// put in host memory, apart.
void textures_vram_census_locked(VramCensus& c) {
    const std::uint64_t now = now_ms();
    constexpr std::uint64_t kColdMs = 20000;
    for (const auto& [base, sf] : g_surfaces) {
        if (!sf.image || sf.failed) continue;
        const std::uint64_t bytes = sf.memory.size;
        if (surface_in_host(sf)) {
            c.tex_host.add(bytes);
            continue;
        }
        const int cls = image_memory_class_locked(sf.memory);
        c.note_block(sf.memory.block, sf.gpu_written || sf.copied_mips ? VramCensus::kBlockGpuWritten : VramCensus::kBlockTexture, bytes);
        if (sf.gpu_written || sf.copied_mips) {
            (sf.written_ms && now - sf.written_ms >= 10000 ? c.gpu_written_idle : c.gpu_written).add(bytes);
            if (cls == kHeapTextures) c.gpu_written_in_tex.add(bytes);
            continue;
        }
        if (cls == kHeapTargets) c.tex_in_targets.add(bytes);
        if (sf.ahead && !sf.ahead_used) {
            c.tex_ahead.add(bytes);
        } else if (sf.used_ms && now - sf.used_ms >= kColdMs) {
            c.tex_cold.add(bytes);
        } else {
            c.tex_bound.add(bytes);
        }
    }
    for (const auto& [key, reg] : g_rt_regions) {
        if (reg.img.image) (image_memory_in_vram(reg.img.memory) ? c.regions : c.tex_host).add(reg.img.memory.size);
        if (reg.img.image) c.note_block(reg.img.memory.block, VramCensus::kBlockRegion, reg.img.memory.size);
    }
    for (const auto& [key, al] : g_level_aliases) {
        if (al.img.image) (image_memory_in_vram(al.img.memory) ? c.regions : c.tex_host).add(al.img.memory.size);
        if (al.img.image) c.note_block(al.img.memory.block, VramCensus::kBlockRegion, al.img.memory.size);
    }
}

std::string textures_return_report() {
    char buf[224];
    std::snprintf(buf, sizeof(buf), ", textures in host memory %llu, back from it %llu (%llu MiB), evicted cold %llu (%llu MiB), not made ahead %llu",
                  static_cast<unsigned long long>(g_host_surfaces), static_cast<unsigned long long>(g_returned_surfaces),
                  static_cast<unsigned long long>(g_returned_bytes >> 20), static_cast<unsigned long long>(g_evicted_surfaces),
                  static_cast<unsigned long long>(g_evicted_bytes >> 20), static_cast<unsigned long long>(g_ahead_held.load()));
    return buf;
}

ReuseRetired textures_retire_reused_locked(std::uint64_t now, std::uint64_t idle_ms, std::chrono::steady_clock::time_point deadline,
                                           bool address_rule) {
    ReuseRetired out;
    static std::uint64_t cursor = 0;  // the next base the scan looks at
    int k = 0;
    auto it = g_surfaces.lower_bound(cursor);
    for (; it != g_surfaces.end();) {
        if ((++k & 15) == 0 && std::chrono::steady_clock::now() >= deadline) break;
        Surface& sf = it->second;
        const std::size_t span = std::max<std::size_t>(sf.total_src, 1);
        if (!address_rule || !sf.image || !sf.gpu_written || sf.written_ms + idle_ms > now || gx_resource_at(sf.base, span, nullptr) ||
            (!gx_resource_newer_overlapping(sf.base, span, sf.written_flip) &&
             !render_target_newer_overlapping_locked(sf.base, span, sf.written_flip, nullptr))) {
            ++it;
            continue;
        }
        static std::atomic<int> logs{0};
        if (logs.fetch_add(1) < 8) {
            host_log("texture: shader-written 0x%llx %ux%u (%llu KiB) retired: a newer object holds its memory, last written %llu s ago",
                     static_cast<unsigned long long>(sf.base), sf.width, sf.height, static_cast<unsigned long long>(sf.memory.size >> 10),
                     static_cast<unsigned long long>((now - sf.written_ms) / 1000));
        }
        ++out.n;
        out.bytes += sf.memory.size;
        // The copies made of its levels go with it: keyed by its base, they
        // would hold their memory until a surface at that base was read again.
        drop_level_aliases_locked(sf.base);
        for (auto& v : sf.views) defer_destroy_view(v.second);
        defer_destroy_image(sf.image, sf.memory);
        if (g_last_view_surface == &sf) g_last_view_surface = nullptr;
        note_surface_erased(sf);
        it = g_surfaces.erase(it);
    }
    cursor = it == g_surfaces.end() ? 0 : it->first;  // at the end the next scan starts over
    if (out.n) bump_view_epoch();
    return out;
}

// The wait above, made first without the renderer's mutex, for the jobs
// queued so far (a copy of the list, taken under it): a submission then finds
// them done, and waits under the mutex only for what was queued in between.
// Waited for under it, the untiling of a burst's new textures - a waiter runs
// a job no worker has taken yet - held up every other thread's draws, copies
// and presents: in the frame after the first fight, the command processor
// waited ~80 ms in five seconds for the mutex, ~40 ms of it held in here.
void textures_prewait_for_submit() {
    std::vector<std::shared_ptr<TexturePrep>> preps;
    {
        std::lock_guard<GpuMutex> lock(g.mu);
        if (g_batch_preps.empty()) return;
        preps = g_batch_preps;
    }
    for (const std::shared_ptr<TexturePrep>& p : preps) {
        if (prep_census::on() && !prep_done(*p)) prep_census::blocked(prep_census::kBatch);
        prep_census::timed_wait(*p, 0);
    }
}

void textures_submitted(int slot) {
    for (WriteBack& wb : g_writebacks) g_slot_writebacks[slot].push_back(wb);
    g_writebacks.clear();
}

void textures_retired(int slot) {
    for (WriteBack& wb : g_slot_writebacks[slot]) {
        auto it = g_surfaces.find(wb.base);
        if (it != g_surfaces.end() && hle_kernel_va_mapped(it->second.base, it->second.total_src)) {
            Surface& sf = it->second;
            auto* dst = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(sf.base));
            bool ok = true;
            for (std::uint32_t sl = 0; sl < sf.slices && ok; ++sl) {
                ok = tile_slice(dst + sl * sf.slice_src_bytes, sf.slice_src_bytes, static_cast<const std::uint8_t*>(wb.staging.map) + sl * sf.slice_dst_bytes,
                                sf.tiling, sf.width_e, sf.height_e, sf.pitch_e, sf.esize, sl);
            }
            if (ok) {
                settle_prep(sf, prep_census::kSettleWriteback);
                sf.content_hash = content_hash_of(sf.base, sf.total_src);
                sf.exact_hash = content_hash_of(sf.base, sf.total_src, true);
            }
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 6) {
                const auto* f = static_cast<const float*>(wb.staging.map);
                const std::size_t n = sf.slice_dst_bytes * sf.slices / 4;
                host_log("texture: wrote back storage image 0x%llx %ux%ux%u to guest memory%s; floats[0,1,2,mid,last]=%g %g %g %g %g",
                         static_cast<unsigned long long>(sf.base), sf.width, sf.height, sf.slices, ok ? "" : " (tiling unsupported)",
                         n > 0 ? f[0] : 0.f, n > 1 ? f[1] : 0.f, n > 2 ? f[2] : 0.f, n > 2 ? f[n / 2] : 0.f, n > 0 ? f[n - 1] : 0.f);
            }
        }
        vkDestroyBuffer(g.device, wb.staging.buffer, nullptr);
        vkFreeMemory(g.device, wb.staging.memory, nullptr);
    }
    g_slot_writebacks[slot].clear();
}

namespace {
struct TexEvent {
    std::uint64_t flip, lo, hi;
    const char* fmt;
    std::uint64_t args[TexEventArgs::kArgs];
    char strings[TexEventArgs::kStrings];
};
constexpr std::size_t kTexEvents = 32768;  // ~8 MiB; tens of seconds of a world frame's events
std::vector<TexEvent> g_tex_events(kTexEvents);
std::uint64_t g_tex_event_next = 0;
std::mutex g_tex_event_mu;

// An event's text: its format with each conversion given the argument kept
// for it, read as the conversion says (printf's own rules for the length).
std::string tex_event_text(const TexEvent& e) {
    std::string out;
    unsigned next = 0;
    char spec[40], piece[256];
    for (const char* f = e.fmt; f && *f;) {
        if (*f != '%') {
            out += *f++;
            continue;
        }
        if (f[1] == '%') {
            out += '%';
            f += 2;
            continue;
        }
        const char* start = f++;
        while (*f && std::strchr("-+ #0", *f)) ++f;
        while (*f && ((*f >= '0' && *f <= '9') || *f == '.')) ++f;
        const char* length = f;
        while (*f && std::strchr("hlLjzt", *f)) ++f;
        const std::size_t length_n = static_cast<std::size_t>(f - length);
        const char conv = *f;
        if (!conv) break;
        ++f;
        const std::size_t head = std::min<std::size_t>(static_cast<std::size_t>(length - start), sizeof(spec) - 4);
        std::memcpy(spec, start, head);
        const std::uint64_t v = next < TexEventArgs::kArgs ? e.args[next++] : 0;
        const bool wide = length_n && (length[0] == 'l' || length[0] == 'j' || length[0] == 'z' || length[0] == 't');
        const bool half = length_n == 1 && length[0] == 'h', byte = length_n == 2 && length[0] == 'h';
        int n = 0;
        switch (conv) {
            case 'd':
            case 'i': {
                const long long x = wide ? static_cast<long long>(v) : half ? static_cast<short>(v) : byte ? static_cast<signed char>(v)
                                                                            : static_cast<int>(v);
                std::memcpy(spec + head, "lld", 4);
                n = std::snprintf(piece, sizeof(piece), spec, x);
                break;
            }
            case 'u':
            case 'o':
            case 'x':
            case 'X': {
                const unsigned long long x = wide ? v : half ? (v & 0xffff) : byte ? (v & 0xff) : (v & 0xffffffffu);
                spec[head] = 'l';
                spec[head + 1] = 'l';
                spec[head + 2] = conv;
                spec[head + 3] = 0;
                n = std::snprintf(piece, sizeof(piece), spec, x);
                break;
            }
            case 'c':
                spec[head] = 'c';
                spec[head + 1] = 0;
                n = std::snprintf(piece, sizeof(piece), spec, static_cast<int>(v));
                break;
            case 'e':
            case 'E':
            case 'f':
            case 'F':
            case 'g':
            case 'G':
            case 'a':
            case 'A': {
                double d;
                std::memcpy(&d, &v, sizeof(d));
                spec[head] = conv;
                spec[head + 1] = 0;
                n = std::snprintf(piece, sizeof(piece), spec, d);
                break;
            }
            case 's':
                spec[head] = 's';
                spec[head + 1] = 0;
                n = std::snprintf(piece, sizeof(piece), spec, e.strings + (v < TexEventArgs::kStrings ? v : TexEventArgs::kStrings - 1));
                break;
            case 'p':
                spec[head] = 'p';
                spec[head + 1] = 0;
                n = std::snprintf(piece, sizeof(piece), spec, reinterpret_cast<void*>(static_cast<std::uintptr_t>(v)));
                break;
            default:
                out.append(start, f);
                continue;
        }
        if (n > 0) out.append(piece, std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(piece) - 1));
    }
    return out;
}
}  // namespace

void tex_event_keep(std::uint64_t lo, std::uint64_t bytes, const char* fmt, const TexEventArgs& args) {
    std::lock_guard<std::mutex> lock(g_tex_event_mu);
    TexEvent& e = g_tex_events[g_tex_event_next++ % kTexEvents];
    e.flip = hle_video_flip_count();
    e.lo = lo;
    e.hi = lo + std::max<std::uint64_t>(bytes, 1);
    e.fmt = fmt;
    std::memcpy(e.args, args.args, args.n * sizeof(args.args[0]));
    std::memcpy(e.strings, args.strings, TexEventArgs::kStrings);
}

void tex_events_for(std::FILE* f, std::uint64_t lo, std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(g_tex_event_mu);
    const std::uint64_t hi = lo + std::max<std::uint64_t>(bytes, 1);
    const std::uint64_t first = g_tex_event_next > kTexEvents ? g_tex_event_next - kTexEvents : 0;
    std::vector<std::uint64_t> hits;
    for (std::uint64_t i = first; i < g_tex_event_next; ++i) {
        const TexEvent& e = g_tex_events[i % kTexEvents];
        if (e.lo < hi && lo < e.hi) hits.push_back(i);
    }
    // The first few (what made it) and the most recent (what keeps it).
    constexpr std::size_t kHead = 12, kTail = 28;
    for (std::size_t k = 0; k < hits.size(); ++k) {
        if (hits.size() > kHead + kTail && k == kHead) {
            std::fprintf(f, "      ... %zu more\n", hits.size() - kHead - kTail);
            k = hits.size() - kTail;
        }
        const TexEvent& e = g_tex_events[hits[k] % kTexEvents];
        std::fprintf(f, "      flip %llu: %s\n", static_cast<unsigned long long>(e.flip), tex_event_text(e).c_str());
    }
}

void tex_events_write(std::FILE* f) {
    std::lock_guard<std::mutex> lock(g_tex_event_mu);
    const std::uint64_t first = g_tex_event_next > kTexEvents ? g_tex_event_next - kTexEvents : 0;
    std::fprintf(f, "\n%llu texture events, the last %llu:\n", static_cast<unsigned long long>(g_tex_event_next),
                 static_cast<unsigned long long>(g_tex_event_next - first));
    for (std::uint64_t i = first; i < g_tex_event_next; ++i) {
        const TexEvent& e = g_tex_events[i % kTexEvents];
        std::fprintf(f, "flip %llu: %s\n", static_cast<unsigned long long>(e.flip), tex_event_text(e).c_str());
    }
}

std::size_t texture_src_bytes_locked(std::uint64_t base) {
    auto it = g_surfaces.find(base);
    return it == g_surfaces.end() ? 0 : it->second.total_src;
}

std::string texture_describe_locked(std::uint64_t base) {
    auto it = g_surfaces.find(base);
    if (it == g_surfaces.end()) return {};
    const Surface& sf = it->second;
    char line[400];
    std::snprintf(line, sizeof(line),
                  "surface vkformat %d %ux%u x%u layers, type %u, tiling %u, %zu level(s), block %u, %zu source bytes; "
                  "%u upload(s), last checked %llu ms ago, unchanged %u, hot %u, gpu_written %d, watched %d%s%s",
                  static_cast<int>(sf.format), sf.width, sf.height, sf.layers, sf.type, sf.tiling, sf.levels.size(),
                  sf.block, sf.total_src, sf.uploads, static_cast<unsigned long long>(now_ms() - sf.checked_at_ms),
                  sf.unchanged, sf.hot, sf.gpu_written ? 1 : 0, sf.watched ? 1 : 0, sf.nodata ? ", made without data" : "",
                  sf.failed ? ", FAILED" : "");
    std::string out = line;
    // The texture's name, as the game loaded it (its TPF entry and pack).
    if (GxResourceInfo r; gx_resource_at(base, std::max<std::size_t>(sf.total_src, 1), &r) && r.memory == base && r.name)
        out += "; name " + texture_name_text(r.name);
    // Texture quality (Surface::drop): the image is smaller than the texture by the levels it leaves out.
    if (sf.drop) {
        char ql[96];
        std::snprintf(ql, sizeof(ql), "; texture quality: image %ux%u, %u levels left out", std::max(1u, sf.width >> sf.drop),
                      std::max(1u, sf.height >> sf.drop), sf.drop);
        out += ql;
    }
    // A replacement from the mods folder: the file, and what the game's texture was.
    if (sf.repl) {
        char rl[320];
        std::snprintf(rl, sizeof(rl), "; REPLACED by %s (DXGI %u, %ux%u, %u levels, %u layers) in place of the game's vkformat %d %ux%u, %u levels",
                      sf.repl->shown.c_str(), sf.repl->info.dxgi, sf.repl->info.width, sf.repl->info.height, sf.repl->info.levels,
                      sf.repl->info.layers, static_cast<int>(sf.repl_game_format), sf.repl_game_width, sf.repl_game_height, sf.repl_game_levels);
        out += rl;
    }
    return out;
}

// Blits level 0 / layer 0 of the surface into an RGBA8 image and writes it
// as a PNG or PPM, by the path's extension (any sampled format the driver can
// blit from, BC included).
bool texture_dump_locked(std::uint64_t base, const char* path, std::uint32_t level, std::uint32_t layer) {
    auto it = g_surfaces.find(base);
    if (it == g_surfaces.end() || it->second.failed) return false;
    Surface& sf = it->second;
    record_pending_locked(sf, ahead_defer::kAtDump);
    if (sf.failed) return false;
    if (level >= sf.levels.size() || layer >= std::max(1u, sf.info.arrayLayers)) return false;
    level = std::max(level, sf.drop);  // a reduced image's first level stands for those it left out (Surface::drop)
    const std::uint32_t lw = std::max(1u, sf.width >> level), lh = std::max(1u, sf.height >> level);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {lw, lh, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage tmp = VK_NULL_HANDLE;
    VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
    if (vkCreateImage(g.device, &ici, nullptr, &tmp) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, tmp, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    MemOwner own_mem("diagnostic readbacks");
    if (vkAllocateMemory(g.device, &mai, nullptr, &tmp_mem) != VK_SUCCESS) {
        vkDestroyImage(g.device, tmp, nullptr);
        return false;
    }
    vkBindImageMemory(g.device, tmp, tmp_mem, 0);
    DevBuffer staging;
    if (!create_dev_buffer(staging, static_cast<std::uint64_t>(lw) * lh * 4, true)) {
        vkDestroyImage(g.device, tmp, nullptr);
        vkFreeMemory(g.device, tmp_mem, nullptr);
        return false;
    }
    begin_recording_locked();
    render_end_pass_locked();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.image = tmp;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - sf.drop, layer, 1};
    blit.srcOffsets[1] = {static_cast<std::int32_t>(lw), static_cast<std::int32_t>(lh), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<std::int32_t>(lw), static_cast<std::int32_t>(lh), 1};
    vkCmdBlitImage(g_cmd(), sf.image, VK_IMAGE_LAYOUT_GENERAL, tmp, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_NEAREST);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g_cmd(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {lw, lh, 1};
    vkCmdCopyImageToBuffer(g_cmd(), tmp, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
    flush_locked();
    ImageFile f;
    bool ok = f.open(path, lw, lh);
    if (ok) {
        const auto* px = static_cast<const std::uint8_t*>(staging.map);
        std::vector<std::uint8_t> row(lw * 3);
        // BBHOST_DUMP_TEXTURE_ALPHA=1 (a test): the alpha channel, as grey, in place of the colour.
        static const bool alpha = [] {
            const char* e = std::getenv("BBHOST_DUMP_TEXTURE_ALPHA");
            return e && e[0] == '1';
        }();
        for (std::uint32_t y = 0; y < lh; ++y) {
            for (std::uint32_t x = 0; x < lw; ++x) {
                const std::uint8_t* p = px + (static_cast<std::size_t>(y) * lw + x) * 4;
                row[x * 3] = alpha ? p[3] : p[0];
                row[x * 3 + 1] = alpha ? p[3] : p[1];
                row[x * 3 + 2] = alpha ? p[3] : p[2];
            }
            f.row(row.data());
        }
        ok = f.close();
    }
    if (ok) {
        host_log("texture: wrote %s (%ux%u, format %d, tiling %u, level %u layer %u)", path, lw, lh, sf.format, sf.tiling, level, layer);
    } else {
        host_log("texture: cannot write %s", path);
    }
    vkDestroyBuffer(g.device, staging.buffer, nullptr);
    vkFreeMemory(g.device, staging.memory, nullptr);
    vkDestroyImage(g.device, tmp, nullptr);
    vkFreeMemory(g.device, tmp_mem, nullptr);
    return ok;
}

// GPU work wrote over this range: any cached surface it covers has to be read
// back from guest memory before its next use. Without this the only thing that
// notices a change is the periodic content hash, and a texture the game rewrites
// every frame - a movie frame, most visibly - was picked up five times a second.
// Drop the cached sampled views of a render target whose image is about to be
// destroyed. Without this a later draw binds a view of a freed image, which is
// a GPU fault - the caller has already waited for the queue to go idle.
void invalidate_rt_views(std::uint64_t base) {
    auto it = g_rt_views.find(base);
    if (it == g_rt_views.end()) return;
    for (auto& [key, view] : it->second) {
        forget_managed_view(view);
        defer_destroy_view(view);
    }
    g_rt_views.erase(it);
    bump_view_epoch();
}

namespace {
// Each memo's entries a T# at either base made, among those that name a target's view (g_view_memo_targets,
// g_id_view_targets), once the two exchanged their images: each names the other image's view of its kind, the one its next
// binding would resolve to (the two are alike, rt_swappable, and their views are kept by the same keys), or is forgotten
// when there is none yet. Copies left unmade exchange two targets' images about three times a flip, and walking both memos
// whole at each was 830 KB, 0.19-0.25 ms of the submitting thread a flip on a Steam Deck (their bases alone, kept
// beside them, still 128 KB an exchange). BBHOST_TEX_FORGET (a check's switch): unset the lists; "walk" both memos
// walked whole; "compare" the walk, with each entry it meets at either base looked up in the lists (missed ones counted)
// and each view exchanged compared with the one its next binding resolves to (textures_report).
void exchange_target_memos_locked(std::uint64_t a, std::uint64_t b) {
    if (!g_images_mode) {
        bump_view_epoch();  // the id memo's entries keep no base without stage 2
        return;
    }
    const auto at = [a, b](std::uint64_t base) { return base && (base == a || base == b); };
    static const std::map<std::uint64_t, VkImageView> none;
    const auto views = [](std::uint64_t base) -> const std::map<std::uint64_t, VkImageView>& {
        const auto it = g_rt_views.find(base);
        return it == g_rt_views.end() ? none : it->second;
    };
    const auto &of_a = views(a), &of_b = views(b);
    // (The entry's view went to the other target with its image: found there, its like is this target's now.)
    const auto other = [&of_a, &of_b](VkImageView view) {
        const VkImageView v = id_views::exchanged(of_a, of_b, view);
        const VkImageView now = v ? v : id_views::exchanged(of_b, of_a, view);
        ++(now ? g_exchanged : g_exchange_forgotten);
        return now;
    };
    // What became of the entry at place `i`: kept names a target's view still, met was of either of the two.
    struct Fate {
        bool kept, met;
    };
    const auto words = [&](std::size_t i) -> Fate {
        ViewMemoEntry& e = g_view_memo[i];
        if (e.epoch != g_view_epoch || e.sf) return {false, false};
        if (!at(tsharp_base(e.w)) && !at(words_vbase(e.w))) return {true, false};
        if (const VkImageView now = other(e.view)) {
            e.view = now;
            return {true, true};
        }
        e.epoch = 0;
        return {false, true};
    };
    const auto ids = [&](std::size_t i) -> Fate {
        IdViewEntry& e = g_id_views[i];
        if (e.epoch != static_cast<std::uint32_t>(g_view_epoch) || e.sf) return {false, false};
        if (!at(e.base)) return {true, false};
        const VkImageView now = other(e.view);
        if (now) {
            e.view = now;
            if (g.bindless) e.slot = bindless_view_slot_locked(now, (e.flags & 1) != 0);
            e.check = g_forget_mode == 2;
        } else {
            e.epoch = 0;
        }
        if (cache_rw::g_readers.load(std::memory_order_relaxed)) {
            if (const IdViewPub* const was = id_view_pub(e.id)) {
                IdViewPub p = *was;
                p.epoch = 0;
                if (now && was->flags == e.flags) {
                    p.epoch = e.epoch;
                    p.view = now;
                    p.slot = e.slot;
                    p.frame = g_cp_frame.load(std::memory_order_relaxed);
                    id_views::follow_turns(p, was);
                }
                id_view_publish(p);
            }
        }
        return {now != VK_NULL_HANDLE, true};
    };
    if (g_forget_mode) {
        const auto walk = [](std::size_t places, auto&& fate, const auto& list) {
            for (std::size_t i = 0; i < places; ++i) {
                if (!fate(i).met || g_forget_mode != 2) continue;
                ++g_forget_checked;
                if (!list.listed(i)) ++g_forget_missed;
            }
        };
        walk(kViewMemoSlots, words, g_view_memo_targets);
        cache_rw::Write cw(cache_rw::kViews);
        walk(id_views::kPlaces, ids, g_id_view_targets);
        return;
    }
    g_view_memo_targets.sweep([&](std::size_t i) { return words(i).kept; });
    cache_rw::Write cw(cache_rw::kViews);  // stage 4b.1a's readers see the entries whole
    g_id_view_targets.sweep([&](std::size_t i) { return ids(i).kept; });
}
}  // namespace

// Copies left unmade (render.cpp, BBHOST_COPY_ELIDE). Two targets of one shape
// that exchange their images: their sampled views go with the images, and the
// memos' entries a T# at either base made (which name the views by the
// target they were made for) name the other image's views from here. Every
// other entry stays, which an epoch bump would empty.
void textures_swap_target_views_locked(std::uint64_t a, std::uint64_t b) {
    auto ia = g_rt_views.find(a), ib = g_rt_views.find(b);
    std::map<std::uint64_t, VkImageView> va, vb;
    if (ia != g_rt_views.end()) va.swap(ia->second);
    if (ib != g_rt_views.end()) vb.swap(ib->second);
    if (!vb.empty()) g_rt_views[a].swap(vb);
    else if (ia != g_rt_views.end()) g_rt_views.erase(ia);
    if (!va.empty()) g_rt_views[b].swap(va);
    else if ((ib = g_rt_views.find(b)) != g_rt_views.end()) g_rt_views.erase(ib);
    exchange_target_memos_locked(a, b);
}

bool live_surfaces_may_cover_locked(std::uint64_t va, std::size_t bytes, int* stale) {
    if (stale) *stale = 0;
    if (!bytes || !surface_pages(va, va + bytes)) return false;
    // Each surface over [va, end), as surfaces_may_cover_locked finds them - the ordinary ones within kLargeSurfaceSrc,
    // then the large ones - told live or stale by host/vertex_recorded.h's surfaces_cover.
    const std::uint64_t end = va + bytes;
    const std::uint64_t first = va > kLargeSurfaceSrc ? va - kLargeSurfaceSrc : 0;
    const std::uint64_t large_first = va > g_max_large_src ? va - g_max_large_src : 0;
    auto kv = g_surfaces.lower_bound(first);
    auto lk = g_large_surfaces.lower_bound(large_first);
    const auto next = [&](vtx_recorded::SurfaceOver& out) {
        const Surface* sf = nullptr;
        for (; !sf && kv != g_surfaces.end() && kv->first < end; ++kv) {
            const Surface& s = kv->second;
            if (s.total_src <= kLargeSurfaceSrc && s.total_src && s.base + s.total_src > va) sf = &s;
        }
        for (; !sf && lk != g_large_surfaces.end() && lk->first < end; ++lk) {
            if (lk->second->base + lk->second->total_src > va) sf = lk->second;
        }
        if (!sf) return false;
        out = vtx_recorded::SurfaceOver{};
        out.by_identity = by_identity(*sf);
        out.gen = sf->gx_gen;
        GxResourceInfo r;
        out.resource_live = out.by_identity && out.gen && gx_resource_at(sf->gx_memory ? sf->gx_memory : sf->base, 1, &r) && r.alive &&
                            r.gen == sf->gx_gen;
        return true;
    };
    return vtx_recorded::surfaces_cover(next, stale);
}

bool surfaces_may_cover_locked(std::uint64_t va, std::size_t bytes) {
    if (!bytes || !surface_pages(va, va + bytes)) return false;
    // The pages hold a surface: whether one overlaps these bytes themselves,
    // found as mark_surfaces_dirty_locked finds them.
    const std::uint64_t end = va + bytes;
    const std::uint64_t first = va > kLargeSurfaceSrc ? va - kLargeSurfaceSrc : 0;
    for (auto kv = g_surfaces.lower_bound(first); kv != g_surfaces.end() && kv->first < end; ++kv) {
        const Surface& sf = kv->second;
        if (sf.total_src <= kLargeSurfaceSrc && sf.total_src && sf.base + sf.total_src > va) return true;
    }
    const std::uint64_t large_first = va > g_max_large_src ? va - g_max_large_src : 0;
    for (auto kv = g_large_surfaces.lower_bound(large_first); kv != g_large_surfaces.end() && kv->first < end; ++kv) {
        if (kv->second->base + kv->second->total_src > va) return true;
    }
    return false;
}

bool surfaces_hold_gpu_content_locked(std::uint64_t va, std::size_t bytes) {
    if (!bytes || !surface_pages(va, va + bytes)) return false;
    const std::uint64_t end = va + bytes;
    const std::uint64_t first = va > kLargeSurfaceSrc ? va - kLargeSurfaceSrc : 0;
    for (auto kv = g_surfaces.lower_bound(first); kv != g_surfaces.end() && kv->first < end; ++kv) {
        const Surface& sf = kv->second;
        if (sf.total_src <= kLargeSurfaceSrc && sf.total_src && sf.base + sf.total_src > va && sf.gpu_written) return true;
    }
    const std::uint64_t large_first = va > g_max_large_src ? va - g_max_large_src : 0;
    for (auto kv = g_large_surfaces.lower_bound(large_first); kv != g_large_surfaces.end() && kv->first < end; ++kv) {
        if (kv->second->base + kv->second->total_src > va && kv->second->gpu_written) return true;
    }
    return false;
}

std::atomic<std::uint64_t> g_fill_marks_skipped{0};  // surfaces under a fill, not marked dirty (the fill wrote no memory)
std::atomic<std::uint64_t> g_marks_outside_resource{0};  // GX textures a write reached only past their resource's memory
// The census of what marks GX textures written: by source, with the first
// ones logged (surface, write range, resource range).
std::map<const char*, std::uint64_t> g_identity_marks;  // under g.mu; the sources are literals
int g_identity_marks_logged = 0;
int mark_surfaces_dirty_locked(std::uint64_t va, std::size_t bytes, bool memory_written, const char* source, bool by_gpu) {
    if (!bytes) return 0;
    shadow_written_locked(va, bytes, by_gpu);  // GPU copies and fills land here too (and the command processor's own)
    // A copy into a GX texture's memory writes that texture as a Map does: its write sequence moves (engine/gx_written.h)
    // - also for one with no image yet, whose first content is then its memory's (nodata_first_content_locked).
    if (memory_written) gx_note_memory_written(va, bytes);
    if (!surface_pages(va, va + bytes)) {
        ++g_dirty_walks_skipped;
        return 0;
    }
    ++g_dirty_walks;
    int touched = 0;
    const std::uint64_t end = va + bytes;
    // Every copy and fill lands here. A surface overlaps [va, end) if it
    // starts below `end` and no further below `va` than its own size: the
    // ordinary ones from g_surfaces within kLargeSurfaceSrc, the large ones
    // from their own map (g_large_surfaces, above).
    static std::vector<Surface*> hit;
    hit.clear();
    const std::uint64_t first = va > kLargeSurfaceSrc ? va - kLargeSurfaceSrc : 0;
    for (auto kv = g_surfaces.lower_bound(first); kv != g_surfaces.end() && kv->first < end; ++kv) {
        Surface& sf = kv->second;
        if (sf.total_src > kLargeSurfaceSrc) continue;  // taken below
        if (sf.total_src && sf.base + sf.total_src > va) hit.push_back(&sf);
    }
    const std::uint64_t large_first = va > g_max_large_src ? va - g_max_large_src : 0;
    for (auto kv = g_large_surfaces.lower_bound(large_first); kv != g_large_surfaces.end() && kv->first < end; ++kv) {
        if (kv->second->base + kv->second->total_src > va) hit.push_back(kv->second);
    }
    const std::uint64_t probe = tex_probe_base();  // BBHOST_TEX_PROBE; 0 (off) checks nothing below
    for (Surface* sp : hit) {
        Surface& sf = *sp;
        ++touched;
        if (!memory_written) {
            g_fill_marks_skipped.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        // A GX texture's content is its resource's memory: a write that lands
        // only where the surface's layout reaches past it (padding the T#
        // describes over a neighbour's memory) is the neighbour's.
        if (by_identity(sf) && sf.gx_bytes && (va >= sf.gx_memory + sf.gx_bytes || va + bytes <= sf.gx_memory)) {
            g_marks_outside_resource.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (by_identity(sf)) {
            ++g_identity_marks[source ? source : "other"];  // a literal: its pointer is the key
            if (g_identity_marks_logged++ < 24) {
                host_log("texture: census: %s over GX texture 0x%llx %ux%u vkformat %d (resource [0x%llx, +0x%llx), %s) writes [0x%llx, +0x%zx) "
                         "at flip %llu",
                         source ? source : "other", static_cast<unsigned long long>(sf.base), sf.width, sf.height, static_cast<int>(sf.format),
                         static_cast<unsigned long long>(sf.gx_memory), static_cast<unsigned long long>(sf.gx_bytes),
                         sf.gpu_written ? "shader-written" : "uploaded", static_cast<unsigned long long>(va), bytes,
                         static_cast<unsigned long long>(hle_video_flip_count()));
            }
        }
        // Only lift the throttle - the content hash still decides whether the
        // surface really changed. Forcing the upload instead made a single
        // 16 MiB copy re-upload every texture it covered, every frame.
        // A texture known by identity: the copy wrote its resource's memory (the write sequence moved above), and the
        // write is uploaded at its next bind, as a Map's is (gx_dirty) - through the GPU's untile after the copy, which
        // the upload finds still to land. Its hashes, which it no longer takes (no_identity_hash), cannot tell: one taken
        // here would see the frame before, and the movies' planes uploaded every second frame.
        if (by_identity(sf)) {
            sf.gx_dirty = true;
            sf.copied_in = true;
            g_copied_in_marks.fetch_add(1, std::memory_order_relaxed);
        }
        sf.checked_at_ms = 0;
        sf.refreshed_serial = 0;
        sf.unchanged = 0;
        sf.cp_dirty = true;
        sf.cp_dirty_serial = g.flushes;
        static_changed(sf);
        if (sf.hot < 2) sf.hot = 2;
        if (probe && sf.base == probe) {
            static std::atomic<int> logs{0};
            if (logs.fetch_add(1) < 24) {
                host_log("texture probe: 0x%llx under a GPU write to [0x%llx,+0x%zx) (gpu-written %d, flip %llu)", static_cast<unsigned long long>(sf.base),
                         static_cast<unsigned long long>(va), bytes, sf.gpu_written ? 1 : 0, static_cast<unsigned long long>(hle_video_flip_count()));
            }
        }
        if (sf.gpu_written && sf.width >= 16) {
            tex_event(sf.base, sf.total_src, "dirty 0x%llx (gpu-written %ux%u) by a write to [0x%llx,+0x%zx)", static_cast<unsigned long long>(sf.base),
                      sf.width, sf.height, static_cast<unsigned long long>(va), bytes);
        }
    }
    return touched;
}

bool describe_view_locked(VkImageView view, ViewRecord& out) {
    auto it = g_view_records.find(view);
    if (it == g_view_records.end()) return false;
    out = it->second;
    return true;
}

bool describe_sampler_locked(VkSampler sampler, VkSamplerCreateInfo& out) {
    auto it = g_sampler_records.find(sampler);
    if (it == g_sampler_records.end()) return false;
    out = it->second;
    return true;
}

void forget_view_locked(VkImageView view) { g_view_records.erase(view); }

bool host_image_by_resource_locked(std::uint64_t memory, std::uint64_t gen, HostImageRef* out) {
    if (!memory || !gen) return false;
    RtImage* r = find_render_target(memory);
    if (r && (!r->image || (static_cast<std::uint32_t>(r->gx_gen) != static_cast<std::uint32_t>(gen) && target_taken_by(*r, memory, gen) <= 0)))
        r = nullptr;
    const auto si = g_surfaces.find(memory);
    const Surface* sf = si != g_surfaces.end() && !si->second.failed && si->second.image && si->second.gx_gen == gen ? &si->second : nullptr;
    // Both the resource's: the one the GPU wrote last holds what its memory
    // would (a shader's store into the surface after the target's draws, or
    // draws after the store).
    if (r && sf && sf->gpu_written && sf->written_seq > r->written_seq) r = nullptr;
    if (r) {
        if (out) {
            *out = HostImageRef{};
            out->image = r->image;
            out->format = r->format;
            out->width = r->width;
            out->height = r->height;
            out->layers = r->layers;
            out->target = true;
            out->depth = r->depth;
            out->gpu_written = r->initialised;
        }
        return true;
    }
    if (!sf) return false;
    if (out) {
        *out = HostImageRef{};
        out->image = sf->image;
        out->format = sf->format;
        out->width = sf->width;
        out->height = sf->height;
        out->layers = sf->type == 10 ? 1 : sf->layers;
        out->levels = static_cast<std::uint32_t>(sf->levels.size());
        out->gpu_written = sf->gpu_written;
    }
    return true;
}

std::uint64_t textures_upload_count() { return g_uploads.load(); }
std::uint64_t textures_copied_in_uploads() { return g_copied_in_uploads.load(std::memory_order_relaxed); }
void textures_time_us(std::uint64_t out[5]) {
    out[0] = g_tex_image_us.load();
    out[1] = g_tex_staging_us.load();
    out[2] = g_tex_untile_us.load();
    out[3] = g_tex_record_us.load();
    out[4] = g_tex_view_us.load();
}
std::uint64_t textures_hash_count() { return g_hashes.load(); }
std::uint64_t textures_hash_us() { return g_hash_us.load(); }
std::uint64_t textures_replacements() { return g_surface_replacements.load(); }

std::string textures_census_window_locked() {
    using ull = unsigned long long;
    static WriteWatchStats last{};
    static std::uint64_t last_new[3] = {}, last_watch = 0, last_unexplained = 0, last_unreg = 0, last_check = 0, last_skipped = 0;
    const WriteWatchStats ws = write_watch_stats();
    char l1[512];
    std::snprintf(l1, sizeof(l1),
                  "resources: write watch: faults %llu (textures %llu, buffer mirrors %llu, both %llu, untagged %llu; handler %.1f ms), arms %llu "
                  "(textures %llu, mirrors %llu; mprotect %.1f ms), pages released %llu (textures %llu, mirrors %llu), remaps %llu",
                  static_cast<ull>(ws.faults - last.faults), static_cast<ull>(ws.faults_by_owner[1] - last.faults_by_owner[1]),
                  static_cast<ull>(ws.faults_by_owner[2] - last.faults_by_owner[2]), static_cast<ull>(ws.faults_by_owner[3] - last.faults_by_owner[3]),
                  static_cast<ull>(ws.faults_by_owner[0] - last.faults_by_owner[0]),
                  // converted from TSC ticks at the session's rate so far, which moves: clamped at 0
                  ws.fault_handler_ns > last.fault_handler_ns ? (ws.fault_handler_ns - last.fault_handler_ns) / 1e6 : 0.0,
                  static_cast<ull>(ws.arms - last.arms), static_cast<ull>(ws.arms_by_owner[1] - last.arms_by_owner[1]),
                  static_cast<ull>(ws.arms_by_owner[2] - last.arms_by_owner[2]), (ws.arm_ns - last.arm_ns) / 1e6,
                  static_cast<ull>([&] {
                      std::uint64_t t = 0;
                      for (int k = 0; k < 4; ++k) t += ws.released_pages_by_owner[k] - last.released_pages_by_owner[k];
                      return t;
                  }()),
                  static_cast<ull>(ws.released_pages_by_owner[1] - last.released_pages_by_owner[1]),
                  static_cast<ull>(ws.released_pages_by_owner[2] - last.released_pages_by_owner[2]), static_cast<ull>(ws.forgets - last.forgets));
    last = ws;
    std::uint64_t reg = 0, unreg = 0, gpu = 0, watched = 0;
    for (const auto& [base, sf] : g_surfaces) {
        if (!sf.image) continue;
        (sf.gx_registered ? reg : unreg) += 1;
        gpu += sf.gpu_written;
        watched += sf.watched;
    }
    const std::uint64_t now_new[3] = {g_census_new_registered.load(), g_census_new_registered_nodata.load(), g_census_new_unregistered.load()};
    const std::uint64_t watch = g_watch_uploads.load(), unexplained = g_census_unexplained.load(), unreg_up = g_census_unregistered.load();
    const std::uint64_t check = g_census_check_hashed.load(), skipped = g_census_hash_skipped.load();
    char l2[512];
    std::snprintf(l2, sizeof(l2),
                  "resources: textures: %zu surfaces (%llu on a GX resource, %llu on none; %llu shader-written, %llu watched); new on a resource %llu "
                  "(%llu without data), on none %llu; re-uploads the watch asked for %llu (%llu on a resource no GX write explains), of surfaces on "
                  "none %llu; hashes skipped %llu, check hashes %llu",
                  g_surfaces.size(), static_cast<ull>(reg), static_cast<ull>(unreg), static_cast<ull>(gpu), static_cast<ull>(watched),
                  static_cast<ull>(now_new[0] + now_new[1] - last_new[0] - last_new[1]), static_cast<ull>(now_new[1] - last_new[1]),
                  static_cast<ull>(now_new[2] - last_new[2]), static_cast<ull>(watch - last_watch), static_cast<ull>(unexplained - last_unexplained),
                  static_cast<ull>(unreg_up - last_unreg), static_cast<ull>(skipped - last_skipped), static_cast<ull>(check - last_check));
    std::memcpy(last_new, now_new, sizeof(last_new));
    last_watch = watch;
    last_unexplained = unexplained;
    last_unreg = unreg_up;
    last_check = check;
    last_skipped = skipped;
    std::string out = std::string(l1) + "\n  " + l2;
    {
        static std::uint64_t last_n[7] = {}, last_us[7] = {};
        static const char* const kName[7] = {"resource, the check", "resource, shader-written", "resource, command-processor written",
                                             "resource, not watched", "none, shader-written", "none, watched", "none, not watched"};
        std::string by;
        for (int k = 0; k < 7; ++k) {
            const std::uint64_t n = g_hash_class_n[k].load(), us = g_hash_class_us[k].load();
            if (n != last_n[k]) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%s%s %llu (%.1f ms)", by.empty() ? "" : ", ", kName[k], static_cast<ull>(n - last_n[k]),
                              (us - last_us[k]) / 1000.0);
                by += buf;
            }
            last_n[k] = n;
            last_us[k] = us;
        }
        if (!by.empty()) out += "\n  resources: surface checks that hashed, by surface: " + by;
    }
    static const bool census = [] {
        const char* e = std::getenv("BBHOST_RESOURCE_CENSUS");
        return e && e[0] == '1';
    }();
    if (census) {
        OrphanImages rt[2];
        render_orphans_locked(rt);
        OrphanImages tex[2];  // [0] shader-written, [1] the rest
        for (const auto& [base, sf] : g_surfaces) {
            if (!sf.image || sf.failed) continue;
            const std::size_t span = std::max<std::size_t>(sf.total_src, 1);
            OrphanImages& o = tex[sf.gpu_written || sf.copied_mips ? 0 : 1];
            GxResourceInfo live;
            const bool covered = gx_resource_at(sf.base, span, &live);
            if (sf.gx_gen && (!covered || live.gen != sf.gx_gen)) {
                ++o.gone;
                o.gone_bytes += sf.memory.size;
            }
            if (covered) continue;
            if (gx_resource_overlapping(sf.base, span, nullptr)) {
                ++o.partial;
                o.partial_bytes += sf.memory.size;
            } else {
                ++o.n;
                o.bytes += sf.memory.size;
                if (const int mw = gx_middleware_at(sf.base, span)) {
                    ++(mw == 1 ? o.yebis : o.scaleform);
                    (mw == 1 ? o.yebis_bytes : o.scaleform_bytes) += sf.memory.size;
                }
            }
        }
        char l3[600];
        std::snprintf(l3, sizeof(l3),
                      "resources: images on memory no live GX resource holds (+ partly holds): targets %llu (%llu MiB) + %llu (%llu MiB), "
                      "snapshots %llu (%llu MiB) + %llu (%llu MiB), shader-written textures %llu (%llu MiB) + %llu (%llu MiB), other textures "
                      "%llu (%llu MiB) + %llu (%llu MiB)",
                      static_cast<ull>(rt[0].n), static_cast<ull>(rt[0].bytes >> 20), static_cast<ull>(rt[0].partial),
                      static_cast<ull>(rt[0].partial_bytes >> 20), static_cast<ull>(rt[1].n), static_cast<ull>(rt[1].bytes >> 20),
                      static_cast<ull>(rt[1].partial), static_cast<ull>(rt[1].partial_bytes >> 20), static_cast<ull>(tex[0].n),
                      static_cast<ull>(tex[0].bytes >> 20), static_cast<ull>(tex[0].partial), static_cast<ull>(tex[0].partial_bytes >> 20),
                      static_cast<ull>(tex[1].n), static_cast<ull>(tex[1].bytes >> 20), static_cast<ull>(tex[1].partial),
                      static_cast<ull>(tex[1].partial_bytes >> 20));
        out += std::string("\n  ") + l3;
        char l4[300];
        std::snprintf(l4, sizeof(l4),
                      "resources: images whose own GX resource (generation) is gone: targets %llu (%llu MiB), snapshots %llu (%llu MiB), "
                      "shader-written textures %llu (%llu MiB), other textures %llu (%llu MiB)",
                      static_cast<ull>(rt[0].gone), static_cast<ull>(rt[0].gone_bytes >> 20), static_cast<ull>(rt[1].gone),
                      static_cast<ull>(rt[1].gone_bytes >> 20), static_cast<ull>(tex[0].gone), static_cast<ull>(tex[0].gone_bytes >> 20),
                      static_cast<ull>(tex[1].gone), static_cast<ull>(tex[1].gone_bytes >> 20));
        out += std::string("\n  ") + l4;
        char l5[480];
        std::snprintf(l5, sizeof(l5),
                      "resources: of those on memory no GX resource holds, on YEBIS's own textures and buffers / on Scaleform's textures: targets "
                      "%llu (%llu MiB) / %llu (%llu MiB), snapshots %llu (%llu MiB) / %llu (%llu MiB), shader-written textures %llu (%llu MiB) / "
                      "%llu (%llu MiB), other textures %llu (%llu MiB) / %llu (%llu MiB)",
                      static_cast<ull>(rt[0].yebis), static_cast<ull>(rt[0].yebis_bytes >> 20), static_cast<ull>(rt[0].scaleform),
                      static_cast<ull>(rt[0].scaleform_bytes >> 20), static_cast<ull>(rt[1].yebis), static_cast<ull>(rt[1].yebis_bytes >> 20),
                      static_cast<ull>(rt[1].scaleform), static_cast<ull>(rt[1].scaleform_bytes >> 20), static_cast<ull>(tex[0].yebis),
                      static_cast<ull>(tex[0].yebis_bytes >> 20), static_cast<ull>(tex[0].scaleform), static_cast<ull>(tex[0].scaleform_bytes >> 20),
                      static_cast<ull>(tex[1].yebis), static_cast<ull>(tex[1].yebis_bytes >> 20), static_cast<ull>(tex[1].scaleform),
                      static_cast<ull>(tex[1].scaleform_bytes >> 20));
        out += std::string("\n  ") + l5;
    }
    return out;
}

void textures_report() {
    if (!g_unreg_new.empty()) {
        std::string by;
        for (const auto& [key, c] : g_unreg_new) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), " %s, first by %s: %llu (%llu MiB);", key.first.c_str(), key.second.c_str(),
                          static_cast<unsigned long long>(c.n), static_cast<unsigned long long>(c.bytes >> 20));
            by += buf;
        }
        host_log("texture: census: new surfaces on no GX resource, by why and what resolved them first:%s", by.c_str());
    }
    if (g_watch_verify) {
        host_log("texture: watch verify: re-uploads the watch asked for whose memory had changed / had not: on a GX resource %llu / %llu, on none "
                 "%llu / %llu",
                 static_cast<unsigned long long>(g_watch_verify_n[1][1].load()), static_cast<unsigned long long>(g_watch_verify_n[1][0].load()),
                 static_cast<unsigned long long>(g_watch_verify_n[0][1].load()), static_cast<unsigned long long>(g_watch_verify_n[0][0].load()));
    }
    if (const std::uint64_t probe = tex_probe_base(); probe && hle_kernel_va_mapped(probe, 32)) {
        std::uint64_t head[4] = {};
        std::memcpy(head, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(probe)), sizeof(head));
        auto it = g_surfaces.find(probe);
        host_log("texture probe: 0x%llx memory now %016llx %016llx %016llx %016llx; surface %s (gpu-written %d, watched %d, uploads %u)",
                 static_cast<unsigned long long>(probe), static_cast<unsigned long long>(head[0]), static_cast<unsigned long long>(head[1]),
                 static_cast<unsigned long long>(head[2]), static_cast<unsigned long long>(head[3]), it == g_surfaces.end() ? "none" : "cached",
                 it == g_surfaces.end() ? 0 : it->second.gpu_written ? 1 : 0, it == g_surfaces.end() ? 0 : it->second.watched ? 1 : 0,
                 it == g_surfaces.end() ? 0u : it->second.uploads);
    }
    if (const std::uint64_t n = g_view_memo_hits + g_view_memo_misses) {
        host_log("texture: view memo %llu of %llu descriptor lookups (%.1f%%), %llu resolved, %llu evicted%s",
                 static_cast<unsigned long long>(g_view_memo_hits), static_cast<unsigned long long>(n),
                 100.0 * g_view_memo_hits / n, static_cast<unsigned long long>(g_view_memo_misses),
                 static_cast<unsigned long long>(g_view_memo_evictions),
                 g_view_memo_mode == 2 ? (g_view_memo_mismatch ? " - DISAGREED with the full resolve"
                                                               : " - agreed with every full resolve")
                                       : "");
    }
    if (g_forget_checked)
        host_log("texture: compare (BBHOST_TEX_FORGET=compare): %llu memo entries met at an exchange of two targets' images, "
                 "%llu of them not in the lists of targets' entries; %llu exchanged views resolved again, %llu of them another",
                 static_cast<unsigned long long>(g_forget_checked), static_cast<unsigned long long>(g_forget_missed),
                 static_cast<unsigned long long>(g_exchange_checked), static_cast<unsigned long long>(g_exchange_differed));
    host_log("texture: upload staging buffers %s", staging_pool_stats().c_str());
    if (g_untile_check) {
        host_log("texture: untile check: %llu slices compared, %llu differed", static_cast<unsigned long long>(g_untile_checked.load()),
                 static_cast<unsigned long long>(g_untile_mismatched.load()));
    }
    std::string hist;
    for (const auto& kv : g_tiling_hist) hist += " " + std::to_string(kv.first) + ":" + std::to_string(kv.second);
    host_log("texture: surfaces by tiling mode:%s", hist.c_str());
    host_log("texture: GPU writes looked for surfaces over %llu times, skipped %llu with no surface on their pages%s",
             static_cast<unsigned long long>(g_dirty_walks), static_cast<unsigned long long>(g_dirty_walks_skipped),
             g_occupancy_off ? " (page counts off: a surface past 4 TiB)" : "");
    host_log("texture: census: new surfaces on GX resources %llu (%llu created without data), on no resource %llu; "
             "re-uploads explained by a GX write %llu, by a command-processor write %llu, unexplained %llu (noticed by the write watch %llu, "
             "the sampled hash %llu, the whole-surface hash %llu), on no resource %llu, asked for by an unmap %llu",
             static_cast<unsigned long long>(g_census_new_registered.load()), static_cast<unsigned long long>(g_census_new_registered_nodata.load()),
             static_cast<unsigned long long>(g_census_new_unregistered.load()), static_cast<unsigned long long>(g_census_gx.load()),
             static_cast<unsigned long long>(g_census_cp.load()), static_cast<unsigned long long>(g_census_unexplained.load()),
             static_cast<unsigned long long>(g_census_unexplained_watch.load()), static_cast<unsigned long long>(g_census_unexplained_hash.load()),
             static_cast<unsigned long long>(g_census_unexplained_exact.load()), static_cast<unsigned long long>(g_census_unregistered.load()),
             static_cast<unsigned long long>(g_census_unmapped.load()));
    host_log("texture: upload tokens: regions copied into images %llu (%llu MiB), surfaces created for them %llu, without a surface %llu, "
             "out of range %llu, another resource's image replaced %llu",
             static_cast<unsigned long long>(g_region_uploads.load()), static_cast<unsigned long long>(g_region_bytes.load() >> 20),
             static_cast<unsigned long long>(g_region_created.load()), static_cast<unsigned long long>(g_region_no_surface.load()),
             static_cast<unsigned long long>(g_region_out_of_range.load()), static_cast<unsigned long long>(g_region_other_gen.load()));
    {
        std::lock_guard<std::mutex> lk(g_tex_updates_mu);
        host_log("texture: YEBIS updates kept for the texture made for them (host/tex_update.h): %llu kept, %llu taken as the texture was made, "
                 "%llu refused, %llu dropped for room; waiting now %zu (%zu KiB)",
                 static_cast<unsigned long long>(g_tex_updates_kept.load()), static_cast<unsigned long long>(g_tex_updates_taken.load()),
                 static_cast<unsigned long long>(g_tex_updates_refused.load()), static_cast<unsigned long long>(g_tex_updates_dropped.load()),
                 g_tex_updates.size(), g_tex_update_bytes >> 10);
    }
    {
        std::uint64_t now_reduced = 0, now_saved = 0;
        std::uint64_t by_origin[kOriginCount][2] = {};  // surfaces of each origin, and of them reduced
        for (const auto& [base, sf] : g_surfaces) {
            GxResourceInfo r;
            const std::uint8_t o = gx_resource_at(base, 1, &r) && r.origin < kOriginCount ? r.origin : 0;
            ++by_origin[o][0];
            if (sf.drop) ++by_origin[o][1];
            if (!sf.drop) continue;
            ++now_reduced;
            for (std::uint32_t l = 0; l < sf.drop; ++l) now_saved += sf.levels[l].dst_slice_bytes * sf.slices;
        }
        host_log("texture: texture quality %s: textures made reduced %llu, leaving out %llu MiB of levels; made at full size again (written by the "
                 "GPU, or the setting raised) %llu; reduced now %llu, leaving out %llu MiB; full size for good %zu",
                 g_quality_drop == 3 ? "Lowest (0.125x)" : g_quality_drop == 2 ? "Low (0.25x)" : g_quality_drop == 1 ? "Medium (0.5x)" : "High (1.0x)", static_cast<unsigned long long>(g_quality_surfaces),
                 static_cast<unsigned long long>(g_quality_saved >> 20), static_cast<unsigned long long>(g_quality_full),
                 static_cast<unsigned long long>(now_reduced), static_cast<unsigned long long>(now_saved >> 20), g_full_size.size());
        std::string by;
        for (int o = 0; o < kOriginCount; ++o) {
            char b[64];
            std::snprintf(b, sizeof(b), " %s %llu (%llu reduced)", texture_origin_name(static_cast<std::uint8_t>(o)),
                          static_cast<unsigned long long>(by_origin[o][0]), static_cast<unsigned long long>(by_origin[o][1]));
            by += b;
        }
        std::uint64_t placed = 0, packs = 0, us = 0;
        texture_origin_stats(&placed, &packs, &us);
        host_log("texture: textures by the folder they came from:%s; %llu placed (%llu TPFs looked up, %.1f ms in all)", by.c_str(),
                 static_cast<unsigned long long>(placed), static_cast<unsigned long long>(packs), us / 1000.0);
    }
    host_log("texture: copy-image tokens' sides by their resources: their own target %llu, their own surface %llu, a dead resource's target "
             "taken (made over it without data) %llu, another resource's target not used %llu, no generation %llu; binds of a view whose "
             "memory holds another resource's target: taken (made over it without data) %llu, not aliased %llu",
             static_cast<unsigned long long>(g_copy_side_by[0].load()), static_cast<unsigned long long>(g_copy_side_by[1].load()),
             static_cast<unsigned long long>(g_copy_side_by[2].load()), static_cast<unsigned long long>(g_copy_side_by[3].load()),
             static_cast<unsigned long long>(g_copy_side_by[4].load()), static_cast<unsigned long long>(g_alias_taken.load()),
             static_cast<unsigned long long>(g_alias_other_gen.load()));
    host_log("texture: copy-image tokens: copies %llu (%llu Mtexels; from a render target %llu, into one %llu), refused: no source %llu, "
             "no destination %llu, formats %llu, range %llu",
             static_cast<unsigned long long>(g_image_copies.load()), static_cast<unsigned long long>(g_image_copy_texels.load() >> 20),
             static_cast<unsigned long long>(g_image_copy_rt_src.load()), static_cast<unsigned long long>(g_image_copy_rt_dst.load()),
             static_cast<unsigned long long>(g_image_copy_no_src.load()), static_cast<unsigned long long>(g_image_copy_no_dst.load()),
             static_cast<unsigned long long>(g_image_copy_format.load()), static_cast<unsigned long long>(g_image_copy_range.load()));
    host_log("texture: render targets sampled through a smaller T# (their top-left region copied): %zu regions, %llu copies (%llu in "
             "a draw's packet); through a "
             "larger T# (the target too small, drawing clipped): %llu binds; memory a target was drawn into read as the live texture the game "
             "put there since: %llu binds; targets created over a shader-written texture of their size, its texels carried: %llu; read in a "
             "format outside the target's view list (through a copy): %llu",
             g_rt_regions.size(), static_cast<unsigned long long>(g_rt_region_copies.load()),
             static_cast<unsigned long long>(g_rt_region_packets.load()),
             static_cast<unsigned long long>(g_rt_smaller_than_tsharp.load()), static_cast<unsigned long long>(g_rt_reused_as_texture.load()),
             static_cast<unsigned long long>(g_rt_from_surface.load()), static_cast<unsigned long long>(g_rt_unlisted_reads.load()));
    host_log("texture: T#s of several levels over levels drawn as targets: %zu chains, copied at %llu binds, the copy still good at %llu; "
             "levels the binding draw itself writes (not kept) %llu, levels whose own copy was made first %llu",
             g_rt_mip_chains.size(), static_cast<unsigned long long>(g_rt_mip_chain_copies.load()),
             static_cast<unsigned long long>(g_rt_mip_chain_kept.load()), static_cast<unsigned long long>(g_rt_mip_chain_own.load()),
             static_cast<unsigned long long>(g_rt_mip_chain_unmade.load()));
    host_log("texture: uploads from memory the GPU holds newer bits for (stale reads): %llu over drawn render targets, %llu over GPU-written "
             "textures (and %llu over a writer's memory holding newer bytes - its resource gone first, or theirs apart: not counted); T#s at a "
             "shader-written level read from the GPU image instead: %zu, %llu copies",
             static_cast<unsigned long long>(g_stale_over_rt.load()), static_cast<unsigned long long>(g_stale_over_surface.load()),
             static_cast<unsigned long long>(g_stale_newer.load()),
             g_level_aliases.size(), static_cast<unsigned long long>(g_level_alias_copies.load()));
    host_log("texture: untiles on the binding thread %llu in %llu ms (the rest on the prep pool)",
             static_cast<unsigned long long>(g_tex_untile_inline.load()), static_cast<unsigned long long>(g_tex_untile_inline_us.load() / 1000));
    host_log("texture: ahead: surfaces created at their resource's creation %llu (%llu the cache already had, %llu failed, %llu left to "
             "their first bind for a GPU write still to land on them); "
             "found by their first bind %llu (%llu before their untile was done), replaced at it %llu; surfaces retired with their resource %llu "
             "(%llu MiB), kept for a live resource %llu",
             static_cast<unsigned long long>(g_ahead_surfaces.load()), static_cast<unsigned long long>(g_ahead_already.load()),
             static_cast<unsigned long long>(g_ahead_failed.load()), static_cast<unsigned long long>(g_ahead_write_pending.load()),
             static_cast<unsigned long long>(g_ahead_used.load()),
             static_cast<unsigned long long>(g_ahead_bind_before_prep.load()), static_cast<unsigned long long>(g_ahead_replaced.load()),
             static_cast<unsigned long long>(g_retired_surfaces.load()), static_cast<unsigned long long>(g_retired_bytes.load() >> 20),
             static_cast<unsigned long long>(g_retire_kept_live.load()));
    {
        using namespace ahead_defer;
        std::string at, waited;
        std::uint64_t before_use = 0;
        for (int k = 1; k < kSites; ++k) {
            before_use += g_recorded[k].load();
            char t[96];
            std::snprintf(t, sizeof t, "%s%s %llu", k > 1 ? ", " : "", kSiteName[k], static_cast<unsigned long long>(g_recorded[k].load()));
            at += t;
            if (const std::uint64_t n = g_waited[k].load()) {
                std::snprintf(t, sizeof t, "%s%s %llu (%.1f ms)", waited.empty() ? "" : ", ", kSiteName[k], static_cast<unsigned long long>(n),
                              static_cast<double>(g_wait_us[k].load()) / 1000.0);
                waited += t;
            }
        }
        host_log("texture: ahead, uploads recorded once their copy was done (BBHOST_GXVK_AHEAD_DEFER=%d%s): %llu (%llu MiB); recorded at a "
                 "submission %llu, before a use %llu (%s; %llu bindings in the submission they were made in), dropped with their surface %llu; "
                 "waited for their copy: %s; no scratch at the record %llu, failed %llu; pending at most %llu; run parts stopped at one "
                 "%llu; bindings that met one still to be recorded %llu, lost without a drop %llu",
                 g_ahead_defer, g_ahead_defer ? "" : ", off: recorded at their creation",
                 static_cast<unsigned long long>(g_deferred.load()), static_cast<unsigned long long>(g_deferred_bytes.load() >> 20),
                 static_cast<unsigned long long>(g_recorded[kAtSubmission].load()), static_cast<unsigned long long>(before_use), at.c_str(),
                 static_cast<unsigned long long>(g_bound_in_made.load()), static_cast<unsigned long long>(g_dropped.load()),
                 waited.empty() ? "none" : waited.c_str(), static_cast<unsigned long long>(g_no_scratch.load()),
                 static_cast<unsigned long long>(g_failed.load()),
                 static_cast<unsigned long long>(g_most.load()), static_cast<unsigned long long>(g_part_stops.load()),
                 static_cast<unsigned long long>(g_met_pending.load()), static_cast<unsigned long long>(g_lost.load()));
    }
    host_log("texture: made by a bind on the binding thread, none made ahead to find: %llu (%llu MiB) - %llu held back from ahead creation "
             "(%llu holds: the reserve or the caches' budget), %llu evicted or drained since they were made, %llu the rest%s; evicted over the "
             "caches' budget %llu",
             static_cast<unsigned long long>(g_bind_made), static_cast<unsigned long long>(g_bind_made_bytes >> 20),
             static_cast<unsigned long long>(g_bind_made_held), static_cast<unsigned long long>(g_ahead_held.load()),
             static_cast<unsigned long long>(g_bind_made_gone),
             static_cast<unsigned long long>(g_bind_made - g_bind_made_held - g_bind_made_gone),
             g_bind_reason_cleared ? " (the reasons' map was full and cleared: some counted with the rest)" : "",
             static_cast<unsigned long long>(g_evicted_budget));
    host_log("texture: identity: binds through a view of another generation than the surface's: surface replaced %llu, kept (the view's "
             "resource is gone) %llu, taken by the new resource it was written for %llu; made ahead over such an image instead taken %llu; uploads "
             "of a GX resource's image not write-watched %llu; checks of a shader-written one not hashed %llu",
             static_cast<unsigned long long>(g_view_other_gen.load()), static_cast<unsigned long long>(g_view_other_gen_kept.load()),
             static_cast<unsigned long long>(g_view_other_gen_adopted.load()), static_cast<unsigned long long>(g_ahead_adopted.load()),
             static_cast<unsigned long long>(g_unwatched_uploads.load()), static_cast<unsigned long long>(g_census_hash_skipped_written.load()));
    {
        std::string by;
        for (const auto& [k, n] : g_identity_marks) by += std::string(" ") + k + " " + std::to_string(n) + ";";
        host_log("texture: GX textures marked written by the command processor, by source:%s", by.empty() ? " none" : by.c_str());
    }
    host_log("texture: surfaces under a fill or an image copy not marked dirty (no memory written) %llu, GX textures a write reached only "
             "past their resource's memory %llu; GX textures the command processor wrote found whole as uploaded, in step again %llu",
             static_cast<unsigned long long>(g_fill_marks_skipped.load()), static_cast<unsigned long long>(g_marks_outside_resource.load()),
             static_cast<unsigned long long>(g_cp_dirty_settled.load()));
    host_log("texture: identity (BBHOST_RES_IDENTITY%s): surfaces retired with their generation %llu (%llu of them over memory a newer resource "
             "holds), kept for another generation %llu, kept as written after their resource died %llu, shader-written ones taken by a "
             "texture made over their memory without data %llu; made ahead over another generation's image %llu",
             res_identity_on() ? "" : "=0, off", static_cast<unsigned long long>(g_retired_by_gen.load()),
             static_cast<unsigned long long>(g_retired_by_gen_live.load()), static_cast<unsigned long long>(g_retire_kept_other_gen.load()),
             static_cast<unsigned long long>(g_retire_kept_written.load()), static_cast<unsigned long long>(g_retire_taken_next.load()),
             static_cast<unsigned long long>(g_ahead_replaced_gen.load()));
    textures_census_report();
    host_log("texture: census: hashes skipped on registered watched surfaces %llu; of the 1-in-64 check hashes %llu, %llu found a change the watch had "
             "not reported",
             static_cast<unsigned long long>(g_census_hash_skipped.load()), static_cast<unsigned long long>(g_census_check_hashed.load()),
             static_cast<unsigned long long>(g_census_check_missed.load()));
    host_log("texture: content hashes=%llu in %llu ms; %llu whole-surface, catching %llu the sampling missed; skipped %llu too big, %llu out of budget",
             static_cast<unsigned long long>(g_hashes.load()), static_cast<unsigned long long>(g_hash_us.load() / 1000),
             static_cast<unsigned long long>(g_exact_hashes.load()), static_cast<unsigned long long>(g_exact_catches.load()),
             static_cast<unsigned long long>(g_exact_too_big.load()), static_cast<unsigned long long>(g_exact_no_budget.load()));
    host_log("texture: uploads prepared off the command processor %s; waited for %llu times (%llu ms in all), %llu of them run on "
             "the waiting thread",
             g_tex_async ? "(BBHOST_TEX_ASYNC)" : "off", static_cast<unsigned long long>(g_prep_waits.load()),
             static_cast<unsigned long long>(g_prep_wait_us.load() / 1000), static_cast<unsigned long long>(g_prep_inline.load()));
    {
        using ull = unsigned long long;
        host_log("texture: detiled on the CPU (BBHOST_TEX_DETILE=%s): made ahead %llu (%llu MiB), each copied into its image once detiled; at "
                 "once %llu, waited for by the submission that copies it; %llu MiB in all, %.1f ms of detiling (made ahead %.1f ms, the longest "
                 "%.1f; at once %.1f ms, the longest %.1f), %.1f ms of it on the prep pool's threads; with a GPU write still to land on "
                 "their bytes %llu (%s): waited for at a loading screen %llu (%.1f ms in all, the longest "
                 "%.1f), in play %llu (%.1f ms, the longest %.1f); with one on their pages alone (not waited for) %llu; made to wait by "
                 "BBHOST_TEST_UPLOAD_WAIT %llu (%llu of them a carried surface's); read by the CPU "
                 "before a write and uploaded again %llu; compared with the GPU's untile of the same bytes %llu (%s), not comparable %llu",
                 detile::mode_name(detile_mode()), static_cast<ull>(g_detile_deferred.load()), static_cast<ull>(g_detile_deferred_bytes.load() >> 20),
                 static_cast<ull>(g_detile_at_once.load()), static_cast<ull>((g_detiled_bytes[0].load() + g_detiled_bytes[1].load()) >> 20),
                 (g_detile_us[0].load() + g_detile_us[1].load()) / 1000.0, g_detile_us[0].load() / 1000.0, g_detile_us_max[0].load() / 1000.0,
                 g_detile_us[1].load() / 1000.0, g_detile_us_max[1].load() / 1000.0, g_detile_on_pool_us.load() / 1000.0,
                 static_cast<ull>(g_detile_pending_gpu.load()),
                 g_tex_write_wait ? "detiled on the CPU once it landed" : "untiled by the GPU after it: BBHOST_TEX_WRITE_WAIT=0",
                 static_cast<ull>(g_detile_waited[1].load()), g_detile_wait_us[1].load() / 1000.0, g_detile_wait_us_max[1].load() / 1000.0,
                 static_cast<ull>(g_detile_waited[0].load()), g_detile_wait_us[0].load() / 1000.0, g_detile_wait_us_max[0].load() / 1000.0,
                 static_cast<ull>(g_detile_page_only.load()), static_cast<ull>(g_test_upload_waits.load()),
                 static_cast<ull>(g_test_upload_waits_carried.load()),
                 static_cast<ull>(g_detile_read_early.load()), static_cast<ull>(g_detile_compared.load()), untile_gpu_report().c_str(),
                 static_cast<ull>(g_detile_not_compared.load()));
        std::uint64_t cp_textures = 0, cp_writes = 0;
        gx_memory_written_counts(&cp_textures, &cp_writes);
        host_log("texture: hashes taken at uploads: of textures known by identity %llu, of the rest %llu (BBHOST_TEX_IDENTITY_HASH%s); refreshes "
                 "of an identity texture with no hashes skipped %llu; copies into a GX texture's memory %llu (%llu textures written, %llu "
                 "of them with an image then, uploaded at their next bind: %llu uploads), uploaded again with no hash to compare %llu",
                 static_cast<ull>(g_upload_hashed[1].load()), static_cast<ull>(g_upload_hashed[0].load()), g_identity_hash ? "=1: taken, with the "
                 "1-in-64 check" : " unset: none", static_cast<ull>(g_census_hash_skipped_identity.load()), static_cast<ull>(cp_writes),
                 static_cast<ull>(cp_textures), static_cast<ull>(g_copied_in_marks.load()), static_cast<ull>(g_copied_in_uploads.load()),
                 static_cast<ull>(g_unhashed_cp_uploads.load()));
    }
    {
        using ull = unsigned long long;
        auto n = [](int k) { return static_cast<ull>(g_nodata_n[k].load()); };
        host_log("texture: made without data (BBHOST_TEX_NODATA=%s): new surfaces %llu - written since (a Map or a copy), uploaded %llu; "
                 "seeded from a target drawn there %llu; made with their resource's pending fill's colour %llu; images cleared to zero "
                 "instead of uploaded %llu, zeros copied in (compressed) %llu; over a drawn target's memory %llu%s",
                 g_nodata == kNodataSkip ? "skip" : g_nodata == kNodataUpload ? "upload" : "census", n(0), n(1), n(2), n(10), n(3), n(4), n(5),
                 g_nodata == kNodataCensus ? "" : " (census: BBHOST_TEX_NODATA=census)");
        if (g_nodata == kNodataCensus) {
            host_log("texture: census: made without data, at the first upload: memory as made %llu, written through GX's Map since %llu, written with "
                     "no GX call %llu, not hashed as made %llu; their later CPU writes no GX call explains are in the re-uploads' census (the "
                     "write watch)",
                     n(6), n(1), n(8), n(9));
        }
        host_log("texture: names kept: %llu distinct TPF entries", static_cast<ull>(texture_names_kept()));
        host_log("texture: census: new surfaces in a 2D thin tiling: made with data %llu (%llu over more than one macro tile), without %llu "
                 "(%llu), not a GX texture's %llu (%llu)",
                 static_cast<ull>(g_2d_new[0].load()), static_cast<ull>(g_2d_multi[0].load()), static_cast<ull>(g_2d_new[1].load()),
                 static_cast<ull>(g_2d_multi[1].load()), static_cast<ull>(g_2d_new[2].load()), static_cast<ull>(g_2d_multi[2].load()));
        if (const std::string mods = texture_mods::report(); !mods.empty()) {
            host_log("%s", mods.c_str());
            host_log("texture mods: %llu images made from files, %llu files not used for their texture (logged by name), %llu dropped back to "
                     "the game's; their levels read %llu times (%llu MiB, %llu ms on the prep pool); textures made at their bind instead of "
                     "ahead while the files made ahead held 512 MiB of staging %llu (%llu MiB held at the most)",
                     static_cast<ull>(g_repl_made.load()), static_cast<ull>(g_repl_refused.load()), static_cast<ull>(g_repl_dropped.load()),
                     static_cast<ull>(g_repl_reads.load()), static_cast<ull>(g_repl_read_bytes.load() >> 20),
                     static_cast<ull>(g_repl_read_us.load() / 1000), static_cast<ull>(g_repl_ahead_held.load()),
                     static_cast<ull>(g_repl_ahead_held_most.load() >> 20));
        }
        if (!g_tex_dump_dir.empty()) {
            host_log("texture: dump (BBHOST_TEX_DUMP=%s): %llu DDS files (%llu MiB), %llu failed%s", g_tex_dump_dir.c_str(),
                     static_cast<ull>(g_tex_dump_files.load()), static_cast<ull>(g_tex_dump_bytes.load() >> 20), static_cast<ull>(g_tex_dump_failed.load()),
                     detile_on_cpu() ? "" : " - none: the dump writes what the CPU detiles, and the GPU untiles (BBHOST_TEX_DETILE=cpu)");
        }
    }
    if (gpu_untile_level() || g_gpu_untiled.load()) {
        host_log("texture: untiled on the GPU (%s): %llu uploads (%llu MiB), %llu left to the CPU, %llu (%llu MiB) "
                 "through device-local scratch (BBHOST_UNTILE_VRAM); %s",
                 detile_on_cpu() ? "in the CPU's mode, sources with a GPU write still to land" : gpu_untile_level() == 2 ? "BBHOST_GPU_UNTILE=2" : "BBHOST_GPU_UNTILE=1",
                 static_cast<unsigned long long>(g_gpu_untiled.load()), static_cast<unsigned long long>(g_gpu_untiled_bytes.load() >> 20),
                 static_cast<unsigned long long>(g_gpu_untile_declined.load()), static_cast<unsigned long long>(g_untiled_vram.load()),
                 static_cast<unsigned long long>(g_untiled_vram_bytes.load() >> 20), untile_gpu_report().c_str());
    }
    if (!imports_whole()) {
        host_log("texture: window imports: tiled sources copied through upload staging, but %llu with a GPU write still to land on "
                 "them read through their import",
                 static_cast<unsigned long long>(g_staged_src_pending.load()));
    }
    {
        // Who takes the faults still in the ring (the last 16384), as Binary
        // Ninja shows them: writer < its caller.
        std::uint64_t pcs[10], callers[10];
        std::uint32_t counts[10];
        const int n = write_watch_fault_writers(pcs, callers, counts, 10);
        std::string top;
        for (int i = 0; i < n; ++i) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), " 0x%llx<0x%llx x%u;", static_cast<unsigned long long>(pcs[i] ? gx_guest_to_bn(pcs[i]) : 0),
                          static_cast<unsigned long long>(callers[i] ? gx_guest_to_bn(callers[i]) : 0), counts[i]);
            top += buf;
        }
        if (n) host_log("texture: write watch: the writers behind the last faults:%s", top.c_str());
    }
    const WriteWatchStats ws = write_watch_stats();
    host_log("texture: write watch by owner: faults textures %llu, buffer mirrors %llu, both %llu, untagged %llu (handler %llu ms); arms textures %llu, "
             "mirrors %llu (mprotect %llu ms); pages released textures %llu, mirrors %llu, untagged %llu",
             static_cast<unsigned long long>(ws.faults_by_owner[1]), static_cast<unsigned long long>(ws.faults_by_owner[2]),
             static_cast<unsigned long long>(ws.faults_by_owner[3]), static_cast<unsigned long long>(ws.faults_by_owner[0]),
             static_cast<unsigned long long>(ws.fault_handler_ns / 1000000), static_cast<unsigned long long>(ws.arms_by_owner[1]),
             static_cast<unsigned long long>(ws.arms_by_owner[2]), static_cast<unsigned long long>(ws.arm_ns / 1000000),
             static_cast<unsigned long long>(ws.released_pages_by_owner[1]), static_cast<unsigned long long>(ws.released_pages_by_owner[2]),
             static_cast<unsigned long long>(ws.released_pages_by_owner[0]));
    host_log("texture: write watch: %llu arms, %llu write faults (%llu pages more released ahead of them), %llu reads released, %llu remaps, %llu refused; "
             "%llu uploads on a watched write (%llu ms sooner in all than the hashes would have looked), %llu caught "
             "by the hashes instead, %llu paused",
             static_cast<unsigned long long>(ws.arms), static_cast<unsigned long long>(ws.faults),
             static_cast<unsigned long long>(ws.ahead_pages), static_cast<unsigned long long>(ws.releases), static_cast<unsigned long long>(ws.forgets),
             static_cast<unsigned long long>(ws.refused), static_cast<unsigned long long>(g_watch_uploads.load()),
             static_cast<unsigned long long>(g_watch_sooner_ms.load()),
             static_cast<unsigned long long>(g_watch_missed.load()), static_cast<unsigned long long>(g_watch_paused.load()));
    host_log("texture: uploads=%llu (%llu KiB) unsupported=%llu samplers=%zu", static_cast<unsigned long long>(g_uploads.load()),
             static_cast<unsigned long long>(g_upload_bytes.load() / 1024), static_cast<unsigned long long>(g_unsupported.load()),
             g_samplers.size());
}

}  // namespace gpu
