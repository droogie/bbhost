// Vertex and index data copied once, as recorded (BBHOST_VERTEX_RECORDED).
//
// GX's vertex and index data that changes lives in two places: the renamed
// copies of its upload heap (a dynamic buffer's Map discard, the ring of the
// user-primitive draws: written by the game on the CPU before the GX call that
// records the draw, and handed out again only behind a label that follows the
// draw's work) and a dynamic buffer's own memory, which GX's map resolves copy
// a renamed copy back into in command order. Before this the renderer read
// both where they lay - host memory across the bus on a discrete GPU - or
// mirrored their 64 KiB pages into video memory behind a write watch, staged
// them per draw, and made copy versions for the copy-backs.
//
// Here the bytes a draw reads of such a record or index range are copied once,
// where the draw is recorded, into the vertex stream (the snapshot ring the
// rewritten vertex data already used): by the command processor for a draw in
// order, by the draw pool for a committed one (its arena; only the heap's: a
// dynamic buffer's own memory depends on copy-backs in stream order, which only
// the command processor has). A copy-back into a dynamic buffer bound only as
// vertex or index data is made by the command processor as it walks the copy
// token - the source's bytes into the buffer's memory, in stream order - so no
// copy version, staging copy or GPU copy is made for it, and the copies of the
// draws after it read those bytes. That write comes earlier than the GPU's
// copy would have: every reader of such a buffer copies its bytes as it
// records, so none reads it in place later; and the CPU reaches a dynamic
// buffer's own memory only through a Map that waits for the GPU
// (BBHOST_COPYBACK_WATCH=1 checks it: host/access_watch.h).
//
// BBHOST_VERTEX_RECORDED=1 on, =0 the old path, =compare the old path with
// each copy this would make checked against the bytes the old path gives the
// draw. Unset: on, on every device - a graphics card, one short of memory and
// an integrated GPU alike (on a Steam Deck, where a copy saves no bus, the frame
// rate stayed within the old path's range at three places).
//
// Pure (no Vulkan, no globals): tests/vertex_recorded_test.cpp drives the
// decisions and the two ledgers with the mistakes they could make.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#ifdef VERTEX_RECORDED_MUTANTS
extern int g_vertex_recorded_mutant;
#define VTX_REC_MUTANT(n) (g_vertex_recorded_mutant == (n))
#else
#define VTX_REC_MUTANT(n) false
#endif

namespace vtx_recorded {

// GxDrawObjects::ib_kind: the index buffer's range at the call.
enum : std::uint8_t { kIbRenamed = 1, kIbDynamic = 2 };

enum class Mode : std::uint8_t { kOff, kOn, kCompare };

// BBHOST_VERTEX_RECORDED's answer: on unless set otherwise, whatever the device.
inline Mode decide(const char* env) {
    if (env && *env) {
        if (std::strcmp(env, "compare") == 0) return Mode::kCompare;
        return env[0] == '0' ? Mode::kOff : Mode::kOn;
    }
    if (VTX_REC_MUTANT(1)) return Mode::kOff;
    return Mode::kOn;
}

// What holds a record's or index range's bytes, for the copy and its counts.
enum Class : int { kClassHeap, kClassDynamic, kClasses };

// D3D11's usage and bind flags (GX keeps them in a buffer's holder).
constexpr std::uint8_t kUsageDynamic = 2;
constexpr std::uint8_t kBindVertex = 0x1, kBindIndex = 0x2;

// A copy-back (GX's map resolve: a renamed copy into its buffer's own memory)
// as the command processor walks its token.
struct CopyBack {
    bool on = false;              // BBHOST_VERTEX_RECORDED=1 (compare and off keep the old path's copy)
    bool buffer = false;          // a live GX buffer holds [dst, dst + bytes) whole
    std::uint8_t usage = 0;       // its usage
    std::uint8_t bind = 0;        // its bind flags
    bool overlap = false;         // the source and destination share bytes
    bool unmapped = false;        // either is not mapped memory
    bool gpu_write = false;       // a GPU write over the destination is still to land
    bool gpu_read = false;        // a GPU read of the destination in place is still to run (an earlier fallback)
    bool version = false;         // a copy version over the destination is still to be put in place (an earlier fallback's)
    bool covered = false;         // a texture surface, render target or twin covers the destination
    bool touched = false;         // the CPU reached this buffer while an earlier copy-back's write was early (access watch)
};
enum CopyBackWhy : int {
    kCbApply,       // made by the command processor, now
    kCbOff,         // the switch: the old path
    kCbNoBuffer,    // no live GX buffer holds the destination whole
    kCbNotDynamic,  // the buffer is not dynamic
    kCbOtherBinds,  // it is bound as more than vertex and index data (a constant buffer, a shader's resource, ...)
    kCbOverlap,     // source and destination overlap
    kCbUnmapped,    // not mapped memory
    kCbGpuWrite,    // a GPU write over it still to land
    kCbGpuRead,     // a GPU read of it in place still to run
    kCbCovered,     // a texture, target or twin over it
    kCbTouched,     // the CPU reached it while an earlier copy-back's write was early
    kCbVersion,     // an earlier copy-back's copy version over it still to be put in place
    kCbWhys
};
inline const char* copyback_why_name(int why) {
    static const char* const kName[kCbWhys] = {"made by the command processor", "switched off", "no live GX buffer holds it",
                                               "not a dynamic buffer", "bound as more than vertex and index data",
                                               "its source overlaps it", "not mapped", "a GPU write over it still to land",
                                               "a GPU read of it in place still to run", "a texture, target or twin over it",
                                               "the CPU reached the buffer in an earlier one's window",
                                               "an earlier one's copy version over it still to be put in place"};
    return why >= 0 && why < kCbWhys ? kName[why] : "?";
}
// Whether the command processor makes the copy-back itself (kCbApply), else
// why the old path keeps it (a copy version or a GPU copy, as before).
inline int copyback_decide(const CopyBack& c) {
    if (!c.on) return kCbOff;
    if (!c.buffer && !VTX_REC_MUTANT(2)) return kCbNoBuffer;
    if (c.usage != kUsageDynamic && !VTX_REC_MUTANT(3)) return kCbNotDynamic;
    if (((c.bind & ~(kBindVertex | kBindIndex)) || !(c.bind & (kBindVertex | kBindIndex))) && !VTX_REC_MUTANT(4)) return kCbOtherBinds;
    if (c.overlap && !VTX_REC_MUTANT(5)) return kCbOverlap;
    if (c.unmapped) return kCbUnmapped;
    if (c.gpu_write && !VTX_REC_MUTANT(6)) return kCbGpuWrite;
    // A copy version is a GPU write the stream has not made yet: put in place at its flush, it would write its older bytes
    // over this one's. The copy-back takes the old path, a copy version after it, in order.
    if (c.version && !VTX_REC_MUTANT(12)) return kCbVersion;
    if (c.gpu_read && !VTX_REC_MUTANT(7)) return kCbGpuRead;
    if (c.covered) return kCbCovered;
    if (c.touched && !VTX_REC_MUTANT(8)) return kCbTouched;
    return kCbApply;
}

// A texture surface over a copy-back's destination, for its 'covered' test (copyback_recorded_locked, through
// live_surfaces_may_cover_locked). One known by its GX resource whose resource is no longer the live one at its memory
// - the texture destroyed, its memory reused for the buffer, its surface not retired yet - holds nothing of the
// buffer's and does not cover it: such a surface over two dynamic buffers sent their first copy-backs after a load to
// the GPU, and each one after them waited on the one before. Any other surface covers it.
struct SurfaceOver {
    bool by_identity = false;    // known by its GX resource, of generation `gen` (0: none to ask)
    std::uint64_t gen = 0;
    bool resource_live = false;  // the GX resource alive at its memory now is of that generation
};
inline bool surface_over_live(const SurfaceOver& s) {
    return (!s.by_identity && !VTX_REC_MUTANT(17)) || !s.gen || s.resource_live || VTX_REC_MUTANT(15);
}
// The surfaces over the range in the order met (`next` fills each, false past the last): covered at the first live
// one; the stale ones met before it counted in `stale` - all of them where none is live.
template <class Next>
bool surfaces_cover(Next&& next, int* stale) {
    SurfaceOver s;
    while (next(s)) {
        if (surface_over_live(s)) return true;
        if (stale) ++*stale;
        if (VTX_REC_MUTANT(16)) return false;
    }
    return false;
}

// A dynamic buffer's range a draw reads, copied as the draw records (shadow_copy_recorded_locked) or filled into the
// draw pool's arena at a commit's splice (list_fills_ok_locked): its memory holds what the stream has there at this
// draw unless a GPU write over it is still to land, or a copy version over it - a copy-back the old path kept - is still
// to be put in place (its bytes are the version's until its flush: the old path binds the version). kDynOk, or why the
// range is left to the old path.
enum DynWhy : int { kDynOk, kDynUnmapped, kDynGpuWrite, kDynVersion, kDynTwin, kDynWhys };
struct DynRange {
    bool mapped = true;     // the range is mapped memory
    bool gpu_write = false;  // a GPU write over it still to land
    bool version = false;    // a copy version over it still to be put in place
    bool twin = false;       // a GX buffer's device-local twin covers it
};
inline int dynamic_copy_decide(const DynRange& r) {
    if (!r.mapped) return kDynUnmapped;
    if (r.gpu_write) return kDynGpuWrite;
    if (r.version && !VTX_REC_MUTANT(13)) return kDynVersion;
    if (r.twin) return kDynTwin;
    return kDynOk;
}
// The pool's fill of the same (its twins are not asked: the arena holds the copy, never the buffer).
inline int dynamic_fill_decide(const DynRange& r) {
    if (!r.mapped) return kDynUnmapped;
    if (r.gpu_write) return kDynGpuWrite;
    if (r.version && !VTX_REC_MUTANT(14)) return kDynVersion;
    return kDynOk;
}

// What a noted in-place read of a dynamic buffer is (recorded_read_in_place_locked), for its counts: a record or index
// range whose copy fell to the old path, a record shorter than its element, a vertex table the game wrote (its records
// name no GX buffer), a vertex shader or tessellation pass that fetches its records itself, an indirect draw's indices
// (their count not known here), a copy token's source read in place by the GPU.
enum InPlaceWhy : int { kInPlaceFell, kInPlaceShort, kInPlaceTable, kInPlaceSelfFetch, kInPlaceIndirect, kInPlaceCopySource, kInPlaceWhys };
inline const char* in_place_why_name(int why) {
    static const char* const kName[kInPlaceWhys] = {"a copy fell to the old path", "a record shorter than its element",
                                                    "a vertex table the game wrote", "a vertex shader fetching its records",
                                                    "an indirect draw's indices", "a copy token's source"};
    return why >= 0 && why < kInPlaceWhys ? kName[why] : "?";
}

// The GPU reads of a dynamic buffer's memory in place that are still to run:
// a draw whose copy could not be made (too long, the ring full) reads the
// buffer where it lies, so a copy-back into those bytes must wait for the GPU
// (the old path's copy) until that draw's submission has completed.
class ReadLedger {
public:
    // A read of [lo, hi) recorded into submission `serial`.
    void note(std::uint64_t lo, std::uint64_t hi, std::uint64_t serial) {
        if (lo >= hi) return;
        for (Read& r : reads_) {
            if (r.serial == serial && lo <= r.hi && r.lo <= hi) {  // the same submission's, touching: one
                r.lo = std::min(r.lo, lo);
                r.hi = std::max(r.hi, hi);
                return;
            }
        }
        reads_.push_back({lo, hi, serial});
    }
    // Whether a read over [lo, hi) is still to run, `completed` submissions having run.
    bool pending(std::uint64_t lo, std::uint64_t hi, std::uint64_t completed) const {
        for (const Read& r : reads_) {
            const bool still = VTX_REC_MUTANT(9) ? r.serial > completed : r.serial >= completed;
            const bool meets = VTX_REC_MUTANT(10) ? lo < r.hi && r.lo + 1 < hi : lo < r.hi && r.lo < hi;
            if (still && meets) return true;
        }
        return false;
    }
    // Every read of the first `completed` submissions has run.
    void retire(std::uint64_t completed) {
        reads_.erase(std::remove_if(reads_.begin(), reads_.end(), [&](const Read& r) { return r.serial < completed; }), reads_.end());
    }
    std::size_t size() const { return reads_.size(); }

private:
    struct Read {
        std::uint64_t lo, hi, serial;
    };
    std::vector<Read> reads_;
};

// BBHOST_VERTEX_RECORDED=compare: the bytes the copy-backs the command
// processor would have made put in dynamic buffers' memory, kept on the side
// (the old path's GPU copies still write the memory itself): the model each
// copy is computed from. A range the CPU writes in place (a Map handing out the
// buffer's own memory) or a buffer gone is forgotten: its memory is the model
// again.
class ShadowStore {
public:
    void apply(std::uint64_t dst, const void* src, std::uint64_t bytes) {
        if (!bytes) return;
        forget(dst, dst + bytes);
        Piece& p = pieces_[dst];
        p.hi = dst + bytes;
        p.bytes.assign(static_cast<const std::uint8_t*>(src), static_cast<const std::uint8_t*>(src) + bytes);
    }
    void forget(std::uint64_t lo, std::uint64_t hi) {
        if (lo >= hi || pieces_.empty()) return;
        auto it = pieces_.upper_bound(lo);
        if (it != pieces_.begin()) --it;
        while (it != pieces_.end() && it->first < hi) {
            const std::uint64_t plo = it->first, phi = it->second.hi;
            if (phi <= lo) {
                ++it;
                continue;
            }
            Piece old = std::move(it->second);
            it = pieces_.erase(it);
            if (plo < lo && !VTX_REC_MUTANT(11)) {  // the part below the cut stays
                Piece left;
                left.hi = lo;
                left.bytes.assign(old.bytes.begin(), old.bytes.begin() + static_cast<std::ptrdiff_t>(lo - plo));
                pieces_.emplace(plo, std::move(left));
            }
            if (phi > hi) {  // the part above it too
                Piece right;
                right.hi = phi;
                right.bytes.assign(old.bytes.begin() + static_cast<std::ptrdiff_t>(hi - plo), old.bytes.end());
                it = pieces_.emplace(hi, std::move(right)).first;
                ++it;
            }
        }
    }
    // `out` holds [va, va + bytes) of guest memory: the shadow's bytes over it.
    // Whether any were.
    bool overlay(std::uint64_t va, std::uint64_t bytes, std::uint8_t* out) const {
        if (!bytes || pieces_.empty()) return false;
        bool any = false;
        auto it = pieces_.upper_bound(va);
        if (it != pieces_.begin()) --it;
        for (; it != pieces_.end() && it->first < va + bytes; ++it) {
            const std::uint64_t lo = std::max(va, it->first), hi = std::min(va + bytes, it->second.hi);
            if (lo >= hi) continue;
            std::memcpy(out + (lo - va), it->second.bytes.data() + (lo - it->first), hi - lo);
            any = true;
        }
        return any;
    }
    std::size_t pieces() const { return pieces_.size(); }
    std::uint64_t bytes() const {
        std::uint64_t n = 0;
        for (const auto& [lo, p] : pieces_) n += p.hi - lo;
        return n;
    }

private:
    struct Piece {
        std::uint64_t hi = 0;
        std::vector<std::uint8_t> bytes;
    };
    std::map<std::uint64_t, Piece> pieces_;  // disjoint, by their first byte
};

}  // namespace vtx_recorded
