// Settled homes (host/gxvk_homes.h, BBHOST_GXVK_HOMES_FLUSH=cpu): a copy-back
// into a constant buffer's home in host memory put in place by the CPU, not by
// a GPU copy - the part of it that needs no GPU (tests/gxvk_homes_test.cpp).
//
// Where the homes lie in host memory on an integrated GPU, the GPU reads the
// same memory the CPU writes: a GPU copy of a copy-back's capture into its
// home - a transfer batch, a barrier and a copy for each of the ~150
// copy-backs a flip on a Steam Deck - moves bytes the CPU could have put there.
// Here the copy-back sets the home's slot to its capture (the copy-back's
// bytes, captured at the GX resolve into a ring of host memory: host/
// cb_capture.h): every binding from then on - by handle or by address - binds
// the capture, as a binding of a home with a GPU copy pending binds that copy's
// source. The home's own bytes stay as they were for the work recorded before
// the copy-back, and once every submission that bound them has completed, the
// command processor copies the newest capture into the home (a memcpy of about
// 1 KiB) at the retire of the last of them, and the slot is cleared: the
// bindings after it take the home again. Nothing is recorded for it.
//
// Exact: a home's bytes are written only by its fill (before its first
// binding), by GPU copies recorded in stream order (a copy the captures missed,
// a copy across a capture's end), and by a settle; a settle comes after every
// submission that bound the home's own bytes (`read`) and every one whose GPU
// copies write it (`gpu`) has completed, and while the slot is set nothing binds
// the home's own bytes - a binding past the capture's bytes, a copy back to
// guest memory or a copy the captures missed puts the capture in place on the
// GPU first, in stream order (unsettle: the slot cleared, its copy pending as
// before). A capture stays where it is while its slot is set: a capture's ring
// piece is written again only once every token in it was walked and the newest
// submission that read one of its captures has completed (cb_capture::bound);
// the slot's own copy-back stamps the piece with the submission under way, the
// settle happens at a retire no later than that submission's, before its
// completion is published to the GX threads that reuse pieces, and every
// binding of the capture stamps the piece too.
//
// The command processor's (under the renderer's lock); a run part's binding by
// handle (BBHOST_RUN_COMMIT, while the command processor holds the lock at its
// fork) stamps `read` beside the others, atomically. Hosted code only, never a
// decomp leaf.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

namespace gxvk_homes {

constexpr std::uint32_t kNoCapture = 0xffffffffu;  // (cb_capture::kNone)

// A home's settle state.
struct Settle {
    std::uint32_t at = kNoCapture;     // the newest copy-back's capture not settled yet (its place in the ring)
    std::uint32_t piece = kNoCapture;  // ... its ring piece (lap << 16 | index)
    std::uint32_t bytes = 0;           // ... its bytes, from the home's start
    std::atomic<std::uint64_t> read{0};  // the newest submission (+1) that bound the home's own bytes
    std::uint64_t gpu = 0;               // the newest submission (+1) whose GPU copies write the home
    bool listed = false;                 // on the settle list

    bool settling() const { return at != kNoCapture; }
    // A binding of the home's own bytes in submission `serial`.
    void stamp_read(std::uint64_t serial) {
        std::uint64_t r = read.load(std::memory_order_relaxed);
        while (r < serial + 1 && !read.compare_exchange_weak(r, serial + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }
    }
    // GPU copies into the home recorded in submission `serial`.
    void stamp_gpu(std::uint64_t serial) {
        if (gpu < serial + 1) gpu = serial + 1;
    }
    // Whether the capture may go into the home now that `completed` submissions have completed: nothing in flight
    // reads the home's own bytes or writes them.
    bool ready(std::uint64_t completed) const {
        return settling() && read.load(std::memory_order_acquire) <= completed && gpu <= completed;
    }
    void set(std::uint32_t capture_at, std::uint32_t capture_piece, std::uint32_t capture_bytes) {
        at = capture_at;
        piece = capture_piece;
        bytes = capture_bytes;
    }
    void clear() {
        at = kNoCapture;
        piece = kNoCapture;
        bytes = 0;
    }
    void reset() {  // (a home made again at the index: `listed` stays the list's, which drops or keeps the index itself)
        clear();
        read.store(0, std::memory_order_relaxed);
        gpu = 0;
    }
};

// Where a binding of [off, off + bytes) of a home goes (off from the home's start): its own bytes, its capture (inside
// the capture's bytes), or past the capture's bytes (the capture put in place on the GPU first, then the home).
enum class SettleBind { kHome, kCapture, kPast };
inline SettleBind settle_bind(const Settle& s, std::uint64_t off, std::uint64_t bytes) {
    if (!s.settling()) return SettleBind::kHome;
    return off < s.bytes && bytes <= s.bytes - off ? SettleBind::kCapture : SettleBind::kPast;
}

// Whether a copy-back of [off, off + bytes) of a home `home_bytes` long may be settled: the whole of it (a copy-back
// writes its buffer whole; a part of one goes on the GPU as before, after the slot's own capture).
inline bool settle_takes(std::uint64_t off, std::uint64_t bytes, std::uint64_t home_bytes) { return off == 0 && bytes == home_bytes; }

// The homes with a capture to settle, by index. retire(): at a submission's retire (`completed` the submissions
// completed with it, before that is published), each listed home `get(index)` names that is ready has its capture
// copied in by `settle(index, settle_state)` and its slot cleared; homes no longer settling (put in place on the GPU,
// taken back) leave the list. Returns how many were settled.
class SettleList {
public:
    void add(std::uint32_t index, Settle& s) {
        if (s.listed) return;
        s.listed = true;
        list_.push_back(index);
    }
    template <class Get, class Fn>
    std::size_t retire(std::uint64_t completed, Get get, Fn settle) {
        std::size_t keep = 0, settled = 0;
        for (std::size_t i = 0; i < list_.size(); ++i) {
            const std::uint32_t index = list_[i];
            Settle* s = get(index);
            if (!s) continue;
            if (s->ready(completed)) {
                settle(index, *s);
                s->clear();
                ++settled;
            }
            if (s->settling()) {
                list_[keep++] = index;
            } else {
                s->listed = false;
            }
        }
        list_.resize(keep);
        return settled;
    }
    std::size_t size() const { return list_.size(); }
    bool empty() const { return list_.empty(); }

private:
    std::vector<std::uint32_t> list_;
};

}  // namespace gxvk_homes
