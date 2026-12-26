#pragma once

// The scene's copy, and who reads it (part of BBHOST_UNREAD_MAPS,
// engine/unread_maps.h).
//
// Each view the scene renderer copies the picture as it stands, whole, into a
// texture of its own (+0x1060), for what bends the view of what lies behind
// it: once ahead of the water while some is in view, and in every view ahead
// of the effects that distort the air. Most views hold neither, and nobody
// reads the copy.
//
// A view's items are recorded on several threads, and the view waits for all of
// them (sub_26b0c70's call of sub_12c6f80); what they recorded is played at the
// frame's end. So by the time the copy's turn comes the recording knows whether
// a draw of its view takes the texture, and one no draw takes is not made: the
// texture keeps an older picture, for nobody.
//
// The thread that runs a view says when it begins and when all of it is
// recorded; the threads that record it tell of each draw that takes the
// texture; the command processor asks at the copy's turn (hle/gx_trace.cpp).
// Whatever does not fit that - a copy or a read outside a view, a view not
// recorded to its end by the copy's turn - has the copy made.
// BBHOST_UNREAD_MAPS=compare makes every copy, and counts each draw that reads
// one that would have been left out (the exit report: none does).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace scene_copy {

// One renderer's views, by their number from 1.
class Views {
public:
    std::uint64_t begin() { return view_.fetch_add(1, std::memory_order_relaxed) + 1; }
    std::uint64_t view() const { return view_.load(std::memory_order_relaxed); }
    // A draw being recorded takes the texture.
    void read() {
        const std::uint64_t n = view();
        std::atomic<std::uint64_t>& r = read_[n % kKept];
        if (r.load(std::memory_order_relaxed) != n) r.store(n, std::memory_order_relaxed);
    }
    bool taken() const {
        const std::uint64_t n = view();
        return read_[n % kKept].load(std::memory_order_relaxed) >= n;
    }
    // The view's draws are recorded.
    void recorded() { recorded_.store(view(), std::memory_order_release); }
    // View `n`'s copy at its turn: read by a draw of it, read by none, or not
    // known yet. (A later view's mark in the place of its own counts as read.)
    enum Why : int { kUnread, kRead, kRecording };
    Why why(std::uint64_t n) const {
        if (recorded_.load(std::memory_order_acquire) < n) return kRecording;
        return read_[n % kKept].load(std::memory_order_relaxed) >= n ? kRead : kUnread;
    }

private:
    static constexpr std::size_t kKept = 64;  // far more views than are ever between the recording and the playing
    std::atomic<std::uint64_t> view_{0}, recorded_{0};
    std::atomic<std::uint64_t> read_[kKept]{};
};

// The switch, BBHOST_UNREAD_MAPS as engine/unread_maps.h reads it (a test sets it).
extern int g_mode;

// ---- The thread that runs a view --------------------------------------------------
// The items of a view of `renderer` begin to be recorded: its copy's texture
// looked up. Null: a view of something else, whose reads are nobody's.
void begin(const std::uint8_t* renderer);
// All of them are recorded.
void recorded();

// ---- The recording threads ---------------------------------------------------------
// The copies' textures by the first word of their descriptors (the memory's
// address >> 8), hashed: a word without its bit is none of them.
extern std::atomic<std::uint64_t> g_bits;
inline std::uint64_t bit(std::uint32_t word) { return 1ull << ((word * 0x9e3779b1u) >> 26); }
void read_one(std::uint32_t word);
// Something being recorded takes the texture whose descriptor begins with `word`.
inline void read(std::uint32_t word) {
    if (g_bits.load(std::memory_order_relaxed) & bit(word)) read_one(word);
}
// A copy into the memory at `to` being recorded: whose view's copy it is, for
// made() - the renderer's place + 1 in the top byte, the view's number below;
// 0: not the running view's copy, always made.
std::uint64_t copied(std::uint64_t to);

// ---- The command processor ----------------------------------------------------------
// The copy's turn: whether it is made.
bool made(std::uint64_t copy);
// compare: a draw in its turn, with the memory of the images it samples.
void drawn(const char* pipeline, const std::uint64_t* sampled, std::size_t n);

// For the reports: the copies and those left out; empty before the first.
std::string report();

}  // namespace scene_copy
