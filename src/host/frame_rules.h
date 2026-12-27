// What a draw is made by beside its own records, with no Vulkan in it (render.cpp frame_rules_now).
//
// A draw's records, and the tables of host/cache_rw.h, say most of what it is. The rest is the same for every draw of a
// frame: the scene and its depth as learned, whose draws are the camera's; the mip bias those take under an upscaler;
// whether the upscaler ran, and the scene was drawn, in the last flips; the settings and a few switches. The submitting
// thread learns and changes all of it at its place in the stream, draw by draw.
//
// A draw the pool records ahead may be made before such a change and drawn after it. Where an upscaler was switched on,
// the resolution changed or the 3D came back after a pause, one or two frames had draws of both kinds: some moved by the
// frame's sub-pixel offset, sampled for the picture's size and stored for the characters' motion, some none of it.
//
// So a commit notes the rules it was made by - given up when they are others as it ends than before it began - and its
// splice asks for the same at its place, else the draw is made there in order. From one frame to the next they are equal:
// where nothing changes, nothing is given up.
//
// tests/frame_rules_test.cpp.
#pragma once

#include <atomic>
#include <cstdint>

namespace frame_rules {

// The upscaler's run and the scene's last draw hold for this many flips: a pause - a loading screen, a menu with no 3D
// behind it - ends them.
constexpr std::uint64_t kRecent = 8;
// `at` is a flip's number + 1, 0 for never. (One past `flip` is recent: read by a thread whose count is the older.)
constexpr bool recent(std::uint64_t at, std::uint64_t flip) { return at && at + kRecent > flip; }

// A value the submitting thread writes at the draws' places and the pool's threads read as it stands.
template <typename T>
class Learned {
public:
    operator T() const { return v_.load(std::memory_order_relaxed); }
    Learned& operator=(T x) {
        v_.store(x, std::memory_order_relaxed);
        return *this;
    }

private:
    std::atomic<T> v_{};
};

// The changes of such values, numbered: the number moves before a change and after it (odd between), so two looks at it
// that agree say that nothing read between them had changed - nor changed and changed back, as a look at the values
// themselves could miss.
class Changes {
public:
    // The submitting thread: `v` becomes `x`.
    template <typename T>
    void set(Learned<T>& v, T x) {
        if (v == x) return;
        const std::uint64_t n = n_.load(std::memory_order_relaxed);
        n_.store(n + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        v = x;
        n_.store(n + 2, std::memory_order_release);
    }
    // Any thread, after what it read: the number then.
    std::uint64_t number() const {
        std::atomic_thread_fence(std::memory_order_acquire);
        return n_.load(std::memory_order_acquire);
    }

private:
    std::atomic<std::uint64_t> n_{0};
};

struct Rules {
    std::uint64_t learned = 0;       // the scene's and its depth's changes so far
    const void* settings = nullptr;  // the settings' snapshot (host/settings_store.h: a change makes another, and each is kept)
    float bias = 0.0f;               // the camera's draws' mip bias, 0 with none taken
    std::uint32_t bits = 0;
    friend bool operator==(const Rules&, const Rules&) = default;
};
constexpr std::uint32_t kRan = 1, kSeen = 2, kFramegen = 4, kHooks = 8, kHooksMotion = 16, kCapture = 32, kMethodShift = 8;

struct Now {
    std::uint64_t learned = 0, ran_flip = 0, seen_flip = 0, flip = 0;
    const void* settings = nullptr;
    float bias = 0.0f;  // the upscaler's for its method and sizes, taken while it runs
    int method = 0;     // 0: none runs
    bool framegen = false, hooks = false, hooks_motion = false;
    bool capture = false;  // the characters' own motion is taken from their draws
};
constexpr Rules rules_of(const Now& n) {
    Rules r;
    r.learned = n.learned;
    r.settings = n.settings;
    const bool ran = recent(n.ran_flip, n.flip);
    r.bias = ran && n.method ? n.bias : 0.0f;
    r.bits = (ran ? kRan : 0u) | (recent(n.seen_flip, n.flip) ? kSeen : 0u) | (n.framegen ? kFramegen : 0u) | (n.hooks ? kHooks : 0u) |
             (n.hooks_motion ? kHooksMotion : 0u) | (n.capture ? kCapture : 0u) | static_cast<std::uint32_t>(n.method) << kMethodShift;
    return r;
}

}  // namespace frame_rules
