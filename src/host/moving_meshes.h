// The meshes the game moves, known by their index buffers (upscale_pass.cpp), with no Vulkan in it.
//
// A mesh the velocity pass has ever drawn is remembered: the G-buffer's draws of its index buffer store where its corners
// went, for the upscaler (upscale_capture_draw_locked). The submitting thread learns a mesh at the place of its velocity
// draw in the stream. A draw a pool's thread records ahead may be made before that and drawn after it: a character that
// had just come into view was without its own motion for a frame more.
//
// So such a draw notes the index buffer it asked for in vain, and how many meshes were known before it asked. Its splice
// looks at the number first - the same from one frame to the next while no mesh is new - and at the buffer where it has
// moved.
//
// tests/moving_meshes_test.cpp.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

class MovingMeshes {
public:
    // At a velocity draw's place in the stream.
    void note(std::uint64_t index_va) {
        std::lock_guard<std::mutex> lk(mu_);
        if (known_.insert(index_va).second) number_.fetch_add(1, std::memory_order_release);
    }
    // From any thread.
    bool known(std::uint64_t index_va) const {
        std::lock_guard<std::mutex> lk(mu_);
        return known_.count(index_va) != 0;
    }
    // How many are known: read before known() was asked, it says from when on its "no" may have become a "yes".
    std::uint64_t number() const { return number_.load(std::memory_order_acquire); }
    // Whether one of these `n`, none known when the number was `at`, is known now.
    bool joined(const std::uint64_t* index_va, std::size_t n, std::uint64_t at) const {
        if (number() == at) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (std::size_t k = 0; k < n; ++k) {
            if (known_.count(index_va[k])) return true;
        }
        return false;
    }

private:
    mutable std::mutex mu_;
    std::unordered_set<std::uint64_t> known_;  // under mu_
    std::atomic<std::uint64_t> number_{0};
};
