// The places of the loaded image that something is about to change, as they are, so that it can be taken back: a plugin's
// bb_plugin_image may give up half way (host/plugins.cpp), and the game is then what it was before it. Before the game
// runs.
//
// tests/image_changes_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ElfImage;

class ImageChanges {
public:
    // The `n` bytes at the runtime address `at` are about to change.
    void note(const ElfImage& image, std::uint64_t at, std::size_t n);
    // Every place noted is as it was, the last one first. How many there were.
    std::size_t undo(ElfImage* image);

private:
    struct Place {
        std::uint64_t at;
        std::vector<std::uint8_t> bytes;
    };
    std::vector<Place> places_;
};
