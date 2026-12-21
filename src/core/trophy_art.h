// The trophies' own pictures, read from the player's dump: the PNG files in
// sce_sys/trophy/trophy00.trp, the trophy pack the PS4 installs with the game.
// The toast (host/window.cpp) and the trophies' list (host/trophy_card.cpp)
// show them. Nothing of them is shipped, and a dump without the pack leaves
// the grade's gem in their place.
//
// The pack, as read from the file (big endian): a 0x60-byte header - the magic
// DC A2 4D 00, a version, the file's size (8 bytes), the entry count, an
// entry's size (0x40) - then the entries: a name (32 bytes), the offset and
// size of its data (8 bytes each) and flags. The texts (*.ESFM) are encrypted
// and not read; the pictures are plain PNG, TROPnnn.PNG with nnn the trophy's
// id.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trophy_art {

struct Entry {
    std::string name;
    std::size_t offset = 0, size = 0;
};
// The pack's entries; false when it is not one or an entry lies outside it.
bool parse_trp(const std::vector<std::uint8_t>& file, std::vector<Entry>& out);

struct Image {
    int width = 0, height = 0;
    std::vector<std::uint8_t> rgba;  // straight alpha, row-major
};
// A PNG of 8 bits a channel, grey or RGB, with or without alpha, not
// interlaced (the pack's are RGB and RGBA); false for any other.
bool decode_png(const std::uint8_t* data, std::size_t size, Image& out);
// The picture at w x h, each pixel the average of the ones it covers.
Image resize(const Image& in, int w, int h);

constexpr int kTrophies = 40;  // the ids the atlas has a place for (core/trophy_defs.h)
constexpr int kCell = 120;     // a picture's size in it: half the pack's 240, the toast's at 4K

// Every trophy's picture in one RGBA texture, each with its edge repeated
// around it so that filtering never reaches a neighbour. Always the same size.
struct Atlas {
    struct Cell {
        bool present = false;
        float u0 = 0, v0 = 0, u1 = 0, v1 = 0;
    };
    int width = 0, height = 0;
    std::vector<std::uint8_t> rgba;
    Cell cell[kTrophies];
    const Cell* find(int id) const { return id >= 0 && id < kTrophies && cell[id].present ? &cell[id] : nullptr; }
};
// From a pack's contents: the pictures it has; false when there are none.
bool build(const std::vector<std::uint8_t>& trp, Atlas& out);

// Where the pack is: the first of `paths` that opens. Read on a thread of its
// own when they change; the same paths again cost a comparison.
// BBHOST_TROPHY_ART=0 leaves the pictures out.
void set_source(const std::vector<std::string>& paths);
// The pictures, or null: not read yet, or there are none.
std::shared_ptr<const Atlas> atlas();

}  // namespace trophy_art
