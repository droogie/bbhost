#pragma once

#include <cstddef>
#include <string>

// A message's lines, cut at their blanks for a box that does not wrap them
// itself: SDL's is as wide as its longest line, and a whole sentence on one
// was some 1,500 pixels wide under Windows - more than a small screen has.
namespace box_lines {
inline constexpr std::size_t kMost = 90;  // characters a line

inline std::string cut(const std::string& text, std::size_t most = kMost) {
    std::string out;
    std::size_t line = 0;                     // characters on this line
    std::size_t blank = std::string::npos;    // its last blank, in `out`
    std::size_t behind = 0;                   // characters behind that blank
    for (const char c : text) {
        out += c;
        if (c == '\n') {
            line = 0;
            blank = std::string::npos;
            continue;
        }
        if ((static_cast<unsigned char>(c) & 0xc0) == 0x80) continue;  // a further byte of the character before
        ++line;
        if (c == ' ') {
            blank = out.size() - 1;
            behind = 0;
        } else {
            ++behind;
        }
        if (line > most && blank != std::string::npos) {
            out[blank] = '\n';
            line = behind;
        }
    }
    return out;
}
}  // namespace box_lines
