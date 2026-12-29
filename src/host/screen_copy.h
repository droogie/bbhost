#pragma once

// The last pass of a frame, where it is a copy (BBHOST_SCREEN_COPY).
//
// The game draws its picture, and the interface over it, into a back buffer. At the frame's end GX's present draws that into the
// display buffer shown next (89cda9e4+38d65b32): each pixel read where it stands, its red, green and blue looked up in a table
// of 1025 values a channel, the screen's brightness. While the brightness is the one the game comes with, every value finds
// itself there, and the pass copies the whole picture: 0.14 ms of a Steam Deck's 16.5 at 1280x800.
//
// So with such a table it is not drawn. The two images change places instead: the display buffer gets the one the game drew,
// and the back buffer the one that was shown some frames ago. What the back buffer would still hold is a pending copy the other
// way (host/copy_elide.h) - whatever reads it finds the display buffer's image - and the next frame's clear ends that.
//
// Here is which tables are such a one. The rest is the renderer's (render.cpp, the last pass left undrawn) and the draw's hook's
// (hle/gx_trace.cpp wrapper_draw), which finds the table by the swap chain being presented (decomp/gx/present.h).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace screen_copy {

// BBHOST_SCREEN_COPY (`env`): 0 the pass drawn always, 1 (and unset) left undrawn where it is a copy, "compare" drawn there too,
// over the whole display buffer, and the two images compared.
enum Mode : int { kDraw, kLeave, kCompare };
inline int mode_for(const char* env) {
    if (!env || !*env) return kLeave;
    return std::strcmp(env, "compare") == 0 || env[0] == '2' ? kCompare : env[0] == '0' ? kDraw : kLeave;
}

// The pass, by its programs' names.
constexpr char kPass[] = "89cda9e4+38d65b32";

// The table as the swap chain keeps what it uploads (SetGammaRamp, 0x2ad6b20): red, green and blue of each entry together.
constexpr int kEntries = 1025, kChannels = 3;
using Table = float[kEntries][kChannels];

#ifndef SCREEN_COPY_MUTANT
#define SCREEN_COPY_MUTANT(n) false
#endif

// What the pass's pixel shader writes of a value: a half float's bits of it, cut off towards zero.
inline float cut(float v) {
    std::uint32_t w;
    std::memcpy(&w, &v, sizeof w);
    w &= 0xffffe000u;
    std::memcpy(&v, &w, sizeof v);
    return v;
}
// The table read through a linear filter, `at` in entries from the first one's middle, its ends held.
inline double filtered(const Table& t, int channel, double at) {
    at = std::clamp(at, 0.0, static_cast<double>(kEntries - 1));
    const int i = std::min(static_cast<int>(at), kEntries - 2);
    return t[i][channel] + (at - i) * (static_cast<double>(t[i + 1][channel]) - t[i][channel]);
}

// Whether the table leaves every value as it is; if not, the first that comes out as another: a channel's step of 255, and what
// becomes of it, in steps.
struct Verdict {
    bool copies = false;
    int channel = 0, step = 0;
    float becomes = 0;
};

// A display buffer's channel holds a step k of 255. The pass reads k / 255 and looks it up there, at entry k / 255 * 1025 - 1/2.
// A GPU works that place out in 256ths of an entry or finer (kSlack is four times that), and stores the result as the nearest
// step, or as one no farther than 0.6 of a step away, as Direct3D allows it to. So a result within 0.4 of k is stored as k.
constexpr double kSlack = 1.0 / 64.0, kWithin = 0.375;
inline Verdict judge(const Table& t) {
    Verdict v;
    for (v.channel = 0; v.channel < (SCREEN_COPY_MUTANT(1) ? 2 : kChannels); ++v.channel) {
        for (v.step = 0; v.step < 256; ++v.step) {
            const double at = v.step / 255.0 * kEntries - 0.5, slack = SCREEN_COPY_MUTANT(2) ? 0 : kSlack;
            // Between two entries the filter's line is straight: its ends, and an entry that lies between them.
            const double places[3] = {at - slack, at + slack, std::clamp(std::round(at), at - slack, at + slack)};
            for (const double p : places) {
                const float r = static_cast<float>(filtered(t, v.channel, p));
                v.becomes = std::clamp(SCREEN_COPY_MUTANT(3) ? r : cut(r), 0.0f, 1.0f) * 255.0f;
                const double off = std::fabs(static_cast<double>(v.becomes) - v.step), within = SCREEN_COPY_MUTANT(5) ? 0.5 : kWithin;
                if (SCREEN_COPY_MUTANT(4) ? off > within : !(off <= within)) return v;  // (a NaN neither)
            }
        }
    }
    v.copies = true;
    return v;
}

// The table last judged: judged again once its bytes have changed.
class Judged {
public:
    // `changed`: whether it was judged now.
    const Verdict& of(const void* table, bool& changed) {
        changed = !known_ || std::memcmp(table_, table, sizeof table_) != 0;
        if (changed) {
            std::memcpy(table_, table, sizeof table_);
            verdict_ = judge(table_);
            known_ = true;
        }
        return verdict_;
    }

private:
    Table table_;
    Verdict verdict_;
    bool known_ = false;
};

}  // namespace screen_copy
