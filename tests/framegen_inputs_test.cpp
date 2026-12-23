// Frame generation's inputs from the renderer to the presenter
// (host/framegen_inputs.h): whatever the lead of one over the other, the frame
// presented is given its own depth and motion or none, and never images the
// renderer writes for a later frame already.
//
// And why AMD's prepare is the presenter's (host/framegen.h): a model of AMD's
// context - its image views in a ring of four calls, the end of each call
// destroying those of the call three before - with only what a wait has proven
// done on the GPU taken as done. Prepare and generation one after the other
// for each frame presented: no view goes while the GPU may still use it. The
// prepare recorded by the renderer a frame ahead, as it was: one does.
#include "host/framegen_inputs.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <utility>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);      \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

using framegen_inputs::kFrames;

struct Inputs {
    int image = 0;  // which pair of images (0: none)
};

void table() {
    framegen_inputs::Table<Inputs> t;
    Inputs in;
    CHECK(!t.find(0, &in));  // an empty place is no frame's
    CHECK(!t.find(1, &in));
    t.note(1, {11});
    t.note(2, {12});
    CHECK(t.find(1, &in) && in.image == 11);
    CHECK(t.find(2, &in) && in.image == 12);
    CHECK(!t.find(0, &in) && !t.find(3, &in));
    t.note(3, {13});
    t.note(4, {14});  // the oldest's place
    CHECK(!t.find(1, &in));
    CHECK(t.find(2, &in) && in.image == 12);
    CHECK(t.find(4, &in) && in.image == 14);
    t.note(4, {15});  // the same frame again
    CHECK(t.find(4, &in) && in.image == 15);
    CHECK(t.find(2, &in) && t.find(3, &in));
    t.rewritten([](const Inputs& i) { return i.image == 13; });
    CHECK(!t.find(3, &in));
    CHECK(t.find(2, &in) && t.find(4, &in));
    t.note(5, {16});  // the place given back before the oldest's
    CHECK(t.find(2, &in) && t.find(4, &in) && t.find(5, &in));
    t.clear();
    for (std::uint64_t id = 0; id < 8; ++id) CHECK(!t.find(id, &in));
}

// The renderer as host/upscale_pass.cpp runs it, its pairs numbers: `content`
// is the frame each was last written for.
struct Renderer {
    framegen_inputs::Table<Inputs>& t;
    framegen_inputs::Pairs<int> pairs;  // 0: not made
    int in_use = 1, made = 1;
    bool noted = false;
    std::uint64_t frames = 0;
    std::vector<std::uint64_t> content = std::vector<std::uint64_t>(16, 0);

    int make(int& p) {
        if (!p) p = ++made;
        return p;
    }
    void rewritten(int image) {
        t.rewritten([image](const Inputs& i) { return i.image == image; });
    }
    // One frame: `copies` as with a plugin's hook that asks for the motion;
    // `fails`: the upscaler failed after the motion was written.
    void frame(bool copies, bool fails) {
        if (noted && !copies) {
            make(pairs.oldest());
            std::swap(in_use, pairs.oldest());
            pairs.swapped();
        }
        noted = false;
        rewritten(in_use);
        content[static_cast<std::size_t>(in_use)] = frames + 1;
        if (fails) return;
        int image = in_use;
        if (copies) {
            image = make(pairs.oldest());
            pairs.copied();
            rewritten(image);
            content[static_cast<std::size_t>(image)] = frames + 1;
        }
        t.note(++frames, {image});
        noted = !copies;
    }
};

void pairs(bool copies, std::size_t lead) {
    framegen_inputs::Table<Inputs> t;
    Renderer r{t, {}};
    std::uint64_t presented = 0;
    for (int k = 0; k < 200; ++k) {
        r.frame(copies, false);
        if (r.frames < 1 + lead) continue;
        ++presented;  // `lead` frames behind the renderer's last
        Inputs in;
        const bool has = t.find(presented, &in);
        CHECK(has == (lead < kFrames));
        if (has) CHECK(r.content[static_cast<std::size_t>(in.image)] == presented);
    }
    CHECK(r.made == static_cast<int>(copies ? kFrames + 1 : kFrames));  // and no pair more
}

// Any lead, hooks that come and go, an upscaler that fails now and then: a
// frame found is given its own images.
void pairs_mixed() {
    std::mt19937 rng(41);
    framegen_inputs::Table<Inputs> t;
    Renderer r{t, {}};
    std::uint64_t presented = 0, found = 0, asked = 0;
    bool copies = false;
    for (int k = 0; k < 20000; ++k) {
        if (rng() % 50 == 0) copies = !copies;
        if (rng() % 2 || presented >= r.frames) {
            r.frame(copies, rng() % 40 == 0);
        } else {
            ++presented;
            ++asked;
            Inputs in;
            if (!t.find(presented, &in)) continue;
            ++found;
            CHECK(r.content[static_cast<std::size_t>(in.image)] == presented);
        }
        if (r.frames > presented + 4) presented = r.frames - 4;
    }
    CHECK(asked > 5000);
    CHECK(found * 2 > asked);
    CHECK(r.made <= static_cast<int>(kFrames) + 1);
}

// AMD's context (ffx_vk.cpp UnregisterResourcesVK, destroyDynamicViews): a
// call's views under its place in the ring, and the place after it emptied at
// its end. Returns the call whose views went, -1 for none.
struct Views {
    int ring[4] = {-1, -1, -1, -1};
    int at = 0;
    int call(int id) {
        ring[at] = id;
        at = (at + 1) % 4;
        return std::exchange(ring[at], -1);
    }
};

// Frames presented one after the other, `ahead` prepares recorded by the
// renderer before the presenter comes to their frame - or none of them the
// renderer's (`ahead` < 0: each prepare in the presenter's own commands). The
// generation is off for the first `off` frames and for one in `again` after
// (0: none), as a loading screen and a menu have it. What is proven done on
// the GPU as the presenter records frame n: its own commands for n - 1 (their
// fence), the renderer's for n - 1 before them, and the generation after
// n - 1 (AMD's swapchain waits for it before it records the next). True if a
// call's views went before its commands were proven done.
bool views_lost(int ahead, int frames, int off = 0, int again = 0) {
    Views ctx;
    std::vector<std::pair<char, int>> calls;  // a prepare 'P' or a generation 'G', of which frame
    int done = -1;                            // every command of the frames up to this one
    bool lost = false;
    const auto call = [&](char what, int frame) {
        calls.emplace_back(what, frame);
        const int gone = ctx.call(static_cast<int>(calls.size()) - 1);
        if (gone >= 0 && calls[static_cast<std::size_t>(gone)].second > done) lost = true;
    };
    int prepared = 0;
    for (int n = 0; n < frames; ++n) {
        if (ahead >= 0)
            for (; prepared <= n + ahead; ++prepared) call('P', prepared);
        done = n - 1;
        if (ahead < 0) call('P', n);
        if (n >= off && !(again && n % again == 0)) call('G', n);
    }
    return lost;
}

void order() {
    CHECK(!views_lost(-1, 100));  // the presenter's own: none, ever
    CHECK(!views_lost(0, 100));   // the renderer's, never ahead: AMD's own sample
    CHECK(views_lost(1, 100));    // a frame ahead
    CHECK(views_lost(2, 100));
    // Switched on after 30 frames, and off and on again: from the switch on.
    for (const int again : {0, 2, 3, 7}) {
        CHECK(!views_lost(-1, 200, 30, again));
        CHECK(!views_lost(0, 200, 30, again));
    }
    CHECK(!views_lost(1, 30, 30));  // off, the renderer a frame ahead: prepares alone, none lost
    CHECK(views_lost(1, 34, 30));
}
}  // namespace

int main() {
    table();
    for (const bool copies : {false, true})
        for (std::size_t lead = 0; lead < kFrames + 2; ++lead) pairs(copies, lead);
    pairs_mixed();
    order();
    std::printf(g_fail ? "%d checks failed\n" : "framegen_inputs_test: ok\n", g_fail);
    return g_fail != 0;
}
