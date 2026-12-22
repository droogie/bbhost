// A copy into a GX texture's memory as a write of that texture (engine/gx_written.h): which live textures a write
// reaches, a texture made without data takes its first content from its memory once anything wrote it, and a texture
// known by its resource is uploaded again exactly when its resource was written since its last upload. Then the game's
// movie as it is: two planes made without data and never mapped, each decoded frame copied into both and drawn once -
// every frame must be uploaded once and the first must be the copy's, not a cleared image (Y = U = V = 0: green). The
// same model with copies that move nothing (the rule this replaced) fails both, as the movies did.
#include "engine/gx_written.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

// The registry in small: resources by key, the live ones' memory bases.
struct Res {
    bool alive = true;
    std::uint32_t type = 2;
    std::uint64_t memory = 0, size = 0, write_seq = 0;
};
struct Registry {
    std::map<std::uint64_t, Res> by_key;
    std::map<std::uint64_t, std::uint64_t> by_memory;
    std::uint64_t seq = 1, next_key = 1;
    std::uint64_t add(std::uint32_t type, std::uint64_t memory, std::uint64_t size) {
        const std::uint64_t k = next_key++;
        by_key[k] = Res{true, type, memory, size, 0};
        by_memory[memory] = k;
        return k;
    }
    // As engine/gx_resources.cpp gx_note_memory_written.
    int written(std::uint64_t va, std::size_t bytes) {
        int n = 0;
        gx_written::each_candidate(by_memory, va, bytes, [&](std::uint64_t key) {
            Res& r = by_key[key];
            if (!gx_written::reaches_texture(r.alive, r.type, r.memory, r.size, va, bytes)) return;
            r.write_seq = ++seq;
            ++n;
        });
        return n;
    }
};

void reaches() {
    Registry g;
    const std::uint64_t buf = g.add(1, 0x10000, 0x1000);   // a buffer
    const std::uint64_t a = g.add(2, 0x11000, 0x2000);     // a 2D texture
    const std::uint64_t b = g.add(4, 0x13000, 0x1000);     // a cube right after it
    const std::uint64_t far = g.add(2, 0x20000, 0x1000);
    CHECK(g.written(0x10000, 0x1000) == 0);               // the buffer alone: no texture moves
    CHECK(g.by_key[buf].write_seq == 0);
    CHECK(g.written(0x10800, 0x800) == 0);                // ends where the texture starts
    CHECK(g.written(0x11800, 0x100) == 1);                // inside the texture (the one before the range's start)
    CHECK(g.by_key[a].write_seq != 0 && g.by_key[b].write_seq == 0);
    const std::uint64_t a1 = g.by_key[a].write_seq;
    CHECK(g.written(0x12ff0, 0x20) == 2);                 // across the two
    CHECK(g.by_key[a].write_seq > a1 && g.by_key[b].write_seq > a1);
    CHECK(g.written(0x14000, 0x100) == 0);                // past the cube, before the far one
    CHECK(g.by_key[far].write_seq == 0);
    CHECK(g.written(0x0, 0x40000) == 3);                  // over everything: the three textures
    CHECK(g.written(0x11000, 0) == 0);                    // nothing written
    g.by_key[far].alive = false;
    CHECK(g.written(0x20000, 0x1000) == 0);               // a dead resource is not written
    CHECK(!gx_written::reaches_texture(true, 5, 0x1000, 0x1000, 0x1000, 0x10));  // not a texture type
}

void rules() {
    using gx_written::first_content_from_memory;
    using gx_written::written_since;
    CHECK(!first_content_from_memory(0, false));  // nothing wrote it: no content of its own
    CHECK(first_content_from_memory(7, false));   // a Map or a landed copy
    CHECK(first_content_from_memory(0, true));    // a copy still to land
    CHECK(written_since(8, 7));
    CHECK(!written_since(7, 7));
    CHECK(!written_since(0, 0));
}

// The movie: per decoded frame a copy into each plane, then one draw that binds both. `copies_write` false is the old
// rule (a copy moved no write sequence). Returns the uploads of each plane and whether each first content was the
// copy's (true) or a cleared image (false); `landed_first`: the first copy ran on the GPU before the first bind.
struct Movie {
    int uploads[2] = {0, 0};
    bool first_from_memory[2] = {false, false};
};
Movie play(int frames, bool copies_write, bool landed_first) {
    Registry g;
    const std::uint64_t plane[2] = {g.add(2, 0x100000, 1920 * 1080), g.add(2, 0x300000, 960 * 540 * 2)};
    bool made[2] = {false, false};
    std::uint64_t seen[2] = {0, 0};
    Movie m;
    for (int f = 0; f < frames; ++f) {
        for (int p = 0; p < 2; ++p) {
            const Res& r = g.by_key[plane[p]];
            if (copies_write) g.written(r.memory, static_cast<std::size_t>(r.size));
        }
        for (int p = 0; p < 2; ++p) {  // the draw binds both
            const Res& r = g.by_key[plane[p]];
            const bool pending = !(f == 0 && landed_first);  // the frame's copy has not run on the GPU yet
            if (!made[p]) {
                made[p] = true;
                m.first_from_memory[p] = gx_written::first_content_from_memory(r.write_seq, copies_write && pending);
                if (m.first_from_memory[p]) ++m.uploads[p];
                seen[p] = r.write_seq;
                continue;
            }
            if (gx_written::written_since(r.write_seq, seen[p])) {
                ++m.uploads[p];
                seen[p] = r.write_seq;
            }
        }
    }
    return m;
}

void movie() {
    for (const bool landed : {false, true}) {
        const Movie m = play(90, true, landed);
        for (int p = 0; p < 2; ++p) {
            CHECK(m.first_from_memory[p]);  // the first frame shown is the movie's: no green start
            CHECK(m.uploads[p] == 90);      // every decoded frame uploaded once
        }
    }
    // The old rule: the first frame cleared and the rest never seen by the sequence - the test fails it.
    const Movie old = play(90, false, true);
    CHECK(!old.first_from_memory[0] && !old.first_from_memory[1]);
    CHECK(old.uploads[0] == 0 && old.uploads[1] == 0);
}

}  // namespace

int main() {
    reaches();
    rules();
    movie();
    std::printf(g_fail ? "%d checks failed\n" : "gx_written_test: ok\n", g_fail);
    return g_fail != 0;
}
