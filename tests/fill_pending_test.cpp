// A texture made after a fill that met no image (host/fill_pending.h): it
// takes the fill's colour only when the fill was made for it - the live GX
// texture whose memory begins at the fill's base, by generation, unwritten by
// GX since - and covers it, and the fill is a colour. The water's interaction
// height map of 2026-11-10 takes it; the memory's next owner (a newer
// generation), the resource after a Map, a texture inside the fill but not at
// its base, one longer than the fill, a fill made over no resource and an
// HTILE word's fill do not. Then five mutants of the rule, each of which a
// case here must catch.
//
// Then a copy from a texture with such a fill still owed (owed_copy_decide):
// zeros into a texture's whole memory clear it as the source was and copy
// nothing; a colour that is not zeros, a destination that is not a texture's
// whole memory, a target or a twin there, a GPU write over it still to land or
// a read of it in place still to run each keep the copy; and five mutants of
// that decision, each caught.
#include "host/fill_pending.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

using Rule = bool (*)(const gpu::PendingFillFor&, std::uint64_t, std::size_t, std::uint64_t, std::uint64_t);

// The water's interaction height map at Moonside Lake's second load (run r20-1):
// a 2x2 R16G16 float texture at 0x23ecf8000 whose 256 bytes the fill of its
// resource's 32 KiB covers, cleared to 0, 0, 0, 1.
constexpr std::uint64_t kBase = 0x23ecf8000ull, kGen = 74702, kSeq = 9310;
constexpr std::size_t kFillBytes = 32768, kMapBytes = 256;

gpu::PendingFillFor fill(std::uint64_t gen = kGen, float r = 0.0f, float b = 0.0f) {
    gpu::PendingFillFor f;
    f.base = kBase;
    f.bytes = kFillBytes;
    f.gen = gen;
    f.write_seq = kSeq;
    f.rgba[0] = r;
    f.rgba[1] = 0.0f;
    f.rgba[2] = b;
    f.rgba[3] = 1.0f;
    return f;
}

struct Case {
    const char* what;
    gpu::PendingFillFor f;
    std::uint64_t base;
    std::size_t bytes;
    std::uint64_t gen;
    std::uint64_t seq;
    bool takes;
};

// How many cases a rule answers wrongly; `say` names them.
int wrong_answers(Rule rule, bool say) {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const Case cases[] = {
        {"the texture the fill was made for", fill(), kBase, kMapBytes, kGen, kSeq, true},
        {"a texture as long as the fill", fill(), kBase, kFillBytes, kGen, kSeq, true},
        {"the title's grey fill", fill(kGen, 0.5f, 0.5f), kBase, kMapBytes, kGen, kSeq, true},
        {"the memory's next owner (a newer resource)", fill(), kBase, kMapBytes, kGen + 1, kSeq + 4, false},
        {"the next owner, its write sequence the same", fill(), kBase, kMapBytes, kGen + 1, kSeq, false},
        {"an older generation", fill(), kBase, kMapBytes, kGen - 1, kSeq, false},
        {"no live resource at the base now", fill(), kBase, kMapBytes, 0, 0, false},
        {"GX wrote the resource since (a Map)", fill(), kBase, kMapBytes, kGen, kSeq + 1, false},
        {"a texture inside the fill, not at its base (0x23f21d100's case)", fill(), kBase + 0x5100, kMapBytes, kGen, kSeq, false},
        {"a texture starting before the fill", fill(), kBase - 0x100, kMapBytes, kGen, kSeq, false},
        {"a texture longer than the fill", fill(), kBase, kFillBytes + 1, kGen, kSeq, false},
        {"a texture of no bytes", fill(), kBase, 0, kGen, kSeq, false},
        {"a fill made over no resource", fill(0), kBase, kMapBytes, 0, kSeq, false},
        {"a fill made over no resource, a texture there now", fill(0), kBase, kMapBytes, kGen, kSeq, false},
        {"an HTILE word's fill (not a colour)", fill(kGen, nan), kBase, kMapBytes, kGen, kSeq, false},
        {"an infinite channel", fill(kGen, 0.0f, inf), kBase, kMapBytes, kGen, kSeq, false},
    };
    int wrong = 0;
    for (const Case& c : cases) {
        if (rule(c.f, c.base, c.bytes, c.gen, c.seq) == c.takes) continue;
        ++wrong;
        if (say) std::fprintf(stderr, "fill_pending_test: wrong for %s (expected %s)\n", c.what, c.takes ? "taken" : "not taken");
    }
    return wrong;
}

// Mutants: the rule with one condition left out.
bool mutant_no_gen(const gpu::PendingFillFor& f, std::uint64_t base, std::size_t bytes, std::uint64_t, std::uint64_t seq) {
    gpu::PendingFillFor g = f;
    if (!g.gen) g.gen = 1;
    return gpu::pending_fill_takes(g, base, bytes, g.gen, seq);
}
bool mutant_no_write(const gpu::PendingFillFor& f, std::uint64_t base, std::size_t bytes, std::uint64_t gen, std::uint64_t) {
    return gpu::pending_fill_takes(f, base, bytes, gen, f.write_seq);
}
bool mutant_no_base(const gpu::PendingFillFor& f, std::uint64_t, std::size_t bytes, std::uint64_t gen, std::uint64_t seq) {
    return gpu::pending_fill_takes(f, f.base, bytes, gen, seq);
}
bool mutant_no_length(const gpu::PendingFillFor& f, std::uint64_t base, std::size_t bytes, std::uint64_t gen, std::uint64_t seq) {
    gpu::PendingFillFor g = f;
    if (bytes > g.bytes) g.bytes = bytes;
    return gpu::pending_fill_takes(g, base, bytes, gen, seq);
}
bool mutant_no_colour(const gpu::PendingFillFor& f, std::uint64_t base, std::size_t bytes, std::uint64_t gen, std::uint64_t seq) {
    gpu::PendingFillFor g = f;
    for (float& c : g.rgba) {
        if (!std::isfinite(c)) c = 0.0f;
    }
    return gpu::pending_fill_takes(g, base, bytes, gen, seq);
}

// The copy's decision (gpu::owed_copy_decide) against the cases: which clears its destination, which copies.
using CopyRule = int (*)(const gpu::OwedCopyAt&);
gpu::OwedCopyAt owed(float r = 0.0f, float a = 0.0f) {
    gpu::OwedCopyAt c;
    c.rgba[0] = r;
    c.rgba[3] = a;
    c.whole_texture = true;  // the loading screen's pair: 640x360 textures cleared to 0, 0, 0, 0
    return c;
}
int wrong_copies(CopyRule rule, bool say) {
    struct CopyCase {
        const char* what;
        gpu::OwedCopyAt c;
        int want;
    };
    const auto with = [](gpu::OwedCopyAt c, int field) {
        (field == 0 ? c.whole_texture : field == 1 ? c.target : field == 2 ? c.twin : field == 3 ? c.gpu_write : c.gpu_read) = field != 0;
        return c;
    };
    const CopyCase cases[] = {
        {"zeros into a texture's whole memory: cleared", owed(), gpu::kOwedClear},
        {"negative zeros are zeros", owed(-0.0f, -0.0f), gpu::kOwedClear},
        {"the title's grey: copied", owed(0.5f, 1.0f), gpu::kOwedNotZero},
        {"zero colour, alpha 1: copied", owed(0.0f, 1.0f), gpu::kOwedNotZero},
        {"not a texture's whole memory: copied", with(owed(), 0), gpu::kOwedNotTexture},
        {"a target at the destination: copied", with(owed(), 1), gpu::kOwedTarget},
        {"a twin over the destination: copied", with(owed(), 2), gpu::kOwedTwin},
        {"a GPU write over the destination still to land: copied", with(owed(), 3), gpu::kOwedGpuWrite},
        {"a read of the destination in place still to run: copied", with(owed(), 4), gpu::kOwedGpuRead},
        {"a target and a GPU write: copied", with(with(owed(), 1), 3), gpu::kOwedTarget},
    };
    int wrong = 0;
    for (const CopyCase& k : cases) {
        const int got = rule(k.c);
        if (got == k.want) continue;
        ++wrong;
        if (say) std::fprintf(stderr, "fill_pending_test: copy decision wrong for %s (%s, expected %s)\n", k.what, gpu::owed_copy_why_name(got),
                              gpu::owed_copy_why_name(k.want));
    }
    return wrong;
}
// Mutants: the decision with one refusal left out.
int copy_no_zero(const gpu::OwedCopyAt& c) {
    gpu::OwedCopyAt d = c;
    for (float& v : d.rgba) v = 0.0f;
    return gpu::owed_copy_decide(d);
}
int copy_no_target(const gpu::OwedCopyAt& c) {
    gpu::OwedCopyAt d = c;
    d.target = false;
    return gpu::owed_copy_decide(d);
}
int copy_no_twin(const gpu::OwedCopyAt& c) {
    gpu::OwedCopyAt d = c;
    d.twin = false;
    return gpu::owed_copy_decide(d);
}
int copy_no_write(const gpu::OwedCopyAt& c) {
    gpu::OwedCopyAt d = c;
    d.gpu_write = false;
    return gpu::owed_copy_decide(d);
}
int copy_no_read(const gpu::OwedCopyAt& c) {
    gpu::OwedCopyAt d = c;
    d.gpu_read = false;
    return gpu::owed_copy_decide(d);
}

}  // namespace

int main() {
    const int wrong = wrong_answers(&gpu::pending_fill_takes, true);
    CHECK(wrong == 0);
    std::printf("fill_pending_test: the rule, %d cases wrong\n", wrong);
    struct Mutant {
        const char* name;
        Rule rule;
    } mutants[] = {{"no generation check", &mutant_no_gen},
                   {"no write check", &mutant_no_write},
                   {"no base check", &mutant_no_base},
                   {"no length check", &mutant_no_length},
                   {"no colour check", &mutant_no_colour}};
    for (const Mutant& m : mutants) {
        const int caught = wrong_answers(m.rule, false);
        std::printf("fill_pending_test: mutant '%s': %d cases wrong%s\n", m.name, caught, caught ? " (caught)" : " - NOT CAUGHT");
        CHECK(caught > 0);
    }
    const int copy_wrong = wrong_copies(&gpu::owed_copy_decide, true);
    CHECK(copy_wrong == 0);
    std::printf("fill_pending_test: the copy's decision, %d cases wrong\n", copy_wrong);
    struct CopyMutant {
        const char* name;
        CopyRule rule;
    } copy_mutants[] = {{"no zeros check", &copy_no_zero},
                        {"no target check", &copy_no_target},
                        {"no twin check", &copy_no_twin},
                        {"no GPU write check", &copy_no_write},
                        {"no in-place read check", &copy_no_read}};
    for (const CopyMutant& m : copy_mutants) {
        const int caught = wrong_copies(m.rule, false);
        std::printf("fill_pending_test: copy mutant '%s': %d cases wrong%s\n", m.name, caught, caught ? " (caught)" : " - NOT CAUGHT");
        CHECK(caught > 0);
    }
    if (g_failures) {
        std::fprintf(stderr, "fill_pending_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("fill_pending_test: ok\n");
    return 0;
}
