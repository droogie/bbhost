// The packed files' step (decomp/files/unpack.cpp) beside the game's own,
// sub_2a19910, in the loaded eboot. The reader and its zlib stream are the
// game's objects, made by its constructors, one pair for each version; the
// memory they take and the input they read from are stand-ins. A file comes
// as a post-processor hands it over: a piece, a call, the next piece.
//   - Streams made at random (tests/deflate_maker.h), whole and broken, with
//     the size the file says, a smaller or a larger one, in one read a call
//     or as many as it takes: after each call both versions have given the
//     same answer and stand at the same place of the same bytes, with the
//     same error.
//   - An input that fails ends both in the same way, and so does one that
//     answers with an error once it has given its last byte: it is asked at
//     the same moments.
//   - What was taken is given back once, also when a file is closed half
//     way, and nothing is written behind the block ours lives in or the
//     file's memory.
//   - A reader that hands its output on, and a stream the game's version has
//     begun, are left to the game's, and come out right.
//   - With the game's files (BBHOST_APP0): the areas' parameters and the
//     menus' texts.
// Each of the source's mutants caught, in a process of its own. Skips
// without the 1.09 eboot.
//   decomp_files_unpack [cases]
#define DECOMP_FILES_UNPACK_MUTANTS
int g_files_unpack_mutant = 0;
#include "decomp/files/unpack.cpp"

#include "deflate_maker.h"
#include "eboot_kit.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

using deflate_maker::Bytes;
using deflate_maker::Maker;

int g_added = 0;
void decomp_add(const DecompFunction& fn) {
    ++g_added;
    if (fn.kind != DecompKind::Leaf || fn.bn != kStep) std::exit(1);
}
double task_loop_ticks_per_ms() { return 1e6; }

namespace {

int g_failed = 0;
bool g_quiet = false;
long g_case = 0;
void fail(const char* what) {
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: case %ld: %s\n", g_case, what);
}

// ---- the memory they take: guarded, counted ----
struct Memory {
    void* const* methods;
    std::map<void*, std::size_t> live;
    int taken = 0, given_back = 0;
};
constexpr std::size_t kGuard = 256;
void* take(Memory* m, std::size_t n) {
    u8* p = static_cast<u8*>(std::malloc(n + kGuard));
    std::memset(p, 0xc3, n + kGuard);
    m->live[p] = n;
    ++m->taken;
    return p;
}
GUEST_ABI void* memory_take(Memory* m, std::size_t n) { return take(m, n); }
GUEST_ABI void memory_give(Memory* m, void* p) {
    const auto it = m->live.find(p);
    if (it == m->live.end()) return fail("given back what was not taken, or twice");
    for (std::size_t i = 0; i < kGuard; ++i) {
        if (static_cast<u8*>(p)[it->second + i] != 0xc3) {
            fail("written behind a block's end");
            break;
        }
    }
    m->live.erase(it);
    ++m->given_back;
    std::free(p);
}

// ---- the input: `at` up to `limit`, which each piece raises ----
struct Source {
    void* const* methods;
    const Bytes* data;
    std::size_t at, limit, fails_at, errs_at;
    s32 error, fails_with;
    u32 most;  // bytes a read gives at most
};
GUEST_ABI s32 source_error(Source* s) { return s->error; }
GUEST_ABI s32 source_read(Source* s, u8* to, u64 n) {
    if (s->at >= s->fails_at) {
        s->error = s->fails_with;
        return -1;
    }
    std::size_t k = std::min(s->limit, s->fails_at) - s->at;
    if (k > n) k = n;
    if (k > s->most) k = s->most;
    std::memcpy(to, s->data->data() + s->at, k);
    s->at += k;
    if (s->at >= s->errs_at) s->error = -7;
    return static_cast<s32>(k);
}
GUEST_ABI bool source_open(Source*) { return true; }
GUEST_ABI void trap() {
    std::puts("FAIL: a method the test has no stand-in for");
    std::_Exit(1);
}

// ---- where a reader hands its output on ----
struct Sink {
    void* const* methods;
    Bytes got;
};
GUEST_ABI s32 sink_error(Sink*) { return 0; }
GUEST_ABI s64 sink_write(Sink* s, const u8* p, u64 n) {
    if (n > 5000) n = 5000;  // (the game's version comes again with the rest)
    s->got.insert(s->got.end(), p, p + n);
    return static_cast<s64>(n);
}

void* g_memory_methods[24];
void* g_source_methods[24];
void* g_sink_methods[24];
void methods() {
    for (int i = 0; i < 24; ++i) g_memory_methods[i] = g_source_methods[i] = g_sink_methods[i] = reinterpret_cast<void*>(&trap);
    g_memory_methods[0x50 / 8] = reinterpret_cast<void*>(&memory_take);
    g_memory_methods[0x58 / 8] = reinterpret_cast<void*>(&memory_take);
    g_memory_methods[0x70 / 8] = reinterpret_cast<void*>(&memory_give);
    g_source_methods[0x18 / 8] = reinterpret_cast<void*>(&source_error);
    g_source_methods[0x20 / 8] = reinterpret_cast<void*>(&source_read);
    g_source_methods[0x48 / 8] = reinterpret_cast<void*>(&source_open);
    g_sink_methods[0x18 / 8] = reinterpret_cast<void*>(&sink_error);
    g_sink_methods[0x20 / 8] = reinterpret_cast<void*>(&sink_write);
}
GUEST_ABI void no_yield() {}

using Step = GUEST_ABI u32 (*)(Reader*, u32);

// A file being read: the game's reader and stream, and the file's memory.
struct File {
    Memory memory{g_memory_methods, {}, 0, 0};
    Source source{g_source_methods, nullptr, 0, 0, 0, 0, 0, 0, 0};
    Sink sink{g_sink_methods, {}};
    alignas(16) u8 reader_raw[0x200];
    alignas(16) u8 stream_raw[0x100];
    Bytes to;  // the file's memory, with a guard behind it
    std::size_t size;

    Reader* reader() { return reinterpret_cast<Reader*>(reader_raw); }
    Stream* stream() { return reinterpret_cast<Stream*>(stream_raw); }

    File(const Bytes& packed, std::size_t bytes, bool into_sink = false) : to(bytes + kGuard, 0xa5), size(bytes) {
        source.data = &packed;
        source.fails_at = source.errs_at = ~std::size_t{0};
        source.most = ~0u;
        std::memset(reader_raw, 0xee, sizeof reader_raw);
        std::memset(stream_raw, 0xee, sizeof stream_raw);
        eboot_kit::fn<GUEST_ABI void (*)(Reader*)>(0x2a18fe0)(reader());
        u8 header[0x20] = {};
        header[0xc] = 9;  // the level, as a file's DCP part names it
        eboot_kit::fn<GUEST_ABI void (*)(Stream*, const u8*, Memory*)>(0x2a259c0)(stream(), header, &memory);
        using Open = GUEST_ABI bool (*)(Stream*, Source*, u64);
        if (!load<Open>(stream()->methods, 0x70)(stream(), &source, 0)) fail("the game's stream did not open");
        store<Memory*>(at(reader()) + 0x18, &memory);
        reader()->stream = stream();
        if (into_sink) {
            reader()->sink = &sink;
            reader()->to = static_cast<u8*>(take(&memory, 0x10000));
            store<u64>(at(reader()) + 0x60, 0x10000);
        } else {
            reader()->to = to.data();
            reader()->left = size;
        }
    }
    static u64 at(const void* p) { return reinterpret_cast<u64>(p); }
    std::size_t done() { return reader()->to ? static_cast<std::size_t>(reader()->to - to.data()) : 0; }
    void close() { eboot_kit::fn<GUEST_ABI void (*)(Reader*)>(kClose)(reader()); }
    // The stream's end (its destructor), and what is left then.
    void end() {
        eboot_kit::fn<GUEST_ABI void (*)(Stream*)>(0x2a25b20)(stream());
        if (!memory.live.empty()) fail("memory not given back");
        for (std::size_t i = 0; i < kGuard; ++i) {
            if (to[size + i] != 0xa5) return fail("written behind the file's memory");
        }
    }
};

constexpr u32 kGameBad = 27;  // zlib 1.2.3's mode BAD

struct Plan {
    const Bytes* packed;
    std::size_t size;       // the file's, as its header says
    std::size_t fails_at = ~std::size_t{0};  // the input answers with an error once it has given so many bytes
    s32 fails_with = 0;                      // and has this error then (the game's sources past their end: none)
    std::size_t errs_at = ~std::size_t{0};   // has an error from there on, and goes on giving
    u32 most_a_read = ~0u;
    int piece = 65536;      // bytes a piece holds at most
    bool same_pieces = true, one = false;
    std::size_t close_after = ~std::size_t{0};  // closed half way, after so many pieces
};

// The two versions side by side; the last answer.
u32 compare(const Plan& p, Maker& m, const Bytes* plain) {
    File game(*p.packed, p.size), ours(*p.packed, p.size);
    for (File* f : {&game, &ours}) f->source.fails_at = p.fails_at, f->source.fails_with = p.fails_with, f->source.errs_at = p.errs_at, f->source.most = p.most_a_read;
    u32 answer = 0;
    std::size_t given = 0;
    // A piece, a call - and two more with the last piece: one read a call has not seen the end yet.
    for (std::size_t pieces = 0, more = 2; !answer && pieces < p.close_after; ++pieces) {
        if (given == p.packed->size() && !more--) break;
        given = std::min(p.packed->size(), given + static_cast<std::size_t>(p.same_pieces ? p.piece : m.range(1, p.piece)));
        game.source.limit = ours.source.limit = given;
        const std::size_t before = game.done();
        const u32 a = eboot_kit::fn<Step>(kStep)(game.reader(), p.one), b = step(ours.reader(), p.one);
        answer = a;
        if (a != b) {
            fail("another answer than the game's");
            if (g_failed < 5 && !g_quiet) std::printf("  0x%x, the game's 0x%x; %zu of %zu bytes given\n", b, a, given, p.packed->size());
            break;
        }
        if (game.reader()->error != ours.reader()->error) fail("another error than the game's");
        if (game.done() != ours.done() || game.reader()->left != ours.reader()->left) fail("not where the game's version is");
        if (ours.stream()->next_out || ours.stream()->avail_out) fail("the stream's output still set");
        // The input's buffer and the state's block; the game's version takes a window besides.
        if (ours.memory.taken != 2 || ours.memory.live.size() != (a ? 1u : 2u)) fail("other memory taken than two blocks");
        if (game.stream()->over != ours.stream()->over || game.stream()->total_out != ours.stream()->total_out) fail("the stream not where the game's is");
        if (!a) {  // (the state is given back with the last answer)
            const bool wrong = game.stream()->state->mode == kGameBad;
            if (wrong != (ours.stream()->state->wrong != 0)) fail("not found wrong when the game's version finds it");
            if (wrong && game.stream()->total_in != ours.stream()->total_in) fail("a mistake at another byte than the game's");
        }
        // (behind the end of a stream that is shorter than its file nobody has written the file's bytes: ours may have touched them)
        const std::size_t made = a ? static_cast<std::size_t>(game.stream()->total_out) : game.done();
        if (made > before && std::memcmp(game.to.data() + before, ours.to.data() + before, made - before) != 0) fail("other bytes than the game's");
    }
    if (plain && (answer != 1 || std::memcmp(ours.to.data(), plain->data(), plain->size()) != 0)) fail("a whole file did not come out");
    if (!answer) game.close(), ours.close();
    if (game.reader()->error != ours.reader()->error) fail("another error than the game's once closed");
    game.end(), ours.end();
    return answer;
}

// The readers ours leaves alone.
void left_alone(const Bytes& packed, const Bytes& plain, Maker& m) {
    const u64 before = g_left_alone.load();
    File sink(packed, 1, true);
    u32 answer = 0;
    for (std::size_t given = 0; !answer && given < packed.size();) {
        sink.source.limit = given = std::min(packed.size(), given + static_cast<std::size_t>(m.range(1, 65536)));
        answer = step(sink.reader(), 0);
    }
    if (answer != 1 || sink.sink.got != plain) fail("a reader that hands its output on");
    if (!answer) sink.close();
    sink.end();

    File begun(packed, plain.size());
    answer = 0;
    for (std::size_t given = 0; !answer && given < packed.size();) {
        const bool first = !given;
        begun.source.limit = given = std::min(packed.size(), first ? packed.size() / 2 + 1 : packed.size());
        answer = first ? eboot_kit::fn<Step>(kStep)(begun.reader(), 0) : step(begun.reader(), 0);
    }
    if (answer != 1 || (plain.size() && std::memcmp(begun.to.data(), plain.data(), plain.size()) != 0)) fail("a stream the game's version had begun");
    if (!answer) begun.close();
    begun.end();
    if (g_left_alone.load() <= before) fail("nothing was left to the game's version");
}

struct Seen {
    long whole = 0, finished = 0, wrong = 0, failing = 0, closed = 0;
    std::size_t bytes = 0;
};
Seen run_cases(long cases, std::uint64_t seed) {
    Maker m(seed);
    Seen seen;
    for (g_case = 0; g_case < cases && !(g_quiet && g_failed); ++g_case) {
        const deflate_maker::Made made = m.make(static_cast<std::size_t>(m.chance(0.4) ? m.range(1, 300) : m.chance(0.8) ? m.range(1, 20000) : m.range(1, 400000)));
        if (made.plain.empty()) continue;
        Plan p{&made.packed, made.plain.size()};
        static constexpr int kPieces[5] = {65536, 65536, 20000, 700, 16384};
        p.piece = kPieces[m.range(0, 4)];
        p.same_pieces = m.chance(0.6);
        p.one = m.chance(0.2);
        if (m.chance(0.2)) p.most_a_read = static_cast<u32>(m.range(1, 900));
        if (m.chance(0.5)) p.fails_at = made.packed.size();  // an error past its last byte, as some of the game's sources have it
        compare(p, m, &made.plain);
        ++seen.whole;
        seen.bytes += made.plain.size();
        Plan q = p;
        q.size = m.chance(0.5) ? static_cast<std::size_t>(m.range(1, static_cast<int>(made.plain.size()))) : made.plain.size() + static_cast<std::size_t>(m.range(1, 5000));
        compare(q, m, nullptr);
        q = p;
        q.close_after = static_cast<std::size_t>(m.range(0, 3));
        compare(q, m, nullptr);
        ++seen.closed;
        q = p;
        const int bytes = static_cast<int>(made.packed.size());
        (m.chance(0.3) ? q.errs_at : q.fails_at) = static_cast<std::size_t>(m.chance(0.4) ? m.range(bytes - 6, bytes) : m.range(0, bytes));  // (every stream has 8 bytes)
        q.fails_with = m.chance(0.3) ? 0 : -5;
        compare(q, m, nullptr);
        ++seen.failing;
        for (int k = 0; k < 4; ++k) {
            const Bytes b = k > 1 ? deflate_maker::broken(made.packed, m)
                            : k   ? m.make_too_far(static_cast<std::size_t>(m.range(0, 9000)))
                                  : m.make_wrong_header(static_cast<std::size_t>(m.range(0, 2000))).packed;
            q = p;
            q.packed = &b;
            if (q.fails_at != ~std::size_t{0}) q.fails_at = b.size();
            ++(compare(q, m, nullptr) ? seen.finished : seen.wrong);
        }
        if (g_case % 8 == 0) left_alone(made.packed, made.plain, m);
    }
    return seen;
}

// The game's own files: the data behind each .dcx header.
long real_files(std::size_t* bytes) {
    const char* root = std::getenv("BBHOST_APP0");
    if (!root || !*root) return 0;
    long n = 0;
    Maker m(1);
    std::error_code ec;
    for (const char* dir : {"dvdroot_ps4/param/drawparam", "dvdroot_ps4/msg/engus"}) {
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(root) / dir, ec)) {
            if (e.path().extension() != ".dcx") continue;
            std::ifstream f(e.path(), std::ios::binary);
            Bytes all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const auto big = [&](std::size_t i) { return static_cast<u32>(all[i]) << 24 | static_cast<u32>(all[i + 1]) << 16 | static_cast<u32>(all[i + 2]) << 8 | all[i + 3]; };
            static constexpr u8 kSizes[4] = {'D', 'C', 'S', 0}, kData[4] = {'D', 'C', 'A', 0};
            const auto sizes = std::search(all.begin(), all.end(), kSizes, kSizes + 4), data = std::search(all.begin(), all.end(), kData, kData + 4);
            if (all.size() < 0x4c || sizes == all.end() || data == all.end()) continue;
            const std::size_t s = static_cast<std::size_t>(sizes - all.begin()), d = static_cast<std::size_t>(data - all.begin());
            const Bytes packed(all.begin() + static_cast<std::ptrdiff_t>(d + 8), all.end());
            g_case = n++;
            Plan p{&packed, big(s + 4)};
            if (n % 2) p.fails_at = packed.size();
            if (compare(p, m, nullptr) != 1) fail("one of the game's files did not finish");
            *bytes += p.size;
        }
    }
    return n;
}

constexpr int kMutants = 11;

}  // namespace

int main(int argc, char** argv) {
    const long cases = argc > 1 ? std::atol(argv[1]) : 400;
    eboot_kit::load("files_unpack_test");
    methods();
    eboot_kit::stub(0x248bab0, reinterpret_cast<const void*>(&no_yield));
    g_game_step = eboot_kit::fn<Step>(kStep);
    decomp_files_unpack_add();
    if (g_added != 1 || std::memcmp(eboot_kit::at(kStep), kEntry, sizeof kEntry) != 0) {
        std::puts("FAIL: the entry is not the eboot's");
        return 1;
    }
    const Seen seen = run_cases(cases, 0x2a19910);
    std::size_t real_bytes = 0;
    const u64 broken = g_broken.load(), other_sum = g_other_sum.load();
    if (!broken || !other_sum) fail("no file counted as broken, or none with another checksum");
    const long real = real_files(&real_bytes);
    if (g_broken.load() != broken || g_other_sum.load() != other_sum) fail("one of the game's files counted as broken");
    if (g_failed) {
        std::printf("%d failed\n", g_failed);
        return 1;
    }
    std::fflush(stdout);
    int missed = 0;
    for (int n = 1; n <= kMutants; ++n) {
        const pid_t child = fork();
        if (child == 0) {
            g_quiet = true;
            g_files_unpack_mutant = n;
            alarm(20);
            run_cases(std::min(cases, 200l), 0x24d9990);
            _exit(g_failed ? 1 : 0);
        }
        int status = 0;
        if (child < 0 || waitpid(child, &status, 0) != child) return 1;
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            std::printf("FAIL: mutant %d was not noticed\n", n);
            ++missed;
        }
    }
    std::printf("%s - %ld files of %zu MB, %ld of their streams broken (%ld came to an end), %ld inputs that failed, %ld closed half way; %ld of the game's own files, %zu MB; "
                "%d of %d mutants caught\n",
                missed ? "FAIL" : "ok", seen.whole, seen.bytes / 1000000, seen.wrong + seen.finished, seen.finished, seen.failing, seen.closed, real, real_bytes / 1000000,
                kMutants - missed, kMutants);
    return missed != 0;
}
