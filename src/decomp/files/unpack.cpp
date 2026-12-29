// The game's packed files (.dcx) unpacked (docs/decomp.md).
//
// A loading screen is mostly this: entering Central Yharnam reads 3,492
// packed files, 754 MiB that become 1,432. The resource system's
// post-processors unpack them, each a thread (sub_24d9990), 64 KiB of a file
// at a time; for every piece one calls the step of the file's reader,
// sub_2a19910, and the reader has the file's zlib stream write into the
// memory the file was given. On a Steam Deck these threads were busy nearly
// all through a load, with hundreds of files waiting for them.
//
// Ours is that step with bbhost's own unpacker (core/inflate_stream.h) where
// the game's zlib 1.2.3 was: the same bytes in the same calls, the same
// answers, in less than half the time. The checksum at each stream's end is
// taken as the game took it, over every byte.
//
// Its state lies in the block the game's inflateInit made for its own, under
// a mode the game's inflate refuses, and the game's inflateEnd frees the
// block as ever. It takes a stream over at its first byte or not at all: one
// already begun stays the game's, as does a reader that passes its output on
// piece by piece instead of keeping it (ours copies a match from where it
// was written, so all of the output has to stay in place).
//
// One thing is left out: the game's version yields its core after every
// 16 KiB of input. On the console the loaders shared their cores with the
// frame; here the system shares them out.
#include "decomp/files/unpack.h"

#include "decomp/decomp.h"
#include "decomp/guest.h"
#include "decomp/tasks/runner.h"

#include "core/inflate_stream.h"
#include "core/write_watch.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <x86intrin.h>

#include "log.h"

#ifdef DECOMP_FILES_UNPACK_MUTANTS
extern int g_files_unpack_mutant;  // tests/decomp/files_unpack_test.cpp plants one mistake at a time
#define MUTANT(n) (g_files_unpack_mutant == (n))
#else
#define MUTANT(n) false
#endif

using namespace decomp;

namespace {

constexpr u64 kStep = 0x2a19910;          // (reader, one read only) -> 0 more to come, 1 finished, else an error
constexpr u64 kClose = 0x2a19880;         // (reader): its stream closed, its buffers given back
constexpr u64 kInflateStream = 0x56b4ed0; // the zlib stream's vtable
constexpr u32 kNoDestination = 0xffff0008, kReadFailed = 0xffff0000;
constexpr s32 kWrongData = -1000;  // the error the game's stream sets itself

// push rbp; mov rbp, rsp; push r15; push r14; push r13; push r12; push rbx; push rax
constexpr u8 kEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50};

struct Input;   // where a stream's packed bytes come from
struct Stream;  // a file's zlib stream
struct Reader;  // a packed file being read

struct InputMethods {
    void* m0[4];
    GUEST_ABI s32 (*read)(Input*, u8* to, u64 n);  // +0x20: how many came: 0 none for now, below 0 an error
};
struct Input {
    const InputMethods* methods;
};

struct StreamMethods {
    GUEST_ABI void (*set_error)(Stream*, s32);
    void* m8[2];
    GUEST_ABI s32 (*error)(Stream*);  // +0x18
    void* m20[5];
    GUEST_ABI bool (*is_open)(Stream*);  // +0x48
};

// The block at the stream's +0x48: the game's zlib state, or ours in it.
constexpr u32 kOurs = 0x62624846;  // the mode: past every one of the game's, whose inflate then does nothing
constexpr std::size_t kStateBytes = 0x2550;
struct State {
    u32 mode;         // 0 as inflateInit leaves it
    u32 wrong;        // the data was no valid stream
    const u8* start;  // the output's first byte
    u8 free[0x30];
    void* window;     // what inflateEnd frees besides the block: null, and stays so
    inflate_stream::State stream;
};
static_assert(offsetof(State, window) == 0x40);
static_assert(sizeof(State) <= kStateBytes);

struct Stream {
    const StreamMethods* methods;
    u64 f8;
    const u8* next_in;  // +0x10: zlib's z_stream
    u32 avail_in, f1c;
    u64 total_in;
    u8* next_out;
    u32 avail_out, f34;
    u64 total_out;
    const char* message;
    State* state;  // +0x48
    u8 f50[0x31];
    u8 over;  // +0x81: at the stream's end, or its input failed
    u8 f82[6];
    void* allocator;
    Input* input;     // +0x90
    u8* buffer;       // +0x98: the input's, of buffer_size bytes (16 KiB)
    u64 buffer_size;
    u64 unread;       // +0xa8: what a read left in the buffer
};
static_assert(offsetof(Stream, total_out) == 0x38 && offsetof(Stream, state) == 0x48);
static_assert(offsetof(Stream, over) == 0x81 && offsetof(Stream, input) == 0x90 && offsetof(Stream, unread) == 0xa8);

struct ReaderMethods {
    GUEST_ABI void (*set_error)(Reader*, s32);
};
struct Reader {
    const ReaderMethods* methods;
    u64 f8;
    Stream* stream;  // +0x10
    u8 f18[0x20];
    s32 error;  // +0x38
    u32 keep;
    void* sink;  // +0x40: who is handed the output piece by piece; null: it goes to `to`
    u8* to;      // +0x48
    u64 left;    // +0x50: bytes of the file still to come
};
static_assert(offsetof(Reader, error) == 0x38 && offsetof(Reader, sink) == 0x40 && offsetof(Reader, left) == 0x50);

GUEST_ABI u32 (*g_game_step)(Reader*, u32) = nullptr;

std::atomic<u64> g_files{0}, g_packed{0}, g_unpacked{0}, g_ticks{0};
std::atomic<u64> g_broken{0}, g_other_sum{0}, g_left_alone{0};

void count(std::atomic<u64>& n, u64 by) { n.fetch_add(by, std::memory_order_relaxed); }

u32 leave(Reader* r, u32 one) {
    count(g_left_alone, 1);
    return g_game_step(r, one);
}

// More of the input, behind what is left of it at the buffer's front.
s32 ask(Stream* s) {
    if (s->avail_in && s->next_in != s->buffer && !MUTANT(1)) std::memmove(s->buffer, s->next_in, s->avail_in);
    s->next_in = s->buffer;
    const s32 n = s->input->methods->read(s->input, s->buffer + s->avail_in, s->buffer_size - s->avail_in);
    if (n < 0) s->over = 1;
    else s->avail_in += static_cast<u32>(n);
    return n;
}

// The stream's read (sub_2a25ca0): up to `room` bytes at `to`; how many, 0
// when its input has none for now, -1 past its end or when its input fails.
s32 read(Stream* s, u8* to, u32 room) {
    if (s->over) return -1;
    State* const u = s->state;
    // One that was wrong gives nothing more, but its input can still end it.
    if (u->wrong) return !s->avail_in && !MUTANT(11) && ask(s) < 0 ? -1 : 0;
    u8 *out = to, *const end = to + room;
    s32 answer = 0;
    inflate_stream::Status status;
    for (;;) {
        const u8* in = s->next_in;
        status = inflate_stream::run(&u->stream, &in, in + s->avail_in, MUTANT(2) ? to : u->start, &out, end);
        const u32 took = static_cast<u32>(in - s->next_in);
        s->next_in = in;
        s->avail_in -= took;
        s->total_in += took;
        if (status == inflate_stream::Status::kEnd && !MUTANT(4)) s->over = 1;
        if (status == inflate_stream::Status::kBad) {
            u->wrong = 1;
            s->methods->set_error(s, kWrongData);
            count(out < end ? g_broken : g_other_sum, 1);  // (a file that is whole but for its checksum is taken as it is, as ever)
        }
        if (status != inflate_stream::Status::kMore || (out == end && !MUTANT(10))) break;
        // All that came is taken, but for the first part of a symbol or of a
        // block's header. Only now is the input asked, and only with room
        // left, as the game's version asks it: there are inputs that answer
        // with an error past their last byte.
        const s32 n = ask(s);
        if (n < 0) answer = -1;
        if (n <= 0 || MUTANT(3)) break;
    }
    const u32 made = static_cast<u32>(out - to);
    s->total_out += made;
    s->next_out = nullptr;
    s->avail_out = 0;
    s->unread = status == inflate_stream::Status::kMore ? 0 : s->avail_in;
    return answer ? answer : static_cast<s32>(made);
}

DECOMP_LEAF u32 step(Reader* r, u32 one) {
    Stream* const s = r->stream;
    if (!s || (r->sink && !MUTANT(5)) || reinterpret_cast<u64>(s->methods) != game_address(kInflateStream) || !s->state) return leave(r, one);
    if (!s->methods->is_open(s)) return 1;
    if (!r->to) return kNoDestination;
    State* const u = s->state;
    if (u->mode != kOurs) {
        const bool begun = u->mode || u->window || s->total_in || s->total_out || s->avail_in || s->over;
        if (begun || !s->buffer || s->buffer_size <= 2 * inflate_stream::kMostLeft) return leave(r, one);
        u->mode = kOurs;
        u->wrong = 0;
        u->start = r->to;
        inflate_stream::begin(&u->stream);
        count(g_files, 1);
        // The whole file is about to be written there (memory/game_memcpy.cpp).
        write_watch_release(r->to, r->left);
    }
    const u64 began = __rdtsc(), in0 = s->total_in, out0 = s->total_out;
    u32 answer = 1;
    while (r->left) {
        const s32 n = read(s, r->to, static_cast<u32>(r->left));
        r->methods->set_error(r, s->methods->error(s));
        if (n < 0) {
            if (MUTANT(6)) answer = 0;
            break;
        }
        r->to += n;
        r->left -= static_cast<u64>(static_cast<s64>(n));
        if (r->error && !MUTANT(7)) {
            answer = kReadFailed;
            break;
        }
        if (!n || (one && !MUTANT(8))) {
            answer = 0;
            break;
        }
    }
    count(g_packed, s->total_in - in0);
    count(g_unpacked, s->total_out - out0);
    if (answer && !MUTANT(9)) game_function<GUEST_ABI void (*)(Reader*)>(kClose)(r);
    count(g_ticks, __rdtsc() - began);
    return answer;
}

void report() {
    const UnpackTotals t = unpack_totals();
    const double s = static_cast<double>(t.ticks) / task_loop_ticks_per_ms() / 1000.0, mib = static_cast<double>(t.unpacked) / 1048576.0;
    host_log("decomp: the packed files: %llu unpacked, %.0f MiB to %.0f, in %.2f s of the game's threads (%.0f MiB/s a thread); %llu broken, %llu with "
             "another checksum than their own; %llu calls left to the game's version",
             static_cast<ull>(t.files), static_cast<double>(t.packed) / 1048576.0, mib, s, s > 0 ? mib / s : 0.0, static_cast<ull>(t.broken),
             static_cast<ull>(g_other_sum.load()), static_cast<ull>(g_left_alone.load()));
}

}  // namespace

UnpackTotals unpack_totals() {
    return {g_files.load(std::memory_order_relaxed), g_packed.load(std::memory_order_relaxed), g_unpacked.load(std::memory_order_relaxed),
            g_ticks.load(std::memory_order_relaxed), g_broken.load(std::memory_order_relaxed)};
}

void decomp_files_unpack_add() {
    DecompFunction fn{"sub_2a19910", "files", kStep, kEntry, sizeof kEntry, reinterpret_cast<void*>(&step), DecompKind::Leaf,
                      reinterpret_cast<void**>(&g_game_step)};
    fn.report = &report;
    decomp_add(fn);
}
