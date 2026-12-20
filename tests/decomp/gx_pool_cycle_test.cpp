// GX's block pool as the game runs it - its init 0x2aa9b50, the draw tables'
// sub-allocator 0x2aaddc0 and the walk 0x2aaa860, all the game's code - with
// our releases (decomp/gx/block_release.cpp, host-completion tokens) and the
// host completions (host/host_completions.cpp) that store their 4, driven
// through the ways a node of the pool comes to be on a release list and in the
// free list at once - after which the walk, which follows a release list by
// +0x28 until it ends, runs into the free list (circular, through the sentinel
// at pool + 0x68) and never returns.
//
// A. A block held while its state word reads 0. The sub-allocator keeps the
//    bytes it has carved from a block in the block's state word; a request of
//    0 bytes with no partial block takes a fresh block that reads 0 - free, to
//    the walk's merges. Its neighbour's release comes free: the walk merges the
//    held block too, and its node goes back to the node allocator. The
//    holder's flush releases it anyway; a later hand-out takes the same node
//    from the node allocator for its free remainder (state 0, +0x28 a link of
//    the free list) - and the release list +0x98 runs into the free list.
//    Checked: the game's walk then never returns (in a child, given 2 s); the
//    pool's check (decomp/gx/pool_check.cpp) first, it sets the list aside and
//    the walk returns.
// B. A release's window. Our release stores the node's state, then pushes it
//    (the game's pushes, then stores): a walk on another thread right after the
//    push - run here at the release's seam - finds the release's 2 and keeps
//    the node. The holder's state there would be the bytes used, 4 for a block
//    holding one 4-byte table: done, to the walk, which would free the block
//    under its release. The game's order (the release's mutant 6) is caught.
// C. A node pushed twice (a release list that closes on itself): the check
//    finds the cycle and sets the list aside; the walk returns.
// Then the check's own mistakes, one at a time, must be caught. Skips without
// the 1.09 eboot.
#define DECOMP_GX_BLOCK_RELEASE_MUTANTS
#include "decomp/gx/block_release.cpp"
#include "host/host_completions.h"
#include "log.h"

#include "eboot_kit.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

int g_release_mutant = 0;
void (*g_release_seam)(std::uint64_t pool, std::uint64_t list, std::uint64_t node) = nullptr;
int g_pool_check_mutant = 0;  // decomp/gx/pool_check.cpp, built with DECOMP_GX_POOL_CHECK_MUTANTS

namespace {

constexpr u64 kPoolInit = 0x2aa9b50;  // (pool, allocator, region, bytes)
constexpr u64 kTables = 0x2aaddc0;    // (sub-allocator, &cb, bytes) -> the table's address
constexpr u64 kWalk = 0x2aaa860;      // (pool, &cb)
using InitFn = GUEST_ABI u64 (*)(u64, u64, u64, u64);
using TablesFn = GUEST_ABI u64 (*)(u64, u64, u64);
using WalkFn = GUEST_ABI u64 (*)(u64, u64);

int g_failed = 0;
bool g_quiet = false;
void check_that(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check_that((x), #x, __LINE__)

// The node allocator's backing (its allocator's vtable +0x58 allocate, +0x70 free) and the pool's lock (+0x18, +0x28).
GUEST_ABI u64 fake_alloc(u64, u64 bytes, u64 align, u64) {
    const std::size_t a = align < 16 ? 16 : static_cast<std::size_t>(align);
    void* p = std::aligned_alloc(a, (static_cast<std::size_t>(bytes) + a - 1) / a * a);
    std::memset(p, 0xcd, static_cast<std::size_t>(bytes));
    return reinterpret_cast<u64>(p);
}
GUEST_ABI void fake_free(u64, u64 p) { std::free(reinterpret_cast<void*>(static_cast<std::uintptr_t>(p))); }
GUEST_ABI u64 fake_lock(u64, u64) { return 0; }
GUEST_ABI u64 fake_unlock(u64) { return 0; }
alignas(16) u64 g_alloc_vtable[32], g_lock_vtable[16];
alignas(16) u64 g_allocator[2];

struct alignas(64) Pool {
    u8 bytes[0x100] = {};
    u64 at() { return reinterpret_cast<u64>(bytes); }
};
// A context as far as the walk's end and the sub-allocator reach it: the
// command buffer object at +0x10 ({+0 start, +8 end, +0x10 the write pointer,
// +0x18 its refill, +0x20 the refill's argument}), the sub-allocator at
// +0xb3e0 ({+0 the pool, +8 + 8 * class the partial lists, +0x88 the full
// list, +0x90 the classes' mask}).
struct alignas(64) Context {
    u8 bytes[0xb600] = {};
    std::vector<u8> chunk = std::vector<u8>(1 << 16);
    u64 cb_ref = 0;  // what the sub-allocator and the releases are handed: where the command buffer is
    u64 at() { return reinterpret_cast<u64>(bytes); }
    u64 cb() { return at() + 0x10; }
    u64 tables() { return at() + 0xb3e0; }
};
GUEST_ABI u64 no_refill(u64, u32, u64, u64) { return 0; }

void context_init(Context& c, Pool& p) {
    std::memset(c.bytes, 0, sizeof c.bytes);
    const u64 chunk = reinterpret_cast<u64>(c.chunk.data());
    store<u64>(c.cb() + 0x0, chunk);
    store<u64>(c.cb() + 0x8, chunk + c.chunk.size());
    store<u64>(c.cb() + 0x10, chunk);
    store<u64>(c.cb() + 0x18, reinterpret_cast<u64>(&no_refill));
    store<u64>(c.tables(), p.at());
    c.cb_ref = c.cb();
}

void pool_init(Pool& p, u64 region) {
    std::memset(p.bytes, 0, sizeof p.bytes);
    store<u64>(p.at() + 0xd8, reinterpret_cast<u64>(g_lock_vtable));
    const u64 made = eboot_kit::fn<InitFn>(kPoolInit)(p.at(), reinterpret_cast<u64>(g_allocator), region, 0x400000ull);
    CHECK(made != 0);
}

u64 table(Context& c, u64 bytes) { return eboot_kit::fn<TablesFn>(kTables)(c.tables(), reinterpret_cast<u64>(&c.cb_ref), bytes); }
// The sub-allocator's block on a class's partial list, and the full list's head.
u64 partial(Context& c, int cls) { return load<u64>(c.tables() + 8 + 8ull * static_cast<u64>(cls)); }
u64 full(Context& c) { return load<u64>(c.tables() + 0x88); }

// The context's flush as GX's (ours, decomp/gx/draw.cpp): every block its
// sub-allocator holds released through ours, the lists cleared.
void flush_tables(Context& c) {
    const u64 t = c.tables();
    for (u32 bits = load<u32>(t + 0x90); bits;) {
        const u32 slot = static_cast<u32>(__builtin_ctz(bits));
        for (u64 node = load<u64>(t + 8 + 8ull * slot); node;) {
            const u64 next = load<u64>(node + 0x28);
            gx_block_pool_release_node_push(load<u64>(t), reinterpret_cast<u64>(&c.cb_ref), node);
            node = next;
        }
        store<u64>(t + 8 + 8ull * slot, 0);
        bits -= 1u << slot;
    }
    store<u32>(t + 0x90, 0);
    for (u64 node = load<u64>(t + 0x88); node;) {
        const u64 next = load<u64>(node + 0x28);
        gx_block_pool_release_node_push(load<u64>(t), reinterpret_cast<u64>(&c.cb_ref), node);
        node = next;
    }
    store<u64>(t + 0x88, 0);
}

u64 write_pointer(Context& c) { return load<u64>(c.cb() + 0x10); }

// The command processor's part, then the GPU's: the tokens our releases wrote
// into the context's buffer since `from`, each queued with submission `due`,
// and that submission run (as the reclaim's apply before its walk).
void tokens_run(Context& c, u64 from, u64 due) {
    const u64 to = write_pointer(c);
    for (u64 p = from; p + 16 <= to;) {
        const u32 hdr = load<u32>(p);
        const u32 n = ((hdr >> 16) & 0x3fff) + 1;
        if (((hdr >> 8) & 0xff) == 0x10 && n >= 3 && load<u32>(p + 4) == kGxReleaseMagic)
            host_completions::add(host_completions::kPoolRelease, due, load<u32>(p + 8) | (static_cast<u64>(load<u32>(p + 12)) << 32), 4, 4);
        p += 4 * (1 + n);
    }
    host_completions::apply(due + 1);
}

void walk(Pool& p, Context& c) {
    u64 holder = c.cb();
    eboot_kit::fn<WalkFn>(kWalk)(p.at(), reinterpret_cast<u64>(&holder));
}

// Where a child's walk was when its time ran out.
void on_alarm(int, siginfo_t*, void* uc) {
    const auto* ctx = static_cast<const ucontext_t*>(uc);
    char b[96];
    const int n = std::snprintf(b, sizeof b, "    (the walk was at 0x%llx after 2 s)\n", static_cast<unsigned long long>(ctx->uc_mcontext.gregs[REG_RIP]));
    if (n > 0 && !g_quiet) (void)!write(1, b, static_cast<std::size_t>(n));
    _exit(3);
}
// The game's walk in a child, the pool's check first if asked.
enum WalkEnd { kReturned, kNeverReturned, kCrashed };
WalkEnd walk_in_child(Pool& p, Context& c, bool check) {
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        struct sigaction sa {};
        sa.sa_sigaction = &on_alarm;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGALRM, &sa, nullptr);
        alarm(2);
        if (check) decomp_gx_pool_check_lists(p.at());
        walk(p, c);
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) return kReturned;
    if (WIFEXITED(st) && WEXITSTATUS(st) == 3) return kNeverReturned;
    return kCrashed;
}
const char* end_name(WalkEnd e) { return e == kReturned ? "returns" : e == kNeverReturned ? "never returns" : "crashes"; }

void test_route_a() {
    static Pool pool;
    static Context a, b, c, d;
    pool_init(pool, 0x143400040ull);
    for (Context* x : {&a, &b, &c, &d}) context_init(*x, pool);
    table(b, 0x100);  // N: b's block (class 15: 0x10000 - 0x100 left)
    const u64 n_node = partial(b, 15);
    table(a, 0);  // H: a's, right after N - a fresh block for 0 bytes, on a's full list
    const u64 h_node = full(a);
    CHECK(n_node && h_node && load<u64>(n_node + 0x18) == h_node);
    CHECK(load<u64>(h_node) == 0);  // held, and reading free
    const u64 from = write_pointer(b);
    flush_tables(b);         // N released
    tokens_run(b, from, 0);  // its submission run: N's 4 stored
    walk(pool, b);           // N freed - and H, the neighbour reading 0, merged with it
    flush_tables(a);         // a's flush releases H all the same
    table(c, 0x100);         // two hand-outs: the second's free remainder takes its node from the node allocator - H's
    table(d, 0x100);
    // H's node is the release list's head and the free list's only node: +0x28 runs to the sentinel.
    CHECK(load<u64>(pool.at() + 0x98) == h_node);
    CHECK(load<u64>(h_node) == 0);
    CHECK(load<u64>(h_node + 0x28) == pool.at() + 0x68);
    const WalkEnd bare = walk_in_child(pool, d, false);
    if (!g_quiet) std::printf("  A: a block held at 0 bytes, merged away and released: the game's walk alone %s\n", end_name(bare));
    CHECK(bare == kNeverReturned);
    decomp_gx::g_pool_check = true;
    const WalkEnd checked = walk_in_child(pool, d, true);
    decomp_gx::g_pool_check = false;
    if (!g_quiet) std::printf("  A: with the pool's check first, the walk %s\n", end_name(checked));
    CHECK(checked == kReturned);
}

// Route B: X holds a single 4-byte table (its state word 4); its release, with
// the game's walk run the moment X is on the list.
Pool* g_seam_pool = nullptr;
Context* g_seam_ctx = nullptr;
void test_route_b() {
    static Pool pool;
    static Context a, b;
    pool_init(pool, 0x153400040ull);
    context_init(a, pool);
    context_init(b, pool);
    table(a, 4);
    const u64 x = partial(a, 15);
    CHECK(x && load<u64>(x) == 4);
    const u64 in_use = load<u64>(pool.at() + 0xc8);
    g_seam_pool = &pool;
    g_seam_ctx = &b;
    g_release_seam = [](std::uint64_t, std::uint64_t, std::uint64_t) { walk(*g_seam_pool, *g_seam_ctx); };
    flush_tables(a);
    g_release_seam = nullptr;
    // The walk kept X: still out, still the list's, its state the release's 2.
    CHECK(load<u64>(pool.at() + 0xc8) == in_use);
    CHECK(load<u64>(pool.at() + 0x98) == x);
    CHECK(load<u64>(x) == 2);
    if (!g_quiet) std::printf("  B: a walk inside a release finds the release's state and keeps the block\n");
}

// Route C: a node pushed twice.
void test_route_c() {
    static Pool pool;
    static Context a;
    pool_init(pool, 0x163400040ull);
    context_init(a, pool);
    table(a, 0x100);
    const u64 y = partial(a, 15);
    gx_block_pool_release_node_push(pool.at(), reinterpret_cast<u64>(&a.cb_ref), y);
    gx_block_pool_release_node_push(pool.at(), reinterpret_cast<u64>(&a.cb_ref), y);  // y -> y
    CHECK(load<u64>(y + 0x28) == y);
    CHECK(walk_in_child(pool, a, false) == kNeverReturned);
    decomp_gx::g_pool_check = true;
    CHECK(walk_in_child(pool, a, true) == kReturned);
    CHECK(!decomp_gx_pool_check_lists(pool.at()));  // in this process too: found, the list set aside
    CHECK(load<u64>(pool.at() + 0x98) == 0);
    decomp_gx::g_pool_check = false;
    if (!g_quiet) std::printf("  C: a node pushed twice: the check sets its list aside and the walk returns\n");
}

int run_all() {
    const int before = g_failed;
    host_completions::test_reset();
    test_route_a();
    test_route_b();
    test_route_c();
    return g_failed - before;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    eboot_kit::load("gx_pool_cycle_test");
    g_alloc_vtable[0x58 / 8] = reinterpret_cast<u64>(&fake_alloc);
    g_alloc_vtable[0x70 / 8] = reinterpret_cast<u64>(&fake_free);
    g_allocator[0] = reinterpret_cast<u64>(g_alloc_vtable);
    g_lock_vtable[0x18 / 8] = reinterpret_cast<u64>(&fake_lock);
    g_lock_vtable[0x28 / 8] = reinterpret_cast<u64>(&fake_unlock);
    decomp_gx::g_release_mode = 1;
    host_log_decide(true);  // the check's lines, as a player's log would hold them (to stderr)
    if (run_all()) {
        std::printf("gx_pool_cycle: FAILED\n");
        return 1;
    }
    struct Mistake {
        int* knob;
        int value;
        const char* what;
    };
    const Mistake kMistakes[] = {
        {&g_release_mutant, 6, "the release's push before its state (the game's order)"},
        {&g_pool_check_mutant, 1, "the check finding a cycle and not setting the list aside"},
        {&g_pool_check_mutant, 2, "the check following the shared lists only"},
    };
    int missed = 0;
    host_log_decide(false);
    for (const Mistake& m : kMistakes) {
        *m.knob = m.value;
        g_quiet = true;
        const int bad = run_all();
        g_quiet = false;
        *m.knob = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake (%s) caught: %d checks failed\n", m.what, bad);
        } else {
            std::printf("FAIL: mistake (%s) not caught\n", m.what);
            ++missed;
        }
    }
    std::printf("gx_pool_cycle: the routes to a release list running into the free list, and the check that sets it aside; %d "
                "mistakes not caught: %s\n",
                missed, missed ? "FAILED" : "ok");
    return missed ? 1 : 0;
}
