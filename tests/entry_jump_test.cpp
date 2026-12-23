// A hook placed at a function's entry while other threads run it (engine/entry_jump.h): each call answers as the function
// does or as the hook does, and none runs into a half-changed entry - 4,000 times over, with four times the threads the
// processors they are kept on can run, so that the system puts them to sleep anywhere in it. The control, in a process of
// its own: the whole jump written front to back, as the hooks were until v0.2.42, ends it by a fault.
#include "engine/entry_jump.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

namespace {

int g_failed = 0;
#define CHECK(what)                                                     \
    do {                                                                \
        if (!(what)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #what); \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

// The function, its entry as the game's are: push rbp; mov rbp, rsp; push r15; pop r15; pop rbp; mov eax, 1 - fourteen
// bytes - and a return.
constexpr std::uint8_t kEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x5f, 0x5d, 0xb8, 0x01, 0x00, 0x00, 0x00};
constexpr std::uint8_t kReturn[] = {0xc3};
// The hook: eax = 2; and a second one's: eax = 3.
constexpr std::uint8_t kHook[] = {0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3};
constexpr std::uint8_t kSecond[] = {0xb8, 0x03, 0x00, 0x00, 0x00, 0xc3};
static_assert(sizeof(kEntry) == entry_jump::kBytes);

// Pages to run code from at exactly `at` (null: wherever, in the low 2 GiB, whose gates are below 4 GiB).
std::uint8_t* code_pages(std::uint64_t at) {
    const int where = at ? MAP_FIXED_NOREPLACE : MAP_32BIT;
    void* const p = mmap(reinterpret_cast<void*>(at), 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | where, -1, 0);
    if (p == MAP_FAILED || (at && p != reinterpret_cast<void*>(at))) {
        std::printf("no pages to run code from at %#llx: skipped\n", static_cast<unsigned long long>(at));
        std::exit(77);
    }
    return static_cast<std::uint8_t*>(p);
}

// `rounds` times: the hook placed, a second one over it, and both taken back while `callers` threads call the function. The
// wrong answers.
std::uint64_t run(int rounds, int callers, bool front_to_back) {
    std::uint8_t* const page = code_pages(0);
    std::memcpy(page, kEntry, sizeof(kEntry));
    std::memcpy(page + sizeof(kEntry), kReturn, sizeof(kReturn));
    std::memcpy(page + 0x100, kHook, sizeof(kHook));
    std::memcpy(page + 0x140, kSecond, sizeof(kSecond));
    const auto fn = reinterpret_cast<int (*)()>(page);
    const std::uint64_t dest = reinterpret_cast<std::uint64_t>(page + 0x100), second = reinterpret_cast<std::uint64_t>(page + 0x140);
    const std::uint64_t gate_at = entry_jump::gate_of(page, reinterpret_cast<std::uint64_t>(page));
    std::uint8_t* const gate = code_pages(gate_at & ~0xfffull) + (gate_at & 0xfff);
    entry_jump::jump(gate, dest);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> wrong{0}, ones{0}, twos{0}, threes{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < callers; ++t) {
        threads.emplace_back([&] {
            std::uint64_t one = 0, two = 0, three = 0, bad = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const int got = fn();
                (got == 1 ? one : got == 2 ? two : got == 3 ? three : bad) += 1;
            }
            ones += one;
            twos += two;
            threes += three;
            wrong += bad;
        });
    }
    for (int i = 0; i < rounds; ++i) {
        if (front_to_back) {
            auto* const at = static_cast<volatile std::uint8_t*>(page);
            at[0] = 0xff;
            at[1] = 0x25;
            for (int k = 2; k < 6; ++k) at[k] = 0;
            for (int k = 0; k < 8; ++k) at[6 + k] = static_cast<std::uint8_t>(dest >> (8 * k));
        } else {
            entry_jump::write_first_byte(page);
        }
        for (int k = 0; k < 40; ++k) _mm_pause();
        if (i % 64 == 32) sched_yield();  // (the callers' turn on this processor: with the hook, and below without)
        if (front_to_back) {
            std::memcpy(page, kEntry, sizeof(kEntry));
        } else {
            wrong += entry_jump::dest_of(gate) != dest;
            entry_jump::lead_to(gate, second);
            for (int k = 0; k < 40; ++k) _mm_pause();
            if (i % 64 == 48) sched_yield();
            *static_cast<volatile std::uint8_t*>(page) = kEntry[0];
            entry_jump::lead_to(gate, dest);
        }
        for (int k = 0; k < 40; ++k) _mm_pause();
        if (i % 64 == 0) sched_yield();
    }
    stop = true;
    for (std::thread& t : threads) t.join();
    if (!front_to_back)
        std::printf("%d rounds, %d threads: %llu calls answered by the function, %llu by the hook, %llu by the second, %llu wrong\n",
                    rounds, callers, static_cast<unsigned long long>(ones.load()), static_cast<unsigned long long>(twos.load()),
                    static_cast<unsigned long long>(threes.load()), static_cast<unsigned long long>(wrong.load()));
    return wrong + (ones ? 0 : 1) + (twos ? 0 : 1) + (front_to_back || threes ? 0 : 1);
}

// Where a function's gate is, and which entries have none.
void gates() {
    CHECK(entry_jump::gate_of(kEntry, 0x1000000) == 0x1000000 + 5 + 0x41e58948ull);
    CHECK(entry_jump::gate_of(kEntry, 0x301000000) == 0x301000000 + 5 + 0x41e58948ull);
    const std::uint8_t back[] = {0x53, 0xfb, 0xff, 0xff, 0xff};  // push rbx, and a distance of -5
    CHECK(entry_jump::gate_of(back, 0x1000000) == 0x1000000);
    // The gate's address over two cache lines: none (55 41 57 41 56 in the last quarter of one).
    const std::uint8_t frameless[] = {0x55, 0x41, 0x57, 0x41, 0x56};
    CHECK(entry_jump::gate_of(frameless, 0x1000020) == 0x1000020 + 5 + 0x56415741ull);
    CHECK(entry_jump::gate_of(frameless, 0x1000030) == 0);
    for (const std::uint8_t first : {0x41, 0x48, 0xe9, 0xc5, 0x58, 0x90}) {
        const std::uint8_t other[] = {first, 0x57, 0x41, 0x56, 0x41};
        CHECK(entry_jump::gate_of(other, 0x1000000) == 0);
    }
}

// The whole jump, for an entry without a gate: its bytes, the traps behind it, and a call through it.
void whole() {
    std::uint8_t* const page = code_pages(0);
    std::memset(page, 0x90, 32);
    std::memcpy(page + 0x100, kHook, sizeof(kHook));
    entry_jump::write_whole(page, 17, reinterpret_cast<std::uint64_t>(page + 0x100));
    CHECK(page[14] == 0xcc && page[15] == 0xcc && page[16] == 0xcc && page[17] == 0x90);
    CHECK(reinterpret_cast<int (*)()>(page)() == 2);
    CHECK(entry_jump::is_jump(page) && !entry_jump::is_jump(page + 1) && !entry_jump::is_jump(kEntry));
    CHECK(entry_jump::in_one_line(0x1000) && entry_jump::in_one_line(0x1032) && !entry_jump::in_one_line(0x1033) &&
          !entry_jump::in_one_line(0x1039) && entry_jump::in_one_line(0x103a));

    // A second hook over it leads it on: nothing behind it is touched, where the first one's way back leads - and that
    // while others call it.
    std::memcpy(page + 0x140, kSecond, sizeof(kSecond));
    const std::uint64_t first = entry_jump::dest_of(page), second = reinterpret_cast<std::uint64_t>(page + 0x140);
    CHECK(first == reinterpret_cast<std::uint64_t>(page + 0x100));
    std::uint8_t behind[32];
    std::memcpy(behind, page + entry_jump::kBytes, sizeof(behind));
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> twos{0}, threes{0}, wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 3; ++t) {
        threads.emplace_back([&] {
            std::uint64_t two = 0, three = 0, bad = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const int got = reinterpret_cast<int (*)()>(page)();
                (got == 2 ? two : got == 3 ? three : bad) += 1;
            }
            twos += two;
            threes += three;
            wrong += bad;
        });
    }
    for (int k = 0; k < 40000; ++k) {
        entry_jump::lead_to(page, k & 1 ? first : second);
        for (int w = 0; w < 20; ++w) _mm_pause();
        if (k % 256 == 0) sched_yield();
    }
    stop = true;
    for (std::thread& t : threads) t.join();
    CHECK(wrong == 0 && twos + threes > 0);
    CHECK(std::memcmp(behind, page + entry_jump::kBytes, sizeof(behind)) == 0);
}

}  // namespace

int main() {
    std::fflush(stdout);
    // The control first, while this process has one thread.
    const pid_t child = fork();
    if (child == 0) {
        prctl(PR_SET_DUMPABLE, 0);  // (its fault leaves no core file)
        _exit(run(20000, 3, true) ? 3 : 0);
    }
    int status = 0;
    waitpid(child, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 77) return 77;
    const bool caught = !WIFEXITED(status) || WEXITSTATUS(status) != 0;
    std::printf("the control (front to back): %s\n", caught ? "faulted, as it should" : "nothing happened (one processor thread?)");
    gates();
    whole();
    // Eight callers and this thread on two processors of those the test may run on.
    cpu_set_t may, two;
    CPU_ZERO(&two);
    if (sched_getaffinity(0, sizeof(may), &may) == 0) {
        for (int c = 0; c < CPU_SETSIZE && CPU_COUNT(&two) < 2; ++c)
            if (CPU_ISSET(c, &may)) CPU_SET(c, &two);
        sched_setaffinity(0, sizeof(two), &two);
    }
    CHECK(run(4000, 8, false) == 0);
    if (g_failed) return 1;
    std::printf("entry jump: all checks passed\n");
    return 0;
}
