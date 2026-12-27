// The image's code pages opened, written and closed by two threads at once (core/memory.h): a page both have open is
// closed by the last of them, so neither writes into a closed one. (Until v0.2.42 the first to be done closed it, and the
// other's write faulted.) And: a page kept writable stays so while others open and close it, and a page nobody has open is
// closed - a write there is a fault again.
#include "core/memory.h"

#include <atomic>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(what)                                                     \
    do {                                                                \
        if (!(what)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #what); \
            ++g_failed;                                                 \
        }                                                               \
    } while (0)

thread_local sigjmp_buf t_back;
thread_local volatile bool t_trying = false;
void on_fault(int, siginfo_t*, void*) {
    if (!t_trying) _Exit(3);
    siglongjmp(t_back, 1);
}
// Whether a byte could be written at `p`.
bool wrote(volatile std::uint8_t* p, std::uint8_t b) {
    t_trying = true;
    const bool ok = sigsetjmp(t_back, 1) == 0;
    if (ok) *p = b;
    t_trying = false;
    return ok;
}

}  // namespace

int main() {
    struct sigaction sa{};
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);

    GuestMemory mem;
    constexpr std::uint64_t kPages = 8;
    if (!guest_alloc(&mem, 0x20000000, kPages * 0x1000)) return 1;
    auto* const base = static_cast<volatile std::uint8_t*>(mem.base);
    const std::uint64_t at = mem.slide;
    CHECK(guest_protect_rx(&mem, at, kPages * 0x1000));  // as the loader seals the code
    guest_mark_executable(&mem, at, kPages * 0x1000);
    CHECK(!wrote(base, 1));

    // One after the other, and one inside the other.
    CHECK(guest_protect_rwx(&mem, at + 0x1000, 0x2000));
    CHECK(wrote(base + 0x1000, 1) && wrote(base + 0x2fff, 1) && !wrote(base + 0xfff, 1) && !wrote(base + 0x3000, 1));
    CHECK(guest_protect_rwx(&mem, at + 0x2000, 0x2000));
    CHECK(guest_protect_rx(&mem, at + 0x1000, 0x2000));
    CHECK(!wrote(base + 0x1000, 1) && wrote(base + 0x2000, 1) && wrote(base + 0x3000, 1));
    CHECK(guest_protect_rx(&mem, at + 0x2000, 0x2000));
    for (std::uint64_t k = 0; k < kPages; ++k) CHECK(!wrote(base + k * 0x1000, 1));
    // For a value, within the code: open until it is closed.
    CHECK(guest_protect_rw(&mem, at + 0x4000, 0x1000));
    CHECK(wrote(base + 0x4000, 1));
    CHECK(guest_protect_rx(&mem, at + 0x4000, 0x1000));
    CHECK(!wrote(base + 0x4000, 1));

    // Two writers on one page, a third on a page kept writable, whose neighbours the first two close with theirs.
    guest_keep_writable(&mem, at + 0x6010);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> refused{0}, kept_refused{0}, written{0};
    std::vector<std::thread> t;
    for (int w = 0; w < 2; ++w) {
        t.emplace_back([&, w] {
            for (int k = 0; k < 20000; ++k) {
                if (!guest_protect_rwx(&mem, at + 0x5000, 0x2000)) refused += 1;
                if (!wrote(base + 0x5000 + 8 * w, static_cast<std::uint8_t>(k))) refused += 1;
                if (!guest_protect_rx(&mem, at + 0x5000, 0x2000)) refused += 1;
            }
        });
    }
    t.emplace_back([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            if (!wrote(base + 0x6010, 1)) kept_refused += 1;
            written += 1;
        }
    });
    t[0].join();
    t[1].join();
    stop = true;
    t[2].join();
    std::printf("code pages: %llu writes refused of 40000 beside each other, %llu of %llu on the page kept writable\n",
                static_cast<unsigned long long>(refused.load()), static_cast<unsigned long long>(kept_refused.load()),
                static_cast<unsigned long long>(written.load()));
    CHECK(refused == 0);
    CHECK(kept_refused == 0);
    CHECK(!wrote(base + 0x5000, 1));
    CHECK(wrote(base + 0x6010, 1));
    guest_free(&mem);
    if (g_failed) return 1;
    std::printf("code_pages_test: ok\n");
    return 0;
}
