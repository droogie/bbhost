// Stage 7's switches (host/mw_native.h): a mode is 0, 1 or 2 as set and the
// switch's default otherwise - unset, empty, out of range or not one digit.
// BBHOST_SF_KNOWN_VERTEX defaults to 1 (Scaleform's vertex records copied as
// known memory).
#include "host/mw_native.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failed = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failed;
    }
}

}  // namespace

int main() {
    for (int fallback = 0; fallback <= 2; ++fallback) {
        check(mw_native::mode_of(nullptr, fallback) == fallback, "unset: the default");
        check(mw_native::mode_of("", fallback) == fallback, "empty: the default");
        check(mw_native::mode_of("0", fallback) == 0, "0 as set");
        check(mw_native::mode_of("1", fallback) == 1, "1 as set");
        check(mw_native::mode_of("2", fallback) == 2, "2 as set");
        check(mw_native::mode_of("3", fallback) == fallback, "out of range: the default");
        check(mw_native::mode_of("-1", fallback) == fallback, "negative: the default");
        check(mw_native::mode_of("10", fallback) == fallback, "two digits: the default");
        check(mw_native::mode_of("on", fallback) == fallback, "a word: the default");
    }
    setenv("BBHOST_MW_NATIVE_TEST_A", "0", 1);
    unsetenv("BBHOST_MW_NATIVE_TEST_B");
    check(mw_native::env_mode("BBHOST_MW_NATIVE_TEST_A", 1) == 0, "env: 0 turns a default-on switch off");
    check(mw_native::env_mode("BBHOST_MW_NATIVE_TEST_B", 1) == 1, "env: unset keeps the default");
    // The process's own switch, as the run reads it: unset here.
    unsetenv("BBHOST_SF_KNOWN_VERTEX");
    check(mw_native::sf_known_vertex() == 1, "BBHOST_SF_KNOWN_VERTEX defaults to 1");
    if (g_failed) return 1;
    std::printf("mw_native_test: ok\n");
    return 0;
}
