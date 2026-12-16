// Which devices round halves themselves (gcn/half.h device_rounds_half_rtz):
// the float controls as real devices report them, and each one the decision
// rests on taken away in turn. No GPU: the host and tools/pipeline_probe.cpp
// read these from the device and hand them over as they are here.
#include "gcn/half.h"

#include <cstdio>

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// Every feature there, and the rounding modes as apart as `apart` says.
gcn::HalfRtzSupport full(bool apart) { return {true, true, true, apart}; }

}  // namespace

int main() {
    // roundingModeIndependence 32_BIT_ONLY or ALL: f16's mode may differ from f32's.
    expect(gcn::device_rounds_half_rtz(full(true)), "a device whose f16 rounding mode is its own rounds halves itself");
    // NONE, the three features there all the same: Intel's Arc B580 under
    // Windows (101.8331), whose light accumulation came out wrong (issue #48).
    expect(!gcn::device_rounds_half_rtz(full(false)), "a device that sets every width's rounding mode alike keeps the integer form");
    // Each feature gone, the modes apart.
    gcn::HalfRtzSupport s = full(true);
    s.float16 = false;
    expect(!gcn::device_rounds_half_rtz(s), "no shaderFloat16: the integer form");
    s = full(true);
    s.rtz16 = false;
    expect(!gcn::device_rounds_half_rtz(s), "no shaderRoundingModeRTZFloat16: the integer form");
    s = full(true);
    s.denorm_preserve16 = false;
    expect(!gcn::device_rounds_half_rtz(s), "no shaderDenormPreserveFloat16: the integer form");
    expect(!gcn::device_rounds_half_rtz({}), "nothing reported: the integer form");
    if (failures) return 1;
    std::printf("gcn_half_device_test ok\n");
    return 0;
}
