// Exact decoding of 16-bit half floats in SPIR-V, shared by the translator and
// the lifter.
//
// GCN's packed exports (v_cvt_pkrtz_f16_f32, then exp ... compr) and
// v_cvt_f32_f16 carry half floats. Decoded with GLSL.std.450
// UnpackHalf2x16, a driver may fold UnpackHalf2x16(PackHalf2x16(x)) back to x
// and so drop the half-precision rounding, depending on what lies between the
// two: on the RTX 4070 driver most translated shaders were folded and
// 3eaa5555+dbeccd9c was not, so the same export differed by one target quantum
// between translation and lift.
// Decoding with exact integer and ldexp operations cannot be folded, so every
// pipeline keeps the rounding and the two builders agree on any driver.
#pragma once

#include "gcn/spirv.h"

namespace gcn {

struct SpvScalarTypes {
    spv::Id t_bool = 0, t_u32 = 0, t_i32 = 0, t_f32 = 0;
};

// The half in `h` (a u32 below 0x10000) as f32: what UnpackHalf2x16 gives for
// it, with infinities and a quiet NaN for exponent 31.
spv::Id emit_unpack_half16(spv::Module& m, const SpvScalarTypes& t, spv::Id h);

// The f32 `x` rounded toward zero to half precision, as v_cvt_pkrtz_f16_f32 and
// then the decode above leave it, without the pack: for a compressed export of
// floats the program packed itself, where decoding the pack was ~18 operations
// a component. Integer operations, which a driver cannot fold. The same for
// magnitudes from half's smallest normal (2^-14) up, zeros, infinities and
// NaNs; a finite magnitude past half's largest becomes it. Below 2^-14, where
// the half is denormal, the result keeps ten bits of mantissa instead: it
// differs by less than 2^-24, and the target's own conversion follows.
// `wide`: a bool, whether the export's target can hold a magnitude past
// half's largest, 65504 (kWideTargetSpecId, translate.h). Where it cannot, a
// finite value past it and 65504 itself reach the target as the same value, so
// clearing the low 13 bits is the whole rounding: one operation where the
// clamp makes it five. 0: any target.
spv::Id emit_rtz_half(spv::Module& m, const SpvScalarTypes& t, spv::Id x, spv::Id wide = 0);
// How compressed exports of a pair the program packed round it: emit_rtz_half,
// by the target (the default); the same for every target, in the integer
// operations of before (BBHOST_EXPORT_RTZ=old) or as if none were wide (=mask,
// a measurement: wrong past 65504 in a wide target); or by decoding the pack
// (=0).
enum class ExportRtz { kDecode, kOld, kByTarget, kMask };
ExportRtz export_rtz_mode();
inline bool export_rtz_on() { return export_rtz_mode() != ExportRtz::kDecode; }
// Half rounding by the device itself (set by the host, off until it is): the
// device converts f32 to f16 rounding toward zero under the module's
// RoundingModeRTZ 16 and keeps f16 denormals (DenormPreserve 16), so
// v_cvt_pkrtz_f16_f32 and the compressed exports that read it are two native
// conversions a pair instead of emit_rtz_half / emit_unpack_half16's integer
// operations - exactly GCN's round toward zero, denormals included.
void set_native_half_rtz(bool on);
bool native_half_rtz();  // and export_rtz_on()
// What a device says of its float controls (VkPhysicalDeviceVulkan12Features
// and Properties, read by the host and tools/pipeline_probe.cpp), for whether
// it rounds halves itself.
struct HalfRtzSupport {
    bool float16 = false;            // shaderFloat16
    bool rtz16 = false;              // shaderRoundingModeRTZFloat16
    bool denorm_preserve16 = false;  // shaderDenormPreserveFloat16
    bool rounding_apart = false;     // roundingModeIndependence is not NONE
};
// Whether it does (set_native_half_rtz's value before BBHOST_HALF_NATIVE=0): the
// three features, and a rounding mode for 16-bit floats that may differ from
// 32-bit floats'. With roundingModeIndependence NONE every width's rounding
// mode must be set identically, and the module's RoundingModeRTZ 16 alone,
// with the f32 arithmetic left to round to nearest, is not something such a
// device takes: Intel's drivers report NONE (the Arc's under Windows, and
// Mesa's ANV), and on an Arc B580 the lights' accumulation came out in wrong
// blue blocks that the frame's post-processing blew out (issue #48), where the
// integer form draws it right. 32_BIT_ONLY (AMD's, RADV's) is enough: the f16
// mode is shared with f64 alone, and neither builder writes 64-bit floats.
bool device_rounds_half_rtz(const HalfRtzSupport& s);
// Whether a program may run under RoundingModeRTZ 16: its only conversion to
// f16 is v_cvt_pkrtz_f16_f32 (no v_cvt_f16_f32, which rounds to nearest, and
// no 16-bit float buffer stores).
bool program_allows_native_half_rtz(const struct Program& prog);
// Whether the legacy multiply's zero rule is written as DXVK writes D3D9's,
// min(|a|, |b|) == 0 - Mesa's compiler makes it one v_mul_legacy_f32 - or as
// a == 0 || b == 0. AMD's own compiler matches neither to its native
// instruction, and there the select is cheaper: an operand's compare serves
// every multiply it is in (a normalize's three share the length's), where each
// min is its own - the main light shader's 741 vector instructions were 711.
// The host sets the device's form (set_legacy_mul_select: true on AMD's
// drivers) before any translation; BBHOST_LEGACY_MUL=min or =select forces one.
bool legacy_mul_min_form();
void set_legacy_mul_select(bool on);
bool legacy_mul_plain();  // BBHOST_LEGACY_MUL=plain: a plain multiply (a measurement)

}  // namespace gcn
