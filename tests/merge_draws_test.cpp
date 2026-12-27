// Two draws over the whole screen made one (host/merge_draws.h): the second's
// pixel shader given the copy's colour, on small hand-made modules in the
// forms the renderer has them in (the lift's, and DXC's; with halves made by
// arithmetic, and by the device) and in ones that the
// rewrite must leave alone. Each rewrite is valid SPIR-V; keeps every
// instruction of the shader where it was; stores the fetched texel, at least 0,
// beside the alpha it had; and takes an image whose texels do not reach that
// alpha. A refusal leaves the module as it was.
// Then a first draw's pixel shader given the second's alpha: valid and kept in
// the same way, its colour stored as it was, and beside it, worked out here from
// the instructions put in, what the second draw's line gives for depths, scales
// and offsets of every kind.
// Where the device makes the halves, a value made one there has lost the digits
// a half does not have by an integer operation first, so that no driver rounds
// it together with the arithmetic it comes from (merge_draws.cpp, halved).
#include "gcn/spirv.h"
#include "host/merge_draws.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                                      \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s (%s)\n", __FILE__, __LINE__, #cond, g_case.c_str()); \
            ++g_failures;                                                                                \
        }                                                                                                \
    } while (0)

namespace {
using u32 = std::uint32_t;
std::string g_case;

spv_target_env env_of(const std::vector<u32>& m) { return m[1] >= 0x00010500u ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0; }

std::vector<u32> assemble(const std::string& text, spv_target_env env) {
    spvtools::SpirvTools tools(env);
    std::string said;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& p, const char* m) { said += std::to_string(p.line) + ": " + m + "\n"; });
    std::vector<u32> m;
    if (!tools.Assemble(text, &m, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS)) {
        std::fprintf(stderr, "%s: does not assemble: %s\n", g_case.c_str(), said.c_str());
        ++g_failures;
        return {};
    }
    return m;
}
bool valid(const std::vector<u32>& m) {
    spvtools::SpirvTools tools(env_of(m));
    std::string said;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* t) { said += t; });
    const bool ok = tools.Validate(m);
    if (!ok) std::fprintf(stderr, "%s: %s\n", g_case.c_str(), said.c_str());
    return ok;
}

// A module's instructions, each as its words.
std::vector<std::vector<u32>> instructions(const std::vector<u32>& m) {
    std::vector<std::vector<u32>> out;
    for (std::size_t i = 5; i < m.size() && m[i] >> 16; i += m[i] >> 16) out.emplace_back(m.begin() + static_cast<std::ptrdiff_t>(i), m.begin() + static_cast<std::ptrdiff_t>(i + (m[i] >> 16)));
    return out;
}
u32 op_of(const std::vector<u32>& i) { return i[0] & 0xffff; }

// What a rewrite put in, and the store of the output before it and after.
struct Rewrite {
    std::vector<std::vector<u32>> added;
    std::vector<u32> old_store, new_store;
};
// Valid SPIR-V, and every instruction it had, in its order; the entry point with more of an interface, the store with
// another value.
Rewrite check_kept(const std::vector<u32>& before, const std::vector<u32>& after) {
    CHECK(valid(after));
    const auto was = instructions(before), is = instructions(after);
    std::size_t at = 0;
    Rewrite r;
    auto &[added, old_store, new_store] = r;
    for (const auto& i : is) {
        bool same = at < was.size() && i == was[at];
        if (!same && at < was.size() && op_of(i) == op_of(was[at])) {
            if (op_of(i) == spv::OpEntryPoint) same = i.size() > was[at].size() && std::equal(was[at].begin() + 1, was[at].end(), i.begin() + 1);
            if (op_of(i) == spv::OpStore && i[1] == was[at][1]) same = true, old_store = was[at], new_store = i;
        }
        if (same) ++at;
        else added.push_back(i);
    }
    CHECK(at == was.size());
    CHECK(old_store.size() == 3 && new_store.size() == 3);
    return r;
}

// Whether value `id` is made a 16-bit float and back, by the device, of one whose digits past a half's an integer operation
// took off: that one's id, 0 where it is not so.
u32 halved_from(std::map<u32, std::vector<u32>>& def, u32 id) {
    u32 at = id;
    for (const u32 op : {spv::OpFConvert, spv::OpFConvert, spv::OpBitcast, spv::OpBitwiseAnd, spv::OpBitcast}) {
        const auto& i = def[at];
        if (i.size() < 4 || op_of(i) != op) return 0;
        if (op == spv::OpBitwiseAnd) {
            const auto& digits = def[i[4]];
            if (digits.size() != 4 || op_of(digits) != spv::OpConstant || digits[3] != 0xffffe000u) return 0;
        }
        at = i[3];
    }
    return at;
}

// A 32-bit float made a 16-bit one toward zero, small ones kept (what a device does under RoundingModeRTZ 16 and
// DenormPreserve 16), and back.
u32 to_half(float x) {
    const u32 b = std::bit_cast<u32>(x), sign = b >> 16 & 0x8000u, size = b & 0x7fffffffu;
    if (size > 0x7f800000u) return sign | 0x7e00u;
    if (size == 0x7f800000u) return sign | 0x7c00u;
    if (size >= 0x477fe000u) return sign | 0x7bffu;                                         // from 65504 on: the largest
    if (size >= 0x38800000u) return sign | (size - 0x38000000u) >> 13;                       // from 2^-14 on
    return sign | static_cast<u32>(std::trunc(std::ldexp(std::bit_cast<float>(size), 24)));  // steps of 2^-24
}
float from_half(u32 h) {
    const u32 size = h & 0x7fffu;
    const float x = size > 0x7c00u    ? std::numeric_limits<float>::quiet_NaN()
                    : size == 0x7c00u ? std::numeric_limits<float>::infinity()
                    : size >= 0x400u  ? std::bit_cast<float>((size << 13) + 0x38000000u)
                                      : std::ldexp(static_cast<float>(size), -24);
    return h & 0x8000u ? -x : x;
}
// A value as a stage puts it out to a 16-bit float target: by the device's conversion, or cut to one, toward zero - a finite
// one brought into their range first where the word's bit 0 says that the target is one.
u32 put_out(float v, u32 wide, bool device) {
    if (device) return std::bit_cast<u32>(from_half(to_half(v)));
    if (!(wide & 1)) return std::bit_cast<u32>(v) & 0xffffe000u;
    return std::isfinite(v) ? std::bit_cast<u32>(std::min(std::max(v, -65504.0f), 65504.0f)) & 0xffffe000u : std::bit_cast<u32>(v);
}
bool same_number(u32 got, u32 want) { return (want & 0x7fffffffu) > 0x7f800000u ? (got & 0x7fffffffu) > 0x7f800000u : got == want; }
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kSome[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.3333f, 1e-8f, 3.3e-5f, -6.1e-5f, -1e-41f, 65503.9f, 65504.0f, 65519.0f, -65520.0f, 70000.0f, -1e30f, kInf, -kInf, kNan};
float any_float(std::mt19937& rng) { return rng() % 4 ? kSome[rng() % std::size(kSome)] : std::bit_cast<float>(static_cast<u32>(rng())); }

using Value = std::array<u32, 4>;
// Value `want` of a rewrite, worked out from what it put in ahead of the store, for one pixel. `half`: the id of the 16-bit
// float type. `reads` answers for an instruction that reads something from outside (a load, a fetch, a sample), `elsewhere`
// for a value that was there before.
template <class Reads, class Elsewhere>
Value worked_out(const Rewrite& r, u32 want, u32 half, const Reads& reads, const Elsewhere& elsewhere) {
    std::map<u32, Value> v;
    const auto word = [&](u32 id) -> Value {
        const auto it = v.find(id);
        return it != v.end() ? it->second : elsewhere(id);
    };
    const auto f = [](u32 bits) { return std::bit_cast<float>(bits); };
    for (const auto& i : r.added) {
        const u32 op = op_of(i);
        if (op == spv::OpDecorate || op == spv::OpMemberDecorate || op == spv::OpExtInstImport || op == spv::OpVariable || (op >= spv::OpTypeVoid && op <= spv::OpTypeFunction)) continue;
        Value to{};
        switch (op) {
        case spv::OpAccessChain:
        case spv::OpSampledImage: break;
        case spv::OpLoad:
        case spv::OpImageFetch:
        case spv::OpImageSampleExplicitLod: to = reads(i, word); break;
        case spv::OpConstant: to = {i[3], 0, 0, 0}; break;
        case spv::OpCompositeExtract: to = {word(i[3])[i[4]], 0, 0, 0}; break;
        case spv::OpConstantComposite:
        case spv::OpCompositeConstruct:
            for (std::size_t k = 3; k < i.size(); ++k) to[k - 3] = word(i[k])[0];
            break;
        case spv::OpConvertFToS: to = {static_cast<u32>(static_cast<std::int32_t>(f(word(i[3])[0]))), 0, 0, 0}; break;
        case spv::OpFMul: to = {std::bit_cast<u32>(f(word(i[3])[0]) * f(word(i[4])[0])), 0, 0, 0}; break;
        case spv::OpIAdd: to = {word(i[3])[0] + word(i[4])[0], 0, 0, 0}; break;
        case spv::OpExtInst: {
            const float a = f(word(i[5])[0]), b = i.size() > 6 ? f(word(i[6])[0]) : 0.0f, c = i.size() > 7 ? f(word(i[7])[0]) : 0.0f;
            // (Of a number and none, NMin and NMax give the number.)
            const float least = std::isnan(a) ? b : std::isnan(b) ? a : std::min(a, b), most = std::isnan(a) ? b : std::isnan(b) ? a : std::max(a, b);
            const float x = i[4] == spv::GlslFma ? std::fma(a, b, c) : i[4] == spv::GlslNMin ? least : i[4] == spv::GlslNMax ? most : std::fabs(a);
            CHECK(i[4] == spv::GlslFma || i[4] == spv::GlslNMin || i[4] == spv::GlslNMax || i[4] == spv::GlslFAbs);
            to = {std::bit_cast<u32>(x), 0, 0, 0};
            break;
        }
        case spv::OpBitcast: to = word(i[3]); break;
        case spv::OpFConvert: to = {i[1] == half ? to_half(f(word(i[3])[0])) : std::bit_cast<u32>(from_half(word(i[3])[0])), 0, 0, 0}; break;
        case spv::OpBitwiseAnd: to = {word(i[3])[0] & word(i[4])[0], 0, 0, 0}; break;
        case spv::OpFOrdLessThan: to = {f(word(i[3])[0]) < f(word(i[4])[0]) ? 1u : 0u, 0, 0, 0}; break;
        case spv::OpINotEqual: to = {word(i[3])[0] != word(i[4])[0] ? 1u : 0u, 0, 0, 0}; break;
        case spv::OpSelect: to = word(i[3])[0] ? word(i[4]) : word(i[5]); break;
        default: CHECK(!"an instruction this does not run");
        }
        v[i[2]] = to;
        if (i[2] == want) return to;
    }
    CHECK(!"no such value among them");
    return {};
}

// What the rewrite promises of `after`, made from `before`; `aside`: the control's; `worked`: the operation the alpha comes
// from where the device makes it a half (0: elsewhere); `through`: of a scene through a filter, by the sampler named there.
void check_rewrite(const std::vector<u32>& before, const std::vector<u32>& after, u32 set, u32 binding, bool aside, u32 worked,
                   const merge_draws::Filtered* through = nullptr) {
    const auto [added, old_store, new_store] = check_kept(before, after);
    if (old_store.size() != 3 || new_store.size() != 3) return;
    const auto is = instructions(after);
    std::map<u32, std::vector<u32>> def;
    std::map<u32, u32> in_set, in_binding;
    for (const auto& i : is) {
        if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecDescriptorSet) in_set[i[1]] = i[3];
        if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecBinding) in_binding[i[1]] = i[3];
        if (i.size() >= 3 && op_of(i) != spv::OpStore && op_of(i) != spv::OpDecorate && op_of(i) != spv::OpMemberDecorate) def[i[2]] = i;
    }
    const auto& both = def[new_store[2]];
    CHECK(both.size() == 7 && op_of(both) == spv::OpCompositeConstruct);
    if (both.size() != 7) return;
    if (worked) {
        const u32 from = halved_from(def, both[6]);
        CHECK(from && !def[from].empty() && op_of(def[from]) == worked);
    } else {
        const auto& alpha = def[both[6]];
        CHECK(alpha.size() == 5 && op_of(alpha) == spv::OpCompositeExtract && alpha[3] == old_store[2] && alpha[4] == 3);
    }
    if (through) {
        u32 half = 0, wide_id = 0, uv = 0;
        for (const auto& i : is) {
            if (op_of(i) == spv::OpTypeFloat && i[2] == 16) half = i[1];
            if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecSpecId && i[3] == through->wide_spec) wide_id = i[1];
            if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecLocation && i[3] == 0 && op_of(def[i[1]]) == spv::OpVariable && def[i[1]][3] == spv::ScInput) uv = i[1];
        }
        std::mt19937 rng(59);
        int wrong = 0;
        for (int k = 0; k < 3000; ++k) {
            const Value at = {std::bit_cast<u32>(static_cast<float>(rng() % 1280) / 1280.0f), std::bit_cast<u32>(static_cast<float>(rng() % 800) / 800.0f), 7u, 9u};
            float here[4], beside[4];
            for (int c = 0; c < 4; ++c) here[c] = any_float(rng), beside[c] = any_float(rng);
            const u32 wide = k & 1 ? 255u : 0u;
            const auto reads = [&](const std::vector<u32>& i, const auto& word) -> Value {
                if (op_of(i) == spv::OpLoad) {
                    if (i[3] == uv) return at;
                    CHECK((in_set[i[3]] == set && in_binding[i[3]] == binding) || (in_set[i[3]] == through->set && in_binding[i[3]] == through->binding));
                    return {};
                }
                CHECK(op_of(i) == spv::OpImageSampleExplicitLod && i.size() == (aside ? 8u : 7u));
                const auto& both_of = def[i[3]];
                CHECK(op_of(both_of) == spv::OpSampledImage);
                const auto &image = def[both_of[3]], &sampler = def[both_of[4]];
                CHECK(op_of(image) == spv::OpLoad && in_set[image[3]] == set && in_binding[image[3]] == binding);
                CHECK(op_of(sampler) == spv::OpLoad && in_set[sampler[3]] == through->set && in_binding[sampler[3]] == through->binding);
                const Value st = word(i[4]);
                CHECK(st[0] == at[0] && st[1] == at[1] && i[5] == (aside ? spv::IoLod | spv::IoConstOffset : spv::IoLod) && word(i[6])[0] == 0);
                if (aside) CHECK(word(i[7])[0] == 1 && word(i[7])[1] == 0);
                Value to;
                for (int c = 0; c < 4; ++c) to[static_cast<std::size_t>(c)] = std::bit_cast<u32>(aside ? beside[c] : here[c]);
                return to;
            };
            const auto elsewhere = [&](u32 id) -> Value {
                CHECK(id == wide_id && wide_id);
                return {wide, 0, 0, 0};
            };
            const Rewrite put{added, old_store, new_store};
            for (u32 c = 0; c < 3; ++c) {
                const float texel = aside ? beside[c] : here[c];
                const u32 want = put_out(std::isnan(texel) ? 0.0f : std::max(0.0f, texel), wide, worked != 0), got = worked_out(put, both[3 + c], half, reads, elsewhere)[0];
                // (Either zero will do: the copy's shader gives one or the other by the device's max.)
                if (!same_number(got, want) && ((got | want) & 0x7fffffffu) && !wrong++) {
                    std::fprintf(stderr, "%s: %g (word %u): %08x, not %08x\n", g_case.c_str(), static_cast<double>(texel), wide, got, want);
                }
            }
        }
        CHECK(!wrong);
        return;
    }
    u32 fetch = 0;
    for (u32 c = 0; c < 3; ++c) {
        const auto& most = def[both[3 + c]];  // max(0, texel)
        CHECK(most.size() == 7 && op_of(most) == spv::OpExtInst && most[4] == spv::GlslNMax);
        if (most.size() != 7) return;
        CHECK(op_of(def[most[5]]) == spv::OpConstant && def[most[5]][3] == 0);
        const auto& texel = def[most[6]];
        CHECK(texel.size() == 5 && op_of(texel) == spv::OpCompositeExtract && texel[4] == c && (!fetch || texel[3] == fetch));
        fetch = texel.size() == 5 ? texel[3] : 0;
    }
    const auto& f = def[fetch];
    CHECK(f.size() == 7 && op_of(f) == spv::OpImageFetch && f[5] == spv::IoLod);
    if (f.size() != 7) return;
    const auto& image = def[f[3]];
    CHECK(op_of(image) == spv::OpLoad && in_set[image[3]] == set && in_binding[image[3]] == binding);
    int adds = 0;
    for (const auto& i : added) adds += op_of(i) == spv::OpIAdd;
    CHECK(adds == (aside ? 1 : 0));
}

// The second draw's alpha, as the lift of its own shader gives it for a target of 16-bit floats.
u32 alpha_of(float scale, float depth, float offset, u32 wide, bool device) { return put_out(std::fma(scale, depth, offset), wide, device); }
// `after`, made from `before` by with_alpha: its colour what it was, and its alpha worked out from what was put in.
void check_alpha(const std::vector<u32>& before, const std::vector<u32>& after, const merge_draws::AlphaFrom& from, bool aside) {
    const Rewrite r = check_kept(before, after);
    if (r.new_store.size() != 3) return;
    std::map<u32, std::vector<u32>> def;
    std::map<u32, u32> set, binding, spec, offset;
    u32 half = 0;  // the 16-bit float type
    for (const auto& i : instructions(after)) {
        const u32 op = op_of(i);
        if (op == spv::OpDecorate && i.size() == 4) (i[2] == spv::DecDescriptorSet ? set : i[2] == spv::DecBinding ? binding : i[2] == spv::DecSpecId ? spec : offset)[i[1]] = i[3];
        if (op == spv::OpMemberDecorate && i.size() == 5 && i[3] == spv::DecOffset && i[2] == 0) offset[i[1]] = i[4];
        if (op == spv::OpTypeFloat && i[2] == 16) half = i[1];
        if (i.size() >= 3 && op != spv::OpStore && op != spv::OpDecorate && op != spv::OpMemberDecorate) def[i[2]] = i;
    }
    const auto& both = def[r.new_store[2]];
    CHECK(both.size() == 7 && op_of(both) == spv::OpCompositeConstruct);
    if (both.size() != 7) return;
    for (u32 c = 0; c < 3; ++c) {
        const auto& colour = def[both[3 + c]];
        CHECK(colour.size() == 5 && op_of(colour) == spv::OpCompositeExtract && colour[3] == r.old_store[2] && colour[4] == c);
    }
    if (from.device_halves) {
        const u32 line = halved_from(def, both[6]);
        CHECK(line && def[line].size() == 8 && op_of(def[line]) == spv::OpExtInst && def[line][4] == spv::GlslFma);
    }
    // Everything put in ahead of the store, run for a pixel.
    const auto run = [&](float px, float py, float depth_here, float depth_aside, const float (&number)[4], u32 wide) {
        const auto reads = [&](const std::vector<u32>& i, const auto& word) -> Value {
            Value to{};
            if (op_of(i) == spv::OpLoad) {
                const auto& p = def[i[3]];
                if (op_of(p) == spv::OpAccessChain) {
                    CHECK(p.size() == 5 && set[p[3]] == from.set && binding[p[3]] == from.block && word(p[4])[0] == 0);
                    for (u32 c = 0; c < 4; ++c) to[c] = std::bit_cast<u32>(number[c]);
                } else if (set.count(i[3])) {
                    CHECK(set[i[3]] == from.set && binding[i[3]] == from.image);
                } else {
                    to = {std::bit_cast<u32>(px + 0.5f), std::bit_cast<u32>(py + 0.5f), 0, 0};  // FragCoord
                }
                return to;
            }
            const Value at = word(i[4]);
            const u32 x = static_cast<u32>((px + 0.5f) * number[2]), y = static_cast<u32>((py + 0.5f) * number[3]);
            CHECK(op_of(i) == spv::OpImageFetch && i[5] == spv::IoLod && word(i[6])[0] == 0 && at[1] == y);
            const bool right = at[0] == x + 1;
            CHECK(right || at[0] == x);
            return {std::bit_cast<u32>(right ? depth_aside : depth_here), 0x7fc00000u, 0x7fc00000u, 0x7fc00000u};
        };
        const auto elsewhere = [&](u32 id) -> Value {
            CHECK(spec.count(id) && spec[id] == 112);
            return {wide, 0, 0, 0};
        };
        return worked_out(r, both[6], half, reads, elsewhere)[0];
    };
    std::mt19937 rng(46);
    const auto any = [&] { return any_float(rng); };
    int wrong = 0;
    for (int k = 0; k < 4000; ++k) {
        const float number[4] = {any(), any(), k % 3 ? 1.0f : 0.75f, k % 3 ? 1.0f : 0.5f}, here = any(), beside = any();
        const u32 wide = k & 1 ? 255u : 0u;
        const u32 want = alpha_of(number[0], aside ? beside : here, number[1], wide, from.device_halves), got = run(static_cast<float>(rng() % 4000), static_cast<float>(rng() % 3000), here, beside, number, wide);
        if (!same_number(got, want) && !wrong++) {
            std::fprintf(stderr, "%s: %g * %g + %g (word %u): %08x, not %08x\n", g_case.c_str(), static_cast<double>(number[0]), static_cast<double>(aside ? beside : here),
                         static_cast<double>(number[1]), wide, got, want);
        }
    }
    CHECK(wrong == 0);
    // The block's one member where the draw puts the two numbers.
    int blocks = 0;
    for (const auto& i : r.added) blocks += op_of(i) == spv::OpTypeStruct && offset.count(i[1]) && offset[i[1]] == from.offset;
    CHECK(blocks == 1);
}

// A second draw's shader: `body` computes %rgba, the entry point stores it. Three images, three samplers, a uniform
// buffer of floats (its member 0's element k), the texture coordinates.
struct Text {
    std::string body;
    std::string interface = "%uv %out";
    std::string decorations, globals, modes;
    std::string end = "OpStore %out %rgba\nOpReturn\n";
    bool import = true;
    bool all = false;  // the entry point names every variable (SPIR-V 1.4's rule)
    bool halves = false, small_halves = true;  // 16-bit floats, by the device toward zero, small ones kept (SPIR-V 1.4)
    // Another sampler beside the one all three images are sampled through (%own, binding 49), and the word of its targets'
    // formats (%wide).
    bool own = false;
    bool moved = false;  // the texture coordinates at location 1
};
std::string text_of(const Text& t) {
    std::string s = "OpCapability Shader\nOpCapability DerivativeControl\n";
    if (t.halves) s += std::string("OpCapability Float16\nOpCapability RoundingModeRTZ\n") + (t.small_halves ? "OpCapability DenormPreserve\n" : "");
    if (t.import) s += "%glsl = OpExtInstImport \"GLSL.std.450\"\n";
    s += "OpMemoryModel Logical GLSL450\nOpEntryPoint Fragment %main \"main\" " + t.interface + (t.all ? " %img0 %img1 %img2 %smp %cb" : "") + (t.all && t.own ? " %own" : "") + "\n";
    s += "OpExecutionMode %main OriginUpperLeft\n" + t.modes;
    if (t.halves) s += std::string("OpExecutionMode %main RoundingModeRTZ 16\n") + (t.small_halves ? "OpExecutionMode %main DenormPreserve 16\n" : "");
    s += std::string("OpDecorate %uv Location ") + (t.moved ? "1" : "0") + "\nOpDecorate %out Location 0\n";
    for (int k = 0; k < 3; ++k) s += "OpDecorate %img" + std::to_string(k) + " DescriptorSet 1\nOpDecorate %img" + std::to_string(k) + " Binding " + std::to_string(16 + k) + "\n";
    s += "OpDecorate %smp DescriptorSet 1\nOpDecorate %smp Binding 48\nOpDecorate %cb DescriptorSet 2\nOpDecorate %cb Binding 138\n"
         "OpDecorate %cb_t Block\nOpMemberDecorate %cb_t 0 Offset 0\nOpDecorate %floats ArrayStride 16\n" +
         std::string(t.own ? "OpDecorate %own DescriptorSet 1\nOpDecorate %own Binding 49\nOpDecorate %wide SpecId 112\n" : "") + t.decorations;
    s += R"(
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v2 = OpTypeVector %float 2
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%f0 = OpConstant %float 0
%f1 = OpConstant %float 1
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u8 = OpConstant %uint 8
%zero4 = OpConstantNull %v4
%zero2 = OpConstantComposite %v2 %f0 %f0
%floats = OpTypeArray %v4 %u8
%cb_t = OpTypeStruct %floats
%p_cb = OpTypePointer Uniform %cb_t
%p_f = OpTypePointer Uniform %float
%image = OpTypeImage %float 2D 0 0 0 1 Unknown
%sampler = OpTypeSampler
%sampled = OpTypeSampledImage %image
%p_image = OpTypePointer UniformConstant %image
%p_sampler = OpTypePointer UniformConstant %sampler
%p_in = OpTypePointer Input %v4
%p_out = OpTypePointer Output %v4
%img0 = OpVariable %p_image UniformConstant
%img1 = OpVariable %p_image UniformConstant
%img2 = OpVariable %p_image UniformConstant
%smp = OpVariable %p_sampler UniformConstant
%cb = OpVariable %p_cb Uniform
%uv = OpVariable %p_in Input
%out = OpVariable %p_out Output
)" + std::string(t.halves ? "%half = OpTypeFloat 16\n%h2 = OpTypeVector %half 2\n" : "") +
         (t.own ? "%own = OpVariable %p_sampler UniformConstant\n%wide = OpSpecConstant %uint 255\n" : "") + t.globals +
         "%main = OpFunction %void None %fn\n%entry = OpLabel\n" + t.body + t.end + "OpFunctionEnd\n";
    return s;
}

// A sample of image `k` at the texture coordinates; `at`: at a value of its own.
std::string sample(const std::string& to, int k, const std::string& at = "%st", const std::string& through = "%smp") {
    const std::string n = std::to_string(k);
    return to + "_i = OpLoad %image %img" + n + "\n" + to + "_s = OpLoad %sampler " + through + "\n" + to + "_c = OpSampledImage %sampled " + to + "_i " + to + "_s\n" + to +
           " = OpImageSampleExplicitLod %v4 " + to + "_c " + at + " Lod %f0\n";
}
const std::string kPlace = "%uv4 = OpLoad %v4 %uv\n%st = OpVectorShuffle %v2 %uv4 %uv4 0 1\n";
const std::string kFlag = "%flag_p = OpAccessChain %p_f %cb %u0 %u1 %u0\n%flag = OpLoad %float %flag_p\n%on = OpFOrdEqual %bool %flag %f1\n";

// The game's second draw: a colour of image `colour` under the constants' flag, the alpha from the depth through a table.
// `through`, `depth_through`: the samplers of the colour and of the depth.
std::string second(int colour, int depth, int table, const std::string& through = "%smp", const std::string& depth_through = "%smp") {
    return kPlace + kFlag + "OpSelectionMerge %join None\nOpBranchConditional %on %yes %no\n%yes = OpLabel\n" + sample("%c", colour, "%st", through) +
           "%cr = OpCompositeExtract %float %c 0\n%cg = OpCompositeExtract %float %c 1\n%cb_ = OpCompositeExtract %float %c 2\nOpBranch %join\n%no = OpLabel\nOpBranch "
           "%join\n%join = OpLabel\n%r = OpPhi %float %cr %yes %f0 %no\n%g = OpPhi %float %cg %yes %f0 %no\n%b = OpPhi %float %cb_ %yes %f0 %no\n" +
           sample("%d", depth, "%st", depth_through) + "%d0 = OpCompositeExtract %float %d 0\n%look = OpCompositeConstruct %v2 %d0 %f0\n" + sample("%t", table, "%look") +
           "%t0 = OpCompositeExtract %float %t 0\n%k_p = OpAccessChain %p_f %cb %u0 %u2 %u0\n%k = OpLoad %float %k_p\n%a = OpExtInst %float %glsl Fma %t0 %k %f1\n";
}

void accepted(const std::string& name, const Text& t, u32 want, spv_target_env env = SPV_ENV_VULKAN_1_0, u32 worked = 0) {
    g_case = name;
    const std::vector<u32> before = assemble(text_of(t), env);
    if (before.empty()) return;
    CHECK(valid(before));
    for (const bool aside : {false, true}) {
        std::vector<u32> m = before;
        u32 set = 0, binding = 0;
        std::string why;
        const bool ok = merge_draws::with_copy(m, set, binding, &why, aside);
        if (!ok) std::fprintf(stderr, "%s: refused: %s\n", name.c_str(), why.c_str());
        CHECK(ok && set == 1 && binding == want);
        if (ok) check_rewrite(before, m, set, binding, aside, worked);
    }
}
void refused(const std::string& name, const Text& t, const std::string& want, bool check_valid = true) {
    g_case = name;
    const std::vector<u32> before = assemble(text_of(t), t.halves ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0);
    if (before.empty()) return;
    if (check_valid) CHECK(valid(before));
    std::vector<u32> m = before;
    u32 set = 77, binding = 77;
    std::string why;
    const bool ok = merge_draws::with_copy(m, set, binding, &why);
    CHECK(!ok && m == before && set == 77 && binding == 77);
    if (why.find(want) == std::string::npos) {
        std::fprintf(stderr, "%s: refused for \"%s\", not \"%s\"\n", name.c_str(), why.c_str(), want.c_str());
        ++g_failures;
    }
}

// The same for a scene through a filter: the image at binding `want` and the sampler at `sampler`.
void filtered_accepted(const std::string& name, const Text& t, u32 want, u32 sampler, spv_target_env env = SPV_ENV_VULKAN_1_0, u32 worked = 0) {
    g_case = name + ", filtered";
    const std::vector<u32> before = assemble(text_of(t), env);
    if (before.empty()) return;
    CHECK(valid(before));
    for (const bool aside : {false, true}) {
        std::vector<u32> m = before;
        u32 set = 0, binding = 0;
        std::string why;
        merge_draws::Filtered through{112};
        const bool ok = merge_draws::with_copy(m, set, binding, &why, aside, &through);
        if (!ok) std::fprintf(stderr, "%s: refused: %s\n", g_case.c_str(), why.c_str());
        CHECK(ok && set == 1 && binding == want && through.set == 1 && through.binding == sampler);
        if (ok) check_rewrite(before, m, set, binding, aside, worked, &through);
    }
}
void filtered_refused(const std::string& name, const Text& t, const std::string& want, u32 word = 112) {
    g_case = name + ", filtered";
    const std::vector<u32> before = assemble(text_of(t), t.halves ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0);
    if (before.empty()) return;
    CHECK(valid(before));
    std::vector<u32> m = before;
    u32 set = 77, binding = 77;
    std::string why;
    merge_draws::Filtered through{word, 77, 77};
    CHECK(!merge_draws::with_copy(m, set, binding, &why, false, &through) && m == before && set == 77 && binding == 77 && through.set == 77 && through.binding == 77);
    if (why.find(want) == std::string::npos) {
        std::fprintf(stderr, "%s: refused for \"%s\", not \"%s\"\n", g_case.c_str(), why.c_str(), want.c_str());
        ++g_failures;
    }
}

constexpr merge_draws::AlphaFrom kFrom{3, 16, 0, 288};
constexpr u32 kWide = 112;
// A first draw's shader: the word of its targets' formats with it.
Text first(const std::string& body) {
    Text t;
    t.body = body;
    t.decorations = "OpDecorate %wide SpecId 112\n";
    t.globals = "%wide = OpSpecConstant %uint 255\n";
    return t;
}
std::vector<u32> assembled(const Text& t, const std::string& from, const std::string& to, spv_target_env env) {
    std::string s = text_of(t);
    if (!from.empty()) {
        const std::size_t at = s.find(from);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) s.replace(at, from.size(), to);
    }
    return assemble(s, env);
}
void alpha_accepted(const std::string& name, const Text& t, spv_target_env env = SPV_ENV_VULKAN_1_0, const std::string& from = {}, const std::string& to = {}) {
    merge_draws::AlphaFrom with = kFrom;
    with.device_halves = t.halves;
    g_case = name;
    const std::vector<u32> before = assembled(t, from, to, env);
    if (before.empty()) return;
    CHECK(valid(before));
    for (const bool aside : {false, true}) {
        std::vector<u32> m = before;
        std::string why;
        const bool ok = merge_draws::with_alpha(m, with, kWide, &why, aside);
        if (!ok) std::fprintf(stderr, "%s: refused: %s\n", name.c_str(), why.c_str());
        CHECK(ok);
        if (ok) check_alpha(before, m, with, aside);
    }
}
void alpha_refused(const std::string& name, const Text& t, const std::string& want, const merge_draws::AlphaFrom& with = kFrom) {
    g_case = name;
    const std::vector<u32> before = assembled(t, {}, {}, t.halves ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0);
    if (before.empty()) return;
    std::vector<u32> m = before;
    std::string why;
    CHECK(!merge_draws::with_alpha(m, with, kWide, &why) && m == before);
    if (why.find(want) == std::string::npos) {
        std::fprintf(stderr, "%s: refused for \"%s\", not \"%s\"\n", name.c_str(), why.c_str(), want.c_str());
        ++g_failures;
    }
}
}  // namespace

int main() {
    const std::string put = "%rgba = OpCompositeConstruct %v4 %r %g %b %a\n";
    // The game's shapes: the colour's image first, and one where it comes last.
    {
        Text t;
        t.body = second(0, 1, 2) + put;
        accepted("the game's second draw", t, 16);
        t.all = true;
        accepted("SPIR-V 1.5: every variable named", t, 16, SPV_ENV_VULKAN_1_2);
        t.all = false;
        t.body = second(2, 0, 1) + put;
        accepted("the colour's image is the last", t, 18);
        // Its place on the screen read already, and the pointer type with it.
        t.body = second(0, 1, 2) + "%fc = OpLoad %v4 %frag\n%fx = OpCompositeExtract %float %fc 0\n%a_ = OpFAdd %float %a %fx\n%rgba = OpCompositeConstruct %v4 %r %g %b %a_\n";
        t.interface = "%uv %frag %out";
        t.decorations = "OpDecorate %frag BuiltIn FragCoord\n";
        t.globals = "%frag = OpVariable %p_in Input\n";
        accepted("a FragCoord of its own", t, 16);
    }
    // An image it reads for nothing, or not at all, will do as well.
    {
        Text t;
        t.body = kPlace + sample("%d", 1) + "%a = OpCompositeExtract %float %d 0\n%rgba = OpCompositeConstruct %v4 %f0 %f0 %f0 %a\n";
        accepted("an image it does not read", t, 16);
        t.import = false;
        accepted("no GLSL.std.450", t, 16);
        t.globals = "%int = OpTypeInt 32 1\n%v2int = OpTypeVector %int 2\n%p_in2 = OpTypePointer Input %v2\n";
        accepted("its integer types there", t, 16);
    }
    // The vector put together in other ways: the alpha alone is followed.
    {
        Text t;
        t.body = second(0, 1, 2) + "%rgb = OpCompositeConstruct %v3 %r %g %b\n%rgba = OpCompositeConstruct %v4 %rgb %a\n";
        accepted("a vector and a scalar", t, 16);
        t.body = second(0, 1, 2) + "%ba = OpCompositeConstruct %v2 %b %a\n%rgba = OpCompositeConstruct %v4 %r %g %ba\n";
        accepted("the alpha in a vector with a colour of its image", t, 16);
        t.body = second(0, 1, 2) + "%xa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpCompositeConstruct %v4 %r %g %xa\n";
        accepted("the alpha in a vector", t, 16);
        t.body = second(0, 1, 2) + "%xa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpCompositeConstruct %v4 %zero2 %xa\n";
        accepted("a constant vector and the alpha's", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%x = OpCompositeInsert %v4 %a %c_all 3\n%rgba = OpCompositeInsert %v4 %r %x 0\n";
        accepted("the alpha put in", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%rgba = OpCompositeInsert %v4 %a %c_all 2\n";
        accepted("a colour for the alpha: the depth's image is free", t, 17);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%aa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpVectorShuffle %v4 %c_all %aa 0 1 2 5\n";
        accepted("a shuffle of the two", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%aa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpVectorShuffle %v4 %c_all %aa 5 1 2 0\n";
        accepted("a shuffle with a colour in the alpha", t, 17);
        t.body = kPlace + sample("%d", 1) + "%rgba = OpFMul %v4 %d %d\n";
        accepted("the whole vector from another image", t, 16);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) + "%rgba = OpFAdd %v4 %c %d\n";
        accepted("the whole vector from two of three", t, 18);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) + "%ce = OpFAdd %v4 %c %e\n%rgba = OpFAdd %v4 %ce %d\n";
        refused("the whole vector from all", t, "every image reaches");
    }
    // Put out as pairs of 16-bit floats that the device makes, and back (gcn/half.h): the lift's way on AMD's GPUs.
    const std::string pairs = "%rg = OpCompositeConstruct %v2 %r %g\n%rgh = OpFConvert %h2 %rg\n%rgf = OpFConvert %v2 %rgh\n%r_ = OpCompositeExtract %float %rgf 0\n"
                              "%g_ = OpCompositeExtract %float %rgf 1\n%ba = OpCompositeConstruct %v2 %b %a\n%bah = OpFConvert %h2 %ba\n%baf = OpFConvert %v2 %bah\n"
                              "%b_ = OpCompositeExtract %float %baf 0\n%a_ = OpCompositeExtract %float %baf 1\n";
    {
        Text t;
        t.halves = t.all = true;
        t.body = second(0, 1, 2) + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %b_ %a_\n";
        accepted("pairs of halves", t, 16, SPV_ENV_VULKAN_1_2, spv::OpExtInst);
        t.body = second(0, 1, 2) + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %a_ %b_\n";
        accepted("pairs of halves, a colour for the alpha", t, 17, SPV_ENV_VULKAN_1_2, spv::OpPhi);
        t.body = second(0, 1, 2) + pairs + "%rgba = OpCompositeConstruct %v4 %rgf %baf\n";
        accepted("pairs of halves, put in as they are", t, 16, SPV_ENV_VULKAN_1_2, spv::OpExtInst);
        t.body = second(0, 1, 2) + "%ah = OpFConvert %half %a\n%a_ = OpFConvert %float %ah\n%rgba = OpCompositeConstruct %v4 %r %g %b %a_\n";
        accepted("one half", t, 16, SPV_ENV_VULKAN_1_2, spv::OpExtInst);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + "%dh = OpFConvert %h4 %d\n%rgba = OpFConvert %v4 %dh\n";
        t.globals = "%h4 = OpTypeVector %half 4\n";
        accepted("four halves at once, the alpha an image's", t, 16, SPV_ENV_VULKAN_1_2, spv::OpCompositeExtract);
        t.globals.clear();
        t.body = second(0, 1, 2) + put;
        refused("no half of the alpha", t, "made a half in a way");
        t.body = second(0, 1, 2) + "%ah = OpFConvert %half %a\n%aa = OpFAdd %half %ah %ah\n%a_ = OpFConvert %float %aa\n%rgba = OpCompositeConstruct %v4 %r %g %b %a_\n";
        refused("a half worked on", t, "made a half in a way");
        t.small_halves = false;
        t.body = second(0, 1, 2) + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %b_ %a_\n";
        refused("small halves lost", t, "made a half in a way");
    }
    // The scene through a filter: the copy's sampler goes in the place of the colour image's own.
    {
        Text t;
        t.own = true;
        t.body = second(0, 1, 2, "%own") + put;
        filtered_accepted("the game's second draw", t, 16, 49);
        accepted("a sampler of its own", t, 16);
        t.all = true;
        filtered_accepted("SPIR-V 1.5: every variable named", t, 16, 49, SPV_ENV_VULKAN_1_2);
        t.all = false;
        t.body = second(2, 0, 1, "%own") + put;
        filtered_accepted("the colour's image is the last", t, 18, 49);
        t.body = second(0, 1, 2, "%smp", "%own") + put;
        filtered_refused("the colour's sampler the table's too", t, "no sampler to itself");
        t.body = second(0, 1, 2, "%own", "%own") + put;
        filtered_refused("the colour's sampler the depth's too", t, "no sampler to itself");
        t.body = second(0, 1, 2) + put;
        filtered_refused("one sampler for all", t, "no sampler to itself");
        t.globals = "%own2 = OpVariable %p_sampler UniformConstant\n";
        t.decorations = "OpDecorate %own2 DescriptorSet 1\nOpDecorate %own2 Binding 50\n";
        t.body = second(0, 1, 2, "%own") + sample("%again", 0, "%st", "%own2") + put;
        filtered_refused("the colour through two samplers", t, "no sampler to itself");
        t.globals.clear(), t.decorations.clear();
        t.body = kPlace + sample("%d", 1) + "%a = OpCompositeExtract %float %d 0\n%rgba = OpCompositeConstruct %v4 %f0 %f0 %f0 %a\n";
        filtered_refused("an image it does not read", t, "no sampler to itself");
        t.body = second(0, 1, 2, "%own") + put;
        t.decorations = "OpDecorate %uv Flat\n";
        filtered_refused("coordinates not worked out across the triangle", t, "no texture coordinates");
        t.interface = "%uv %out %also";
        t.decorations = "OpDecorate %also Location 1\n";
        t.globals = "%also = OpVariable %p_in Input\n";
        filtered_accepted("another input behind them", t, 16, 49);
        t.interface = "%uv %out %also";
        t.decorations = "OpDecorate %also Location 0\nOpDecorate %also Component 0\n";
        t.globals = "%p_in2 = OpTypePointer Input %v2\n%also = OpVariable %p_in2 Input\n";
        t.moved = true;
        filtered_refused("two numbers there, the four elsewhere", t, "no texture coordinates");
        t.moved = false;
        t.interface = "%uv %out";
        t.globals.clear();
        t.decorations.clear();
        filtered_refused("no word of the formats", t, "no word", 113);
        t.halves = t.all = true;
        t.body = second(0, 1, 2, "%own") + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %b_ %a_\n";
        filtered_accepted("pairs of halves", t, 16, 49, SPV_ENV_VULKAN_1_2, spv::OpExtInst);
        t.small_halves = false;
        filtered_refused("small halves lost", t, "made a half in a way");
    }
    // An id that has the number of an instruction or an index beside it: %80 comes from the colour's image, and NMax is
    // GLSL's 80; %3 too, and the alpha's place is 3.
    {
        Text t;
        t.body = kPlace + sample("%c", 0) + "%80 = OpCompositeExtract %float %c 0\n%3 = OpFMul %float %80 %80\n" + sample("%d", 1) +
                 "%d3 = OpCompositeExtract %float %d 3\n%a = OpExtInst %float %glsl NMax %d3 %f0\n%all = OpCompositeConstruct %v4 %80 %3 %f0 %f0\n%rgba = OpCompositeInsert %v4 %a "
                 "%all 3\n";
        accepted("ids that look like literals", t, 16);
    }
    // Ways from an image to the alpha that a look at the values alone would miss.
    {
        Text t;
        t.globals = "%p_var = OpTypePointer Function %float\n%p_vec = OpTypePointer Function %v4\n";
        const std::string vars = "%var = OpVariable %p_var Function\n%vec = OpVariable %p_vec Function\n";
        const std::string all = "%rgba = OpCompositeConstruct %v4 %f0 %f0 %f0 %a\n";
        t.body = vars + kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\nOpStore %var %c0\n%v = OpLoad %float %var\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %v %d0\n" + all;
        accepted("through a variable", t, 18);
        t.body = vars + kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\n%at = OpConvertFToU %uint %c0\n%two = OpBitwiseAnd %uint %at %u1\n%to = OpAccessChain %p_var %vec %two\nOpStore %to %f1\n"
                 "%from = OpAccessChain %p_var %vec %u0\n%v = OpLoad %float %from\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %v %d0\n" + all;
        accepted("through a variable's index", t, 18);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\n%less = OpFOrdLessThan %bool %c0 %f1\nOpSelectionMerge %join None\nOpBranchConditional %less %yes %join\n%yes = "
                 "OpLabel\nOpBranch %join\n%join = OpLabel\n%a0 = OpPhi %float %f0 %entry %f1 %yes\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %a0 %d0\n" + all;
        accepted("by a branch", t, 18);
        t.body = kPlace + sample("%c", 0) + "%c0 = OpCompositeExtract %float %c 0\n%c1 = OpCompositeExtract %float %c 1\n%look = OpCompositeConstruct %v2 %c0 %c1\n" +
                 sample("%d", 1, "%look") + sample("%e", 2) + "%a = OpCompositeExtract %float %d 0\n" + all;
        accepted("by where another is read", t, 18);
    }
    // What it must leave alone.
    {
        Text t;
        t.body = second(0, 1, 2) + put;
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %drop %rest\n%drop = OpLabel\nOpKill\n%rest = OpLabel\nOpStore %out %rgba\nOpReturn\n";
        refused("a discard", t, "may leave a pixel out");
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %early %rest\n%early = OpLabel\nOpReturn\n%rest = OpLabel\nOpStore %out %rgba\nOpReturn\n";
        refused("a return before the store", t, "more than one return");
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %some %rest\n%some = OpLabel\nOpStore %out %rgba\nOpBranch %rest\n%rest = OpLabel\nOpReturn\n";
        refused("a store on one path", t, "not written on every path");
        t.end = "OpStore %out %zero4\nOpStore %out %rgba\nOpReturn\n";
        refused("two stores", t, "more than once");
        t.end = "%part = OpAccessChain %p_outf %out %u0\nOpStore %part %r\nOpReturn\n";
        t.globals = "%p_outf = OpTypePointer Output %float\n";
        refused("a store of one channel", t, "in parts");
        t.end = "OpStore %out %rgba\n%again = OpLoad %v4 %out\nOpReturn\n";
        refused("its output read back", t, "read back");
        t.end = "OpStore %out %rgba\nOpStore %deep %r\nOpReturn\n";
        t.globals = "%p_outf = OpTypePointer Output %float\n%deep = OpVariable %p_outf Output\n";
        t.interface = "%uv %out %deep";
        t.decorations = "OpDecorate %deep BuiltIn FragDepth\n";
        t.modes = "OpExecutionMode %main DepthReplacing\n";
        refused("a depth of its own", t, "writes a depth");
        t = Text();
        t.body = second(0, 1, 2) + put + "%group = OpDPdxFine %float %a\n";
        accepted("a derivative", t, 16);
        t.body = kPlace + "%rgba = OpImageRead %v4 %zero2 %zero2\n";
        refused("an instruction it does not know", t, "does not know", false);
        t.body = second(0, 1, 2) + put;
        t.end = "OpStore %out %rgba\nOpStore %mem %f0\nOpReturn\n";
        t.globals = "%p_st = OpTypePointer StorageBuffer %float\n%mem = OpVariable %p_st StorageBuffer\n";
        refused("a store to memory", t, "writes memory", false);
    }
    // A first draw's shader given another alpha: every image of it may reach its own, which goes.
    {
        const std::string mix = kPlace + sample("%c", 0) + sample("%d", 1) + "%ca = OpCompositeExtract %float %c 3\n%mixed = OpVectorTimesScalar %v4 %d %ca\n%rgba = OpFAdd %v4 %c %mixed\n";
        Text t = first(mix);
        alpha_accepted("the game's composite", t);
        alpha_accepted("as DXC declares an image", t, SPV_ENV_VULKAN_1_0, "OpTypeImage %float 2D 0", "OpTypeImage %float 2D 2");
        t.all = true;
        alpha_accepted("SPIR-V 1.5: every variable named", t, SPV_ENV_VULKAN_1_2);
        t.all = false;
        t.interface = "%uv %frag %out";
        t.decorations += "OpDecorate %frag BuiltIn FragCoord\n";
        t.globals += "%frag = OpVariable %p_in Input\n";
        alpha_accepted("a FragCoord of its own", t);
        t = first(mix);
        t.import = false;
        alpha_accepted("no GLSL.std.450", t);
        t.globals += "%int = OpTypeInt 32 1\n%v2int = OpTypeVector %int 2\n%p_v4 = OpTypePointer Uniform %v4\n";
        alpha_accepted("its integer types and a pointer there", t);
        t = first("%rgba = OpCompositeConstruct %v4 %f1 %f0 %f1 %f0\n");
        alpha_accepted("no plain image declared", t, SPV_ENV_VULKAN_1_0, "OpTypeImage %float 2D 0 0", "OpTypeImage %float 2D 0 1");
        // The game's: colours worked out, the blurred picture's alpha put out as it is.
        const std::string mixed = kPlace + sample("%c", 0) + sample("%d", 1) + "%a = OpCompositeExtract %float %d 3\n" + [] {
            std::string s;
            for (int k = 0; k < 3; ++k) {
                const std::string n = std::to_string(k), to(1, "rgb"[k]);
                s += "%c" + n + " = OpCompositeExtract %float %c " + n + "\n%d" + n + " = OpCompositeExtract %float %d " + n + "\n%" + to + " = OpExtInst %float %glsl Fma %c" + n + " %a %d" + n + "\n";
            }
            return s;
        }();
        t = first(mixed + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %b_ %a_\n");
        t.halves = t.all = true;
        alpha_accepted("halves by the device", t, SPV_ENV_VULKAN_1_2);
        t.decorations.clear(), t.globals.clear();
        alpha_accepted("halves by the device, no word of the formats", t, SPV_ENV_VULKAN_1_2);
        t.body = "%rgba = OpCompositeConstruct %v4 %f1 %f0 %f1 %f0\n";
        t.import = false;
        alpha_accepted("halves by the device, none declared", t, SPV_ENV_VULKAN_1_2, "%half = OpTypeFloat 16\n%h2 = OpTypeVector %half 2\n", "");
        t.import = true;
        alpha_refused("halves by the device, the second's by arithmetic", t, "in another way");
        merge_draws::AlphaFrom device = kFrom;
        device.device_halves = true;
        t.body = mix;
        alpha_refused("halves by the device, its own alpha worked out", t, "is worked out", device);
        t.body = second(0, 1, 2) + pairs + "%rgba = OpCompositeConstruct %v4 %r_ %g_ %b_ %a_\n";
        alpha_refused("halves by the device, its own alpha worked out and made one", t, "is worked out", device);
        t.small_halves = false;
        alpha_refused("halves by the device, small ones lost", t, "in another way", device);
        t = first(mix);
        alpha_refused("halves by arithmetic, the second's by the device", t, "in another way", device);
        alpha_refused("a set it uses", t, "something in that set", {1, 16, 0, 288});
        alpha_refused("its buffers' set", t, "something in that set", {2, 16, 0, 288});
        t.decorations = "OpDecorate %wide SpecId 113\n";
        alpha_refused("no word of the formats", t, "no word");
        t = first(mix);
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %true %some %rest\n%some = OpLabel\nOpStore %out %rgba\nOpBranch %rest\n%rest = OpLabel\nOpReturn\n";
        t.globals += "%true = OpConstantTrue %bool\n";
        alpha_refused("a store on one path", t, "not written on every path");
        t = first(mix);
        t.end = "OpKill\n";
        alpha_refused("a discard", t, "may leave a pixel out");
    }
    g_case = "not a module";
    std::vector<u32> none = {1, 2, 3};
    u32 set = 0, binding = 0;
    CHECK(!merge_draws::with_copy(none, set, binding) && !merge_draws::with_alpha(none, kFrom, kWide));
    g_case = "the switch";
    CHECK(merge_draws::kDefault == merge_draws::kMerged);
    CHECK(merge_draws::mode_of(nullptr) == merge_draws::kDefault && merge_draws::mode_of("") == merge_draws::kDefault);
    CHECK(merge_draws::mode_of("0") == merge_draws::kApart && merge_draws::mode_of("1") == merge_draws::kMerged);
    CHECK(merge_draws::mode_of("compare") == merge_draws::kCompare && merge_draws::mode_of("copy") == merge_draws::kCopyAlone && merge_draws::mode_of("mix") == merge_draws::kMixAlone);
    for (const char* const name : {"0", "1", "compare", "copy", "mix"}) CHECK(std::string(merge_draws::mode_name(merge_draws::mode_of(name))) == name);
    if (g_failures) {
        std::fprintf(stderr, "merge_draws_test: %d failures\n", g_failures);
        return 1;
    }
    std::puts("merge_draws_test: ok");
    return 0;
}
