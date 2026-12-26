// Where a vertex stage puts a mesh on the screen, read out of its module (host/vertex_affine.h).
//
// Each stage here is worked out twice for the same constants and vertices: by the recipe read out of it, as a matrix, and by
// Direct below, which follows the module's instructions with real numbers. The two may differ by rounding alone. Then boxes:
// one that is said to lie past a side of the screen must hold no point the stage puts within it, and one that does so by a
// clear margin must be said to. The stages a recipe must not be made of are here too: read() has to say no to each.
//
// The modules are written by hand in the shape the lift writes its own. With BBHOST_VERTEX_STAGES=<folder> the test also reads
// every *.vs.lift.spv in it (a dump of the game's shaders) and says how many have a recipe; with BBHOST_VERTEX_CLASSES=<file>,
// lines of "class name", it compares them.
#include "gcn/translate.h"
#include "host/vertex_affine.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            if (++g_failures < 40) std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                 \
    } while (0)

namespace {

using u32 = std::uint32_t;
using Module = std::vector<u32>;

float as_float(u32 b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
u32 as_bits(float f) {
    u32 b;
    std::memcpy(&b, &f, 4);
    return b;
}

// gl_Position of one vertex, by following the instructions with numbers.
class Direct {
public:
    struct Inputs {
        std::map<u32, std::vector<u32>> buffers;   // by binding of set 2
        std::vector<u32> parameters;               // the parameters block, 128 dwords
        std::map<u32, std::vector<u32>> vertex;    // by location, the attribute's dwords
        u32 instance = 0;                          // gl_InstanceIndex
    };
    explicit Direct(const Module& m) {
        for (std::size_t i = 5; i < m.size();) {
            const u32 n = m[i] >> 16, op = m[i] & 0xffff;
            const u32* a = &m[i];
            i += n;
            if (op == 71 /* OpDecorate */ && n >= 4) m_dec[{a[1], a[2]}] = a[3];
            else if (op == 72 /* OpMemberDecorate */ && n >= 5 && a[3] == 35) m_off[{a[1], a[2]}] = a[4];
            else if (op == 62 /* OpStore */) m_stores[a[1]].push_back(a[2]);
            else if (op == 59 /* OpVariable */) m_vars[a[2]] = {a[1], a[3]};
            else if (op >= 19 && op <= 33) m_defs[a[1]] = a;
            else if (n >= 3 && op > 40 && op != 71 && op != 72) m_defs.emplace(a[2], a);
            else if (op == 12 /* OpExtInst */) m_defs[a[2]] = a;
        }
        for (const auto& [k, v] : m_dec)
            if (k.second == 11 && v == 0) m_position = k.first;
    }
    bool run(const Inputs& in, float out[4]) {
        m_in = &in;
        m_memo.clear();
        m_bad.clear();
        const auto s = m_stores.find(m_position);
        if (s == m_stores.end()) return false;
        const std::vector<u32> v = value(s->second[0]);
        if (!m_bad.empty() || v.size() != 4) return false;
        for (int k = 0; k < 4; ++k) out[k] = as_float(v[static_cast<std::size_t>(k)]);
        return true;
    }
    const std::string& bad() const { return m_bad; }

private:
    std::vector<u32> fail(const std::string& s) {
        if (m_bad.empty()) m_bad = s;
        return {0, 0, 0, 0};
    }
    std::vector<u32> value(u32 id) {
        const auto m = m_memo.find(id);
        if (m != m_memo.end()) return m->second;
        std::vector<u32> v = work_out(id);
        return m_memo[id] = v;
    }
    u32 one(u32 id) {
        const std::vector<u32> v = value(id);
        return v.empty() ? 0 : v[0];
    }
    std::vector<u32> load(u32 p) {
        std::vector<u32> path;
        while (!m_vars.count(p)) {
            const auto d = m_defs.find(p);
            if (d == m_defs.end() || (d->second[0] & 0xffff) != 65 /* OpAccessChain */) return fail("a pointer");
            const u32 n = d->second[0] >> 16;
            std::vector<u32> more;
            for (u32 k = 4; k < n; ++k) more.push_back(one(d->second[k]));
            path.insert(path.begin(), more.begin(), more.end());
            p = d->second[3];
        }
        const auto [type, storage] = m_vars[p];
        const u32 pointee = m_defs[type][3];
        if (storage == 1) {
            if (m_dec.count({p, 11})) return m_dec[{p, 11}] == 43 ? std::vector<u32>{m_in->instance} : fail("a builtin");
            const auto a = m_in->vertex.find(m_dec[{p, 30}]);
            if (a == m_in->vertex.end()) return fail("an attribute that is not given");
            std::vector<u32> v = a->second;
            if ((m_defs[pointee][0] & 0xffff) == 23 /* OpTypeVector */) v.resize(m_defs[pointee][3]);
            else v.resize(1);
            return path.empty() ? v : std::vector<u32>{v[path[0]]};
        }
        if (storage == 7 || storage == 6) return m_stores[p].size() == 1 ? value(m_stores[p][0]) : fail("a variable");
        if (storage != 2 && storage != 12) return fail("a storage class");
        const u32 binding = m_dec[{p, 33}], set = m_dec[{p, 34}];
        if (set == 0 && binding == 0) {
            u32 at = m_off[{pointee, path[0]}] / 4;
            if (path.size() == 3) at += path[1] * 4 + path[2];
            return {m_in->parameters[at]};
        }
        const auto b = m_in->buffers.find(binding);
        if (b == m_in->buffers.end()) return fail("a buffer that is not given");
        const u32 at = storage == 2 ? path[1] * 4 + path[2] : path[1];
        return at < b->second.size() ? std::vector<u32>{b->second[at]} : fail("past a buffer's end");
    }
    std::vector<u32> work_out(u32 id) {
        const auto d = m_defs.find(id);
        if (d == m_defs.end()) return fail("no definition");
        const u32* a = d->second;
        const u32 op = a[0] & 0xffff, n = a[0] >> 16;
        const auto x = [&](u32 k) { return one(a[3 + k]); };
        const auto f = [&](u32 k) { return as_float(one(a[3 + k])); };
        switch (op) {
        case 43: case 50: return {a[3]};
        case 41: case 48: return {1};
        case 42: case 49: return {0};
        case 44: case 80: {
            std::vector<u32> v;
            for (u32 k = 3; k < n; ++k)
                for (const u32 w : value(a[k])) v.push_back(w);
            return v;
        }
        case 81: {
            const std::vector<u32> v = value(a[3]);
            return a[4] < v.size() ? std::vector<u32>{v[a[4]]} : fail("an extract");
        }
        case 79: {
            std::vector<u32> v = value(a[3]), w = value(a[4]), out;
            v.insert(v.end(), w.begin(), w.end());
            for (u32 k = 5; k < n; ++k) out.push_back(v[a[k]]);
            return out;
        }
        case 124: case 83: return value(a[3]);
        case 61: return load(a[3]);
        case 169: return x(0) ? value(a[4]) : value(a[5]);
        case 128: return {x(0) + x(1)};
        case 130: return {x(0) - x(1)};
        case 132: return {x(0) * x(1)};
        case 149: return {x(0) + x(1), x(0) + x(1) < x(0) ? 1u : 0u};
        case 194: return {x(0) >> (x(1) & 31)};
        case 196: return {x(0) << (x(1) & 31)};
        case 199: return {x(0) & x(1)};
        case 197: return {x(0) | x(1)};
        case 198: return {x(0) ^ x(1)};
        case 203: return {x(2) ? (x(0) >> x(1)) & (x(2) > 31 ? ~0u : (1u << x(2)) - 1) : 0u};
        case 202: return {x(2) ? static_cast<u32>(static_cast<std::int32_t>(x(0) << (32 - x(1) - x(2))) >> (32 - x(2))) : 0u};
        case 129: return {as_bits(f(0) + f(1))};
        case 131: return {as_bits(f(0) - f(1))};
        case 133: return {as_bits(f(0) * f(1))};
        case 136: return {as_bits(f(0) / f(1))};
        case 127: return {as_bits(-f(0))};
        case 112: return {as_bits(static_cast<float>(x(0)))};
        case 111: return {as_bits(static_cast<float>(static_cast<std::int32_t>(x(0))))};
        case 170: case 164: return {x(0) == x(1)};
        case 171: case 165: return {x(0) != x(1)};
        case 176: return {x(0) < x(1)};
        case 178: return {x(0) <= x(1)};
        case 172: return {x(0) > x(1)};
        case 174: return {x(0) >= x(1)};
        case 166: return {x(0) | x(1)};
        case 167: return {x(0) & x(1)};
        case 168: return {!x(0)};
        case 12: {
            const auto g = [&](u32 k) { return as_float(one(a[5 + k])); };
            switch (a[4]) {
            case 50: return {as_bits(std::fma(g(0), g(1), g(2)))};
            case 38: return {std::min(one(a[5]), one(a[6]))};
            case 41: return {std::max(one(a[5]), one(a[6]))};
            case 40: case 80: return {as_bits(std::fmax(g(0), g(1)))};
            case 13: return {as_bits(std::sin(g(0)))};
            default: return fail("function " + std::to_string(a[4]));
            }
        }
        default: return fail("operation " + std::to_string(op));
        }
    }

    std::map<std::pair<u32, u32>, u32> m_dec, m_off;
    std::unordered_map<u32, std::vector<u32>> m_stores, m_memo;
    std::unordered_map<u32, std::pair<u32, u32>> m_vars;
    std::unordered_map<u32, const u32*> m_defs;
    u32 m_position = 0;
    const Inputs* m_in = nullptr;
    std::string m_bad;
};

// ---- the stages written by hand

const char* const kHead = R"(
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint Vertex %main "main" %params %like_params %cb0 %cb2 %cb3 %word %in0 %in1 %gl_Position %gl_VertexIndex %gl_InstanceIndex %other
               OpDecorate %arr4 ArrayStride 16
               OpDecorate %arrblock ArrayStride 16
               OpDecorate %P Block
               OpMemberDecorate %P 0 Offset 80
               OpMemberDecorate %P 1 Offset 96
               OpMemberDecorate %P 2 Offset 160
               OpMemberDecorate %P 3 Offset 224
               OpMemberDecorate %P 4 Offset 288
               OpMemberDecorate %P 5 Offset 8
               OpMemberDecorate %P 6 Offset 0
               OpDecorate %A Block
               OpMemberDecorate %A 0 Offset 0
               OpDecorate %params DescriptorSet 0
               OpDecorate %params Binding 0
               OpDecorate %like_params DescriptorSet 2
               OpDecorate %like_params Binding 125
               OpDecorate %word DescriptorSet 2
               OpDecorate %word Binding 113
               OpDecorate %U Block
               OpMemberDecorate %U 0 Offset 0
               OpDecorate %cb0 DescriptorSet 2
               OpDecorate %cb0 Binding 122
               OpDecorate %cb3 DescriptorSet 2
               OpDecorate %cb3 Binding 123
               OpDecorate %run ArrayStride 4
               OpDecorate %S Block
               OpMemberDecorate %S 0 Offset 0
               OpDecorate %cb2 DescriptorSet 2
               OpDecorate %cb2 Binding 112
               OpDecorate %in0 Location 0
               OpDecorate %in1 Location 1
               OpDecorate %fs0 SpecId 64
               OpDecorate %fs1 SpecId 65
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %gl_VertexIndex BuiltIn VertexIndex
               OpDecorate %gl_InstanceIndex BuiltIn InstanceIndex
               OpDecorate %other Location 0
       %void = OpTypeVoid
       %bool = OpTypeBool
          %u = OpTypeInt 32 0
          %f = OpTypeFloat 32
         %v4 = OpTypeVector %f 4
         %u4 = OpTypeVector %u 4
      %carry = OpTypeStruct %u %u
         %fn = OpTypeFunction %void
      %pi_u4 = OpTypePointer Input %u4
       %pi_u = OpTypePointer Input %u
      %po_v4 = OpTypePointer Output %v4
       %po_f = OpTypePointer Output %f
       %pu_u = OpTypePointer Uniform %u
       %ps_u = OpTypePointer StorageBuffer %u
       %pf_f = OpTypePointer Function %f
      %pf_v4 = OpTypePointer Function %v4
         %u0 = OpConstant %u 0
         %u1 = OpConstant %u 1
         %u2 = OpConstant %u 2
         %u3 = OpConstant %u 3
         %u4c = OpConstant %u 4
         %u5 = OpConstant %u 5
         %u7 = OpConstant %u 7
         %u8 = OpConstant %u 8
        %u12 = OpConstant %u 12
        %u13 = OpConstant %u 13
        %u16 = OpConstant %u 16
        %u24 = OpConstant %u 24
        %u31 = OpConstant %u 31
       %u255 = OpConstant %u 255
      %u4096 = OpConstant %u 4096
         %f0 = OpConstant %f 0
         %f1 = OpConstant %f 1
         %f2 = OpConstant %f 2
      %fhalf = OpConstant %f 0.5
        %fs0 = OpSpecConstant %u 0
        %fs1 = OpSpecConstant %u 0
       %arr4 = OpTypeArray %u4 %u4c
         %ul = OpTypeInt 64 0
       %ul16 = OpConstant %ul 16
      %pu_ul = OpTypePointer Uniform %ul
          %A = OpTypeStruct %u
       %pa_A = OpTypePointer PhysicalStorageBuffer %A
       %pa_u = OpTypePointer PhysicalStorageBuffer %u
          %P = OpTypeStruct %u %arr4 %arr4 %arr4 %arr4 %ul %ul
      %pu_P = OpTypePointer Uniform %P
     %params = OpVariable %pu_P Uniform
%like_params = OpVariable %pu_P Uniform
       %ps_A = OpTypePointer StorageBuffer %A
       %word = OpVariable %ps_A StorageBuffer
   %arrblock = OpTypeArray %u4 %u4096
          %U = OpTypeStruct %arrblock
       %pu_U = OpTypePointer Uniform %U
        %cb0 = OpVariable %pu_U Uniform
        %cb3 = OpVariable %pu_U Uniform
        %run = OpTypeRuntimeArray %u
          %S = OpTypeStruct %run
       %ps_S = OpTypePointer StorageBuffer %S
        %cb2 = OpVariable %ps_S StorageBuffer
        %in0 = OpVariable %pi_u4 Input
        %in1 = OpVariable %pi_u4 Input
%gl_Position = OpVariable %po_v4 Output
%gl_VertexIndex = OpVariable %pi_u Input
%gl_InstanceIndex = OpVariable %pi_u Input
      %other = OpVariable %po_v4 Output
       %main = OpFunction %void None %fn
      %entry = OpLabel
)";
const char* const kTail = R"(
               OpReturn
               OpFunctionEnd
)";

struct Text {
    std::string s, variables;
    int next = 0;
    std::string id() { return "%t" + std::to_string(next++); }
    std::string op(const std::string& rest) {
        const std::string r = id();
        s += r + " = " + rest + "\n";
        return r;
    }
    void put(const std::string& line) { s += line + "\n"; }
    std::string u(u32 v) {  // a constant of the head's
        static const std::set<u32> have = {0, 1, 2, 3, 5, 7, 8, 12, 13, 16, 24, 31, 255, 4096};
        if (v == 4) return "%u4c";
        if (!have.count(v)) std::abort();
        return "%u" + std::to_string(v);
    }
    std::string sum_of(u32 v) {  // any number, from the constants there are
        std::string r = u(v < 4 ? v : 0);
        if (v < 4) return r;
        for (int bit = 31; bit >= 0; --bit) {
            r = op("OpShiftLeftLogical %u " + r + " %u1");
            if ((v >> bit) & 1) r = op("OpIAdd %u " + r + " %u1");
        }
        return r;
    }
    std::string bits(const std::string& x) { return op("OpBitcast %f " + x); }
    std::string uniform(const std::string& cb, u32 dword) {  // a dword of a uniform block of uvec4s, at a constant place
        const std::string v = constant(dword / 4), l = constant(dword % 4);
        return op("OpLoad %u " + op("OpAccessChain %pu_u " + cb + " %u0 " + v + " " + l));
    }
    std::string constant(u32 v) {
        const std::string name = "%k" + std::to_string(v);
        if (!consts.count(v)) consts[v] = name;
        return name;
    }
    std::map<u32, std::string> consts;
    std::string parameter(u32 member, u32 n) {
        return op("OpLoad %u " + op("OpAccessChain %pu_u %params " + constant(member) + " " + constant(n / 4) + " " + constant(n % 4)));
    }
    std::string rows(const std::string& row) {  // the dword of cb2 where that row of it begins, by its stride and its bias
        const std::string line = op("OpIMul %u " + row + " " + op("OpShiftRightLogical %u " + parameter(2, 1) + " %u2"));
        return op("OpIAdd %u " + parameter(1, 1) + " " + line);
    }
    std::string storage(const std::string& dword) { return op("OpLoad %u " + op("OpAccessChain %ps_u %cb2 %u0 " + dword)); }
    std::string instance() { return op("OpLoad %u %gl_InstanceIndex"); }
    // What the game's stages of meshes drawn several times over begin with: the instance's record, `wide` rows long, says in
    // the first dword of its row `row` where its parts begin. (The records lie behind the palette here, from row kRecords on.)
    std::string record(u32 wide, u32 row) {
        const std::string at = op("OpIAdd %u " + op("OpIMul %u " + instance() + " " + constant(wide)) + " " + constant(kRecords + row));
        return storage(rows(at));
    }
    static constexpr u32 kRecords = 1024;
    std::string choose(const std::string& c, const std::string& a, const std::string& b, const char* type = "%u") {
        return op(std::string("OpSelect ") + type + " " + c + " " + a + " " + b);
    }
    // A component of an attribute as the loader decodes it: the format's word from the specialization constant, else the block.
    std::string component(int location, u32 k) {
        const std::string l = std::to_string(location);
        const std::string spec = op("OpINotEqual %bool %fs" + l + " %u0");
        const std::string fmt = choose(spec, "%fs" + l, parameter(4, static_cast<u32>(location)));
        const std::string in = op("OpLoad %u4 %in" + l);
        const std::string kind = op("OpBitwiseAnd %u " + fmt + " %u7");
        const std::string count = op("OpBitFieldUExtract %u " + fmt + " %u4c %u3");
        const std::string one = op("OpBitwiseAnd %u " + op("OpShiftRightLogical %u " + fmt + " " + constant(8 + k)) + " %u1");
        const std::string packed = op("OpIEqual %bool " + op("OpBitFieldUExtract %u " + fmt + " %u12 %u2") + " %u1");
        const std::string whole = op("OpCompositeExtract %u " + in + " " + std::to_string(k));
        const std::string byte = op("OpBitFieldUExtract %u " + op("OpCompositeExtract %u " + in + " 0") + " " + constant(8 * k) + " %u8");
        const std::string raw = choose(packed, byte, whole);
        const std::string unorm = op("OpBitcast %u " + op("OpFDiv %f " + op("OpConvertUToF %f " + raw) + " %f255"));
        const std::string there = choose(op("OpIEqual %bool " + kind + " %u3"), unorm, raw);
        const std::string past = choose(op("OpINotEqual %bool " + one + " %u0"), "%f1bits", "%u0");
        return choose(op("OpULessThan %bool " + constant(k) + " " + count), there, past);
    }
    std::string fma(const std::string& a, const std::string& b, const std::string& c) { return op("OpExtInst %f %1 Fma " + a + " " + b + " " + c); }
    void position(const std::string& x, const std::string& y, const std::string& z, const std::string& w) {
        put("OpStore %gl_Position " + op("OpCompositeConstruct %v4 " + x + " " + y + " " + z + " " + w));
    }
};

Module assemble(Text& t, bool valid = true) {
    std::string constants = "%f1bits = OpConstant %u 1065353216\n%f255 = OpConstant %f 255\n%minus = OpConstant %f -1\n";
    for (const auto& [v, name] : t.consts) constants += name + " = OpConstant %u " + std::to_string(v) + "\n";
    std::string head = kHead;
    head.insert(head.find("       %arr4 = OpTypeArray"), constants);
    const std::string text = head + t.variables + t.s + kTail;
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::string messages;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& p, const char* m) { messages += std::to_string(p.line) + ": " + m + "\n"; });
    Module m;
    if (!tools.Assemble(text, &m) || (valid && !tools.Validate(m))) {
        std::fprintf(stderr, "a test's module is not valid: %s\n", messages.c_str());
        ++g_failures;
    }
    return m;
}

struct Rng {
    std::mt19937 g{20261224};
    u32 below(u32 n) { return static_cast<u32>(g() % n); }
    float in(float a, float b) { return a + (b - a) * static_cast<float>(g() % 65536) / 65535.0f; }
};

const std::vector<u32> kBindings = {122, 112, 123};  // cb0, cb2, cb3
constexpr u32 kFloat3 = 1 | 3 << 4 | 8 << 8, kFloat4 = 1 | 4 << 4, kBytes = 2 | 4 << 4 | 1 << 12, kBytesApart = 2 | 4 << 4, kUnorm = 3 | 4 << 4 | 1 << 12;

vertex_affine::Shape shape_of(u32 f0, u32 f1, u32 stride = 16) {
    vertex_affine::Shape s;
    s.vertex_formats[0] = f0;
    s.vertex_formats[1] = f1;
    for (u32 k = 0; k < 16; ++k) {
        s.cb_stride[k] = k == 1 ? stride : 40 + 4 * k;  // (cb2's; the others' are of no use to these stages)
        s.cb_w3[k] = k == 1 ? 0xfac : 0;
    }
    return s;
}
std::vector<u32> parameters_of(const vertex_affine::Shape& s, const u32 bias[16]) {
    gcn::StageParams p{};
    std::memcpy(p.cb_bias_dw, bias, 64);
    std::memcpy(p.cb_stride, s.cb_stride, 64);
    std::memcpy(p.cb_w3, s.cb_w3, 64);
    std::memcpy(p.vertex_formats, s.vertex_formats, 64);
    std::vector<u32> w(sizeof p / 4);
    std::memcpy(w.data(), &p, w.size() * 4);
    return w;
}

// A view: the camera at `cam`, its projection from random angles, as a game's constants hold them. vp[16] rows.
void view_of(Rng& r, float vp[16], float cam[3]) {
    const float yaw = r.in(-3.1f, 3.1f), pitch = r.in(-1.2f, 1.2f), fov = r.in(0.4f, 1.6f), aspect = r.in(1.0f, 3.6f);
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    // (one in four sees all but half the world: there x's and y's rounding is nothing against w's)
    const float t = (r.below(4) ? 1.0f : 1e-4f) / std::tan(fov / 2);
    const float right[3] = {cy, 0, -sy}, up[3] = {sy * sp, cp, cy * sp}, front[3] = {sy * cp, -sp, cy * cp};
    const float n = 0.1f, fa = 2000.0f;
    for (int k = 0; k < 3; ++k) {
        vp[k] = right[k] * t / aspect;
        vp[4 + k] = up[k] * t;
        vp[8 + k] = front[k] * fa / (fa - n);
        vp[12 + k] = front[k];
        cam[k] = r.in(-400.0f, 400.0f);
    }
    vp[3] = r.in(-0.001f, 0.001f);  // (what a jitter leaves)
    vp[7] = r.in(-0.001f, 0.001f);
    vp[11] = -n * fa / (fa - n);
    vp[15] = 0;
}

// The game's world stage: base + the vertex's part picks three rows of cb2; cb3 holds the camera and the view's rows.
struct World {
    std::string x, y, z;
};
World world_stage(Text& t, bool palette, u32 part_component = 3, const char* carry = "OpIAddCarry",
                  const std::function<std::string(const std::string& base)>& place = {}) {
    const std::string p[3] = {t.bits(t.component(0, 0)), t.bits(t.component(0, 1)), t.bits(t.component(0, 2))};
    const std::string w = t.bits(t.component(0, 3));  // (three components: 1)
    std::string rows[3];
    if (palette) {
        const std::string base = t.uniform("%cb0", 20), part = place ? "" : t.component(1, part_component);
        const std::string at = place                                 ? place(base)
                               : std::string(carry) == "OpIAddCarry" ? t.op("OpCompositeExtract %u " + t.op("OpIAddCarry %carry " + base + " " + part) + " 0")
                                                                   : t.op("OpIAdd %u " + base + " " + part);
        const std::string row = t.op("OpIMul %u " + at + " %u3");
        const std::string bias = t.parameter(1, 1), stride = t.op("OpShiftRightLogical %u " + t.parameter(2, 1) + " %u2");
        for (u32 r = 0; r < 3; ++r) {
            const std::string line = t.op("OpIMul %u " + t.op("OpIAdd %u " + row + " " + t.u(r)) + " " + stride);
            std::string m[4];
            for (u32 k = 0; k < 4; ++k)
                m[k] = t.bits(t.op("OpLoad %u " + t.op("OpAccessChain %ps_u %cb2 %u0 " + t.op("OpIAdd %u " + bias + " " + t.op("OpIAdd %u " + line + " " + t.u(k))))));
            rows[r] = t.fma(p[0], m[0], t.fma(p[1], m[1], t.fma(p[2], m[2], t.op("OpFMul %f " + m[3] + " " + w))));
        }
    } else {
        for (int r = 0; r < 3; ++r) rows[r] = p[r];
    }
    return {rows[0], rows[1], rows[2]};
}
void view_stage(Text& t, const World& at, int pos_x_twice = 0) {
    std::string d[3];
    const std::string from[3] = {at.x, at.y, at.z};
    for (u32 k = 0; k < 3; ++k) d[k] = t.op("OpFSub %f " + from[k] + " " + t.bits(t.uniform("%cb3", 4 + k)));
    std::string clip[4];
    for (u32 r = 0; r < 4; ++r) {
        std::string v[4];
        for (u32 k = 0; k < 4; ++k) v[k] = t.bits(t.uniform("%cb3", 16 + 4 * r + k));
        clip[r] = t.fma(d[0], v[0], t.fma(d[1], v[1], t.fma(d[2], v[2], v[3])));
    }
    if (pos_x_twice) clip[0] = t.op("OpFMul %f " + clip[0] + " " + at.x);
    t.position(clip[0], clip[1], clip[2], clip[3]);
}

constexpr u32 kInstances = 8;

// The numbers a stage reads: every constant buffer 16,384 dwords.
struct Numbers {
    Direct::Inputs direct;
    std::vector<vertex_affine::Buffer> buffers;  // as the recipe names them
};
Numbers numbers_of(const std::vector<u32>& bindings, const vertex_affine::Shape& shape, const vertex_affine::Recipe& r, Rng& g, bool shifted) {
    Numbers n;
    u32 bias[16] = {};
    std::vector<u32> pad(bindings.size(), 0);
    for (std::size_t k = 0; k < bindings.size(); ++k) {
        std::vector<u32> b(16384);
        for (u32& x : b) x = as_bits(g.in(-2.0f, 2.0f));
        for (const auto& w : r.wholes)
            for (u32 i = 0; w.buffer == k && i < kInstances; ++i) b[w.at + i * w.instance_step] = g.below(5);
        // A storage buffer is bound from where its bytes' block begins, the rest in its bias: the recipe is given the buffer
        // from its own first dword.
        if (shifted && k < 16 && bindings[k] < 122) bias[k] = pad[k] = 4 * g.below(16);
        n.direct.buffers[bindings[k]] = std::move(b);
    }
    for (std::size_t k = 0; k < bindings.size(); ++k) {
        std::vector<u32>& b = n.direct.buffers[bindings[k]];
        b.insert(b.begin(), pad[k], 0x7fc00000u);  // (NaN: a read before the buffer's start would show)
        n.buffers.push_back({b.data() + pad[k], static_cast<u32>(b.size()) - pad[k]});
    }
    n.direct.parameters = parameters_of(shape, bias);
    return n;
}
// A view and a palette of rigid parts, where the hand-written stages look for them.
void place_world(Numbers& n, Rng& g, u32 parts, float cam[3]) {
    float vp[16];
    view_of(g, vp, cam);
    std::vector<u32>& view = n.direct.buffers[123];
    for (u32 k = 0; k < 3; ++k) view[4 + k] = as_bits(cam[k]);
    for (u32 k = 0; k < 16; ++k) view[16 + k] = as_bits(vp[k]);
    float* palette = const_cast<float*>(static_cast<const float*>(n.buffers[1].bytes));
    for (u32 part = 0; part < parts; ++part) {
        const float a = g.in(-3.1f, 3.1f), s = g.in(0.5f, 2.0f);
        const float m[12] = {s * std::cos(a), 0, s * std::sin(a), cam[0] + g.in(-90, 90), 0, s, 0, cam[1] + g.in(-30, 30),
                             -s * std::sin(a), 0, s * std::cos(a), cam[2] + g.in(-90, 90)};
        std::memcpy(palette + 12 * part, m, sizeof m);
    }
}
void set_part(std::vector<u32>& attribute, const vertex_affine::Recipe& r, u32 part) {
    if (r.part < 0) return;
    u32& w = attribute[r.part_dword];
    const u32 mask = (r.part_bits > 31 ? ~0u : (1u << r.part_bits) - 1) << r.part_shift;
    w = (w & ~mask) | (part << r.part_shift & mask);
}

struct Totals {
    std::uint64_t vertices = 0, boxes = 0, outside = 0, clearly = 0;
    double worst = 0;
};

// The same vertices both ways; their difference as a part of the slack a box is given.
void compare(Direct& direct, Numbers& n, const vertex_affine::Recipe& r, Rng& g, int rounds, Totals& t, const char* name) {
    for (int k = 0; k < rounds; ++k) {
        std::map<u32, std::vector<u32>>& v = n.direct.vertex;
        for (u32 l = 0; l < 16; ++l) v[l] = {as_bits(g.in(-50, 50)), as_bits(g.in(-50, 50)), as_bits(g.in(-50, 50)), as_bits(g.in(-50, 50))};
        const u32 part = r.part < 0 ? 0 : g.below(1u << std::min<u32>(r.part_bits, 8));
        if (r.part >= 0) set_part(v[static_cast<u32>(r.part)], r, part);
        const u32 instance = n.direct.instance = g.below(kInstances);
        float a[4];
        if (!direct.run(n.direct, a)) {
            if (++g_failures < 40) std::fprintf(stderr, "%s: the stage could not be followed: %s\n", name, direct.bad().c_str());
            return;
        }
        vertex_affine::Matrix m;
        if (!vertex_affine::evaluate(r, n.buffers.data(), part, instance, m)) {
            if (++g_failures < 40) std::fprintf(stderr, "%s: the recipe gives nothing\n", name);
            return;
        }
        const std::vector<u32>& p = v[static_cast<u32>(r.position)];
        const float x[4] = {as_float(p[0]), as_float(p[1]), as_float(p[2]), 1};
        for (int c = 0; c < 4; ++c) {
            double is = 0, sum = 0;
            for (int j = 0; j < 4; ++j) is += static_cast<double>(m.at[c][j]) * x[j], sum += static_cast<double>(m.sum[c][j]) * std::fabs(x[j]);
            const double off = std::fabs(is - a[c]), slack = sum * vertex_affine::kSlack;
            if (!(off <= slack)) {
                if (++g_failures < 40) std::fprintf(stderr, "%s: clip %d is %.9g, the recipe says %.9g (slack %.3g)\n", name, c, a[c], is, slack);
                return;
            }
            if (slack > 0) t.worst = std::max(t.worst, off / slack);
        }
        ++t.vertices;
    }
}

// The sides' margin, written out: vertex_affine::kEdge would follow a mistake in itself.
constexpr double kWide = 1 + 1.0 / 256;

// Boxes: what past() says against the points of the box, each worked out by the stage itself.
void boxes(Direct& direct, Numbers& n, const vertex_affine::Recipe& r, Rng& g, u32 parts, const float cam[3], int rounds, Totals& t) {
    for (int k = 0; k < rounds; ++k) {
        const u32 part = r.part < 0 ? 0 : g.below(parts);
        const u32 instance = n.direct.instance = g.below(kInstances);
        vertex_affine::Box b;
        for (int a = 0; a < 3; ++a) {
            b.middle[a] = (r.part < 0 && !r.by_instance ? cam[a] : 0.0f) + g.in(-60, 60);
            b.half[a] = std::pow(10.0f, g.in(-2, 1.5f));
        }
        vertex_affine::Matrix m;
        vertex_affine::Planes p;
        CHECK(vertex_affine::evaluate(r, n.buffers.data(), part, instance, m));
        if (k & 1) {  // one that all but touches a side: moved along its normal until its farthest corner lies there
            const int side = static_cast<int>(g.below(4));
            const double sign = side % 2 ? -1 : 1;
            double c[3], most = kWide * m.at[3][3] + sign * m.at[side / 2][3], square = 0;
            for (int a = 0; a < 3; ++a) {
                c[a] = kWide * m.at[3][a] + sign * m.at[side / 2][a];
                most += c[a] * b.middle[a] + std::fabs(c[a]) * b.half[a];
                square += c[a] * c[a];
            }
            const double to = (g.below(2) ? 1 : -1) * std::pow(10.0, g.in(-7, -1));
            for (int a = 0; a < 3; ++a) b.middle[a] += static_cast<float>((to - most) * c[a] / square);
        }
        float reach[3];
        for (int a = 0; a < 3; ++a) reach[a] = std::fabs(b.middle[a]) + b.half[a];
        CHECK(vertex_affine::planes(m, reach, p));
        const unsigned out = vertex_affine::past(p, b.middle, b.half);
        ++t.boxes;
        // The largest of each side's plane over the box, in doubles: how clearly it is outside.
        for (int side = 0; side < 4; ++side) {
            const double sign = side % 2 ? -1 : 1;
            double most = kWide * m.at[3][3] + sign * m.at[side / 2][3], size = 0;
            for (int a = 0; a < 3; ++a) {
                const double c = kWide * m.at[3][a] + sign * m.at[side / 2][a];
                most += c * b.middle[a] + std::fabs(c) * b.half[a];
                size += static_cast<double>(m.sum[3][a] + m.sum[side / 2][a]) * reach[a];
            }
            size += m.sum[3][3] + m.sum[side / 2][3];
            const bool said = (out >> side) & 1;
            if (most < -size * 1e-5) {
                ++t.clearly;
                CHECK(said);
            }
            if (most > size * 1e-6) CHECK(!said);
        }
        CHECK(out < 16);
        if (!out) continue;
        ++t.outside;
        for (int q = 0; q < 40; ++q) {
            std::map<u32, std::vector<u32>>& v = n.direct.vertex;
            for (u32 l = 0; l < 16; ++l) v[l] = {0, 0, 0, 0};
            std::vector<u32>& at = v[static_cast<u32>(r.position)];
            for (int a = 0; a < 3; ++a) {
                const float f = q < 8 ? ((q >> a) & 1 ? 1.0f : -1.0f) : g.in(-1, 1);
                at[static_cast<std::size_t>(a)] = as_bits(b.middle[a] + f * b.half[a]);
            }
            if (r.part >= 0) set_part(v[static_cast<u32>(r.part)], r, part);
            float c[4];
            CHECK(direct.run(n.direct, c));
            for (int side = 0; side < 4; ++side)
                if ((out >> side) & 1) CHECK(kWide * c[3] + (side % 2 ? -c[side / 2] : c[side / 2]) < 0);
        }
    }
}

struct Expect {
    int part = -1;
    u32 dword = 0, shift = 0, bits = 0;
    u32 buffers = 0, words3 = 0;  // 0: cb3 alone, and cb0 and cb2 with a part
    bool by_instance = false;
};
bool same(const vertex_affine::Recipe& a, const vertex_affine::Recipe& b) {
    const auto bytes = [](const auto& x, const auto& y) { return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0); };
    return a.position == b.position && a.part == b.part && a.part_dword == b.part_dword && a.part_shift == b.part_shift && a.part_bits == b.part_bits &&
           a.buffers == b.buffers && a.by_instance == b.by_instance && bytes(a.constants, b.constants) && bytes(a.wholes, b.wholes) && bytes(a.loads, b.loads) && bytes(a.steps, b.steps) &&
           std::memcmp(a.out, b.out, sizeof a.out) == 0;
}
// A draw whose shape differs only in words the recipe did not say it read must get the same recipe.
void told(const Module& m, const std::vector<u32>& bindings, const vertex_affine::Shape& shape, const vertex_affine::Recipe& r, const char* name) {
    vertex_affine::Shape other = shape;
    for (u32 k = 0; k < 16; ++k) {
        if (!((r.formats_read >> k) & 1)) other.vertex_formats[k] ^= 0x1a5;
        if (!((r.strides_read >> k) & 1)) other.cb_stride[k] += 52;
        if (!((r.w3_read >> k) & 1)) other.cb_w3[k] ^= 0x249;
    }
    vertex_affine::Recipe again;
    if (!vertex_affine::read(m, bindings, other, again) || !same(r, again)) {
        if (++g_failures < 40) std::fprintf(stderr, "%s: a word of the shape it did not say it read changes it\n", name);
    }
}
Totals g_totals;
void good(const char* name, const std::function<void(Text&)>& body, const vertex_affine::Shape& shape, const Expect& e, u32 formats, u32 strides) {
    Text t;
    body(t);
    const Module m = assemble(t);
    vertex_affine::Recipe r;
    std::string why;
    if (!vertex_affine::read(m, kBindings, shape, r, &why)) {
        std::fprintf(stderr, "%s: no recipe: %s\n", name, why.c_str());
        ++g_failures;
        return;
    }
    CHECK(r.position == 0 && r.part == e.part && r.by_instance == e.by_instance);
    if (e.part >= 0) CHECK(r.part_dword == e.dword && r.part_shift == e.shift && r.part_bits == e.bits);
    if (r.formats_read != formats || r.strides_read != strides || r.w3_read != e.words3) {
        std::fprintf(stderr, "%s: it read formats %x, strides %x, words 3 %x\n", name, r.formats_read, r.strides_read, r.w3_read);
        ++g_failures;
    }
    CHECK(r.buffers == (e.buffers ? e.buffers : e.part < 0 ? 4u : 7u));
    told(m, kBindings, shape, r, name);
    Direct direct(m);
    Rng g;
    for (int k = 0; k < 12; ++k) {
        Numbers n = numbers_of(kBindings, shape, r, g, true);
        compare(direct, n, r, g, 40, g_totals, name);
        float cam[3];
        place_world(n, g, 100, cam);
        boxes(direct, n, r, g, 30, cam, 60, g_totals);
    }
}
int g_refused = 0;
void bad(const char* name, const std::function<void(Text&)>& body, const vertex_affine::Shape& shape, const char* expected,
         const std::vector<u32>& bindings = kBindings, bool valid = true) {
    Text t;
    body(t);
    const Module m = assemble(t, valid);
    vertex_affine::Recipe r;
    std::string why;
    if (vertex_affine::read(m, bindings, shape, r, &why) || why != expected) {
        std::fprintf(stderr, "%s: %s, not refused as \"%s\"\n", name, why.empty() ? "a recipe" : why.c_str(), expected);
        ++g_failures;
    }
    ++g_refused;
}

void by_hand() {
    const vertex_affine::Shape bytes = shape_of(kFloat3, kBytes);
    const Expect fourth{1, 0, 24, 8};
    good("a mesh in the world", [](Text& t) { view_stage(t, world_stage(t, false)); }, bytes, {}, 1, 0);
    good("a mesh of parts", [](Text& t) { view_stage(t, world_stage(t, true)); }, bytes, fourth, 3, 2);
    good("its parts by a plain sum", [](Text& t) { view_stage(t, world_stage(t, true, 3, "OpIAdd")); }, bytes, fourth, 3, 2);
    good("the part a channel of its own", [](Text& t) { view_stage(t, world_stage(t, true)); }, shape_of(kFloat3, kBytesApart), {1, 3, 0, 32}, 3, 2);
    good("the part in the second byte", [](Text& t) { view_stage(t, world_stage(t, true, 1)); }, bytes, {1, 0, 8, 8}, 3, 2);
    good("rows of 32 bytes", [](Text& t) { view_stage(t, world_stage(t, true)); }, shape_of(kFloat3, kBytes, 32), fourth, 3, 2);
    good("a branch after the position", [](Text& t) {
        view_stage(t, world_stage(t, true));
        t.put("OpSelectionMerge %after None\nOpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %after\n%then = OpLabel\n"
              "OpStore %other " + std::string("%nothing") + "\nOpBranch %after\n%after = OpLabel");
        t.variables = "";
        t.s = "%nothing = OpCompositeConstruct %v4 %f0 %f0 %f0 %f0\n" + t.s;
    }, bytes, fourth, 3, 2);
    good("a branch closed before it", [](Text& t) {
        t.put("OpSelectionMerge %after None\nOpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %after\n%then = OpLabel\n"
              "OpBranch %after\n%after = OpLabel");
        view_stage(t, world_stage(t, true));
    }, bytes, fourth, 3, 2);
    good("through a variable", [](Text& t) {
        t.variables = "%v = OpVariable %pf_f Function\n";
        World w = world_stage(t, true);
        t.put("OpStore %v " + w.x);
        w.x = t.op("OpLoad %f %v");
        view_stage(t, w);
    }, bytes, fourth, 3, 2);
    good("scaled, turned round and moved", [](Text& t) {
        World w = world_stage(t, true);
        w.x = t.op("OpFNegate %f " + t.op("OpFMul %f " + w.x + " %f2"));
        w.y = t.op("OpFAdd %f " + t.op("OpFDiv %f " + w.y + " %f2") + " %fhalf");
        w.z = t.op("OpFSub %f %f1 " + t.op("OpFMul %f %minus " + w.z));
        view_stage(t, w);
    }, bytes, fourth, 3, 2);

    good("a place of two numbers, one of them twice, and two constants", [](Text& t) {
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string& base) {
            const std::string two = t.op("OpIAdd %u " + t.op("OpIAdd %u " + base + " " + t.uniform("%cb0", 21)) + " " + base);
            return t.op("OpISub %u " + t.op("OpIAdd %u " + t.op("OpIAdd %u " + two + " " + t.component(1, 3)) + " %u5") + " %u3");
        }));
    }, bytes, fourth, 3, 2);
    good("the part's bits taken in steps", [](Text& t) {
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string& base) {
            const std::string n = t.op("OpCompositeExtract %u " + t.op("OpLoad %u4 %in1") + " 0");
            const std::string half = t.op("OpBitFieldUExtract %u " + n + " %u8 %u24");  // bits 8 to 31, of them 8 to 15, and those wider than they are
            const std::string byte = t.op("OpBitwiseAnd %u " + t.op("OpBitFieldUExtract %u " + half + " %u8 %u8") + " " + t.constant(4095));
            const std::string none = t.op("OpShiftRightLogical %u " + byte + " %u12");  // nothing left
            return t.op("OpIAdd %u " + t.op("OpIAdd %u " + base + " " + byte) + " " + none);
        }));
    }, bytes, {1, 0, 16, 8}, 1, 2);
    good("the palette's word 3 asked", [](Text& t) {
        World w = world_stage(t, true);
        const std::string there = t.op("OpIEqual %bool " + t.op("OpBitwiseAnd %u " + t.parameter(3, 1) + " %u7") + " %u4c");
        w.x = t.choose(there, w.x, "%f0", "%f");
        view_stage(t, w);
    }, bytes, {1, 0, 24, 8, 0, 2}, 3, 2);
    good("the same place in two buffers", [](Text& t) {
        World w = world_stage(t, false);
        w.y = t.fma(w.y, t.bits(t.uniform("%cb0", 17)), w.z);
        view_stage(t, w);
    }, bytes, {-1, 0, 0, 0, 5}, 1, 0);

    // Drawn several times at once: which rows are read rests on the instance's number.
    const auto placed = [](Text& t, const std::function<std::string(const std::string& base)>& place) { return world_stage(t, true, 3, "", place); };
    const Expect many{1, 0, 24, 8, 6, 0, true}, alone{-1, 0, 0, 0, 6, 0, true};
    good("an instance's record", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string&) { return t.op("OpIAdd %u " + t.component(1, 3) + " " + t.record(13, 5)); }));
    }, bytes, many, 3, 2);
    good("rows of 32 bytes and an instance's record", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string&) { return t.op("OpIAdd %u " + t.component(1, 3) + " " + t.record(13, 5)); }));
    }, shape_of(kFloat3, kBytes, 32), many, 3, 2);
    good("its number beside the part and the draw's", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string& base) {
            const std::string n = t.instance(), five = t.op("OpIAdd %u " + t.op("OpIMul %u " + n + " %u5") + " " + n);
            return t.op("OpIAdd %u " + t.op("OpIAdd %u " + base + " " + t.component(1, 3)) + " " + t.op("OpISub %u " + five + " " + t.op("OpIMul %u " + n + " %u2")));
        }));
    }, bytes, {1, 0, 24, 8, 7, 0, true}, 3, 2);
    good("its number alone", [&](Text& t) { view_stage(t, placed(t, [&](const std::string&) { return t.instance(); })); }, bytes, alone, 1, 2);
    good("its own place, in floats", [&](Text& t) {
        World w = world_stage(t, true);
        w.x = t.op("OpFAdd %f " + w.x + " " + t.bits(t.record(4, 0)));
        w.z = t.op("OpFAdd %f " + w.z + " " + t.bits(t.record(7, 0)));
        view_stage(t, w);
    }, bytes, {1, 0, 24, 8, 7, 0, true}, 3, 2);
    good("two of its records", [&](Text& t) {  // (the first of either lies at the same place)
        const auto by = [&](u32 wide) { return placed(t, [&](const std::string&) { return t.op("OpIAdd %u " + t.component(1, 3) + " " + t.record(wide, 5)); }); };
        const World a = by(13), b = by(7);
        view_stage(t, {a.x, b.x, a.z});
    }, bytes, many, 3, 2);
    good("two rows by its number", [&](Text& t) {
        const auto by = [&](const char* times) { return placed(t, [&](const std::string&) { return t.op("OpIMul %u " + t.instance() + " " + times); }); };
        const World a = by("%u2"), b = by("%u5");
        view_stage(t, {a.x, b.x, a.z});
    }, bytes, alone, 1, 2);
    good("its number, of no use to the position", [&](Text& t) {
        view_stage(t, world_stage(t, true));
        t.put("OpStore %other " + t.op("OpCompositeConstruct %v4 " + t.bits(t.record(13, 5)) + " %f0 %f0 %f0"));
    }, bytes, fourth, 3, 2);
    good("its number times nothing", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string& base) {
            return t.op("OpIAdd %u " + t.op("OpIAdd %u " + base + " " + t.component(1, 3)) + " " + t.op("OpIMul %u " + t.instance() + " %u0"));
        }));
    }, bytes, fourth, 3, 2);
    bad("the instance's number as a number", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.op("OpConvertUToF %f " + t.instance()));
        view_stage(t, w);
    }, bytes, "a whole number made a float");
    bad("its bits as a number", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.bits(t.instance()));
        view_stage(t, w);
    }, bytes, "a whole number's bits as a float");
    bad("every other instance", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string& base) {
            return t.op("OpIAdd %u " + t.op("OpIAdd %u " + base + " " + t.component(1, 3)) + " " + t.op("OpShiftRightLogical %u " + t.instance() + " %u1"));
        }));
    }, bytes, "bits of a number that is worked out");
    bad("a record the part picks", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string&) { return t.storage(t.rows(t.op("OpIAdd %u " + t.component(1, 3) + " " + t.constant(Text::kRecords)))); }));
    }, bytes, "a float as a whole number");
    bad("a record its record picks", [&](Text& t) {
        view_stage(t, placed(t, [&](const std::string&) { return t.storage(t.rows(t.op("OpIAdd %u " + t.record(13, 5) + " " + t.constant(Text::kRecords)))); }));
    }, bytes, "a float as a whole number");

    bad("the vertex times itself", [](Text& t) { view_stage(t, world_stage(t, true), 1); }, bytes, "the vertex times the vertex");
    bad("a wave", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.op("OpExtInst %f %1 Sin " + w.x));
        view_stage(t, w);
    }, bytes, "a function that is no sum of products");
    bad("the vertex's number", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.op("OpConvertUToF %f " + t.op("OpLoad %u %gl_VertexIndex")));
        view_stage(t, w);
    }, bytes, "the vertex's number");
    bad("the vertex chooses", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.choose(t.op("OpIEqual %bool " + t.component(1, 0) + " %u5"), w.y, w.x, "%f");
        view_stage(t, w);
    }, bytes, "a comparison");
    bad("a constant chooses", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.choose(t.op("OpIEqual %bool " + t.uniform("%cb0", 3) + " %u5"), w.y, w.x, "%f");
        view_stage(t, w);
    }, bytes, "a comparison");
    bad("the part as a number", [](Text& t) {
        World w = world_stage(t, true);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.op("OpConvertUToF %f " + t.component(1, 3)));
        view_stage(t, w);
    }, bytes, "a whole number made a float");
    bad("two parts", [](Text& t) {
        const World a = world_stage(t, true, 3), b = world_stage(t, true, 2);
        view_stage(t, {a.x, b.y, a.z});
    }, bytes, "two parts in one vertex");
    bad("a part that is a fraction", [](Text& t) { view_stage(t, world_stage(t, true)); }, shape_of(kFloat3, kUnorm), "a whole number made a float");
    bad("a position of bytes", [](Text& t) { view_stage(t, world_stage(t, false)); }, shape_of(kUnorm, kBytes), "a whole number made a float");
    bad("a position of four numbers", [](Text& t) { view_stage(t, world_stage(t, true)); }, shape_of(kFloat4, kBytes), "the vertex's place is not three floats");
    bad("a position of halves", [](Text& t) {
        World w = world_stage(t, false);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.bits(t.op("OpBitwiseAnd %u " + t.op("OpCompositeExtract %u " + t.op("OpLoad %u4 %in0") + " 1") + " " + t.constant(4095))));
        view_stage(t, w);
    }, bytes, "the vertex's place is not three floats");
    bad("a position of high bits", [](Text& t) {
        World w = world_stage(t, false);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.bits(t.op("OpShiftRightLogical %u " + t.op("OpCompositeExtract %u " + t.op("OpLoad %u4 %in0") + " 1") + " %u8")));
        view_stage(t, w);
    }, bytes, "the vertex's place is not three floats");
    bad("a part with a sign", [](Text& t) {
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string& base) {
            return t.op("OpIAdd %u " + base + " " + t.op("OpBitFieldSExtract %u " + t.op("OpCompositeExtract %u " + t.op("OpLoad %u4 %in1") + " 0") + " %u24 %u8"));
        }));
    }, bytes, "a signed value of the vertex's as a place");
    bad("a part of scattered bits", [](Text& t) {
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string& base) {
            return t.op("OpIAdd %u " + base + " " + t.op("OpBitwiseAnd %u " + t.op("OpCompositeExtract %u " + t.op("OpLoad %u4 %in1") + " 0") + " " + t.constant(0xf0f)));
        }));
    }, bytes, "scattered bits of a value");
    bad("a place of three numbers", [](Text& t) {
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string& base) {
            const std::string two = t.op("OpIAdd %u " + base + " " + t.uniform("%cb0", 21));
            return t.op("OpIAdd %u " + t.op("OpIAdd %u " + two + " " + t.uniform("%cb0", 22)) + " " + t.component(1, 3));
        }));
    }, bytes, "a place of three numbers");
    bad("another word of the parameters", [](Text& t) {
        World w = world_stage(t, false);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.bits(t.op("OpLoad %u " + t.op("OpAccessChain %pu_u %params %u0"))));
        view_stage(t, w);
    }, bytes, "another parameter");
    bad("two attributes", [](Text& t) {
        World w = world_stage(t, false);
        w.y = t.op("OpFAdd %f " + w.y + " " + t.bits(t.component(1, 1)));
        view_stage(t, w);
    }, shape_of(kFloat3, kFloat3), "two attributes in the position");
    bad("a buffer of another's", [](Text& t) { view_stage(t, world_stage(t, true)); }, bytes, "a buffer that is not one of the stage's", {122, 113, 123});
    bad("in a branch", [](Text& t) {
        const World w = world_stage(t, true);
        t.put("OpSelectionMerge %after None\nOpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %after\n%then = OpLabel");
        view_stage(t, w);
        t.put("OpBranch %after\n%after = OpLabel");
    }, bytes, "a branch decides the position");
    bad("after a way out", [](Text& t) {
        const World w = world_stage(t, true);
        t.put("OpSelectionMerge %after None\nOpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %after\n%then = OpLabel\n"
              "OpReturn\n%after = OpLabel");
        view_stage(t, w);
    }, bytes, "a branch decides the position");
    bad("after a branch that says not where it ends", [](Text& t) {  // (no module of the lift's: SPIR-V forbids it)
        const World w = world_stage(t, true);
        t.put("OpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %after\n%then = OpLabel");
        view_stage(t, w);
        t.put("OpBranch %after\n%after = OpLabel");
    }, bytes, "a branch decides the position", kBindings, false);
    bad("stored twice", [](Text& t) {
        const World w = world_stage(t, true);
        view_stage(t, w);
        view_stage(t, {w.y, w.x, w.z});
    }, bytes, "the position stored twice");
    bad("one lane stored over", [](Text& t) {
        view_stage(t, world_stage(t, true));
        t.put("OpStore " + t.op("OpAccessChain %po_f %gl_Position %u1") + " %f0");
    }, bytes, "the position stored in parts");
    bad("a variable written twice", [](Text& t) {
        t.variables = "%v = OpVariable %pf_f Function\n";
        World w = world_stage(t, true);
        t.put("OpStore %v " + w.x + "\nOpStore %v " + w.y);
        w.x = t.op("OpLoad %f %v");
        view_stage(t, w);
    }, bytes, "a variable written more than once");
    bad("a variable written over in part", [](Text& t) {
        t.variables = "%v = OpVariable %pf_v4 Function\n";
        World w = world_stage(t, true);
        t.put("OpStore %v " + t.op("OpCompositeConstruct %v4 " + w.x + " " + w.y + " " + w.z + " %f1"));
        t.put("OpStore " + t.op("OpAccessChain %pf_f %v %u1") + " " + w.x);
        w.y = t.op("OpCompositeExtract %f " + t.op("OpLoad %v4 %v") + " 1");
        view_stage(t, w);
    }, bytes, "a variable written more than once");
    // What it would leave out with a triangle: a word of a buffer, by a store or an atomic, before the position or after it.
    for (const bool before : {false, true}) {
        const auto writing = [before](const std::function<void(Text&)>& write) {
            return [before, write](Text& t) {
                if (before) write(t);
                view_stage(t, world_stage(t, true));
                if (!before) write(t);
            };
        };
        bad("a store to a buffer", writing([](Text& t) { t.put("OpStore " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5") + " %u1"); }), bytes, "it writes to memory");
        bad("a store to a whole block", writing([](Text& t) { t.put("OpStore %word " + t.op("OpCompositeConstruct %A %u1")); }), bytes, "it writes to memory");
        bad("a store by an address made", writing([](Text& t) {
            t.put("OpStore " + t.op("OpCopyObject %ps_u " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5")) + " %u1");
        }), bytes, "it writes to memory", kBindings, false);
        bad("an atomic", writing([](Text& t) { t.op("OpAtomicIAdd %u " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5") + " %u1 %u0 %u1"); }), bytes, "it writes to memory");
        bad("an atomic exchange", writing([](Text& t) { t.op("OpAtomicExchange %u " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5") + " %u1 %u0 %u1"); }), bytes, "it writes to memory");
        bad("an atomic store", writing([](Text& t) { t.put("OpAtomicStore " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5") + " %u1 %u0 %u1"); }), bytes, "it writes to memory");
    }
    // The lift's own copy of the position, at the address the parameters hold for it; and one at any other address.
    const auto copy = [](Text& t, const std::string& address) {
        const std::string at = t.op("OpIMul %ul " + t.op("OpUConvert %ul " + t.op("OpLoad %u %gl_VertexIndex")) + " %ul16");
        t.put("OpStore " + t.op("OpAccessChain %pa_u " + t.op("OpConvertUToPtr %pa_A " + t.op("OpIAdd %ul " + address + " " + at)) + " %u0") + " %u1 Aligned 4");
    };
    const auto held = [](Text& t, u32 member) { return t.op("OpLoad %ul " + t.op("OpAccessChain %pu_ul %params " + t.constant(member))); };
    good("the lift's copy of what it gives", [&](Text& t) {
        copy(t, held(t, 5));
        view_stage(t, world_stage(t, true));
        copy(t, t.op("OpIAdd %ul %ul16 " + held(t, 5)));
    }, bytes, fourth, 3, 2);
    bad("a store at another parameter's address", [&](Text& t) {
        view_stage(t, world_stage(t, true));
        copy(t, held(t, 5));
        copy(t, held(t, 6));
    }, bytes, "it writes to memory");
    bad("a store at the address another block like it holds", [&](Text& t) {
        copy(t, t.op("OpLoad %ul " + t.op("OpAccessChain %pu_ul %like_params " + t.constant(5))));
        view_stage(t, world_stage(t, true));
    }, bytes, "it writes to memory");
    bad("a store at an address of the game's", [&](Text& t) {
        copy(t, t.op("OpUConvert %ul " + t.uniform("%cb0", 7)));
        view_stage(t, world_stage(t, true));
    }, bytes, "it writes to memory");
    bad("a store at an address the lift's is multiplied into", [&](Text& t) {
        copy(t, t.op("OpIMul %ul %ul16 " + held(t, 5)));
        view_stage(t, world_stage(t, true));
    }, bytes, "it writes to memory");
    good("an atomic read, and an output in parts", [](Text& t) {
        t.op("OpAtomicLoad %u " + t.op("OpAccessChain %ps_u %cb2 %u0 %u5") + " %u1 %u0");
        view_stage(t, world_stage(t, true));
        t.put("OpStore " + t.op("OpAccessChain %po_f %other %u1") + " %f0");
    }, bytes, fourth, 3, 2);
    bad("a branch's value", [](Text& t) {
        World w = world_stage(t, true);
        t.put("OpSelectionMerge %after None\nOpBranchConditional " + t.op("OpINotEqual %bool " + t.uniform("%cb0", 0) + " %u0") + " %then %otherwise\n%then = OpLabel\n"
              "OpBranch %after\n%otherwise = OpLabel\nOpBranch %after\n%after = OpLabel");
        w.x = t.op("OpPhi %f " + w.x + " %then " + w.y + " %otherwise");
        view_stage(t, w);
    }, bytes, "a branch chooses");
    bad("nothing of the vertex", [](Text& t) { view_stage(t, {"%f1", "%f2", "%f0"}); }, bytes, "no vertex attribute in the position");
    bad("no position", [](Text& t) { t.put("OpStore %other " + t.op("OpCompositeConstruct %v4 %f0 %f0 %f0 %f0")); }, bytes, "no store to the position");
    vertex_affine::Recipe r;
    std::string why;
    CHECK(!vertex_affine::read({}, kBindings, bytes, r, &why) && why == "not a SPIR-V module");
    CHECK(!vertex_affine::read({0x07230203u, 0x10000, 0, 1, 0, 0}, kBindings, bytes, r, &why) && why == "a malformed instruction");
}

// How often a number is rounded in a recipe's steps, at most (a division counted as a product).
unsigned rounds(const vertex_affine::Recipe& r) {
    std::map<unsigned, unsigned> of;
    unsigned most = 0;
    for (const vertex_affine::Recipe::Step& s : r.steps) most = std::max(most, of[s.dst] = std::max(of[s.k] + of[s.a] + 1, of[s.c]) + 1);
    return most;
}

// As many steps one after another as the slack is good for, and more.
void deepest() {
    const vertex_affine::Shape shape = shape_of(kFloat3, kBytes);
    for (const bool by_products : {false, true}) {
        unsigned most = 0;
        bool refused = false;
        for (int extra = 0; extra < 40 && !refused; ++extra) {
            Text t;
            World w = world_stage(t, false);
            std::string by = t.bits(t.uniform("%cb3", 40));
            for (int k = 0; by_products && k < 4; ++k) w.y = t.op("OpFMul %f " + w.y + " %fhalf");  // (what both factors were rounded by counts)
            for (int k = 0; k < extra; ++k) (by_products ? by : w.y) = t.op(std::string(by_products ? "OpFMul" : "OpFAdd") + " %f " + (by_products ? by : w.y) + " " + (k & 1 ? "%f2" : "%fhalf"));
            if (by_products) w.y = t.op("OpFMul %f " + by + " " + w.y);
            view_stage(t, w);
            vertex_affine::Recipe r;
            std::string why;
            if (vertex_affine::read(assemble(t), kBindings, shape, r, &why)) {
                CHECK(rounds(r) >= most);
                most = rounds(r);
            } else {
                refused = true;
                CHECK(why == "too many steps one after another");
            }
        }
        CHECK(refused && most <= 26 && most >= 24);
    }
}

// As long as a recipe may be, and longer.
void longest() {
    const vertex_affine::Shape shape = shape_of(kFloat3, kBytes);
    std::size_t most = 0;
    for (int extra = 60; extra < 200; ++extra) {
        Text t;
        World w = world_stage(t, false);
        // (Many numbers added up two by two, so that none goes through many sums.)
        std::vector<std::string> many;
        for (int k = 0; k < extra / 2; ++k) many.push_back(t.op("OpFMul %f " + t.bits(t.uniform("%cb3", static_cast<u32>(300 + k))) + " " + (extra & 1 && !k ? "%f2" : "%fhalf")));
        while (many.size() > 1) {
            std::vector<std::string> sums;
            for (std::size_t k = 0; k + 1 < many.size(); k += 2) sums.push_back(t.op("OpFAdd %f " + many[k] + " " + many[k + 1]));
            if (many.size() & 1) sums.push_back(many.back());
            many = sums;
        }
        w.y = t.op("OpFAdd %f " + w.y + " " + many[0]);
        view_stage(t, w);
        vertex_affine::Recipe r;
        std::string why;
        const Module m = assemble(t);
        if (!vertex_affine::read(m, kBindings, shape, r, &why)) {
            CHECK(why == "too long" && most > vertex_affine::Recipe::kMostRegisters - 4);
            return;
        }
        most = vertex_affine::Recipe::kFirstFree + r.constants.size() + r.loads.size() + r.steps.size();
        CHECK(most <= vertex_affine::Recipe::kMostRegisters);
    }
    CHECK(!"no recipe is too long");
}

// What evaluate() and planes() must refuse.
void short_buffers() {
    Text t;
    view_stage(t, world_stage(t, true));
    const Module m = assemble(t);
    const vertex_affine::Shape shape = shape_of(kFloat3, kBytes);
    vertex_affine::Recipe r;
    CHECK(vertex_affine::read(m, kBindings, shape, r));
    Rng g;
    Numbers n = numbers_of(kBindings, shape, r, g, false);
    float cam[3];
    place_world(n, g, 256, cam);
    const_cast<u32*>(static_cast<const u32*>(n.buffers[0].bytes))[20] = 2;
    vertex_affine::Matrix out;
    std::vector<vertex_affine::Buffer> b = n.buffers;
    b[1].dwords = (2 + 7) * 12 + 12;
    CHECK(vertex_affine::evaluate(r, b.data(), 7, 0, out));
    CHECK(!vertex_affine::evaluate(r, b.data(), 8, 0, out));  // a part past the palette's end
    b[1].dwords -= 1;
    CHECK(!vertex_affine::evaluate(r, b.data(), 7, 0, out));
    b = n.buffers;
    b[0].dwords = 20;
    CHECK(!vertex_affine::evaluate(r, b.data(), 0, 0, out));
    b = n.buffers;
    b[2] = {};
    CHECK(!vertex_affine::evaluate(r, b.data(), 0, 0, out));
    float* view = const_cast<float*>(static_cast<const float*>(n.buffers[2].bytes));
    const float reach[3] = {1, 1, 1};
    for (const float f : {INFINITY, -INFINITY, NAN, 1e36f}) {
        const float was = view[16];
        view[16] = f;
        CHECK(!vertex_affine::evaluate(r, n.buffers.data(), 0, 0, out));
        view[16] = was;
    }
    vertex_affine::Planes p;
    CHECK(vertex_affine::evaluate(r, n.buffers.data(), 0, 0, out) && vertex_affine::planes(out, reach, p));
    for (const float f : {INFINITY, NAN, 1e36f}) {
        vertex_affine::Matrix m = out;
        m.sum[0][0] = f;
        CHECK(!vertex_affine::planes(m, reach, p));
    }
    const float far[3] = {1e33f, 1e33f, 1e33f}, none[3] = {NAN, 1, 1};
    CHECK(!vertex_affine::planes(out, far, p) && !vertex_affine::planes(out, none, p));
    // A box of no size and a box that is not a number: never outside where it is not known.
    vertex_affine::planes(out, reach, p);
    const float lost[3] = {NAN, 0, 0}, here[3] = {0, 0, 0}, endless[3] = {INFINITY, INFINITY, INFINITY};
    CHECK(!vertex_affine::past(p, lost, reach) && !vertex_affine::past(p, here, endless));
}

// What each of the sums' numbers adds to a side's distance: those of a row weigh on the sides the row is in, the first three by the
// mesh's reach.
void shares() {
    const float reach[3] = {2, 3, 5};
    vertex_affine::Planes none;
    CHECK(vertex_affine::planes(vertex_affine::Matrix{}, reach, none));
    for (int row = 0; row < 4; ++row)
        for (int k = 0; k < 4; ++k) {
            vertex_affine::Matrix m{};
            m.sum[row][k] = 4 / vertex_affine::kSlack;
            vertex_affine::Planes p;
            CHECK(vertex_affine::planes(m, reach, p));
            for (int side = 0; side < 4; ++side) {
                const double by = row == 3 ? 4 * kWide : row == side / 2 ? 4 : 0;
                CHECK(std::fabs(p.d[side] - none.d[side] - by * (k < 3 ? reach[k] : 1)) < 1e-4);
            }
        }
}

// The same for what an instance reads: a record of its own, and rows by its number.
void short_records() {
    const vertex_affine::Shape shape = shape_of(kFloat3, kBytes);
    vertex_affine::Matrix out;
    Rng g;
    for (const bool record : {true, false}) {
        Text t;
        view_stage(t, world_stage(t, true, 3, "", [&](const std::string&) { return record ? t.op("OpIAdd %u " + t.component(1, 3) + " " + t.record(13, 5)) : t.instance(); }));
        vertex_affine::Recipe r;
        CHECK(vertex_affine::read(assemble(t), kBindings, shape, r) && r.by_instance);
        const Numbers n = numbers_of(kBindings, shape, r, g, false);
        std::vector<vertex_affine::Buffer> b = n.buffers;
        // The record: the first dword of row 13 x instance + 5 behind the palette; the rows: three to an instance, of four dwords.
        const auto last = [&](u32 instance) { return record ? (Text::kRecords + 13 * instance + 5) * 4 : 12 * instance + 11; };
        for (const u32 instance : {0u, 1u, 7u}) {
            b[1].dwords = last(instance) + 1;
            CHECK(vertex_affine::evaluate(r, b.data(), 0, instance, out));
            CHECK(!vertex_affine::evaluate(r, b.data(), 0, instance + 1, out));
            b[1].dwords -= 1;
            CHECK(!vertex_affine::evaluate(r, b.data(), 0, instance, out));
        }
    }
}

// A folder of the game's own stages.
void folder(const char* dir, const char* classes_file) {
    std::map<std::string, std::string> classes;
    if (classes_file) {
        std::ifstream f(classes_file);
        for (std::string line; std::getline(f, line);) {
            std::istringstream s(line);
            std::string c, name;
            if (s >> c >> name) classes[name] = c;
        }
    }
    std::map<std::string, std::map<std::string, int>> by_class;  // class -> what read() said -> how many
    std::map<std::string, std::string> example;
    int files = 0, found = 0;
    Totals t;
    Rng g;
    std::size_t registers = 0, loads = 0, wholes = 0;
    unsigned rounded = 0;
    std::vector<std::filesystem::path> paths;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().string().ends_with(".vs.lift.spv")) paths.push_back(e.path());
    std::sort(paths.begin(), paths.end());
    for (const auto& path : paths) {
        std::ifstream f(path, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(f)), {});
        Module m(bytes.size() / 4);
        std::memcpy(m.data(), bytes.data(), m.size() * 4);
        ++files;
        std::set<u32> locations;
        std::map<u32, u32> set_of, binding_of, storage_of, location_of, buffer_of;
        std::vector<u32> variables;  // the uniform and storage blocks, in the order the stage lists them
        for (std::size_t i = 5; i < m.size() && m[i] >> 16; i += m[i] >> 16) {
            const u32 op = m[i] & 0xffff;
            const char* const text = reinterpret_cast<const char*>(&m[i + 2]);
            if (op == 5 && std::strncmp(text, "cb", 2) == 0 && std::isdigit(static_cast<unsigned char>(text[2])))  // its number among the stage's buffers
                buffer_of[m[i + 1]] = static_cast<u32>(std::atoi(text + 2));
            if (op == 71 && m[i + 2] == 30) location_of[m[i + 1]] = m[i + 3];
            if (op == 71 && m[i + 2] == 33) binding_of[m[i + 1]] = m[i + 3];
            if (op == 71 && m[i + 2] == 34) set_of[m[i + 1]] = m[i + 3];
            if (op == 59) storage_of[m[i + 2]] = m[i + 3];
            if (op == 59 && (m[i + 3] == 2 || m[i + 3] == 12)) variables.push_back(m[i + 2]);
        }
        if (buffer_of.empty()) {  // (named as the game's source names them)
            u32 next = 0;
            for (const u32 id : variables)
                if (set_of[id] == 2) buffer_of[id] = next++;
        }
        for (const auto& [id, l] : location_of)
            if (storage_of[id] == 1) locations.insert(l);
        std::vector<u32> bindings;
        for (const auto& [id, b] : binding_of) {
            if (set_of[id] != 2) continue;
            if (!buffer_of.count(id)) continue;  // (not a constant buffer)
            if (bindings.size() <= buffer_of[id]) bindings.resize(buffer_of[id] + 1, ~0u);
            bindings[buffer_of[id]] = b;
        }
        // The elements' formats are the draw's, and a dump has none: three floats for one attribute, four bytes for another.
        vertex_affine::Recipe r;
        vertex_affine::Shape shape;
        std::string why, first;
        bool ok = false;
        for (const u32 p : locations) {
            for (int q = -1; q < 32 && !ok; ++q) {
                if (q >= 0 && (!locations.count(static_cast<u32>(q)) || static_cast<u32>(q) == p)) continue;
                shape = shape_of(kFloat4, kFloat4);
                for (u32& x : shape.vertex_formats) x = kFloat4;
                shape.vertex_formats[p] = kFloat3;
                if (q >= 0) shape.vertex_formats[q] = kBytes;
                ok = vertex_affine::read(m, bindings, shape, r, &why);
                if (!ok && (first.empty() || why == "a function that is no sum of products" || why == "the vertex times the vertex")) first = why;
            }
            if (ok) break;
        }
        const std::string name = path.filename().string(), c = classes.count(name) ? classes[name] : "?";
        by_class[c][ok ? (r.part < 0 ? "a matrix" : "a matrix by part") : first]++;
        if (!example.count(c + first) && !ok) example[c + first] = name;
        if (!ok) continue;
        ++found;
        registers = std::max(registers, vertex_affine::Recipe::kFirstFree + r.constants.size() + r.loads.size() + r.steps.size());
        rounded = std::max(rounded, rounds(r));
        loads = std::max(loads, r.loads.size());
        wholes = std::max(wholes, r.wholes.size());
        told(m, bindings, shape, r, name.c_str());
        Direct direct(m);
        for (int k = 0; k < 3; ++k) {
            Numbers n = numbers_of(bindings, shape, r, g, k > 0);
            compare(direct, n, r, g, 8, t, name.c_str());
        }
    }
    std::printf("%s: %d stages, %d with a recipe (at most %zu registers, %zu loads, %zu whole numbers, a number rounded %u times); %llu vertices the same both ways (worst %.3f of the slack)\n",
                dir, files, found, registers, loads, wholes, rounded, static_cast<unsigned long long>(t.vertices), t.worst);
    for (const auto& [c, said] : by_class)
        for (const auto& [what, n] : said) std::printf("  class %-2s %5d  %s%s\n", c.c_str(), n, what.c_str(), example.count(c + what) ? ("  (" + example[c + what] + ")").c_str() : "");
}

}  // namespace

int main() {
    by_hand();
    deepest();
    longest();
    short_buffers();
    shares();
    short_records();
    std::printf("vertex_affine_test: %d refused; %llu vertices the same both ways (worst %.3f of the slack), %llu boxes, %llu outside (%llu clearly)\n", g_refused,
                static_cast<unsigned long long>(g_totals.vertices), g_totals.worst, static_cast<unsigned long long>(g_totals.boxes),
                static_cast<unsigned long long>(g_totals.outside), static_cast<unsigned long long>(g_totals.clearly));
    CHECK(g_totals.outside > g_totals.boxes / 5 && g_totals.outside < g_totals.boxes * 9 / 10);  // both answers are tried
    if (const char* dir = std::getenv("BBHOST_VERTEX_STAGES")) folder(dir, std::getenv("BBHOST_VERTEX_CLASSES"));
    if (g_failures) std::fprintf(stderr, "vertex_affine_test: %d failures\n", g_failures);
    return g_failures ? 1 : 0;
}
