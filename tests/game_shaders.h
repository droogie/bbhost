// The game's own shaders, for the tests that run over all of them: every vertex,
// pixel and compute program of its shader bundles once, with the options the
// renderer gives it, and two devices to translate and lift them for. Without the
// dump (BBHOST_APP0) there are none, and the test skips (test_app0.h).
#pragma once

#include "test_app0.h"

#include "gcn/container.h"
#include "gcn/half.h"
#include "gcn/lift.h"
#include "gcn/translate.h"

#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct Case {
    gcn::Program prog;
    gcn::TranslateOptions o;
};

// A device's switches, as gpu.cpp sets them (init_locked).
struct Profile {
    const char* name;
    std::uint32_t subgroup_stages;
    bool clip_demote, half_rtz, legacy_mul_select, runtime_offsets;
};
// An NVIDIA desktop card; an AMD APU under RADV with the lavapipe-like subgroup gate (fragment and compute only).
constexpr Profile kProfiles[2] = {
    {"nvidia", 0x7fffffffu, true, false, false, true},
    {"amd", 0x30u /* VK_SHADER_STAGE_FRAGMENT_BIT | COMPUTE_BIT */, true, true, true, false},
};

inline void apply(const Profile& p) {
    gcn::set_subgroup_stages(p.subgroup_stages);
    gcn::set_clip_demote(p.clip_demote);
    gcn::set_native_half_rtz(p.half_rtz);
    gcn::set_legacy_mul_select(p.legacy_mul_select);
    gcn::set_runtime_sample_offsets(p.runtime_offsets);
    gcn::set_image_store_bounds(true);
    gcn::set_index_bounds(false);
}

inline std::vector<Case> cases_of(const std::vector<std::string>& bundles) {
    std::vector<Case> all;
    std::set<std::string> seen;
    for (const std::string& path : bundles) {
        std::vector<std::uint8_t> raw;
        if (!gcn::read_file(path, raw)) continue;
        std::string err;
        std::vector<gcn::BundleEntry> entries;
        const std::vector<std::uint8_t> b = gcn::dcx_decompress(raw, &err);
        if (b.empty() || !gcn::bnd4_entries(b, entries, &err)) continue;
        for (const gcn::BundleEntry& e : entries) {
            gcn::ShaderCode code;
            if (!gcn::shader_code(e.data, code) || (code.type != 1 && code.type != 2 && code.type != 4)) continue;
            std::size_t shdr = 0;
            while (shdr + 0x50 <= e.data.size() && std::memcmp(e.data.data() + shdr, "Shdr", 4) != 0) ++shdr;
            if (shdr + 0x50 > e.data.size()) continue;
            std::uint32_t regs[16];
            std::memcpy(regs, e.data.data() + shdr + 16, sizeof(regs));
            const std::uint32_t used[6] = {code.type, regs[4], regs[5], regs[8], code.type == 4 ? regs[6] : 0, code.type == 4 ? regs[7] : 0};
            std::string id(reinterpret_cast<const char*>(used), sizeof(used));
            id.append(reinterpret_cast<const char*>(code.words.data()), code.words.size() * 4);
            if (!seen.insert(std::move(id)).second) continue;
            Case c;
            c.prog = gcn::decode(code.words.data(), code.words.size());
            if (!c.prog.errors.empty()) continue;
            c.o.rsrc1 = regs[4];
            c.o.rsrc2 = regs[5];
            if (code.type == 4) {
                c.o.stage = gcn::Stage::Compute;
                for (int k = 0; k < 3; ++k) c.o.cs_threads[k] = regs[6 + k];
                // As a dispatch's lean variant: buffers pushed (gpu.cpp compute_options).
                c.o.cb_ssbo = c.o.cb_no_fallback = true;
                c.o.cb_descriptor_set = 1;
            } else {
                // As the renderer's no-fallback variants: constant buffers on storage buffers, in the stage's own set, those
                // read only at constant offsets uniform buffers in the lift (TranslateOptions::cb_uniform_dwords).
                c.o.stage = code.type == 1 ? gcn::Stage::Vertex : gcn::Stage::Pixel;
                c.o.cb_ssbo = c.o.cb_no_fallback = true;
                c.o.cb_uniform_dwords = gcn::kCbUniformDwords;
                if (code.type == 2) {
                    c.o.ps_input_ena = regs[8];
                    c.o.descriptor_set = 1;
                } else {
                    c.o.vs_out_cntl = regs[8];
                }
            }
            all.push_back(std::move(c));
        }
    }
    return all;
}

// A mesh for a vertex program: its fetch shader's call as eight attributes of four floats, v4 to v35. (Its own mesh is
// known at a draw alone, and the lift takes no program that calls a fetch shader it knows nothing of.)
inline void give_mesh(Case& c) {
    for (std::uint32_t k = 0; k < 8; ++k) c.o.vertex_input.push_back({k, 4 + 4 * k, 4, 14u << 15 | 7u << 12 | 0xfac, 0});
}

inline gcn::LiftResult lift_of(const Case& c, const gcn::TranslateResult& t) {
    return c.o.stage == gcn::Stage::Pixel    ? gcn::lift_pixel_shader(c.prog, c.o, t)
           : c.o.stage == gcn::Stage::Vertex ? gcn::lift_vertex_shader(c.prog, c.o, t)
                                             : gcn::lift_compute_shader(c.prog, c.o, t);
}

// The bundles named on the command line, else all of the dump's.
inline std::vector<std::string> game_shader_bundles(int argc, char** argv) {
    std::vector<std::string> r;
    for (int a = 1; a < argc; ++a) r.emplace_back(argv[a]);
    if (!r.empty()) return r;
    for (const char* b : {"gxrenderershader", "gxposteffect", "gxffxshader", "gxdecal", "gxgui", "gxshader", "gxflvershader"}) {
        r.push_back(test_app0_file((std::string("dvdroot_ps4/shader/") + b + ".shaderbnd.dcx").c_str()));
    }
    return r;
}
