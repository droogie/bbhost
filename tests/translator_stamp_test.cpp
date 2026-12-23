// The translator's stamps (gcn/stamp.h) against what the translator and the
// HLSL printer make: every vertex, pixel and compute program of the game's
// shader bundles is translated, lifted and printed for two device profiles,
// each lift made twice - against the translation, and against its metadata
// alone, as a stage that is lifted takes it (render.cpp translation_for): the
// two must be the same module, byte for byte -
// the translations and lifts as the translation cache encodes them
// (host/translation_cache.cpp, included), and hashed - one hash for what
// kTranslatorStamp names, one for kPrinterStamp's HLSL. Fails when a hash
// moved and its stamp did not (a player's cache would hand out the old
// shaders), or when the stamp moved and the hash was not recorded with it.
// tests/golden/translator_stamp.txt holds the hashes recorded with each stamp:
//
//   BBHOST_STAMP_RECORD=1 translator_stamp_test   records them (after a stamp moved)
//
// Skips (77) without the dump (BBHOST_APP0).
#include "test_app0.h"

// The entries' encoding is part of what the stamp names: the cache's own.
#include "host/translation_cache.cpp"

#include "gcn/container.h"
#include "gcn/hlsl.h"
#include "gcn/half.h"
#include "gcn/lift.h"
#include "gcn/stamp.h"
#include "gcn/translate.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef BBHOST_SOURCE_DIR
#error "BBHOST_SOURCE_DIR: the tree whose tests/golden is read"
#endif

std::uint32_t host_thread_id() { return 1; }
void host_thread_set_name(const char*) {}
void host_thread_background() {}
int host_opt_motion_rebuilt_bits() { return 0; }

using namespace gpu;

namespace {

struct Case {
    gcn::Program prog;
    gcn::TranslateOptions o;
};

// FNV-1a, 64 bits, over everything in order: two of them (another basis) for 128.
struct Hash {
    std::uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
    void bytes(const void* p, std::size_t n) {
        const auto* c = static_cast<const std::uint8_t*>(p);
        for (std::size_t i = 0; i < n; ++i) {
            a = (a ^ c[i]) * 0x100000001b3ull;
            b = (b ^ c[i]) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull;
        }
    }
    void u64(std::uint64_t v) { bytes(&v, sizeof(v)); }
    std::string hex() const {
        char s[40];
        std::snprintf(s, sizeof(s), "%016llx%016llx", static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
        return s;
    }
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

void apply(const Profile& p) {
    gcn::set_subgroup_stages(p.subgroup_stages);
    gcn::set_clip_demote(p.clip_demote);
    gcn::set_native_half_rtz(p.half_rtz);
    gcn::set_legacy_mul_select(p.legacy_mul_select);
    gcn::set_runtime_sample_offsets(p.runtime_offsets);
    gcn::set_image_store_bounds(true);
    gcn::set_index_bounds(false);
}

std::vector<Case> cases_of(const std::vector<std::string>& bundles) {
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

struct Golden {
    std::string translator_stamp, translator_hash, printer_stamp, printer_hash;
};

Golden read_golden(const std::string& path) {
    Golden g;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream l(line);
        std::string kind, stamp, hash;
        if (!(l >> kind >> stamp >> hash) || kind[0] == '#') continue;
        if (kind == "translator") g.translator_stamp = stamp, g.translator_hash = hash;
        if (kind == "printer") g.printer_stamp = stamp, g.printer_hash = hash;
    }
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> bundles;
    for (int a = 1; a < argc; ++a) bundles.emplace_back(argv[a]);
    if (bundles.empty()) {
        for (const char* b : {"gxrenderershader", "gxposteffect", "gxffxshader", "gxdecal", "gxgui", "gxshader", "gxflvershader"}) {
            bundles.push_back(test_app0_file((std::string("dvdroot_ps4/shader/") + b + ".shaderbnd.dcx").c_str()));
        }
    }
    const std::vector<Case> cases = cases_of(bundles);
    if (cases.empty()) {
        std::fprintf(stderr, "no shader bundles (BBHOST_APP0); skipped\n");
        return kTestSkip;
    }
    Hash translator, printer;
    std::size_t translated = 0, lifted = 0, printed = 0, meta_differs = 0;
    for (const Profile& p : kProfiles) {
        apply(p);
        translator.bytes(p.name, std::strlen(p.name));
        printer.bytes(p.name, std::strlen(p.name));
        for (const Case& c : cases) {
            const gcn::TranslateResult t = gcn::translate(c.prog, c.o);
            Writer tw;
            write_result(tw, t, true);
            translator.u64(tw.out.size());
            translator.bytes(tw.out.data(), tw.out.size());
            translated += t.ok();
            if (!t.ok()) continue;
            const gcn::LiftResult l = c.o.stage == gcn::Stage::Pixel    ? gcn::lift_pixel_shader(c.prog, c.o, t)
                                      : c.o.stage == gcn::Stage::Vertex ? gcn::lift_vertex_shader(c.prog, c.o, t)
                                                                        : gcn::lift_compute_shader(c.prog, c.o, t);
            Writer lw;
            write_lift(lw, l);
            translator.u64(lw.out.size());
            translator.bytes(lw.out.data(), lw.out.size());
            gcn::TranslateResult meta = t;
            meta.spirv.clear();
            const gcn::LiftResult m = c.o.stage == gcn::Stage::Pixel    ? gcn::lift_pixel_shader(c.prog, c.o, meta)
                                      : c.o.stage == gcn::Stage::Vertex ? gcn::lift_vertex_shader(c.prog, c.o, meta)
                                                                        : gcn::lift_compute_shader(c.prog, c.o, meta);
            Writer mw;
            write_lift(mw, m);
            meta_differs += mw.out != lw.out;
            if (!l.ok()) continue;
            ++lifted;
            const gcn::HlslResult h = gcn::emit_hlsl(l.spirv);
            printer.u64(h.source.size());
            printer.bytes(h.source.data(), h.source.size());
            printer.bytes(h.profile.data(), h.profile.size());
            printer.bytes(h.language.data(), h.language.size());
            for (const std::string& a : h.arguments) printer.bytes(a.data(), a.size() + 1);
            printed += !h.source.empty();
        }
    }
    std::printf("%zu programs, %zu profiles: %zu translated, %zu lifted (%zu otherwise against the metadata alone), %zu printed; translator "
                "%s, printer %s\n",
                cases.size(), std::size(kProfiles), translated, lifted, meta_differs, printed, translator.hex().c_str(), printer.hex().c_str());
    if (meta_differs) {
        std::fprintf(stderr, "%zu lifts differ against their reference's metadata alone: a stage lifted from the cache's metadata would "
                             "not be the module its translation makes\n", meta_differs);
        return 1;
    }

    const std::string path = std::string(BBHOST_SOURCE_DIR) + "/tests/golden/translator_stamp.txt";
    if (const char* e = std::getenv("BBHOST_STAMP_RECORD"); e && e[0] == '1') {
        std::ofstream out(path, std::ios::trunc);
        out << "# What tests/translator_stamp_test.cpp hashed under the stamps of src/gcn/stamp.h:\n"
               "# kind stamp hash (the game's 1.09 shader bundles, two device profiles). Recorded with\n"
               "# BBHOST_STAMP_RECORD=1 after a stamp moved; never edited by hand.\n"
            << "translator " << gcn::kTranslatorStamp << " " << translator.hex() << "\n"
            << "printer " << gcn::kPrinterStamp << " " << printer.hex() << "\n";
        std::printf("recorded in %s\n", path.c_str());
        return out ? 0 : 1;
    }
    const Golden g = read_golden(path);
    int failures = 0;
    const auto check = [&](const char* what, const char* stamp, const std::string& hash, const std::string& rec_stamp,
                           const std::string& rec_hash, const char* where) {
        if (rec_stamp != stamp) {
            std::fprintf(stderr, "%s: the stamp is %s, the golden file has %s's hash: record it (BBHOST_STAMP_RECORD=1)\n", what, stamp,
                         rec_stamp.empty() ? "no" : rec_stamp.c_str());
            ++failures;
        } else if (rec_hash != hash && g.translator_stamp != gcn::kTranslatorStamp) {  // (the printer's: its lifts moved under it)
            std::fprintf(stderr,
                         "%s: the lifts moved with the translator's stamp, and what it makes of them too (%s, recorded %s): record it "
                         "(BBHOST_STAMP_RECORD=1). Move %s only if the printer writes other HLSL for the same lift - DXC's modules are "
                         "keyed on the lift's words, so the others of a player's cache stay good\n",
                         what, hash.c_str(), rec_hash.c_str(), where);
            ++failures;
        } else if (rec_hash != hash) {
            std::fprintf(stderr,
                         "%s: what it makes moved (%s, recorded %s) and its stamp %s did not: move %s in src/gcn/stamp.h, then record "
                         "(BBHOST_STAMP_RECORD=1) - a player's cache would hand out the old shaders\n",
                         what, hash.c_str(), rec_hash.c_str(), stamp, where);
            ++failures;
        }
    };
    check("translator", gcn::kTranslatorStamp, translator.hex(), g.translator_stamp, g.translator_hash, "kTranslatorStamp");
    check("printer", gcn::kPrinterStamp, printer.hex(), g.printer_stamp, g.printer_hash, "kPrinterStamp");
    if (failures) return 1;
    std::printf("translator stamps: ok\n");
    return 0;
}
