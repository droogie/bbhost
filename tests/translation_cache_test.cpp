// The translation cache (host/translation_cache.cpp) against the shipped
// shader bundles: every entry reads back as the translation and the lift it
// was written from, a file written by one "start" serves the next one entirely
// from the cache with the same results, and a changed translation switch, a
// damaged entry and another translator's file each fall back to translating.
// Skips (77) when the dump is absent.
//
//   translation_cache_test [bundle.dcx...]   (default: BBHOST_APP0's dvdroot_ps4/shader bundles)
//   BBHOST_TC_TEST_ALL=1: every shader, not a sample of ~600
#include "test_app0.h"

// The cache's internals (its anonymous namespace) are what is tested.
#include "host/translation_cache.cpp"

#include "gcn/container.h"
#include "gcn/translate.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include <unistd.h>

std::uint32_t host_thread_id() { return 1; }
void host_thread_set_name(const char*) {}
void host_thread_background() {}
// Motion vectors as the settings have them (host/options.cpp): not rebuilt.
int host_opt_motion_rebuilt_bits() { return 0; }

using namespace gpu;

static int g_failures = 0;
#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
            if (++g_failures > 20) std::exit(1);                                           \
        }                                                                                  \
    } while (0)

namespace {

struct Case {
    std::string name;
    gcn::Program prog;
    gcn::TranslateOptions o;
    bool lift_ps = false;
};

bool same_path(const gcn::ResourcePath& a, const gcn::ResourcePath& b) {
    return a.user_sgpr == b.user_sgpr && a.loads == b.loads && a.final_offset_dw == b.final_offset_dw && a.final_vsharp == b.final_vsharp &&
           a.immediate == b.immediate;
}

bool same(const gcn::TranslateResult& a, const gcn::TranslateResult& b) {
    if (a.spirv != b.spirv || a.bindless != b.bindless || a.images.size() != b.images.size() || a.samplers.size() != b.samplers.size() ||
        a.buffers.size() != b.buffers.size() || a.image_at != b.image_at || a.sampler_at != b.sampler_at || a.buffer_at != b.buffer_at ||
        a.errors != b.errors || a.lds_bytes != b.lds_bytes || a.store_buffers.size() != b.store_buffers.size() ||
        a.untraced_stores != b.untraced_stores || a.unnormalized_samples != b.unnormalized_samples || a.walks != b.walks ||
        a.vs_params != b.vs_params || a.ps_inputs != b.ps_inputs || a.vs_clip_count != b.vs_clip_count || a.vs_point_size != b.vs_point_size ||
        a.oob_slot != b.oob_slot || a.early_tests_matter != b.early_tests_matter) {
        return false;
    }
    for (std::size_t i = 0; i < a.images.size(); ++i) {
        const gcn::ImageBinding &x = a.images[i], &y = b.images[i];
        if (!same_path(x.path, y.path) || x.sgpr != y.sgpr || x.binding != y.binding || x.storage != y.storage || x.r128 != y.r128 ||
            x.da != y.da || x.dim != y.dim || x.arrayed != y.arrayed || x.depth != y.depth || x.cube != y.cube || x.kind != y.kind) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.samplers.size(); ++i) {
        const gcn::SamplerBinding &x = a.samplers[i], &y = b.samplers[i];
        if (!same_path(x.path, y.path) || x.sgpr != y.sgpr || x.binding != y.binding || x.compare != y.compare) return false;
    }
    for (std::size_t i = 0; i < a.buffers.size(); ++i) {
        const gcn::BufferBinding &x = a.buffers[i], &y = b.buffers[i];
        if (!same_path(x.path, y.path) || x.binding != y.binding || x.max_dw != y.max_dw || x.pointer != y.pointer || x.indexed != y.indexed) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.store_buffers.size(); ++i) {
        if (!same_path(a.store_buffers[i], b.store_buffers[i])) return false;
    }
    return true;
}

bool same_lift(const gcn::LiftResult& a, const gcn::LiftResult& b) { return a.spirv == b.spirv && a.rejections == b.rejections; }

gcn::TranslateResult without_spirv(gcn::TranslateResult t) {
    t.spirv = {};
    return t;
}

// The cache as a new process finds it: nothing loaded.
void reset_cache() {
    std::lock_guard<std::mutex> fl(g_tc.file_mu);
    std::lock_guard<std::mutex> lk(g_tc.mu);
    g_tc.ready.store(false);
    g_tc.on = false;
    g_tc.slots.clear();
    if (g_tc.file) std::fclose(g_tc.file);
    g_tc.file = nullptr;
    g_tc.reopen.clear();
    g_tc.file_gen = 0;
    g_tc.file_bytes = 0;
    g_tc.parts = 0;
    g_tc.rewrite = false;
    g_tc.next_seq = 0;
    g_tc.bytes = 0;
    g_tc.saved_bytes = 0;
    g_tc.dirty = false;
    g_tc.loaded = 0;
    for (std::atomic<std::uint64_t>* c : {&g_tc.hits, &g_tc.hit_us, &g_tc.misses, &g_tc.miss_us, &g_tc.stored, &g_tc.store_us, &g_tc.bad,
                                          &g_tc.early, &g_tc.raw_hit_bytes, &g_tc.lift_hits, &g_tc.lift_hit_us, &g_tc.lift_misses,
                                          &g_tc.lift_miss_us}) {
        c->store(0);
    }
    g_tc_loaded.store(false);
}

// One "start": every case through the cache (stage, paths, and the pixel
// shaders' lifts), each compared with what the translator makes now.
void run_start(const std::vector<Case>& cases, const std::vector<gcn::TranslateResult>& fresh, const std::vector<gcn::LiftResult>& lifts) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        const gcn::TranslateResult t = translate_cached(c.prog, c.o);
        CHECK(same(t, fresh[i]));
        const gcn::TranslateResult p = translate_cached(c.prog, c.o, TranslationUse::kPaths);
        CHECK(p.spirv.empty() && same(p, without_spirv(fresh[i])));
        if (c.lift_ps) CHECK(same_lift(lift_cached(false, c.prog, c.o, t), lifts[i]));
    }
}

}  // namespace

int main(int argc, char** argv) {
    // The cache alone: the HLSL path's entries are hlsl_default_test's.
    setenv("BBHOST_HLSL", "0", 1);
    std::vector<std::string> bundles;
    for (int a = 1; a < argc; ++a) bundles.emplace_back(argv[a]);
    if (bundles.empty()) {
        for (const char* b : {"gxrenderershader", "gxposteffect", "gxffxshader", "gxdecal", "gxgui", "gxshader", "gxflvershader"}) {
            bundles.push_back(test_app0_file((std::string("dvdroot_ps4/shader/") + b + ".shaderbnd.dcx").c_str()));
        }
    }
    std::vector<Case> all;
    std::set<std::string> seen;  // a shader in two bundles is one entry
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
            // What the options below take: one case per program and registers.
            const std::uint32_t used[6] = {code.type, regs[4], regs[5], regs[8], code.type == 4 ? regs[6] : 0, code.type == 4 ? regs[7] : 0};
            std::string id(reinterpret_cast<const char*>(used), sizeof(used));
            id.append(reinterpret_cast<const char*>(code.words.data()), code.words.size() * 4);
            if (!seen.insert(std::move(id)).second) continue;
            Case c;
            c.name = e.name;
            c.prog = gcn::decode(code.words.data(), code.words.size());
            if (!c.prog.errors.empty()) continue;
            c.o.rsrc1 = regs[4];
            c.o.rsrc2 = regs[5];
            if (code.type == 4) {
                c.o.stage = gcn::Stage::Compute;
                for (int k = 0; k < 3; ++k) c.o.cs_threads[k] = regs[6 + k];
            } else {
                // As the renderer's no-fallback variants: constant buffers on
                // storage buffers, in the stage's own set.
                c.o.stage = code.type == 1 ? gcn::Stage::Vertex : gcn::Stage::Pixel;
                c.o.cb_ssbo = c.o.cb_no_fallback = true;
                if (code.type == 2) {
                    c.o.ps_input_ena = regs[8];
                    c.o.descriptor_set = 1;
                    c.lift_ps = true;
                } else {
                    c.o.vs_out_cntl = regs[8];
                }
            }
            all.push_back(std::move(c));
        }
    }
    if (all.empty()) {
        std::fprintf(stderr, "no shader bundles (BBHOST_APP0); skipped\n");
        return kTestSkip;
    }
    std::vector<Case> cases;
    const char* every = std::getenv("BBHOST_TC_TEST_ALL");
    const std::size_t step = every && every[0] == '1' ? 1 : std::max<std::size_t>(1, all.size() / 600);
    for (std::size_t i = 0; i < all.size(); i += step) cases.push_back(std::move(all[i]));

    // 1. Every entry reads back as what was written.
    std::vector<gcn::TranslateResult> fresh;
    std::vector<gcn::LiftResult> lifts(cases.size());
    std::size_t lifted = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        fresh.push_back(gcn::translate(c.prog, c.o));
        for (const bool with_spirv : {true, false}) {
            Writer w;
            write_result(w, fresh[i], with_spirv);
            Reader r{w.out.data(), w.out.data() + w.out.size()};
            gcn::TranslateResult back;
            CHECK(read_result(r, back));
            CHECK(same(back, with_spirv ? fresh[i] : without_spirv(fresh[i])));
        }
        if (c.lift_ps) {
            lifts[i] = gcn::lift_pixel_shader(c.prog, c.o, fresh[i]);
            lifted += lifts[i].ok();
            Writer w;
            write_lift(w, lifts[i]);
            Reader r{w.out.data(), w.out.data() + w.out.size()};
            gcn::LiftResult back;
            CHECK(read_lift(r, back));
            CHECK(same_lift(back, lifts[i]));
        }
    }
    std::size_t lift_cases = 0;
    for (const Case& c : cases) lift_cases += c.lift_ps;
    std::printf("%zu shaders (of %zu), %zu pixel shaders lifted of %zu\n", cases.size(), all.size(), lifted, lift_cases);

    // 2. A first start fills the file, a second takes everything from it. The
    // file is this process's own (two test runs at once, from two build
    // folders, would load what the other saved), and it goes at any exit, a
    // CHECK's std::exit too.
    static const std::string path =
        (std::filesystem::temp_directory_path() / ("bbhost-translation-cache-test-" + std::to_string(getpid()) + ".bin")).generic_string();
    std::atexit([] {
        std::error_code gone;
        std::filesystem::remove(path, gone);
    });
    std::error_code ec;
    std::filesystem::remove(path, ec);
    const std::uint64_t entries = cases.size() * 2 + lift_cases;
    reset_cache();
    translation_cache_load(path);
    CHECK(g_tc.on && g_tc.loaded == 0);
    run_start(cases, fresh, lifts);
    CHECK(g_tc.misses.load() == cases.size() * 2 && g_tc.hits.load() == 0 && g_tc.lift_misses.load() == lift_cases);
    const std::uint64_t made_us = g_tc.miss_us.load() + g_tc.lift_miss_us.load();
    run_start(cases, fresh, lifts);  // the same run: from memory
    CHECK(g_tc.hits.load() == cases.size() * 2 && g_tc.lift_hits.load() == lift_cases && g_tc.stored.load() == entries);
    translation_cache_save(path, true);
    reset_cache();
    translation_cache_load(path);
    CHECK(g_tc.loaded == entries);
    run_start(cases, fresh, lifts);
    CHECK(g_tc.misses.load() == 0 && g_tc.lift_misses.load() == 0 && g_tc.hits.load() == cases.size() * 2 && g_tc.lift_hits.load() == lift_cases);
    std::printf("second start: %llu translations and %llu lifts from the file (%.1f MiB) in %.2f s, none translated; the first start "
                "made them in %.2f s\n",
                static_cast<unsigned long long>(g_tc.hits.load()), static_cast<unsigned long long>(g_tc.lift_hits.load()),
                g_tc.file_bytes / 1048576.0, (g_tc.hit_us.load() + g_tc.lift_hit_us.load()) / 1e6, made_us / 1e6);
    {
        // Only the index was read: every entry is the file's, none in memory.
        std::lock_guard<std::mutex> lk(g_tc.mu);
        std::size_t in_memory = 0;
        for (const auto& [key, sl] : g_tc.slots) in_memory += sl.made ? 1 : 0;
        CHECK(in_memory == 0 && g_tc.file != nullptr);
    }

    // 2b. A periodic write waits for a minute since the last and for 4 MiB or
    // 2% of new entries; the exit's (forced) only for something new.
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        CHECK(!save_due_locked(false) && !save_due_locked(true));  // nothing new since the load
        g_tc.dirty = true;
        CHECK(save_due_locked(true) && !save_due_locked(false));  // new, within the minute
        g_tc.saved -= std::chrono::minutes(2);
        const std::uint64_t at_load = g_tc.bytes, enough = std::max<std::uint64_t>(4ull << 20, at_load / 50);
        CHECK(g_tc.saved_bytes == at_load);
        g_tc.bytes = at_load + enough - 1;
        CHECK(!save_due_locked(false));  // a minute on, not enough new
        g_tc.bytes = at_load + enough;
        CHECK(save_due_locked(false));
        g_tc.bytes = at_load;
        g_tc.dirty = false;
    }

    // 3. Another switch for the translator: nothing is taken.
    gcn::set_runtime_sample_offsets(!gcn::runtime_sample_offsets());
    reset_cache();
    translation_cache_load(path);
    CHECK(g_tc.loaded == entries);
    {
        const gcn::TranslateResult t = translate_cached(cases[0].prog, cases[0].o);
        CHECK(same(t, gcn::translate(cases[0].prog, cases[0].o)));
        CHECK(g_tc.hits.load() == 0 && g_tc.misses.load() == 1);
    }
    gcn::set_runtime_sample_offsets(!gcn::runtime_sample_offsets());

    // 3b. The typed loads' index check (gcn::set_index_bounds) is in the key of
    // the programs that hold such a load (gcn::indexed_typed_load), and of no
    // other: turned on, those translate again - as the translator makes them
    // now - and every other program is still taken from the file.
    {
        gcn::set_index_bounds(true);
        reset_cache();
        translation_cache_load(path);
        std::size_t indexed = 0, by_kind[3] = {}, changed = 0, changed_kind[3] = {};
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            bool has = false;
            for (const gcn::Inst& in : c.prog.insts) has = has || gcn::indexed_typed_load(in);
            const std::uint64_t misses = g_tc.misses.load();
            const gcn::TranslateResult t = translate_cached(c.prog, c.o);
            CHECK(same(t, gcn::translate(c.prog, c.o)));
            CHECK((g_tc.misses.load() != misses) == has);
            const int kind = c.o.stage == gcn::Stage::Vertex ? 0 : c.o.stage == gcn::Stage::Pixel ? 1 : 2;
            if (has) {
                ++indexed;
                ++by_kind[kind];
            }
            // Its module changed: a load the bound path takes (indexed_buffer_load), not a walk.
            if (t.spirv != fresh[i].spirv) {
                ++changed;
                ++changed_kind[kind];
            }
        }
        gcn::set_index_bounds(false);
        std::printf("index bounds: %zu of %zu programs hold a typed load by index (vertex %zu, pixel %zu, compute %zu): their keys "
                    "moved, no other's; %zu modules changed (vertex %zu, pixel %zu, compute %zu)\n", indexed, cases.size(), by_kind[0],
                    by_kind[1], by_kind[2], changed, changed_kind[0], changed_kind[1], changed_kind[2]);
    }

    // 4. A damaged entry is translated again, and left out of the next write.
    {
        std::vector<std::uint8_t> bytes;
        CHECK(gcn::read_file(path, bytes));
        Reader r{bytes.data(), bytes.data() + bytes.size()};
        r.u32();
        r.u32();
        r.str();
        r.str();
        r.str();
        CHECK(r.u32() == kPartMagic);
        const std::uint32_t n = r.u32();
        r.u32();
        const std::size_t data0 = static_cast<std::size_t>(r.p - bytes.data()) + std::size_t{n} * kIndexEntry;
        r.u64();
        r.u64();
        r.u32();
        const std::uint32_t size = r.u32();
        CHECK(r.ok && size > 8 && data0 + size <= bytes.size());
        bytes[data0 + size / 2] ^= 0x5a;
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()),
                                                                       static_cast<std::streamsize>(bytes.size()));
        reset_cache();
        translation_cache_load(path);
        run_start(cases, fresh, lifts);
        CHECK(g_tc.bad.load() == 1);
        CHECK(g_tc.misses.load() + g_tc.lift_misses.load() == 1);
        translation_cache_save(path, true);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == entries);  // translated again in 4, written whole
        run_start(cases, fresh, lifts);
        CHECK(g_tc.bad.load() == 0 && g_tc.misses.load() == 0 && g_tc.lift_misses.load() == 0);
    }

    // 4b. A write while the game runs adds a part of what is new: what this run
    // made is then read from the file, and the entries in it stay where they are.
    // Written again whole, the open file is swapped for the new one.
    {
        reset_cache();
        translation_cache_load(path);
        run_start(cases, fresh, lifts);  // every entry taken: their order is this run's
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.dirty = true;
        }
        const std::uint64_t gen = g_tc.file_gen;
        // Something this run made: an entry of its own, not in the file yet.
        Writer w;
        w.u32(0x12345678u);
        const Key own{0x0123456789abcdefull, 0xfedcba9876543210ull};
        store(own, w);
        translation_cache_save(path, true);
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            CHECK(g_tc.file_gen == gen && g_tc.parts == 2);
            std::size_t in_memory = 0;
            for (const auto& [key, sl] : g_tc.slots) in_memory += sl.made ? 1 : 0;
            CHECK(in_memory == 0 && g_tc.slots.size() == entries + 1);
        }
        run_start(cases, fresh, lifts);  // from the new file
        bool own_back = false;
        CHECK(lookup(own, [&](Reader& r) {
            own_back = r.u32() == 0x12345678u && r.ok && r.p == r.end;
            return own_back;
        }));
        CHECK(own_back && g_tc.bad.load() == 0 && g_tc.misses.load() == 0 && g_tc.lift_misses.load() == 0);
        // The next start's file: the first part as before, and the entry added in a part of its own.
        const auto parts_of = [&](std::vector<std::uint32_t>& counts) {
            std::vector<std::uint8_t> bytes;
            CHECK(gcn::read_file(path, bytes));
            Reader r{bytes.data(), bytes.data() + bytes.size()};
            r.u32();
            r.u32();
            r.str();
            r.str();
            r.str();
            counts.clear();
            while (r.ok && r.p < r.end) {
                CHECK(r.u32() == kPartMagic);
                const std::uint32_t n = r.u32(), n_used = r.u32();
                CHECK(n_used <= n);
                std::uint64_t data = 0;
                for (std::uint32_t k = 0; k < n && r.ok; ++k) {
                    r.u64();
                    r.u64();
                    r.u32();
                    data += r.u32();
                    CHECK(r.u32() < kKinds);
                }
                CHECK(r.ok && data <= static_cast<std::uint64_t>(r.end - r.p));
                r.p += data;
                counts.push_back(n);
            }
        };
        std::vector<std::uint32_t> counts;
        parts_of(counts);
        CHECK(counts.size() == 2 && counts[0] == entries && counts[1] == 1);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == entries + 1 && g_tc.parts == 2);
        // Past kMaxParts, written again whole: one part.
        for (std::uint32_t k = 2; k <= kMaxParts; ++k) {
            Writer wk;
            wk.u32(k);
            store(Key{0x1111ull * k, 0x2222ull * k}, wk);
            translation_cache_save(path, true);
        }
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            CHECK(g_tc.parts == 1 && g_tc.file_gen == gen + 1 && g_tc.slots.size() == entries + kMaxParts);
        }
        parts_of(counts);
        CHECK(counts.size() == 1 && counts[0] == entries + kMaxParts);
        // As if never made: out of the file, written whole again.
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.slots.erase(own);
            for (std::uint32_t k = 2; k <= kMaxParts; ++k) g_tc.slots.erase(Key{0x1111ull * k, 0x2222ull * k});
            g_tc.dirty = true;
            g_tc.rewrite = true;
        }
        translation_cache_save(path, true);
        parts_of(counts);
        CHECK(counts.size() == 1 && counts[0] == entries);
    }

    // 4c. Over the byte cap, what this run did not use is left out first: a run
    // that takes half the shaders keeps those whole and the rest up to the cap.
    {
        reset_cache();
        translation_cache_load(path);
        const std::uint64_t all_bytes = g_tc.bytes;
        const std::size_t half = cases.size() / 2;
        std::uint64_t used_bytes = 0;
        for (std::size_t i = 0; i < half; ++i) {
            const Case& c = cases[i];
            const gcn::TranslateResult t = translate_cached(c.prog, c.o);
            CHECK(same(t, fresh[i]));
            if (c.lift_ps) CHECK(same_lift(lift_cached(false, c.prog, c.o, t), lifts[i]));
        }
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            for (const auto& [key, sl] : g_tc.slots) used_bytes += sl.used ? sl.size : 0;
            g_tc.dirty = true;
        }
        CHECK(used_bytes > 0 && used_bytes < all_bytes);
        const std::uint64_t cap = g_max_bytes, test_cap = used_bytes + (all_bytes - used_bytes) / 2;
        g_max_bytes = test_cap;
        translation_cache_save(path, true);
        g_max_bytes = cap;
        std::size_t kept_used = 0, kept = 0;
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            kept = g_tc.slots.size();
            for (const auto& [key, sl] : g_tc.slots) kept_used += sl.used ? 1 : 0;
            CHECK(g_tc.bytes <= test_cap && g_tc.bytes >= used_bytes);
        }
        CHECK(kept < entries && kept_used > 0);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == kept);
        for (std::size_t i = 0; i < half; ++i) {  // the half it used, every one from the file
            const Case& c = cases[i];
            const gcn::TranslateResult t = translate_cached(c.prog, c.o);
            CHECK(same(t, fresh[i]));
            if (c.lift_ps) CHECK(same_lift(lift_cached(false, c.prog, c.o, t), lifts[i]));
        }
        CHECK(g_tc.misses.load() == 0 && g_tc.lift_misses.load() == 0);
        std::printf("byte cap: %zu of %llu entries kept under a cap of %.1f of %.1f MiB, the %zu the run used among them\n", kept,
                    static_cast<unsigned long long>(entries), test_cap / 1048576.0, all_bytes / 1048576.0, kept_used);
        run_start(cases, fresh, lifts);  // the rest made again, and the file whole for 4d
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.dirty = true;
        }
        translation_cache_save(path, true);
    }

    // 4d. A file cut short keeps the entries before the cut.
    {
        std::vector<std::uint8_t> bytes;
        CHECK(gcn::read_file(path, bytes));
        bytes.resize(bytes.size() - bytes.size() / 4);
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()),
                                                                       static_cast<std::streamsize>(bytes.size()));
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.on && g_tc.loaded > 0 && g_tc.loaded < entries);
        const std::size_t loaded = g_tc.loaded;
        run_start(cases, fresh, lifts);
        CHECK(g_tc.bad.load() == 0 && g_tc.misses.load() + g_tc.lift_misses.load() > 0);
        CHECK(g_tc.hits.load() + g_tc.lift_hits.load() >= loaded);
        translation_cache_save(path, true);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == entries);
    }

    // 4e. A stamp a kind: DXC's modules (keyed on the lifts' own words) are kept under another translator stamp, and
    // left out under another printer stamp; translations and lifts the other way round.
    {
        reset_cache();
        translation_cache_load(path);
        Writer w;
        w.u8(1);
        w.words({0x07230203u, 0x00010000u});
        w.str("");
        const Key module{0x5151515151515151ull, 0x2626262626262626ull};
        store(module, w, kKindPrinter);
        Writer tw;
        tw.u32(7);
        const Key tess{0x7373737373737373ull, 0x1919191919191919ull};
        store(tess, tw, kKindTessGs);
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.rewrite = true;
        }
        translation_cache_save(path, true);
        const auto stamps_moved = [&](bool translator, bool printer, bool tess_gs = false) {
            std::vector<std::uint8_t> bytes;
            CHECK(gcn::read_file(path, bytes));
            std::uint32_t len = 0, len2 = 0;
            std::memcpy(&len, bytes.data() + 8, 4);
            std::memcpy(&len2, bytes.data() + 12 + len, 4);
            if (translator) bytes[12] ^= 1;  // its first character, after magic, version and its length
            if (printer) bytes[12 + len + 4] ^= 1;
            if (tess_gs) bytes[12 + len + 4 + len2 + 4 + 1] ^= 1;  // past its first character (the translator's own)
            std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()),
                                                                           static_cast<std::streamsize>(bytes.size()));
            reset_cache();
            translation_cache_load(path);
        };
        // Other sources for the tessellation and geometry stages: their entry alone left out.
        stamps_moved(false, false, true);
        bool kept = false, tess_kept = true;
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            kept = g_tc.slots.count(module) == 1;
            tess_kept = g_tc.slots.count(tess) == 1;
        }
        CHECK(kept && !tess_kept && g_tc.loaded == entries + 1);
        translation_cache_save(path, true);  // written again with this build's stamps, without it
        stamps_moved(true, false);
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            kept = g_tc.slots.count(module) == 1;
        }
        CHECK(kept && g_tc.loaded == 1);  // the module alone
        // Written again: its stamps this build's, the module still there.
        translation_cache_save(path, true);
        stamps_moved(false, true);
        CHECK(g_tc.loaded == 0);  // another printer's: none of its kind; the translations were gone already
        // A file with no entry of a kind whose stamp moved: a module made now is there at the next start (the file is
        // written again under this build's stamps; added as a part it would be read under the old one).
        run_start(cases, fresh, lifts);
        translation_cache_save(path, true);  // translations and lifts alone
        stamps_moved(false, true);
        CHECK(g_tc.loaded == entries);
        store(module, w, kKindPrinter);
        translation_cache_save(path, true);
        reset_cache();
        translation_cache_load(path);
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            CHECK(g_tc.slots.count(module) == 1 && g_tc.loaded == entries + 1);
            g_tc.slots.erase(module);
            g_tc.rewrite = true;
        }
        run_start(cases, fresh, lifts);  // as before, for 5
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.dirty = true;
        }
        translation_cache_save(path, true);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == entries);
    }

    // 4f. The file not open (Windows, where another program held the new one as a whole write ended): a lookup opens it
    // again; where it still cannot, the entry is a miss for now, kept and not marked.
    {
        reset_cache();
        translation_cache_load(path);
        const auto shut = [&](const std::string& reopen) {
            std::lock_guard<std::mutex> fl(g_tc.file_mu);
            if (g_tc.file) std::fclose(g_tc.file);
            g_tc.file = nullptr;
            g_tc.reopen = reopen;
        };
        const Case& c = cases[0];
        shut(path + ".gone");
        CHECK(same(translate_cached(c.prog, c.o), fresh[0]));
        CHECK(g_tc.hits.load() == 0 && g_tc.misses.load() == 1 && g_tc.bad.load() == 0 && !g_tc.file);
        shut(path);
        CHECK(same(translate_cached(c.prog, c.o), fresh[0]));
        CHECK(g_tc.hits.load() == 1 && g_tc.bad.load() == 0 && g_tc.file && g_tc.reopen.empty());
        // A whole write opens it first too: what is in it is read from it.
        shut(path);
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.dirty = true;
            g_tc.rewrite = true;
        }
        translation_cache_save(path, true);
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == entries);
    }

    // 5. Another translator's file: its translations and lifts are translated again.
    {
        std::vector<std::uint8_t> bytes;
        CHECK(gcn::read_file(path, bytes));
        bytes[12] ^= 1;  // the translator stamp's first character, after magic, version and its length
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()),
                                                                       static_cast<std::streamsize>(bytes.size()));
        reset_cache();
        translation_cache_load(path);
        CHECK(g_tc.loaded == 0 && g_tc.on);
        run_start(cases, fresh, lifts);
        CHECK(g_tc.hits.load() == 0 && g_tc.misses.load() == cases.size() * 2);
    }
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("translation cache: ok\n");
    return 0;
}
