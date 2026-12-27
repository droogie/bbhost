#include "host/translation_cache.h"

#include "core/paced_file.h"
#include "core/portable.h"
#include "log.h"
#include "gcn/stamp.h"
#include "gcn_source_hash.h"
#include "gcn/hlsl.h"
#include "gcn/masked_writes.h"
#include "gcn/range_guards.h"
#include "host/dxc.h"
#include "host/options.h"
#include "host/shader_cache_files.h"
#include "host/shader_overrides.h"
#include "host/velo_cloth.h"

#ifdef BBHOST_HAVE_SPIRV_TOOLS
#include <spirv-tools/libspirv.hpp>
#endif

#include <zlib.h>

#if defined(__GLIBC__) && !defined(_WIN32)
#include <malloc.h>
#endif
#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpu {

namespace {

// A field added to any of these must be added to the key (options) or the
// entry (results) below, and the size here updated: a translation that
// depends on something the key does not hold would be handed to the wrong
// program, and a result field the entry does not hold would come back empty.
#if defined(__GLIBCXX__) && defined(__x86_64__)
static_assert(sizeof(gcn::TranslateOptions) == 328, "a new TranslateOptions field: add it to hash_options");  // a bool can land in padding: check the list too
static_assert(sizeof(gcn::TranslateResult) == 464, "a new TranslateResult field: add it to write_result and read_result");
static_assert(sizeof(gcn::ResourcePath) == 40 && sizeof(gcn::ResourceStep) == 8, "a new ResourcePath field: add it to the entry");
static_assert(sizeof(gcn::ImageBinding) == 64 && sizeof(gcn::SamplerBinding) == 56 && sizeof(gcn::BufferBinding) == 56,
              "a new binding field: add it to the entry");
static_assert(sizeof(gcn::VertexElement) == 20, "a new VertexElement field: add it to hash_options");
// (A lift's proof, listing, wave-operation counts and engine names are not
// kept: the names are put on after the cache (render.cpp name_stage), the rest
// is diagnostics.)
static_assert(sizeof(gcn::LiftResult) == 296, "a new LiftResult field: add it to the lift's entry (write_lift, read_lift)");
#endif

constexpr std::uint32_t kMagic = 0x43544242;  // "BBTC"
// The file's own layout. What the translator makes is its stamps' (gcn/stamp.h,
// translator_fingerprint); this changes only when the file is laid out differently.
// 2: wave64_needs; 3: gds_counters; 4: oob_slot; 5: parts, each its index
// ahead of its entries, so that a start reads the indexes alone and each entry
// as it is taken, and a write adds a part of what is new.
constexpr std::uint32_t kVersion = 5;
// A part: kPartMagic, its count, how many of them the start that wrote it had
// taken (they come first), the index (key, raw and compressed sizes), then the
// entries. A write adds one part of the entries made since the last; past
// kMaxParts parts, or the cap, or after an entry that did not read back, it
// writes the file again as one part, what the start took first.
constexpr std::uint32_t kPartMagic = 0x50544242;  // "BBTP"
// An index entry: the key (two u64), the raw and compressed sizes, its kind (Kind). The file's header names the stamp
// each kind was made under (gcn/stamp.h): a start keeps the kinds whose stamp is its own.
constexpr std::size_t kIndexEntry = 28;
enum Kind : std::uint32_t {
    kKindTranslator = 0,  // translations and lifts: gcn::kTranslatorStamp
    kKindPrinter = 1,     // DXC's modules, keyed on the lift's own words: gcn::kPrinterStamp
    kKindTessGs = 2,      // the tessellation, geometry and export stages' translations and lifts: tess_gs_stamp
};
constexpr std::size_t kKinds = 3;
// The tessellation, geometry and export stages' stamp: the translator's, and its
// sources without their comments and spacing (cmake/gcn_source_hash.cmake). The
// stamp's golden check (tests/translator_stamp_test.cpp) runs no such stage -
// its inputs come from a draw's state - so any change to the code moves theirs
// and they are made again: a few hundred entries a tour, made in a moment, their
// DXC modules kept (keyed on the lifts' words).
const std::string& tess_gs_stamp() {
    static const std::string s = std::string(gcn::kTranslatorStamp) + "+" + BBHOST_GCN_SOURCE_HASH;
    return s;
}
bool tess_gs_options(const gcn::TranslateOptions& o) {
    return o.tess_role != gcn::TranslateOptions::TessRole::None || o.gs_role != gcn::TranslateOptions::GsRole::None ||
           o.stage == gcn::Stage::TessControl || o.stage == gcn::Stage::TessEval;
}
constexpr std::uint32_t kMaxParts = 32;
// What the file may hold (compressed): past it, the entries this run did not
// use go first. The game's memory holds the file's index - ~100 bytes an
// entry - and the entries this run made until they are written, not the file
// (until v0.2.40 it was read whole and kept: 255 MiB). The byte cap is
// host/shader_cache_files.h's, BBHOST_TRANSLATION_CACHE_MIB=<n> (64 to 16384,
// a test switch) this start's.
constexpr std::size_t kMaxEntries = 1u << 20;
std::uint64_t g_max_bytes = [] {
    const char* e = std::getenv("BBHOST_TRANSLATION_CACHE_MIB");
    const long long v = e && *e ? std::atoll(e) : 0;
    return v >= 64 && v <= 16384 ? static_cast<std::uint64_t>(v) << 20 : shader_cache_files::kTranslationMaxBytes;
}();
constexpr std::uint32_t kMaxRaw = 64u << 20;  // one entry uncompressed: the largest translations are ~1 MiB
// A periodic write at most this often, and only once this much is new
// (compressed): 4 MiB or 2% of what the file holds, the pipeline cache's rule
// (gpu.cpp). The file is rewritten whole, 170 MiB in a world run, and a minute
// of play adds a dozen entries. The exit writes whatever is new.
constexpr auto kSaveInterval = std::chrono::seconds(60);
constexpr std::uint64_t kSaveMinNew = 4ull << 20;

struct Key {
    std::uint64_t a = 0, b = 0;
    bool operator==(const Key& o) const { return a == o.a && b == o.b; }
};
struct KeyHash {
    std::size_t operator()(const Key& k) const { return static_cast<std::size_t>(k.a ^ (k.b * 0x9e3779b97f4a7c15ull)); }
};

// Two lanes over the same 32-bit words - FNV-1a over their bytes and a
// multiply-xorshift - so a key is 128 bits: ~10^4 entries a file make a
// collision of both something to ignore.
struct KeyHasher {
    std::uint64_t a = 0xcbf29ce484222325ull, b = 0x2545f4914f6cdd1dull;
    void u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) a = (a ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
        b = (b ^ v) * 0x9e3779b97f4a7c15ull;
        b ^= b >> 31;
    }
    void u64(std::uint64_t v) {
        u32(static_cast<std::uint32_t>(v));
        u32(static_cast<std::uint32_t>(v >> 32));
    }
    void i32(int v) { u32(static_cast<std::uint32_t>(v)); }
    void flag(bool v) { u32(v ? 1u : 0u); }
    void str(const std::string& s) {
        u32(static_cast<std::uint32_t>(s.size()));
        for (char c : s) u32(static_cast<std::uint8_t>(c));
    }
    template <typename T>
    void list(const std::vector<T>& v) {
        u32(static_cast<std::uint32_t>(v.size()));
        for (const T& x : v) u32(static_cast<std::uint32_t>(x));
    }
};

// The decoded program as gcn::translate sees it: its instructions' words.
void hash_program(KeyHasher& h, const gcn::Program& p) {
    h.u32(static_cast<std::uint32_t>(p.insts.size()));
    h.u32(p.end);
    bool indexed = false;  // a typed load by index (gcn::indexed_typed_load)
    bool stores = false;   // an image store (gcn::image_store_inst)
    for (const gcn::Inst& in : p.insts) {
        h.u32(in.size);
        for (std::uint32_t k = 0; k < in.size && k < 3; ++k) h.u32(in.words[k]);
        if (in.has_literal) h.u32(in.literal);
        indexed = indexed || gcn::indexed_typed_load(in);
        stores = stores || gcn::image_store_inst(in);
    }
    // Its index checked against num_records (gcn::set_index_bounds): the
    // programs without such a load keep their keys.
    if (indexed && gcn::index_bounds()) h.u32(0x1d0bu);
    // Its image stores' lanes outside the view skipped (gcn::set_image_store_bounds):
    // the programs that store no image keep their keys.
    if (stores && gcn::image_store_bounds()) h.u32(0x5b0du);
}

// Every TranslateOptions field, in declaration order (translate.h).
void hash_options(KeyHasher& h, const gcn::TranslateOptions& o) {
    h.u32(static_cast<std::uint32_t>(o.stage));
    h.flag(o.cb_ssbo);
    h.flag(o.bindless);
    h.u32(o.bindless_set);
    h.u32(static_cast<std::uint32_t>(o.cb_ssbo_exclude.size()));
    for (const std::string& s : o.cb_ssbo_exclude) h.str(s);
    h.flag(o.cb_no_fallback);
    h.flag(o.exec_known);
    h.u32(o.rsrc1);
    h.u32(o.rsrc2);
    h.u32(o.ps_input_ena);
    h.u32(o.ps_flat_mask);
    h.u32(o.vs_out_cntl);
    h.u32(o.ps_clip_discard);
    h.list(o.ps_input_map);
    h.flag(o.link_outputs);
    h.list(o.output_links);
    h.i32(o.debug_ps);
    for (std::uint32_t t : o.cs_threads) h.u32(t);
    h.u32(o.max_lds_bytes);
    h.flag(o.fetch != nullptr);  // the program it points at, after the options
    h.u32(static_cast<std::uint32_t>(o.vertex_input.size()));
    for (const gcn::VertexElement& e : o.vertex_input) {
        h.u32(e.location);
        h.u32(e.vdata);
        h.u32(e.count);
        h.u32(e.w3);
        h.u32(e.packed);
    }
    h.flag(o.vertex_formats_from_params);
    h.flag(o.force_dispatcher);
    h.flag(o.invariant_position);
    h.flag(o.capture_position);
    h.u32(o.descriptor_set);
    h.i32(o.cb_descriptor_set);
    h.u32(o.cb_binding_base);
    h.flag(o.cb_bias_zero);
    if (o.cb_uniform_dwords) h.u32(0xcb000000u ^ o.cb_uniform_dwords);  // (0: the keys as they were)
    if (o.cb_ranged_dwords) h.u32(0xcc000000u ^ o.cb_ranged_dwords);
    h.u32(static_cast<std::uint32_t>(o.image_dims.size()));
    for (const auto& d : o.image_dims) {
        h.u32(d.first);
        h.flag(d.second);
    }
    h.u32(static_cast<std::uint32_t>(o.sampler_force_unnormalized.size()));
    for (bool m : o.sampler_force_unnormalized) h.flag(m);
    h.flag(o.early_fragment_tests);
    h.u32(static_cast<std::uint32_t>(o.tess_role));
    h.u32(o.domain_level);
    h.u32(o.tess_patch_control_points);
    h.flag(o.tess_lds_attributes);
    h.u32(o.tess_attr_vec4s);
    h.u32(o.tess_window);
    h.flag(o.tess_lds_bound);
    h.flag(o.tess_quads);
    h.i32(o.tess_spacing);
    h.flag(o.tess_cw);
    std::uint32_t near_bits;
    std::memcpy(&near_bits, &o.tess_near_cull, 4);
    h.u32(near_bits);
    h.flag(o.tess_patch_cull);
    h.flag(o.tess_patch_cull_all);
    h.flag(o.gds_counters);
    if (o.gds_subgroup) h.u32(0x6d51u);  // the lift's GDS counters a subgroup at a time (lift.cpp gds_counter)
    if (o.gs_role != gcn::TranslateOptions::GsRole::None) h.u32(0x6510u | static_cast<std::uint32_t>(o.gs_role));  // other stages' keys as they were
    // A stage the device runs no subgroup operations in (gcn::subgroup_ops_in):
    // waves of one; a device with them in every stage keeps its keys.
    if (!gcn::subgroup_ops_in(o)) h.u32(0x5b01u);
    // A clip-discarding pixel shader that demotes the pixel rather than ending it.
    if (o.stage == gcn::Stage::Pixel && o.ps_clip_discard && gcn::clip_demote()) h.u32(0xde40u);
    // The out-of-range counters (gcn::set_oob_count, a diagnostic): buffers,
    // images and compute stages since 0x00be.
    if (gcn::oob_count()) h.u32(gcn::oob_control() ? 0x00bfu : 0x00beu);
}

// ---- an entry: the TranslateResult, every field ----
struct Writer {
    std::vector<std::uint8_t> out;
    void u8(std::uint8_t v) { out.push_back(v); }
    void u32(std::uint32_t v) { out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(&v), reinterpret_cast<const std::uint8_t*>(&v) + 4); }
    void u64(std::uint64_t v) { out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(&v), reinterpret_cast<const std::uint8_t*>(&v) + 8); }
    void i32(int v) { u32(static_cast<std::uint32_t>(v)); }
    void str(const std::string& s) {
        u32(static_cast<std::uint32_t>(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }
    void words(const std::vector<std::uint32_t>& v) {
        u32(static_cast<std::uint32_t>(v.size()));
        if (!v.empty()) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
            out.insert(out.end(), p, p + v.size() * 4);
        }
    }
    void path(const gcn::ResourcePath& p) {
        i32(p.user_sgpr);
        u32(static_cast<std::uint32_t>(p.loads.size()));
        for (const gcn::ResourceStep& s : p.loads) {
            u32(s.offset_dw);
            u8(s.vsharp ? 1 : 0);
        }
        i32(p.final_offset_dw);
        u8(static_cast<std::uint8_t>((p.final_vsharp ? 1 : 0) | (p.immediate ? 2 : 0)));
    }
    void at(const std::map<std::uint32_t, std::uint32_t>& m) {
        u32(static_cast<std::uint32_t>(m.size()));
        for (const auto& [k, v] : m) {
            u32(k);
            u32(v);
        }
    }
};
struct Reader {
    const std::uint8_t* p;
    const std::uint8_t* end;
    bool ok = true;
    bool take(void* dst, std::size_t n) {
        if (!ok || static_cast<std::size_t>(end - p) < n) return ok = false;
        std::memcpy(dst, p, n);
        p += n;
        return true;
    }
    std::uint8_t u8() {
        std::uint8_t v = 0;
        take(&v, 1);
        return v;
    }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        take(&v, 4);
        return v;
    }
    std::uint64_t u64() {
        std::uint64_t v = 0;
        take(&v, 8);
        return v;
    }
    int i32() { return static_cast<int>(u32()); }
    std::uint32_t count(std::size_t each) {  // a length that fits what is left
        const std::uint32_t n = u32();
        if (!ok || static_cast<std::size_t>(end - p) < static_cast<std::size_t>(n) * each) return ok = false, 0;
        return n;
    }
    std::string str() {
        const std::uint32_t n = count(1);
        std::string s(reinterpret_cast<const char*>(p), n);
        p += n;
        return s;
    }
    void words(std::vector<std::uint32_t>& v) {
        v.resize(count(4));
        if (!v.empty()) take(v.data(), v.size() * 4);
    }
    void path(gcn::ResourcePath& r) {
        r.user_sgpr = i32();
        r.loads.resize(count(5));
        for (gcn::ResourceStep& s : r.loads) {
            s.offset_dw = u32();
            s.vsharp = u8() != 0;
        }
        r.final_offset_dw = i32();
        const std::uint8_t f = u8();
        r.final_vsharp = f & 1;
        r.immediate = f & 2;
    }
    void at(std::map<std::uint32_t, std::uint32_t>& m) {
        const std::uint32_t n = count(8);
        for (std::uint32_t k = 0; k < n; ++k) {
            const std::uint32_t key = u32();
            m[key] = u32();
        }
    }
};

void write_result(Writer& w, const gcn::TranslateResult& r, bool with_spirv) {
    w.words(with_spirv ? r.spirv : std::vector<std::uint32_t>{});
    w.u8(r.bindless ? 1 : 0);
    w.u32(static_cast<std::uint32_t>(r.images.size()));
    for (const gcn::ImageBinding& b : r.images) {
        w.path(b.path);
        w.i32(b.sgpr);
        w.u32(b.binding);
        w.u8(static_cast<std::uint8_t>((b.storage ? 1 : 0) | (b.r128 ? 2 : 0) | (b.da ? 4 : 0) | (b.arrayed ? 8 : 0) | (b.depth ? 16 : 0) |
                                       (b.cube ? 32 : 0)));
        w.u32(b.dim);
        w.u32(b.kind);
    }
    w.u32(static_cast<std::uint32_t>(r.samplers.size()));
    for (const gcn::SamplerBinding& b : r.samplers) {
        w.path(b.path);
        w.i32(b.sgpr);
        w.u32(b.binding);
        w.u8(b.compare ? 1 : 0);
    }
    w.u32(static_cast<std::uint32_t>(r.buffers.size()));
    for (const gcn::BufferBinding& b : r.buffers) {
        w.path(b.path);
        w.u32(b.binding);
        w.u32(b.max_dw);
        w.u8(static_cast<std::uint8_t>((b.pointer ? 1 : 0) | (b.indexed ? 2 : 0) | (b.ranged ? 4 : 0) | (b.written ? 8 : 0) | (b.bytes ? 16 : 0)));
    }
    w.at(r.image_at);
    w.at(r.sampler_at);
    w.at(r.buffer_at);
    w.u32(static_cast<std::uint32_t>(r.errors.size()));
    for (const std::string& e : r.errors) w.str(e);
    w.u32(r.lds_bytes);
    w.u32(static_cast<std::uint32_t>(r.store_buffers.size()));
    for (const gcn::ResourcePath& p : r.store_buffers) w.path(p);
    w.u32(r.untraced_stores);
    w.u32(static_cast<std::uint32_t>(r.read_buffers.size()));
    for (const gcn::TranslateResult::BufferRead& b : r.read_buffers) {
        w.path(b.path);
        w.u8(b.pointer ? 1 : 0);
        w.u32(b.max_dw);
    }
    w.u32(r.untraced_reads);
    w.u32(r.unnormalized_samples);
    w.u32(static_cast<std::uint32_t>(r.walks.size()));
    for (const auto& [why, n] : r.walks) {
        w.str(why);
        w.u32(n);
    }
    w.words(r.vs_params);
    w.words(r.ps_inputs);
    w.i32(r.vs_clip_count);
    w.u8(r.vs_point_size ? 1 : 0);
    w.u32(r.oob_slot);  // gcn::set_oob_count
    w.u32(r.wave64_needs);  // what keeps a pixel program at 64 lanes (gcn/wave.h)
    w.u32(r.gds_counters);
    w.u8(r.early_tests_matter ? 1 : 0);  // kept without the SPIR-V it is read from (TranslationUse::kPaths)
}

bool read_result(Reader& r, gcn::TranslateResult& t) {
    r.words(t.spirv);
    t.bindless = r.u8() != 0;
    t.images.resize(r.count(14));
    for (gcn::ImageBinding& b : t.images) {
        r.path(b.path);
        b.sgpr = r.i32();
        b.binding = r.u32();
        const std::uint8_t f = r.u8();
        b.storage = f & 1;
        b.r128 = f & 2;
        b.da = f & 4;
        b.arrayed = f & 8;
        b.depth = f & 16;
        b.cube = f & 32;
        b.dim = r.u32();
        b.kind = r.u32();
    }
    t.samplers.resize(r.count(14));
    for (gcn::SamplerBinding& b : t.samplers) {
        r.path(b.path);
        b.sgpr = r.i32();
        b.binding = r.u32();
        b.compare = r.u8() != 0;
    }
    t.buffers.resize(r.count(14));
    for (gcn::BufferBinding& b : t.buffers) {
        r.path(b.path);
        b.binding = r.u32();
        b.max_dw = r.u32();
        const std::uint8_t f = r.u8();
        b.pointer = f & 1;
        b.indexed = f & 2;
        b.ranged = f & 4;
        b.written = f & 8;
        b.bytes = f & 16;
    }
    r.at(t.image_at);
    r.at(t.sampler_at);
    r.at(t.buffer_at);
    t.errors.resize(r.count(4));
    for (std::string& e : t.errors) e = r.str();
    t.lds_bytes = r.u32();
    t.store_buffers.resize(r.count(10));
    for (gcn::ResourcePath& p : t.store_buffers) r.path(p);
    t.untraced_stores = r.u32();
    t.read_buffers.resize(r.count(10));
    for (gcn::TranslateResult::BufferRead& b : t.read_buffers) {
        r.path(b.path);
        b.pointer = r.u8() != 0;
        b.max_dw = r.u32();
    }
    t.untraced_reads = r.u32();
    t.unnormalized_samples = r.u32();
    const std::uint32_t walks = r.count(8);
    for (std::uint32_t k = 0; k < walks && r.ok; ++k) {
        std::string why = r.str();
        t.walks[why] = r.u32();
    }
    r.words(t.vs_params);
    r.words(t.ps_inputs);
    t.vs_clip_count = r.i32();
    t.vs_point_size = r.u8() != 0;
    t.oob_slot = r.u32();
    t.wave64_needs = r.u32();
    t.gds_counters = r.u32();
    t.early_tests_matter = r.u8() != 0;
    return r.ok && r.p == r.end;
}

// ---- the cache ----
struct Slot {
    // Compressed: an entry this run made, until a write has put it in the file
    // (a lookup holds its own reference while it reads it)...
    std::shared_ptr<const std::uint8_t[]> made;
    std::uint64_t off = 0;  // ...or where it lies in the file (`Cache::file`)
    std::uint32_t size = 0, raw = 0;
    std::uint32_t seq = 0;  // the order this run first took or made it: the order the next write keeps
    std::uint32_t kind = kKindTranslator;
    bool used = false;      // taken or made in this run: kept first when the file is full
    bool bad = false;       // did not read back: neither taken nor written again
};
struct Cache {
    std::mutex mu;
    std::atomic<bool> ready{false};
    bool on = false;
    std::string switches;                                  // gcn::translation_switches() at the load
    // The file the slots' offsets are in, open for reading while the game runs.
    // A write moves what it keeps, so it changes `file_gen` (under both
    // mutexes): a lookup whose slot was read under another generation looks
    // again. Order: file_mu, then mu.
    std::mutex file_mu;
    std::FILE* file = nullptr;      // under file_mu
    std::string reopen;             // under file_mu: the file could not be opened again after a write: its path (file_locked)
    std::uint64_t file_gen = 0;     // under file_mu and mu
    std::uint64_t file_bytes = 0;   // under mu: its size, where the next part goes
    std::uint32_t parts = 0;        // under mu: its parts
    bool rewrite = false;           // under mu: the next write writes the file again whole (a part did not read, an entry did not read back)
    std::uint32_t next_seq = 0;     // under mu
    std::unordered_map<Key, Slot, KeyHash> slots;          // under mu
    std::uint64_t bytes = 0;                               // under mu: compressed, every slot
    std::uint64_t saved_bytes = 0;                         // under mu: `bytes` at the last write (or the load)
    bool dirty = false;                                    // under mu
    std::chrono::steady_clock::time_point saved{};         // under mu: the last write
    std::size_t loaded = 0;
    std::atomic<std::uint64_t> hits{0}, hit_us{0}, misses{0}, miss_us{0}, stored{0}, store_us{0}, bad{0}, early{0};
    std::atomic<std::uint64_t> bounded_left_out{0};  // translation_cache_bounded's, past the byte limit
    std::atomic<std::uint64_t> raw_hit_bytes{0};
    std::atomic<std::uint64_t> lift_hits{0}, lift_hit_us{0}, lift_misses{0}, lift_miss_us{0};
} g_tc;

const bool g_tc_enabled = [] {
    const char* e = std::getenv("BBHOST_TRANSLATION_CACHE");
    return !(e && e[0] == '0');
}();
std::atomic<bool> g_tc_loaded{false};  // translation_cache_load ran (tests/translation_cache_test.cpp resets it)

std::uint64_t us_since(std::chrono::steady_clock::time_point t0) {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
}

Key key_for(const gcn::Program& prog, const gcn::TranslateOptions& o, TranslationUse use) {
    KeyHasher h;
    h.str(g_tc.switches);
    h.u32(static_cast<std::uint32_t>(use));
    hash_program(h, prog);
    hash_options(h, o);
    if (o.fetch) hash_program(h, *o.fetch);
    return {h.a, h.b};
}

// A lift's entry: its SPIR-V and its rejections.
void write_lift(Writer& w, const gcn::LiftResult& l) {
    w.words(l.spirv);
    w.u32(static_cast<std::uint32_t>(l.rejections.size()));
    for (const std::string& e : l.rejections) w.str(e);
}
bool read_lift(Reader& r, gcn::LiftResult& l) {
    r.words(l.spirv);
    l.rejections.resize(r.count(4));
    for (std::string& e : l.rejections) e = r.str();
    return r.ok && r.p == r.end;
}

// `n` bytes at `off` of `f`.
bool read_at(std::FILE* f, std::uint64_t off, std::uint8_t* out, std::size_t n) {
#if defined(_WIN32)
    if (_fseeki64(f, static_cast<__int64>(off), SEEK_SET) != 0) return false;
#else
    if (fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0) return false;
#endif
    return std::fread(out, 1, n, f) == n;
}
// The file opened for the lookups: unbuffered - each read is a whole entry, and
// a part added later is read where it was written.
std::FILE* open_for_reads(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) std::setvbuf(f, nullptr, _IONBF, 0);
    return f;
}
// The open file, or it opened again where a whole write could not (Windows
// closes it for its rename, and another program may hold the new one a
// moment: a virus scanner). Null when it still cannot be opened. Under file_mu.
std::FILE* file_locked() {
    if (!g_tc.file && !g_tc.reopen.empty()) g_tc.file = open_for_reads(g_tc.reopen);
    if (g_tc.file) g_tc.reopen.clear();
    return g_tc.file;
}
// Of the open file. Under file_mu.
bool read_at_locked(std::uint64_t off, std::uint8_t* out, std::size_t n) {
    std::FILE* const f = file_locked();
    return f && read_at(f, off, out, n);
}

// The entry under `key`, uncompressed and given to `parse`: false when there
// is none. One that does not read back is marked, translated again by the
// caller, and left out of the next write.
template <typename Parse>
bool lookup(const Key& key, Parse&& parse) {
    Slot found;
    std::uint64_t gen = 0;
    bool have = false;
    const auto find_locked = [&] {
        have = false;
        if (const auto it = g_tc.slots.find(key); it != g_tc.slots.end() && !it->second.bad) {
            if (!it->second.used) {
                it->second.used = true;
                it->second.seq = ++g_tc.next_seq;
            }
            found = it->second;
            gen = g_tc.file_gen;
            have = true;
        }
    };
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        find_locked();
    }
    if (!have) return false;
    std::vector<std::uint8_t> bytes;
    const std::uint8_t* src = found.made.get();
    bool read = src != nullptr;
    // From the file: where the slot says, unless a write moved it since (then where it is now).
    for (int tries = 0; !read && tries < 3; ++tries) {
        {
            std::lock_guard<std::mutex> fl(g_tc.file_mu);
            if (g_tc.file_gen == gen) {
                if (!file_locked()) return false;  // not open now: a miss, the entry kept for later
                bytes.resize(found.size);
                read = read_at_locked(found.off, bytes.data(), found.size);
                if (!read) break;
                src = bytes.data();
                continue;
            }
        }
        std::lock_guard<std::mutex> lk(g_tc.mu);
        find_locked();
        if (!have) return false;  // left out by the write
        src = found.made.get();
        read = src != nullptr;
    }
    std::vector<std::uint8_t> raw(found.raw);
    uLongf n = static_cast<uLongf>(found.raw);
    if (read && uncompress(raw.data(), &n, src, static_cast<uLong>(found.size)) == Z_OK && n == found.raw) {
        Reader r{raw.data(), raw.data() + raw.size()};
        if (parse(r)) {
            g_tc.raw_hit_bytes.fetch_add(found.raw, std::memory_order_relaxed);
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(g_tc.mu);
    if (const auto it = g_tc.slots.find(key); it != g_tc.slots.end()) it->second.bad = true;
    g_tc.dirty = true;  // the next write leaves it out: the file written again
    g_tc.rewrite = true;
    if (g_tc.bad.fetch_add(1) < 4) host_log("render: translation cache: an entry did not read back; translating it again");
    return false;
}

// The entry under `key` no longer holds: made again by the caller, and left
// out of the next write.
void forget(const Key& key) {
    std::lock_guard<std::mutex> lk(g_tc.mu);
    const auto it = g_tc.slots.find(key);
    if (it == g_tc.slots.end()) return;
    it->second.bad = true;
    g_tc.dirty = g_tc.rewrite = true;
}

thread_local bool t_bounded = false;  // translation_cache_bounded

void store(const Key& key, const Writer& w, Kind kind = kKindTranslator) {
    if (t_bounded) {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        if (g_tc.bytes + w.out.size() / 4 > g_max_bytes) {  // a typical entry compresses to a third or less
            g_tc.bounded_left_out.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    uLongf n = compressBound(static_cast<uLong>(w.out.size()));
    thread_local std::vector<std::uint8_t> scratch;
    scratch.resize(n);
    if (compress2(scratch.data(), &n, w.out.data(), static_cast<uLong>(w.out.size()), Z_BEST_SPEED) != Z_OK) return;
    std::shared_ptr<std::uint8_t[]> data(new std::uint8_t[n]);  // as large as it compressed to: held until it is written
    std::memcpy(data.get(), scratch.data(), n);
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        Slot s;
        s.made = data;
        s.size = static_cast<std::uint32_t>(n);
        s.raw = static_cast<std::uint32_t>(w.out.size());
        s.used = true;
        s.seq = ++g_tc.next_seq;
        s.kind = kind;
        auto [it, fresh] = g_tc.slots.try_emplace(key, s);
        if (!fresh && it->second.bad) {  // translated again because the entry did not read back: this one replaces it
            g_tc.bytes -= it->second.size;
            it->second = s;
            fresh = true;
        }
        if (fresh) {  // else another thread translated the same and kept its own
            g_tc.bytes += n;
            g_tc.dirty = true;
            g_tc.stored.fetch_add(1, std::memory_order_relaxed);
        }
    }
    g_tc.store_us.fetch_add(us_since(t0), std::memory_order_relaxed);
}

std::string path_tmp(const std::string& path) { return path + ".tmp" + std::to_string(host_thread_id()); }

// Under g_tc.mu: a write is due when entries came in (or one is to be left
// out) and, unless forced, a minute has passed and enough of them are new.
// DXC modules bb-hlsl kept since the last write, and whether its queue has
// emptied since: a few hundred modules are less than the byte threshold, and a
// start that is killed (SIGKILL, the power) writes nothing at its exit, so they
// are written on their own count - every 512, and when the queue empties.
std::atomic<std::uint64_t> g_hlsl_unsaved{0};
std::atomic<bool> g_hlsl_drained{false};
bool save_due_locked(bool force) {
    if (!g_tc.dirty) return false;
    if (force) return true;
    if (std::chrono::steady_clock::now() - g_tc.saved < kSaveInterval) return false;
    if (const std::uint64_t n = g_hlsl_unsaved.load(); n >= 512 || (n > 0 && g_hlsl_drained.load())) return true;
    const std::uint64_t fresh = g_tc.bytes > g_tc.saved_bytes ? g_tc.bytes - g_tc.saved_bytes : 0;
    return fresh >= std::max<std::uint64_t>(kSaveMinNew, g_tc.saved_bytes / 50);
}

std::atomic<std::uint64_t> g_window_hits{0}, g_window_hit_us{0}, g_window_misses{0}, g_window_miss_us{0};
std::atomic<std::uint64_t> g_window_lift_hits{0}, g_window_lift_misses{0};

}  // namespace

gcn::TranslateResult translate_cached(const gcn::Program& prog, const gcn::TranslateOptions& o, TranslationUse use) {
    const bool paths = use == TranslationUse::kPaths;
    if (!g_tc.ready.load(std::memory_order_acquire) || !g_tc.on) {
        if (g_tc_enabled && !g_tc.ready.load(std::memory_order_acquire)) g_tc.early.fetch_add(1, std::memory_order_relaxed);
        gcn::TranslateResult t = gcn::translate(prog, o);
        if (paths) t.spirv = {};
        return t;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Key key = key_for(prog, o, use);
    gcn::TranslateResult t;
    if (lookup(key, [&](Reader& r) { return read_result(r, t); })) {
        const std::uint64_t us = us_since(t0);
        g_tc.hits.fetch_add(1, std::memory_order_relaxed);
        g_tc.hit_us.fetch_add(us, std::memory_order_relaxed);
        g_window_hits.fetch_add(1, std::memory_order_relaxed);
        g_window_hit_us.fetch_add(us, std::memory_order_relaxed);
        return t;
    }
    const auto t1 = std::chrono::steady_clock::now();
    t = gcn::translate(prog, o);
    if (paths) t.spirv = {};  // as a hit has it: the bindings are what is read
    const std::uint64_t us = us_since(t1);
    g_tc.misses.fetch_add(1, std::memory_order_relaxed);
    g_tc.miss_us.fetch_add(us, std::memory_order_relaxed);
    g_window_misses.fetch_add(1, std::memory_order_relaxed);
    g_window_miss_us.fetch_add(us, std::memory_order_relaxed);
    Writer w;
    write_result(w, t, !paths);
    store(key, w, tess_gs_options(o) ? kKindTessGs : kKindTranslator);
    return t;
}

namespace {
template <typename Lift>
gcn::LiftResult lift_through_cache(const Key& key, const Lift& lift, Kind kind = kKindTranslator);

// ---- BBHOST_HLSL: the lift through HLSL and DXC ----
int hlsl_level() {
    static const int level = [] {
        const char* e = std::getenv("BBHOST_HLSL_O");
        return e && *e ? std::clamp(std::atoi(e), 0, 3) : 3;
    }();
    return level;
}
Dxc& hlsl_dxc() {
    static Dxc dxc;
    static std::once_flag once;
    std::call_once(once, [] {
        if (dxc.load())
            host_log("render: HLSL path on (%s): DXC %s from %s, -O%d",
                     hlsl_mode() == 2 ? "DXC's modules from the cache, the rest compiled behind the game for the next start" : "compiled at use",
                     dxc.version().c_str(), dxc.path().c_str(), hlsl_level());
        else host_log("render: HLSL path on, but %s: every lift keeps the lifter's SPIR-V", dxc.error().c_str());
    });
    return dxc;
}
struct HlslStats {
    std::atomic<std::uint64_t> taken{0}, compiled{0}, compile_us{0}, cached{0}, kept{0};
    std::mutex mu;
    std::map<std::string, std::uint64_t> reasons;  // under mu: why a lift kept its SPIR-V
} g_hlsl;
// A reason without the numbers in it, so like ones count together.
std::string hlsl_reason_key(const std::string& r) {
    std::string k;
    bool digits = false;
    for (char c : r.substr(0, 160)) {
        if (c == '\n') break;
        if (c >= '0' && c <= '9') {
            if (!digits) k += '#';
            digits = true;
            continue;
        }
        digits = false;
        k += c;
    }
    return k;
}
constexpr bool kHlslValidator =
#ifdef BBHOST_HAVE_SPIRV_TOOLS
    true;
#else
    false;
#endif
std::string hlsl_validate(const std::vector<std::uint32_t>& spirv) {
#ifdef BBHOST_HAVE_SPIRV_TOOLS
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string msg;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) {
        if (msg.empty()) msg = m;
    });
    spvtools::ValidatorOptions vo;
    vo.SetAllowOffsetTextureOperand(true);
    return tools.Validate(spirv.data(), spirv.size(), vo) ? std::string() : (msg.empty() ? "invalid" : msg);
#else
    (void)spirv;
    return {};
#endif
}
// BBHOST_HLSL_DUMP: the HLSL (and the lift it was printed from, to compile it
// again with gcn2hlsl --spv) under the lift's hash; empty without the variable.
// BBHOST_HLSL_DUMP=1: <data>/bbhost/hlsl-dump (hlsl_set_folders).
std::mutex g_hlsl_dump_mu;
std::string g_hlsl_dump_default;  // under g_hlsl_dump_mu
const char* hlsl_dump_dir() {
    static const char* const env = std::getenv("BBHOST_HLSL_DUMP");
    if (!env || !*env) return nullptr;
    if (std::strcmp(env, "1") != 0) return env;
    std::lock_guard<std::mutex> lk(g_hlsl_dump_mu);
    return g_hlsl_dump_default.empty() ? nullptr : g_hlsl_dump_default.c_str();  // set once at device start, never changed after
}
std::atomic<std::string (*)(const std::string&)> g_hlsl_name_lookup{nullptr};
// The program's name for a header: its bundle entry's beside the GX name.
std::string hlsl_title(const std::string& name) {
    if (name.empty()) return name;
    if (auto lookup = g_hlsl_name_lookup.load()) {
        if (const std::string file = lookup(name); !file.empty()) return file + " (" + name + ")";
    }
    return name;
}
// The shader's stable identity, what its dumped and edited files are named
// by: the bundle entry and GX's name ("GXGuiShader_Tex.ppo@6d921b0b"), or GX's
// name alone for the eboot's own programs. Both come from the game's files, so
// a translator update keeps them; the lift's hash does not survive one. Empty
// when the lift's program is not known.
std::string hlsl_stable_name(const std::string& gx) {
    if (gx.empty()) return {};
    std::string file;
    if (auto lookup = g_hlsl_name_lookup.load()) file = lookup(gx);
    std::string name = file.empty() ? gx : file + "@" + gx;
    for (char& c : name) {
        if (std::strchr("<>:\"/\\|?*", c) || static_cast<unsigned char>(c) < 32) c = '_';  // a file name on every system
    }
    return name;
}
// "ps", "vs", "hs", "ds", "gs", "cs": the lift's stage, from its entry
// point's execution model - the dump's file names' (its profile's first two
// letters), so an edited file finds its stage.
std::string lift_stage_tag(const std::vector<std::uint32_t>& spirv) {
    for (std::size_t i = 5; i < spirv.size();) {
        const std::uint32_t len = spirv[i] >> 16, op = spirv[i] & 0xffff;
        if (!len) break;
        if (op == 15 && i + 1 < spirv.size()) {  // OpEntryPoint
            switch (spirv[i + 1]) {
                case 0: return "vs";
                case 1: return "hs";
                case 2: return "ds";
                case 3: return "gs";
                case 4: return "ps";
                case 5: return "cs";
                default: return "xx";
            }
        }
        i += len;
    }
    return "xx";
}
std::string lift_hash_hex(const std::vector<std::uint32_t>& lifted) {
    KeyHasher n;
    for (const std::uint32_t w : lifted) n.u32(w);
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(n.a));
    return buf;
}
// A dumped file's text: the printed source with the lift's hash on the
// second line - the dump's own check, and an edited file's fallback match.
std::string hlsl_dump_text(const std::string& source, const std::string& hash16) {
    const std::size_t nl = source.find('\n');
    if (nl == std::string::npos) return source + "\n// lift " + hash16 + "\n";
    return source.substr(0, nl + 1) + "// lift " + hash16 + " (this build's lift; the name above is what a translator update keeps)\n" +
           source.substr(nl + 1);
}
// Whether the dumped file at `p` was written for the lift `hash16` (its second
// line says "// lift <hash>").
bool dump_is_lift(const std::filesystem::path& p, const std::string& hash16) {
    std::ifstream in(p, std::ios::binary);
    std::string line;
    for (int k = 0; k < 3 && std::getline(in, line); ++k) {
        if (line.find("// lift " + hash16) == 0) return true;
    }
    return false;
}
// BBHOST_HLSL_DUMP: the HLSL, and the lift it was printed from (to compile it
// again with gcn2hlsl --spv). Named by the shader's stable identity and stage
// - <stable>.<stage>.hlsl for the first lift of that program and stage met,
// <stable>.<stage>~<lift hash>.hlsl for each other variant - or, for a lift
// whose program is not known, by the lift's hash (<hash>.<stage>.hlsl).
std::string hlsl_dump(const std::vector<std::uint32_t>& lifted, const gcn::HlslResult& h, const std::string& stable) {
    const char* dir = hlsl_dump_dir();
    if (!dir) return {};
    std::vector<std::uint32_t> own;  // (a light's program goes on with its branches: with_range_guards)
    const std::string hash16 = lift_hash_hex(hlsl_lift_of(lifted, own) ? own : lifted);
    const std::string stage = h.profile.size() >= 2 ? h.profile.substr(0, 2) : lift_stage_tag(lifted);
    std::lock_guard<std::mutex> lk(g_hlsl_dump_mu);  // the name chosen and the file written as one
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string name;
    if (stable.empty()) {
        name = hash16 + "." + stage;
    } else {
        const std::filesystem::path first = std::filesystem::path(dir) / (stable + "." + stage + ".hlsl");
        name = !std::filesystem::exists(first, ec) || dump_is_lift(first, hash16) ? stable + "." + stage : stable + "." + stage + "~" + hash16;
    }
    const std::filesystem::path base = std::filesystem::path(dir) / name;
    if (std::filesystem::exists(base.string() + ".hlsl", ec)) return base.string();  // written already
    if (!h.source.empty()) std::ofstream(base.string() + ".hlsl", std::ios::binary) << hlsl_dump_text(h.source, hash16);
    // bbhost.hlsli beside them, the helpers an edited shader can include (host/shader_overrides.h).
    static std::atomic<bool> helpers{false};
    if (!helpers.exchange(true)) std::ofstream(std::filesystem::path(dir) / "bbhost.hlsli", std::ios::binary) << override_include_text();
    std::ofstream(base.string() + ".lift.spv", std::ios::binary)
        .write(reinterpret_cast<const char*>(lifted.data()), static_cast<std::streamsize>(lifted.size() * 4));
    return base.string();
}
// Prints, compiles and checks one lifted module: DXC's SPIR-V, or empty with `why`.
std::vector<std::uint32_t> hlsl_compile(const std::vector<std::uint32_t>& lifted, const gcn::HlslOptions& hopt, const Dxc& dxc, std::string& why) {
    gcn::HlslOptions titled = hopt;  // a dump's header names the program by its bundle entry too
    const bool dumping = hlsl_dump_dir() != nullptr;
    if (dumping) titled.title = hlsl_title(hopt.title);
    const gcn::HlslResult h = gcn::emit_hlsl(lifted, titled);
    const std::string dumped = dumping ? hlsl_dump(lifted, h, hlsl_stable_name(hopt.title)) : std::string();
    // The first few failures in full, with where they were dumped.
    const auto log_failure = [&](const std::string& what) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1) < 8)
            host_log("render: HLSL: a lift kept its SPIR-V%s%s: %s", dumped.empty() ? "" : " (", dumped.empty() ? "" : (dumped + ")").c_str(),
                     what.substr(0, 600).c_str());
    };
    if (!h.ok()) {
        why = "the printer does not take it: " + (h.errors.empty() ? std::string("no source") : h.errors[0]);
        log_failure(why);
        return {};
    }
    if (h.validate_offsets && !kHlslValidator) {
        why = "a run-time sample offset, which DXC's validator refuses, and no SPIR-V validator in this build";
        log_failure(why);
        return {};
    }
    DxcOptions o;
    o.optimize = hlsl_level();
    std::vector<std::uint32_t> spirv;
    std::string error;
    if (!dxc.compile(h, o, spirv, error)) {
        why = "DXC: " + error.substr(0, error.find('\n'));
        log_failure("DXC: " + error);
        return {};
    }
    if (std::string d = gcn::hlsl_interface_diff(lifted, spirv); !d.empty()) {
        why = "another interface: " + d;
        log_failure(why);
        return {};
    }
    if (std::string d = gcn::hlsl_operation_diff(lifted, spirv); !d.empty()) {
        why = "other operations: " + d;
        log_failure(why);
        return {};
    }
    if (std::string v = hlsl_validate(spirv); !v.empty()) {
        why = "invalid SPIR-V: " + v;
        log_failure(why);
        return {};
    }
    return spirv;
}
// Why versions up to v0.3.0 turned DXC's module of a constant colour down:
// gcn::hlsl_interface_diff takes such a module now, so a cache's entry that
// says this is compiled again, once.
constexpr const char* kHlslOldRefusal = "another interface: specialization constant ids differ";
void hlsl_keep(const std::string& why) {
    g_hlsl.kept.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_hlsl.mu);
    g_hlsl.reasons[hlsl_reason_key(why)]++;
}
// BBHOST_HLSL: `l`'s module through HLSL and DXC, cached; unchanged where that
// fails. `lift_key`: the lift's own entry in this cache (null when it was made
// without the cache), which hlsl_lift_of finds it by. `o`: a tessellation
// stage's options (a hull's domain, partitioning and winding are HLSL's to
// declare).
void hlsl_stage(gcn::LiftResult& l, const Key* lift_key, const gcn::TranslateOptions* o = nullptr);

// ---- BBHOST_HLSL: the lift behind each of DXC's modules ----
// A driver may refuse a pipeline of DXC's modules that it builds from the
// lifts' (NVIDIA's compiler did, for eight compute modules, until df928d5);
// the stage is then built from the lift's own module (hlsl_lift_of), never
// skipped. A module is known by its words without the debug instructions -
// OpSource*, OpName, OpMemberName, OpString, OpLine, OpNoLine,
// OpModuleProcessed - since the engine's names go on the module after this
// cache gives it out (render.cpp name_stage), DXC's included.
Key module_identity(const std::vector<std::uint32_t>& spirv) {
    KeyHasher h;
    const std::size_t n = spirv.size();
    h.u32(static_cast<std::uint32_t>(n >= 5 ? 5 : n));
    for (std::size_t i = 0; i < n && i < 5; ++i) h.u32(spirv[i]);
    for (std::size_t i = 5; i < n;) {
        const std::uint32_t len = spirv[i] >> 16, op = spirv[i] & 0xffff;
        if (!len || i + len > n) {  // malformed: every word counts
            for (; i < n; ++i) h.u32(spirv[i]);
            break;
        }
        const bool debug = (op >= 2 && op <= 8) || op == 317 || op == 330;
        if (!debug) {
            for (std::uint32_t k = 0; k < len; ++k) h.u32(spirv[i + k]);
        }
        i += len;
    }
    return {h.a, h.b};
}
struct HlslLiftOf {
    struct From {
        Key lift_key{};  // the lift's entry in this cache
        bool cached = false;
        std::vector<std::uint32_t> words;  // the lift itself, when it was made without the cache
        std::shared_ptr<const OverrideSource> override;  // an edited shader's module: its source (hlsl_note_override_refused)
    };
    std::mutex mu;
    std::unordered_map<Key, From, KeyHash> by_module;  // under mu: DXC's module (module_identity) -> its lift
    std::map<std::string, std::uint64_t> refused;      // under mu: pipelines the driver refused with DXC's modules, by what was built
    std::atomic<std::uint64_t> refusals{0}, stages{0}, rebuilt{0}, refused_again{0}, lift_again{0};
} g_hlsl_lift_of;
void hlsl_remember_lift(const std::vector<std::uint32_t>& dxc_module, const Key* lift_key, const std::vector<std::uint32_t>& lift,
                        std::shared_ptr<const OverrideSource> override = nullptr) {
    HlslLiftOf::From from;
    from.override = std::move(override);
    if (lift_key) {
        from.lift_key = *lift_key;
        from.cached = true;
    } else {
        from.words = lift;
    }
    const Key id = module_identity(dxc_module);
    std::lock_guard<std::mutex> lk(g_hlsl_lift_of.mu);
    g_hlsl_lift_of.by_module.insert_or_assign(id, std::move(from));
}
bool hlsl_from(const std::vector<std::uint32_t>& module, HlslLiftOf::From& from) {  // false: not one of DXC's
    if (!hlsl_on() || module.empty()) return false;
    const Key id = module_identity(module);
    std::lock_guard<std::mutex> lk(g_hlsl_lift_of.mu);
    const auto it = g_hlsl_lift_of.by_module.find(id);
    if (it == g_hlsl_lift_of.by_module.end()) return false;
    from = it->second;
    return true;
}
bool hlsl_lift_from(HlslLiftOf::From& from, std::vector<std::uint32_t>& lift) {
    if (!from.cached) {
        lift = std::move(from.words);
        return !lift.empty();
    }
    gcn::LiftResult l;
    if (!lookup(from.lift_key, [&](Reader& r) { return read_lift(r, l); }) || !l.ok()) return false;
    lift = std::move(l.spirv);
    return true;
}
}  // namespace

bool hlsl_lift_of(const std::vector<std::uint32_t>& module, std::vector<std::uint32_t>& lift) {
    HlslLiftOf::From from;
    return hlsl_from(module, from) && hlsl_lift_from(from, lift);
}

std::vector<std::uint32_t> hlsl_arithmetic_of(const std::vector<std::uint32_t>& module) {
    HlslLiftOf::From from;
    if (!hlsl_from(module, from)) return module;
    std::vector<std::uint32_t> lift;
    if (from.override || !hlsl_lift_from(from, lift)) return {};
    return lift;
}

void hlsl_note_override_refused(const std::vector<std::uint32_t>& module) {
    if (!override_gen() || module.empty()) return;
    std::shared_ptr<const OverrideSource> src;
    {
        const Key id = module_identity(module);
        std::lock_guard<std::mutex> lk(g_hlsl_lift_of.mu);
        const auto it = g_hlsl_lift_of.by_module.find(id);
        if (it == g_hlsl_lift_of.by_module.end()) return;
        src = it->second.override;
    }
    if (!src) return;
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8)
        host_log("render: HLSL override %s: the driver refused a pipeline holding it; that pipeline draws with the lift's own module",
                 override_label(*src).c_str());
    override_outcome(*src, false, "the driver refused a pipeline holding it, which draws with the lift's own module");
}

void hlsl_note_refused(const char* what, int stages, bool rebuilt) {
    g_hlsl_lift_of.refusals.fetch_add(1, std::memory_order_relaxed);
    g_hlsl_lift_of.stages.fetch_add(static_cast<std::uint64_t>(stages), std::memory_order_relaxed);
    (rebuilt ? g_hlsl_lift_of.rebuilt : g_hlsl_lift_of.refused_again).fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_hlsl_lift_of.mu);
        g_hlsl_lift_of.refused[what]++;
    }
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8) {
        host_log("render: HLSL: the driver refused %s holding DXC's modules; %s from the lifts' own (%d stage%s)", what,
                 rebuilt ? "built" : "refused again when built", stages, stages == 1 ? "" : "s");
    }
}

void hlsl_note_lift_again(int stages) { g_hlsl_lift_of.lift_again.fetch_add(static_cast<std::uint64_t>(stages), std::memory_order_relaxed); }

namespace {
// The Shaders setting (hlsl_set_setting): -1 not given, else the mode it asks for.
std::atomic<int> g_hlsl_setting{-1};
}  // namespace

void hlsl_set_setting(bool hlsl) { g_hlsl_setting.store(hlsl ? 2 : 0); }
namespace {
std::atomic<bool> g_hlsl_inline{false};
}  // namespace
void hlsl_set_inline(bool on) { g_hlsl_inline.store(on); }

int hlsl_mode() {
    // Decided once, at the first lift: BBHOST_HLSL wins (0 lift only, 1 compile
    // at use, 2 behind the game), then the Shaders setting, then the default -
    // DXC's modules from the cache, the rest compiled behind the game.
    static const int mode = [] {
        // BBHOST_OOB_COUNT (gpu.cpp): the counters live in the lifter's
        // SPIR-V, not in DXC's modules - the lift only while they count.
        if (const char* o = std::getenv("BBHOST_OOB_COUNT"); o && (o[0] == '1' || o[0] == '2')) return 0;
        const char* e = std::getenv("BBHOST_HLSL");
        if (e && (e[0] >= '0' && e[0] <= '2') && !e[1]) return e[0] - '0';
        const int s = g_hlsl_setting.load();
        return s >= 0 ? s : 2;
    }();
    return mode;
}
bool hlsl_on() { return hlsl_mode() != 0; }

namespace {
// ---- The compiles behind the game (BBHOST_HLSL=2, the default) ----
// A stage whose DXC module is not in the cache keeps the lift's SPIR-V for
// this start; bb-hlsl compiles the module at the lowest priority and keeps it
// in the cache, and the next start takes it. Nothing waits on DXC.
//
// The order is the pipeline manifest's: what this start's draws met first
// (kHlslLaneDrawn), then what the last starts drew (the pipeline and stage
// manifests' replays, kHlslLaneManifest, in the manifest's most-recent-first
// order), then what GX created but nothing has drawn yet (kHlslLaneCreated),
// then predictions and the opt-in sweep (kHlslLaneLater). A stage met again
// from a lane before its own moves up to it.
thread_local int t_hlsl_lane = kHlslLaneDrawn;
thread_local std::string t_hlsl_name;  // hlsl_name_next
thread_local std::uint64_t t_hlsl_salt = 0;   // and its salt (host/shader_overrides.h)
thread_local bool t_hlsl_took_override = false;  // hlsl_took_override
constexpr int kLanes = 4;
struct HlslBehind {
    struct Job {
        Key key;
        std::vector<std::uint32_t> lifted;
        gcn::HlslOptions hopt;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<const Job>> jobs[kLanes];             // under mu
    // Under mu: the stage (render.cpp's stage-cache key) each waiting job was
    // lifted for, so a draw that takes the stage moves its job up (hlsl_note_drawn).
    std::unordered_map<std::uint64_t, std::weak_ptr<const Job>> by_stage;  // the queues hold the jobs
    // Under mu: queued in this run - the lane it waits in, or kRunning, kDone.
    std::unordered_map<Key, int, KeyHash> seen;
    static constexpr int kRunning = 100, kDone = 101;
    std::size_t waiting = 0;                                         // under mu: distinct stages queued, not yet taken
    bool started = false;                                            // under mu
    bool drained_logged = false;                                     // under mu
    int threads = 0;
    std::chrono::steady_clock::time_point first{};                   // under mu: the first job's queueing
    std::atomic<std::uint64_t> deferred{0}, done{0}, done_us{0}, failed{0}, promoted{0}, gated_ms{0};
    std::atomic<std::uint64_t> lane_done[kLanes] = {};
};
// Never destroyed: its threads wait on it until the process ends.
HlslBehind& g_hlsl_behind = *new HlslBehind;
// render.cpp's: whether the start's own compiles (the precompile workers) are
// still busy; bb-hlsl waits for them.
std::atomic<bool (*)()> g_hlsl_busy{nullptr};

void hlsl_behind_thread() {
    host_thread_set_name("bb-hlsl");
    host_thread_background();
    const Dxc& dxc = hlsl_dxc();
    for (;;) {
        std::shared_ptr<const HlslBehind::Job> job;
        int lane = 0;
        {
            std::unique_lock<std::mutex> lk(g_hlsl_behind.mu);
            for (;;) {
                g_hlsl_behind.cv.wait(lk, [] { return g_hlsl_behind.waiting > 0; });
                for (lane = 0; lane < kLanes && g_hlsl_behind.jobs[lane].empty(); ++lane) {
                }
                if (lane == kLanes) {  // only stale copies were counted: none
                    g_hlsl_behind.waiting = 0;
                    continue;
                }
                job = std::move(g_hlsl_behind.jobs[lane].front());
                g_hlsl_behind.jobs[lane].pop_front();
                int& state = g_hlsl_behind.seen[job->key];
                if (state != lane) continue;  // moved up to another lane, or taken from it already
                state = HlslBehind::kRunning;
                --g_hlsl_behind.waiting;
                break;
            }
        }
        // Behind the start's own compiles: while the precompile workers have
        // work, the cores are theirs (and on an integrated GPU, while the world
        // is drawn: render.cpp's probe).
        if (bool (*busy)() = g_hlsl_busy.load()) {
            const auto g0 = std::chrono::steady_clock::now();
            while (busy()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            g_hlsl_behind.gated_ms.fetch_add(static_cast<std::uint64_t>(us_since(g0) / 1000), std::memory_order_relaxed);
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        const std::vector<std::uint32_t> spirv = hlsl_compile(job->lifted, job->hopt, dxc, why);
        Writer w;
        w.u8(spirv.empty() ? 0 : 1);
        w.words(spirv);
        w.str(why);
        store(job->key, w, kKindPrinter);
        g_hlsl_unsaved.fetch_add(1, std::memory_order_relaxed);
        g_hlsl_behind.done.fetch_add(1, std::memory_order_relaxed);
        g_hlsl_behind.lane_done[lane].fetch_add(1, std::memory_order_relaxed);
        g_hlsl_behind.done_us.fetch_add(us_since(t0), std::memory_order_relaxed);
        if (spirv.empty()) g_hlsl_behind.failed.fetch_add(1, std::memory_order_relaxed);
        bool drained = false;
        {
            std::lock_guard<std::mutex> lk(g_hlsl_behind.mu);
            g_hlsl_behind.seen[job->key] = HlslBehind::kDone;
            bool running = false;
            for (const auto& [k, st] : g_hlsl_behind.seen) {
                if (st == HlslBehind::kRunning) {
                    running = true;
                    break;
                }
            }
            if (g_hlsl_behind.waiting == 0 && !running && !g_hlsl_behind.drained_logged) {
                g_hlsl_behind.drained_logged = true;
                g_hlsl_drained.store(true);  // the next periodic save writes them
                drained = true;
            }
        }
        job.reset();
        if (!drained) continue;
        // DXC's heap on these threads stays with them (glibc keeps a thread's
        // arena): handed back to the system each time the queue empties, out
        // of the queue's lock.
        long trimmed_kib = 0;
#if defined(__GLIBC__) && !defined(_WIN32)
        {
            const auto rss_kib = [] {
                long pages = 0, rss = 0;
                if (FILE* f = std::fopen("/proc/self/statm", "r")) {
                    if (std::fscanf(f, "%ld %ld", &pages, &rss) != 2) rss = 0;
                    std::fclose(f);
                }
                return rss * (sysconf(_SC_PAGESIZE) / 1024);
            };
            const long before = rss_kib();
            malloc_trim(0);
            trimmed_kib = before - rss_kib();
        }
#endif
        // Logged the first few times: later ones are a few stages a new place brought.
        static std::atomic<int> drained_logs{0};
        if (drained_logs.fetch_add(1) < 3) {
            host_log("render: HLSL: every stage met so far has its DXC module for the next start: %llu compiled on %d bb-hlsl thread%s in %.1f s of "
                     "their time, %.1f s after the first was queued (%llu waited %.1f s, held back by the start's own compiles or the world); %llu failed; %.0f MiB of "
                     "DXC's heap handed back to the system",
                     static_cast<unsigned long long>(g_hlsl_behind.done.load()), g_hlsl_behind.threads, g_hlsl_behind.threads == 1 ? "" : "s",
                     g_hlsl_behind.done_us.load() / 1e6,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - g_hlsl_behind.first).count(),
                     static_cast<unsigned long long>(g_hlsl_behind.done.load()), g_hlsl_behind.gated_ms.load() / 1e3,
                     static_cast<unsigned long long>(g_hlsl_behind.failed.load()), trimmed_kib > 0 ? trimmed_kib / 1024.0 : 0.0);
        }
    }
}
thread_local std::shared_ptr<const HlslBehind::Job> t_last_deferred;  // hlsl_tag_stage's
void hlsl_promote_locked(const std::shared_ptr<const HlslBehind::Job>& job, int lane) {
    int& state = g_hlsl_behind.seen[job->key];
    if (state >= HlslBehind::kRunning || state <= lane) return;
    state = lane;
    g_hlsl_behind.jobs[lane].push_back(job);
    g_hlsl_behind.promoted.fetch_add(1, std::memory_order_relaxed);
    g_hlsl_behind.cv.notify_one();
}
void hlsl_defer(const Key& key, const std::vector<std::uint32_t>& lifted, const gcn::HlslOptions& hopt) {
    const int lane = std::clamp(t_hlsl_lane, 0, kLanes - 1);
    std::lock_guard<std::mutex> lk(g_hlsl_behind.mu);
    const auto [it, fresh] = g_hlsl_behind.seen.try_emplace(key, lane);
    if (!fresh) {
        // Met again from an earlier lane while it waits: it moves up. The
        // job queued first is found through the stage it was made for, or
        // made again.
        t_last_deferred = nullptr;
        if (it->second >= HlslBehind::kRunning || it->second <= lane) return;
        auto job = std::make_shared<const HlslBehind::Job>(HlslBehind::Job{key, lifted, hopt});
        t_last_deferred = job;
        hlsl_promote_locked(job, lane);
        return;
    }
    auto job = std::make_shared<const HlslBehind::Job>(HlslBehind::Job{key, lifted, hopt});
    t_last_deferred = job;
    g_hlsl_behind.jobs[lane].push_back(std::move(job));
    ++g_hlsl_behind.waiting;
    g_hlsl_behind.drained_logged = false;
    g_hlsl_behind.deferred.fetch_add(1, std::memory_order_relaxed);
    if (!g_hlsl_behind.started) {
        g_hlsl_behind.started = true;
        g_hlsl_behind.first = std::chrono::steady_clock::now();
        // BBHOST_HLSL_THREADS, else two (one on a machine of fewer than eight
        // hardware threads), at the lowest priority: the module set fills in
        // a few minutes of play without taking the game's cores.
        const char* e = std::getenv("BBHOST_HLSL_THREADS");
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int n = e && *e ? std::clamp(std::atoi(e), 1, 16) : (hw > 0 && hw < 8 ? 1 : 2);
        g_hlsl_behind.threads = n;
        for (int k = 0; k < n; ++k) std::thread(hlsl_behind_thread).detach();
    }
    g_hlsl_behind.cv.notify_one();
}

// ---- Edited HLSL (host/shader_overrides.h) ----
// A source for a stage, named as BBHOST_HLSL_DUMP names its files: compiled
// with DXC where its stage is built and taken in place of the lift's module
// when it declares the same interface and validates; otherwise the stage
// keeps its own module (the lift's, or DXC's of it). Which source a stage
// compiles is its salt's (hlsl_name_next): the registry's set, never changed
// once named, so a stage's key and its module agree whatever changed since.
// A module is compiled once a run for each lift, source and owner - a return
// to an earlier source compiles nothing - and never kept in this cache.
struct HlslOverrides {
    struct Id {
        std::uint64_t lift = 0, source = 0;
        int owner = 0;
        bool operator==(const Id& o) const { return lift == o.lift && source == o.source && owner == o.owner; }
    };
    struct IdHash {
        std::size_t operator()(const Id& k) const {
            return static_cast<std::size_t>(k.lift ^ (k.source * 0x9e3779b97f4a7c15ull) ^ static_cast<std::uint64_t>(k.owner));
        }
    };
    struct Done {
        std::vector<std::uint32_t> spirv;  // empty: refused
        std::string why;
    };
    std::mutex mu;
    std::unordered_map<Id, Done, IdHash> compiled;  // under mu
    std::atomic<std::uint64_t> taken{0}, refused{0}, compiles{0}, compile_us{0};
} g_hlsl_overrides;

std::uint64_t lift_hash(const std::vector<std::uint32_t>& lifted) {
    KeyHasher n;
    for (const std::uint32_t w : lifted) n.u32(w);
    return n.a;
}

// `src`'s module for the lift `lifted` (`hash` its lift_hash), compiled once
// a run; false when it was refused (logged once, and the caller goes on as
// without it). The outcome of each stage that asks is the source's state.
bool hlsl_override_module(const std::vector<std::uint32_t>& lifted, std::uint64_t hash, const gcn::HlslOptions& hopt, const Dxc& dxc,
                          const OverrideSource& src, std::vector<std::uint32_t>& out) {
    const HlslOverrides::Id id{hash, src.identity, src.owner};
    // (The outcome is told out of the lock: the registry's is taken after this one, never inside.)
    const auto kept = [&](std::string why_kept) {
        override_outcome(src, !out.empty(), why_kept);
        return !out.empty();
    };
    {
        std::unique_lock<std::mutex> lk(g_hlsl_overrides.mu);
        if (const auto it = g_hlsl_overrides.compiled.find(id); it != g_hlsl_overrides.compiled.end()) {
            out = it->second.spirv;
            std::string why_kept = it->second.why;
            lk.unlock();
            return kept(std::move(why_kept));
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    char hash16[24];
    std::snprintf(hash16, sizeof(hash16), "%016llx", static_cast<unsigned long long>(hash));
    const std::string stable = hlsl_stable_name(hopt.title);
    std::vector<std::uint32_t> spirv;
    std::string why, source;
    gcn::HlslResult h = gcn::emit_hlsl(lifted, hopt);  // the profile, entry point and arguments the lift needs
    if (!override_read(src, source, why)) {
        // A file changed since it was listed: nothing kept - the listing moved
        // on, and the stage's next build compiles what the file holds now.
        out.clear();
        return false;
    }
    if (h.profile.empty()) {
        why = "the printer does not take this lift, so its profile and arguments are unknown" +
              (h.errors.empty() ? std::string() : " (" + h.errors[0] + ")");
    } else if (source.empty()) {
        why = "the file is empty or unreadable";
    } else if (!dxc.loaded()) {
        why = "DXC not found";
    } else if (h.validate_offsets && !kHlslValidator) {
        why = "the lift takes a run-time sample offset, and this build has no SPIR-V validator to check it";
    } else {
        h.source = override_dxc_text(src, source);
        h.errors.clear();
        // Its owner's shader data at a device address the module keeps (bbhost.hlsli).
        if (const std::uint64_t data = override_data_address(src.owner)) {
            char define[48];
            std::snprintf(define, sizeof(define), "BBHOST_DATA=0x%016llxull", static_cast<unsigned long long>(data));
            h.arguments.push_back("-D");
            h.arguments.push_back(define);
        }
        DxcOptions o;
        o.optimize = hlsl_level();
        std::string error;
        if (!dxc.compile(h, o, spirv, error)) {
            why = "DXC: " + error.substr(0, 400);
        } else if (std::string d = gcn::hlsl_interface_diff(lifted, spirv); !d.empty()) {
            why = "another interface than the lift's: " + d;
        } else if (std::string v = hlsl_validate(spirv); !v.empty()) {
            why = "invalid SPIR-V: " + v;
        }
        if (!why.empty()) spirv.clear();
    }
    const std::uint64_t compile_us = us_since(t0);
    g_hlsl_overrides.compiles.fetch_add(1, std::memory_order_relaxed);
    g_hlsl_overrides.compile_us.fetch_add(compile_us, std::memory_order_relaxed);
    override_note_compile(compile_us);
    {
        // Two threads can meet the same stage at once: the first result is
        // kept, counted and logged; the other takes it.
        std::unique_lock<std::mutex> lk(g_hlsl_overrides.mu);
        const auto [it, fresh] = g_hlsl_overrides.compiled.try_emplace(id, HlslOverrides::Done{spirv, why});
        if (!fresh) {
            out = it->second.spirv;
            std::string why_kept = it->second.why;
            lk.unlock();
            return kept(std::move(why_kept));
        }
    }
    const std::string label = override_label(src);
    if (spirv.empty()) {
        g_hlsl_overrides.refused.fetch_add(1, std::memory_order_relaxed);
        host_log("render: HLSL override %s refused for %s (lift %s), the stage keeps its own module: %s", label.c_str(),
                 stable.empty() ? "a lift of no known program" : stable.c_str(), hash16, why.c_str());
    } else {
        g_hlsl_overrides.taken.fetch_add(1, std::memory_order_relaxed);
        host_log("render: HLSL override %s compiled and taken for %s (lift %s, %zu words)", label.c_str(),
                 stable.empty() ? "a lift of no known program" : stable.c_str(), hash16, spirv.size());
    }
    override_outcome(src, !spirv.empty(), why);
    out = std::move(spirv);
    return !out.empty();
}

// The module of the source `salt` names for this lift (override_pick), in
// `out` with `src` the source; false for none or a refusal.
bool hlsl_override(const std::vector<std::uint32_t>& lifted, const gcn::HlslOptions& hopt, const Dxc& dxc, std::uint64_t salt,
                   std::vector<std::uint32_t>& out, std::shared_ptr<const OverrideSource>& src) {
    if (!salt) return false;
    const std::uint64_t hash = lift_hash(lifted);
    char hash16[24];
    std::snprintf(hash16, sizeof(hash16), "%016llx", static_cast<unsigned long long>(hash));
    if (!override_pick(salt, hlsl_stable_name(hopt.title), lift_stage_tag(lifted), hash16, src)) return false;
    return hlsl_override_module(lifted, hash, hopt, dxc, *src, out);
}

// ---- The lifts met: what a changed edited shader is compiled ahead for ----
// Every lift the HLSL path meets while edited shaders apply, by its program
// and stage, the first met first: its entry in this cache (or its words,
// without one) and the options it was printed with. A new or changed source
// is compiled for each one its name applies to on bb-hlsl-ahead before it
// takes effect (override_prepare), so the draws keep the source they had
// until then and the change compiles nothing on the thread that draws.
struct HlslMet {
    struct Lift {
        Key key{};
        bool cached = false;
        std::vector<std::uint32_t> words;  // the lift itself, when it was made without the cache
        std::uint64_t hash = 0;            // its lift_hash, for one made without the cache
        gcn::HlslOptions hopt;             // its title and tessellation fields
    };
    std::mutex mu;
    std::unordered_map<std::string, std::vector<std::shared_ptr<const Lift>>> by_program;  // "<program>.<stage>"
};
HlslMet& g_hlsl_met = *new HlslMet;  // never destroyed: bb-hlsl-ahead reads it until the process ends

void hlsl_note_met(const std::vector<std::uint32_t>& lifted, const Key* lift_key, const gcn::HlslOptions& hopt) {
    if (hopt.title.empty() || !overrides_on()) return;
    const std::uint64_t hash = lift_key ? 0 : lift_hash(lifted);
    const std::string id = hopt.title + "." + lift_stage_tag(lifted);
    std::lock_guard<std::mutex> lk(g_hlsl_met.mu);
    std::vector<std::shared_ptr<const HlslMet::Lift>>& met = g_hlsl_met.by_program[id];
    for (const std::shared_ptr<const HlslMet::Lift>& m : met) {  // a program's few variants: met already?
        if (lift_key ? m->cached && m->key == *lift_key : !m->cached && m->hash == hash) return;
    }
    auto m = std::make_shared<HlslMet::Lift>();
    if (lift_key) {
        m->key = *lift_key;
        m->cached = true;
    } else {
        m->words = lifted;
        m->hash = hash;
    }
    m->hopt.title = hopt.title;
    m->hopt.tess_quads = hopt.tess_quads;
    m->hopt.tess_spacing = hopt.tess_spacing;
    m->hopt.tess_cw = hopt.tess_cw;
    met.push_back(std::move(m));
}

bool hlsl_met_words(const HlslMet::Lift& m, std::vector<std::uint32_t>& words) {
    if (!m.cached) {
        words = m.words;
        return !words.empty();
    }
    gcn::LiftResult l;
    if (!lookup(m.key, [&](Reader& r) { return read_lift(r, l); }) || !l.ok()) return false;
    words = std::move(l.spirv);
    return true;
}

struct HlslAhead {
    struct Job {
        std::shared_ptr<const OverrideSource> src;
        std::vector<std::shared_ptr<const HlslMet::Lift>> lifts;
        std::string hash16;  // a variant's or a lift hash's name: that lift's alone
        bool by_lift = false;  // a lift hash's: the programs whose lift it is are tied to it
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> jobs;  // under mu
    bool started = false;  // under mu
    std::atomic<std::uint64_t> sources{0}, compiles{0};
};
HlslAhead& g_hlsl_ahead = *new HlslAhead;

void hlsl_ahead_thread() {
    host_thread_set_name("bb-hlsl-ahead");
    host_thread_background();
    for (;;) {
        HlslAhead::Job job;
        {
            std::unique_lock<std::mutex> lk(g_hlsl_ahead.mu);
            g_hlsl_ahead.cv.wait(lk, [] { return !g_hlsl_ahead.jobs.empty(); });
            job = std::move(g_hlsl_ahead.jobs.front());
            g_hlsl_ahead.jobs.pop_front();
        }
        const Dxc& dxc = hlsl_dxc();
        for (const std::shared_ptr<const HlslMet::Lift>& m : job.lifts) {
            std::vector<std::uint32_t> words;
            if (!hlsl_met_words(*m, words)) continue;
            const std::uint64_t hash = lift_hash(words);
            char hex[24];
            std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));
            if (!job.hash16.empty() && job.hash16 != hex) continue;
            if (job.by_lift) override_attribute(hash, m->hopt.title);
            std::vector<std::uint32_t> out;
            (void)hlsl_override_module(words, hash, m->hopt, dxc, *job.src, out);
            g_hlsl_ahead.compiles.fetch_add(1, std::memory_order_relaxed);
        }
        g_hlsl_ahead.sources.fetch_add(1, std::memory_order_relaxed);
        override_install(job.src);
    }
}

// ---- Rebuilt motion vectors (host/options.h host_opt_motion_rebuilt_bits) ----
// The game's moving meshes draw their motion into motion blur's velocity map
// with GXFlver_*_Velo pixel shaders, from each vertex where it is (attr0) and
// where it was a frame ago (attr1), clip space, skinned with this frame's and
// the last's bones. The blur wants that scaled by its strength, clamped to
// [0, 1] and packed to 16 bits in the shader. Rebuilt, the same shaders keep
// their discards and write the exact NDC motion instead - now minus then -
// alpha 0.5 marking a mesh's texel (the camera's pass writes 1, the clear 0):
// as it is at 16 and 32 bits, at 8 as x 2 + 0.5 (+-0.25 of the screen, steps
// of about 2 pixels at 1080p). host/upscale_pass.cpp reads it.
bool velo_rebuilt(const std::vector<std::uint32_t>& lifted, const gcn::HlslOptions& hopt, const Dxc& dxc, std::vector<std::uint32_t>& out) {
    const int bits = host_opt_motion_rebuilt_bits();
    if (!bits) return false;
    static const char* const kVelo[] = {"749e4f9e", "b25e4fae", "34bc187c", "d79de945"};  // GXFlver_{Col,Col_[A],Emi,Water}_Velo
    bool velo = false;
    for (const char* v : kVelo) velo |= hopt.title == v;
    if (!velo || lift_stage_tag(lifted) != "ps") return false;
    static std::mutex mu;
    static std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> done;
    // Each bit depth its own module: the setting changes while the game runs,
    // and render.cpp keys the velocity shaders' pipelines by it.
    const std::uint64_t hash = lift_hash(lifted) ^ (0x9e3779b97f4a7c15ull * static_cast<std::uint64_t>(bits));
    {
        std::lock_guard<std::mutex> lk(mu);
        if (const auto it = done.find(hash); it != done.end()) {
            out = it->second;
            return !out.empty();
        }
    }
    gcn::HlslResult h = gcn::emit_hlsl(lifted, hopt);
    std::string why;
    std::vector<std::uint32_t> spirv;
    const std::size_t body = h.source.find("void lifted_main()");
    const std::size_t end = body == std::string::npos ? body : h.source.find("\n    return;\n}\n", body);
    if (h.profile.empty() || end == std::string::npos) {
        why = "its HLSL has no lifted_main to end";
    } else if (!dxc.loaded()) {
        why = "DXC not found";
    } else {
        // (16 and 32 bits: the fragment's view distance, clip w, in blue -
        // upscale_pass.cpp's motion takes a mesh's motion only where it is
        // the surface seen.)
        const char* write = bits == 8 ? "    mrt0 = float4(saturate((attr0.xy / attr0.w - attr1.xy / attr1.w) * 2.0f + 0.5f), 0.0f, 0.5f);\n"
                                      : "    mrt0 = float4(attr0.xy / attr0.w - attr1.xy / attr1.w, attr0.w, 0.5f);\n";
        h.source.insert(end + 1, write);
        // No discards: an alpha-tested mesh's motion over its cards' whole
        // area, the gaps between a cape's fur strands too - its motion a
        // solid silhouette, as BBNextGenSuite gives FSR, not the strands
        // alone over the background's (each strand then crossed pixels whose
        // history was the wall's, and left trails).
        for (std::size_t at = h.source.find("discard;", body); at != std::string::npos; at = h.source.find("discard;", at))
            h.source.replace(at, 8, "{}");
        h.errors.clear();
        DxcOptions o;
        o.optimize = hlsl_level();
        std::string error;
        if (!dxc.compile(h, o, spirv, error)) {
            why = "DXC: " + error.substr(0, 400);
        } else if (std::string d = gcn::hlsl_interface_diff(lifted, spirv); !d.empty()) {
            why = "another interface than the lift's: " + d;
        } else if (std::string v = hlsl_validate(spirv); !v.empty()) {
            why = "invalid SPIR-V: " + v;
        }
        if (!why.empty()) spirv.clear();
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        done.emplace(hash, spirv);
    }
    host_log("render: rebuilt motion vectors (%d-bit) %s for velocity shader %s%s%s", bits, spirv.empty() ? "refused" : "taken", hopt.title.c_str(),
             why.empty() ? "" : ": ", why.c_str());
    out = std::move(spirv);
    return !out.empty();
}

// ---- The cloth's last positions (host/render.cpp velo_cloth_twin_locked) ----
// The game rewrites a cloth mesh's vertex records every frame - its
// simulation's positions - and its velocity vertex shader makes both of its
// clip positions from them: where the vertex is (param 0) and, with last
// frame's bones, where it was (param 1). So the cloth's own swing was in
// neither. Here the shader reads its inputs 0 and 1 a second time, at
// locations 14 and 15, and param 1 is made from those: each value that
// depends on the inputs and reaches param 1 is computed again from the twins,
// next to the original. render.cpp binds the twins to last frame's copy of
// the records. The lift's own SPIR-V stays (no HLSL compile), so the rewrite
// meets the lifter's form: SSA values, one load an input, whole stores.
bool velo_cloth_prev(std::vector<std::uint32_t>& spirv, const std::string& name) {
    if (!velo_cloth_vs(name) || spirv.size() < 5 || lift_stage_tag(spirv) != "vs") return false;
    const std::vector<std::uint32_t>& w = spirv;
    struct Ins {
        std::size_t at;
        std::uint32_t op, n;
    };
    std::vector<Ins> ins;
    for (std::size_t i = 5; i < w.size();) {
        const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > w.size()) return false;
        ins.push_back({i, op, n});
        i += n;
    }
    // The inputs at locations 0 and 1, param 1 (its location 1), their types.
    std::unordered_map<std::uint32_t, std::uint32_t> location, var_class, var_type;
    for (const Ins& x : ins) {
        if (x.op == 71 && x.n == 4 && w[x.at + 2] == 30) location[w[x.at + 1]] = w[x.at + 3];  // OpDecorate Location
        if (x.op == 59 && x.n >= 4) {                                                       // OpVariable
            var_type[w[x.at + 2]] = w[x.at + 1];
            var_class[w[x.at + 2]] = w[x.at + 3];
        }
    }
    std::uint32_t in_var[2] = {}, out_prev = 0;
    for (const auto& [id, loc] : location) {
        const auto c = var_class.find(id);
        if (c == var_class.end()) continue;
        if (c->second == 1 && loc < 2) in_var[loc] = id;  // Input
        if (c->second == 3 && loc == 1) out_prev = id;    // Output
    }
    if (!in_var[0] || !out_prev) return false;
    // The body's values: each one's operands that are ids (an opcode's literal
    // words left out), for the ops the lifter writes; another op stops it.
    const auto value_op = [](std::uint32_t op) {
        switch (op) {
            case 12: case 61: case 65: case 66: case 77: case 78: case 79: case 80: case 81: case 82: case 83:
            case 109: case 110: case 111: case 112: case 113: case 114: case 115: case 116: case 124: case 126: case 127:
            case 128: case 129: case 130: case 131: case 132: case 133: case 134: case 135: case 136: case 137: case 138:
            case 139: case 140: case 141: case 142: case 143: case 144: case 145: case 146: case 147: case 148: case 149:
            case 150: case 151: case 152: case 154: case 155: case 156: case 157: case 164: case 165: case 166: case 167:
            case 168: case 169: case 170: case 171: case 172: case 173: case 174: case 175: case 176: case 177: case 178:
            case 179: case 180: case 181: case 182: case 183: case 184: case 185: case 186: case 187: case 188: case 189:
            case 190: case 191: case 194: case 195: case 196: case 197: case 198: case 199: case 200: case 201: case 202:
            case 203: case 204: case 205: case 245:
                return true;
            default:
                return false;
        }
    };
    // Its id operands' word range [first, end) (OpExtInst: the set and the
    // operands, not the instruction's number - handled by `is_id` below).
    const auto id_words = [&](const Ins& x, std::size_t& first, std::size_t& end) {
        first = 3;
        end = x.n;
        if (x.op == 81) end = 4;                    // OpCompositeExtract: indices
        if (x.op == 82 || x.op == 79) end = 5;      // OpCompositeInsert, OpVectorShuffle
        if (x.op == 61) end = 4;                    // OpLoad: a memory access mask
    };
    const auto is_id = [](const Ins& x, std::size_t k) { return !(x.op == 12 && k == 4); };  // OpExtInst's number
    std::size_t body = ins.size(), body_end = ins.size();
    for (std::size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].op == 54 && body == ins.size()) body = i;  // OpFunction
        if (ins[i].op == 56) body_end = i;                    // OpFunctionEnd
    }
    if (body == ins.size() || body_end == ins.size() || body_end < body) return false;
    std::unordered_map<std::uint32_t, std::size_t> def;
    std::vector<std::uint32_t> stores;  // param 1's values
    for (std::size_t i = body + 1; i < body_end; ++i) {
        const Ins& x = ins[i];
        if (value_op(x.op)) {
            if (x.n < 3) return false;
            def[w[x.at + 2]] = i;
        } else if (x.op == 62) {  // OpStore
            if (x.n < 3) return false;
            if (w[x.at + 1] == out_prev) stores.push_back(w[x.at + 2]);
        } else if (x.op != 248 && x.op != 249 && x.op != 250 && x.op != 247 && x.op != 253 && x.op != 8 && x.op != 317 && x.op != 0) {
            return false;  // (labels, branches, merges, return, line info)
        }
    }
    if (stores.empty()) return false;
    // What depends on the inputs (to a fixed point: a phi takes values from below).
    std::unordered_set<std::uint32_t> tainted;
    std::uint32_t loads[2] = {};
    for (const auto& [id, i] : def) {
        const Ins& x = ins[i];
        for (int k = 0; k < 2; ++k)
            if (x.op == 61 && in_var[k] && w[x.at + 3] == in_var[k]) {
                if (loads[k]) return false;  // (one load an input)
                loads[k] = id;
                tainted.insert(id);
            }
    }
    for (bool more = true; more;) {
        more = false;
        for (std::size_t i = body + 1; i < body_end; ++i) {
            const Ins& x = ins[i];
            if (!value_op(x.op) || tainted.count(w[x.at + 2])) continue;
            std::size_t first = 0, end = 0;
            id_words(x, first, end);
            for (std::size_t k = first; k < end; ++k) {
                if (is_id(x, k) && tainted.count(w[x.at + k])) {
                    tainted.insert(w[x.at + 2]);
                    more = true;
                    break;
                }
            }
        }
    }
    // What param 1's values come from, of that: the values to compute again.
    std::unordered_set<std::uint32_t> again;
    std::vector<std::uint32_t> todo(stores);
    while (!todo.empty()) {
        const std::uint32_t id = todo.back();
        todo.pop_back();
        const auto d = def.find(id);
        if (d == def.end() || !tainted.count(id) || !again.insert(id).second) continue;
        const Ins& x = ins[d->second];
        std::size_t first = 0, end = 0;
        id_words(x, first, end);
        for (std::size_t k = first; k < end; ++k)
            if (is_id(x, k)) todo.push_back(w[x.at + k]);
    }
    if (again.empty()) return false;
    std::uint32_t bound = w[3];
    std::unordered_map<std::uint32_t, std::uint32_t> twin;  // value -> its twin
    for (const std::uint32_t id : again) twin[id] = bound++;
    std::uint32_t twin_var[2] = {};
    for (int k = 0; k < 2; ++k)
        if (loads[k] && again.count(loads[k])) twin_var[k] = bound++;
    std::vector<std::uint32_t> out(w.begin(), w.begin() + 5);
    out[3] = bound;
    for (std::size_t i = 0; i < ins.size(); ++i) {
        const Ins& x = ins[i];
        const std::size_t at = out.size();
        out.insert(out.end(), w.begin() + static_cast<std::ptrdiff_t>(x.at), w.begin() + static_cast<std::ptrdiff_t>(x.at + x.n));
        if (x.op == 15) {  // OpEntryPoint: the twins in its interface
            for (const std::uint32_t v : twin_var)
                if (v) out.push_back(v);
            out[at] = static_cast<std::uint32_t>(out.size() - at) << 16 | 15;
        } else if (x.op == 71 && x.n == 4 && w[x.at + 2] == 30) {
            for (int k = 0; k < 2; ++k)
                if (twin_var[k] && w[x.at + 1] == in_var[k]) out.insert(out.end(), {4u << 16 | 71, twin_var[k], 30u, 14u + k});
        } else if (x.op == 59 && x.n >= 4) {
            for (int k = 0; k < 2; ++k)
                if (twin_var[k] && w[x.at + 2] == in_var[k]) out.insert(out.end(), {4u << 16 | 59, var_type[in_var[k]], twin_var[k], 1u});
        } else if (x.op == 62 && i > body && i < body_end && w[x.at + 1] == out_prev) {
            if (const auto t = twin.find(w[x.at + 2]); t != twin.end()) out[at + 2] = t->second;
        } else if (i > body && i < body_end && value_op(x.op) && again.count(w[x.at + 2])) {
            // The twin, next to the value: its operands' twins, an input's load
            // from the input's twin.
            const std::size_t t = out.size();
            out.insert(out.end(), w.begin() + static_cast<std::ptrdiff_t>(x.at), w.begin() + static_cast<std::ptrdiff_t>(x.at + x.n));
            out[t + 2] = twin[w[x.at + 2]];
            std::size_t first = 0, end = 0;
            id_words(x, first, end);
            for (std::size_t k = first; k < end; ++k) {
                if (!is_id(x, k)) continue;
                if (const auto o = twin.find(w[x.at + k]); o != twin.end()) out[t + k] = o->second;
            }
            for (int k = 0; k < 2; ++k)
                if (x.op == 61 && w[x.at + 2] == loads[k]) out[t + 3] = twin_var[k];
        }
    }
    host_log("render: cloth velocity shader %s takes last frame's positions (%zu values computed again)", name.c_str(), again.size());
    spirv = std::move(out);
    return true;
}

// An edited shader the host's own rewrite of this lift sets aside: refused, why.
void hlsl_override_set_aside(const std::vector<std::uint32_t>& lifted, const std::string& title, std::uint64_t salt, const char* why) {
    char hash16[24];
    std::snprintf(hash16, sizeof(hash16), "%016llx", static_cast<unsigned long long>(lift_hash(lifted)));
    std::shared_ptr<const OverrideSource> src;
    if (!override_pick(salt, hlsl_stable_name(title), lift_stage_tag(lifted), hash16, src)) return;
    static std::atomic<int> logs{0};
    if (logs.fetch_add(1) < 8) host_log("render: HLSL override %s not used: %s", override_label(*src).c_str(), why);
    override_outcome(*src, false, why);
}

// ---- GX's local lights (gcn/range_guards.h) ----
// The light accumulation draws a tile of the screen with the program for as
// many lights as reach into it, and that computes every one of them at every
// pixel, in its range or not. Their lifts go on with a branch round what a
// light has nothing to add with: what DXC compiles, and what the stage takes
// until DXC's module is there. The pass that sees through the game's cut-down
// exec masks goes first (gcn/masked_writes.h). An edited shader stands for the
// lift as it was. Made at each start, a few milliseconds a program: DXC's
// modules are kept under the words they are compiled from, so this has no
// stamp and no entry of its own.
//
// BBHOST_RANGE_GUARDS=0 leaves the programs as they are; =2 makes each light's
// own branch and none around several (a timing arm).
int range_guards_mode() {
    static const int v = [] {
        const char* e = std::getenv("BBHOST_RANGE_GUARDS");
        return e && (*e == '0' || *e == '2') ? *e - '0' : 1;
    }();
    return v;
}
struct RangeGuardCounts {
    std::atomic<std::uint64_t> programs{0}, guards{0}, plain{0}, us{0};
} g_range_guards;
bool light_program(const std::string& name) {
    const auto lookup = g_hlsl_name_lookup.load();
    return lookup && !name.empty() && lookup(name).compare(0, 11, "GXLightAcc_") == 0;
}
bool with_range_guards(const std::string& name, const std::vector<std::uint32_t>& lift, std::vector<std::uint32_t>& out) {
    if (!range_guards_mode() || !light_program(name)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const gcn::MaskedWrites m = gcn::drop_masked_writes(lift);
    gcn::RangeGuardOptions o;
    o.around = range_guards_mode() == 1;
    gcn::RangeGuards r = gcn::range_guards(m.spirv.empty() ? lift : m.spirv, o);
    g_range_guards.us.fetch_add(us_since(t0), std::memory_order_relaxed);
    if (r.spirv.empty()) {  // the sun's, which reaches everywhere
        g_range_guards.plain.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_range_guards.programs.fetch_add(1, std::memory_order_relaxed);
    g_range_guards.guards.fetch_add(r.guards.size(), std::memory_order_relaxed);
    out = std::move(r.spirv);
    return true;
}

void hlsl_stage(gcn::LiftResult& l, const Key* lift_key, const gcn::TranslateOptions* to) {
    t_last_deferred = nullptr;
    t_hlsl_took_override = false;
    std::string name = std::move(t_hlsl_name);  // taken by this lift, whatever happens to it
    t_hlsl_name.clear();
    const std::uint64_t salt = t_hlsl_salt;  // and the edited shaders its stage's key names (hlsl_name_next)
    t_hlsl_salt = 0;
    // An edited shader named by a lift's hash: the program the lift is met for.
    if (l.ok() && override_fallback_wanted()) override_lift_seen(lift_hash(l.spirv), name);
    // A cloth's velocity shader keeps its lift, rewritten (no HLSL compile).
    if (l.ok() && velo_cloth_vs(name)) {
        const std::vector<std::uint32_t> lift = salt ? l.spirv : std::vector<std::uint32_t>();
        if (velo_cloth_prev(l.spirv, name)) {
            if (salt) hlsl_override_set_aside(lift, name, salt, "the host rewrites this shader's lift for the cloth's last positions");
            return;
        }
    }
    if (!hlsl_on() || !l.ok()) return;
    gcn::HlslOptions hopt;
    hopt.title = std::move(name);
    if (to) {
        hopt.tess_quads = to->tess_quads;
        hopt.tess_spacing = to->tess_spacing;
        hopt.tess_cw = to->tess_cw;
    }
    hlsl_note_met(l.spirv, lift_key, hopt);  // what a changed edited shader is compiled ahead for
    const Dxc& dxc = hlsl_dxc();
    if (!dxc.loaded()) {
        hlsl_keep("DXC not found");
        return;
    }
    if (std::vector<std::uint32_t> own; velo_rebuilt(l.spirv, hopt, dxc, own)) {
        if (salt) hlsl_override_set_aside(l.spirv, hopt.title, salt, "rebuilt motion vectors (the Motion vectors setting) replace this shader");
        g_hlsl.taken.fetch_add(1, std::memory_order_relaxed);
        hlsl_remember_lift(own, lift_key, l.spirv);
        l.spirv = std::move(own);
        return;
    }
    std::shared_ptr<const OverrideSource> src;
    if (std::vector<std::uint32_t> own; hlsl_override(l.spirv, hopt, dxc, salt, own, src)) {
        g_hlsl.taken.fetch_add(1, std::memory_order_relaxed);
        hlsl_remember_lift(own, lift_key, l.spirv, src);
        t_hlsl_took_override = true;
        override_note_stage();
        l.spirv = std::move(own);
        return;
    }
    std::vector<std::uint32_t> plain;  // the lift itself, where l.spirv goes on with a light's branches
    if (std::vector<std::uint32_t> guarded; with_range_guards(hopt.title, l.spirv, guarded)) {
        hlsl_remember_lift(guarded, lift_key, l.spirv);
        plain = std::exchange(l.spirv, std::move(guarded));
    }
    const bool cache = g_tc.ready.load(std::memory_order_acquire) && g_tc.on;
    KeyHasher h;
    h.str(g_tc.switches);
    h.u32(static_cast<std::uint32_t>(TranslationUse::kHlsl));
    h.str(dxc.version());
    DxcOptions o;
    o.optimize = hlsl_level();
    for (const std::string& a : dxc_arguments(o)) h.str(a);
    h.flag(hopt.tess_quads);
    h.i32(hopt.tess_spacing);
    h.flag(hopt.tess_cw);
    h.u32(static_cast<std::uint32_t>(l.spirv.size()));
    for (const std::uint32_t w : l.spirv) h.u32(w);
    const Key key{h.a, h.b};
    std::vector<std::uint32_t> spirv;
    std::string why;
    bool found = false;
    if (cache) {
        found = lookup(key, [&](Reader& r) {
            const bool ok = r.u8() != 0;
            r.words(spirv);
            why = r.str();
            if (ok == spirv.empty()) return false;
            return r.ok && r.p == r.end;
        });
        if (found && spirv.empty() && why == kHlslOldRefusal) {
            forget(key);
            found = false;
        }
    }
    if (found) {
        g_hlsl.cached.fetch_add(1, std::memory_order_relaxed);
        // BBHOST_HLSL_DUMP: the source of a module the cache had, too.
        if (!spirv.empty() && hlsl_dump_dir()) {
            gcn::HlslOptions titled = hopt;
            titled.title = hlsl_title(hopt.title);
            hlsl_dump(l.spirv, gcn::emit_hlsl(l.spirv, titled), hlsl_stable_name(hopt.title));
        }
    } else if (hlsl_mode() == 2 && !g_hlsl_inline.load(std::memory_order_relaxed)) {
        // Behind the game: never compiled on the thread that needs the stage.
        // Before the cache is loaded (or with it off) there is nowhere to keep
        // the module for the next start, so the lift's is all there is.
        if (cache) hlsl_defer(key, l.spirv, hopt);
        else hlsl_keep("no translation cache to keep DXC's module in");
        return;  // the lift's SPIR-V this start
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        spirv = hlsl_compile(l.spirv, hopt, dxc, why);
        g_hlsl.compiled.fetch_add(1, std::memory_order_relaxed);
        g_hlsl.compile_us.fetch_add(us_since(t0), std::memory_order_relaxed);
        if (cache) {
            Writer w;
            w.u8(spirv.empty() ? 0 : 1);
            w.words(spirv);
            w.str(why);
            store(key, w, kKindPrinter);
        }
    }
    if (spirv.empty()) {
        hlsl_keep(why);
        return;
    }
    g_hlsl.taken.fetch_add(1, std::memory_order_relaxed);
    hlsl_remember_lift(spirv, lift_key, plain.empty() ? l.spirv : plain);
    l.spirv = std::move(spirv);
}
}  // namespace

bool velo_cloth_vs(const std::string& name) { return velo_cloth::is(name); }

void hlsl_counts(std::uint64_t& taken, std::uint64_t& compiled, std::uint64_t& kept, std::string& reasons) {
    taken = g_hlsl.taken.load();
    compiled = g_hlsl.compiled.load();
    kept = g_hlsl.kept.load();
    std::lock_guard<std::mutex> lk(g_hlsl.mu);
    for (const auto& [why, n] : g_hlsl.reasons) reasons += why + " x" + std::to_string(n) + "\n";
}
void hlsl_lane(int lane) { t_hlsl_lane = lane; }
void hlsl_name_next(std::string name, std::uint64_t salt) {
    t_hlsl_name = std::move(name);
    t_hlsl_salt = salt;
}
bool hlsl_took_override() {
    const bool took = t_hlsl_took_override;
    t_hlsl_took_override = false;
    return took;
}
std::string hlsl_file_name(const std::string& program) { return hlsl_stable_name(program); }

int hlsl_override_source(const std::string& shader, std::string& out) {
    std::string stable, stage, hash16;
    if (!overrides_on()) return 2;
    if (!override_parse(shader, stable, stage, hash16)) return 1;
    std::vector<std::shared_ptr<const HlslMet::Lift>> lifts;
    {
        std::lock_guard<std::mutex> lk(g_hlsl_met.mu);
        if (!stable.empty()) {
            const auto it = g_hlsl_met.by_program.find(stable.substr(stable.rfind('@') + 1) + "." + stage);
            if (it != g_hlsl_met.by_program.end()) lifts = it->second;
        } else {
            const std::string tail = "." + stage;
            for (const auto& [id, met] : g_hlsl_met.by_program) {
                if (id.size() > tail.size() && id.compare(id.size() - tail.size(), tail.size(), tail) == 0)
                    lifts.insert(lifts.end(), met.begin(), met.end());
            }
        }
    }
    // The first met of the program's (its bundle entry the name's), or the
    // variant whose lift's hash the name gives.
    for (const std::shared_ptr<const HlslMet::Lift>& m : lifts) {
        if (!stable.empty() && hlsl_stable_name(m->hopt.title) != stable) continue;
        std::vector<std::uint32_t> words;
        if (!hlsl_met_words(*m, words)) continue;
        const std::string hex = lift_hash_hex(words);
        if (!hash16.empty() && hex != hash16) continue;
        gcn::HlslOptions titled = m->hopt;
        titled.title = hlsl_title(m->hopt.title);
        const gcn::HlslResult h = gcn::emit_hlsl(words, titled);
        if (!h.ok()) return 1;
        out = hlsl_dump_text(h.source, hex);
        return 0;
    }
    return 1;
}

bool override_prepare(const std::shared_ptr<const OverrideSource>& s) {
    std::string stable, stage, hash16;
    if (!overrides_on() || !override_parse(s->name, stable, stage, hash16)) return false;
    HlslAhead::Job job;
    {
        std::lock_guard<std::mutex> lk(g_hlsl_met.mu);
        if (!stable.empty()) {
            // Its program, by GX's name (after the bundle entry's '@').
            const auto it = g_hlsl_met.by_program.find(stable.substr(stable.rfind('@') + 1) + "." + stage);
            if (it != g_hlsl_met.by_program.end()) job.lifts = it->second;
        } else {
            // A lift hash's: the stage's lifts of every program, the one with that hash found by its words.
            const std::string tail = "." + stage;
            for (const auto& [id, lifts] : g_hlsl_met.by_program) {
                if (id.size() > tail.size() && id.compare(id.size() - tail.size(), tail.size(), tail) == 0)
                    job.lifts.insert(job.lifts.end(), lifts.begin(), lifts.end());
            }
        }
    }
    // Only lifts of the program the name is for (a bundle entry of another name is not its).
    if (!stable.empty()) {
        job.lifts.erase(std::remove_if(job.lifts.begin(), job.lifts.end(),
                                       [&](const std::shared_ptr<const HlslMet::Lift>& m) { return hlsl_stable_name(m->hopt.title) != stable; }),
                        job.lifts.end());
    }
    if (job.lifts.empty()) return false;
    job.src = s;
    job.hash16 = hash16;
    job.by_lift = stable.empty();
    std::lock_guard<std::mutex> lk(g_hlsl_ahead.mu);
    g_hlsl_ahead.jobs.push_back(std::move(job));
    if (!g_hlsl_ahead.started) {
        g_hlsl_ahead.started = true;
        std::thread(hlsl_ahead_thread).detach();
    }
    g_hlsl_ahead.cv.notify_one();
    return true;
}
void hlsl_set_name_lookup(std::string (*lookup)(const std::string& name)) { g_hlsl_name_lookup.store(lookup); }
int hlsl_lane_now() { return t_hlsl_lane; }
void hlsl_set_busy_probe(bool (*busy)()) { g_hlsl_busy.store(busy); }

void hlsl_tag_stage(std::uint64_t stage_key) {
    if (!t_last_deferred) return;
    std::lock_guard<std::mutex> lk(g_hlsl_behind.mu);
    g_hlsl_behind.by_stage[stage_key] = t_last_deferred;
    t_last_deferred = nullptr;
}

void hlsl_note_drawn(std::uint64_t stage_key) {
    if (hlsl_mode() != 2) return;
    std::lock_guard<std::mutex> lk(g_hlsl_behind.mu);
    const auto it = g_hlsl_behind.by_stage.find(stage_key);
    if (it == g_hlsl_behind.by_stage.end()) return;
    if (const std::shared_ptr<const HlslBehind::Job> job = it->second.lock()) hlsl_promote_locked(job, kHlslLaneDrawn);
    g_hlsl_behind.by_stage.erase(it);
}

namespace {
// The off switch (hlsl_set_overrides): video.shader_overrides, BBHOST_SHADER_OVERRIDES.
bool g_overrides_switch = true;
std::string g_overrides_why;
}  // namespace

void hlsl_set_overrides(bool on, const std::string& why_off) {
    g_overrides_switch = on;
    g_overrides_why = why_off;
}

void hlsl_set_folders(const std::string& bbhost_dir) {
    if (bbhost_dir.empty()) return;
    if (!hlsl_on()) {
        // The lift alone: edited shaders are listed for the report, never applied.
        overrides_start(false, "the HLSL path is off (the Shaders setting at Lifted, BBHOST_HLSL=0 or BBHOST_OOB_COUNT)", bbhost_dir);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(g_hlsl_dump_mu);
        g_hlsl_dump_default = (std::filesystem::path(bbhost_dir) / "hlsl-dump").string();
    }
    overrides_start(g_overrides_switch, g_overrides_why, bbhost_dir);  // <bbhost_dir>/shaders, the player's (host/shader_overrides.h)
}

gcn::LiftResult lift_cached(bool vertex, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference) {
    const auto lift = [&] {
        return vertex ? gcn::lift_vertex_shader(prog, o, reference) : gcn::lift_pixel_shader(prog, o, reference);
    };
    if (!g_tc.ready.load(std::memory_order_acquire) || !g_tc.on) {
        gcn::LiftResult l = lift();
        hlsl_stage(l, nullptr);
        return l;
    }
    const Key key = key_for(prog, o, vertex ? TranslationUse::kLiftVertex : TranslationUse::kLiftPixel);
    gcn::LiftResult l = lift_through_cache(key, lift);
    hlsl_stage(l, &key);
    return l;
}

gcn::LiftResult lift_compute_cached(const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference) {
    const auto lift = [&] { return gcn::lift_compute_shader(prog, o, reference); };
    if (!g_tc.ready.load(std::memory_order_acquire) || !g_tc.on) {
        gcn::LiftResult l = lift();
        hlsl_stage(l, nullptr);
        return l;
    }
    const Key key = key_for(prog, o, TranslationUse::kLiftCompute);
    gcn::LiftResult l = lift_through_cache(key, lift);
    hlsl_stage(l, &key);
    return l;
}

gcn::LiftResult lift_tess_cached(TranslationUse use, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference,
                                 const gcn::TessLift& tess) {
    const auto lift = [&] {
        if (use == TranslationUse::kLiftDomain && reference.spirv.empty() && reference.ok()) {
            // A domain lift reads its reference's outputs from the SPIR-V (lift.cpp module_outputs), which a reference
            // kept as metadata (TranslationUse::kPaths, render.cpp translation_for) does not hold: made again here.
            return gcn::lift_domain_shader(prog, o, gcn::translate(prog, o), tess);
        }
        return use == TranslationUse::kLiftLs     ? gcn::lift_ls_shader(prog, o, reference, tess)
               : use == TranslationUse::kLiftHull ? gcn::lift_hull_shader(prog, o, reference, tess)
                                                  : gcn::lift_domain_shader(prog, o, reference, tess);
    };
    if (!g_tc.ready.load(std::memory_order_acquire) || !g_tc.on) {
        gcn::LiftResult l = lift();
        hlsl_stage(l, nullptr, &o);
        return l;
    }
    KeyHasher h;
    h.str(g_tc.switches);
    h.u32(static_cast<std::uint32_t>(use));
    hash_program(h, prog);
    hash_options(h, o);
    if (o.fetch) hash_program(h, *o.fetch);
    h.u32(tess.attr_vec4s);
    h.flag(tess.window);
    h.flag(tess.own_params);
    for (const std::uint32_t v : {tess.control_points, tess.ls_stride, tess.cp_stride, tess.patch_constants, tess.params_binding}) h.u32(v);
    h.str(tess.constants_path);
    for (const std::uint32_t v : tess.constants) h.u32(v);
    const Key key{h.a, h.b};
    gcn::LiftResult l = lift_through_cache(key, lift, kKindTessGs);
    hlsl_stage(l, &key, &o);
    return l;
}

gcn::LiftResult lift_gs_cached(TranslationUse use, const gcn::Program& prog, const gcn::TranslateOptions& o, const gcn::TranslateResult& reference,
                               const gcn::GsLift& gs) {
    const auto lift = [&] {
        return use == TranslationUse::kLiftEs ? gcn::lift_es_shader(prog, o, reference, gs) : gcn::lift_gs_shader(prog, o, reference, gs);
    };
    if (!g_tc.ready.load(std::memory_order_acquire) || !g_tc.on) {
        gcn::LiftResult l = lift();
        hlsl_stage(l, nullptr, &o);
        return l;
    }
    KeyHasher h;
    h.str(g_tc.switches);
    h.u32(static_cast<std::uint32_t>(use));
    hash_program(h, prog);
    hash_options(h, o);
    for (const std::uint32_t v : {gs.es_dwords, gs.max_vertices, gs.vertex_dwords, gs.out_prim, gs.in_vertices}) h.u32(v);
    h.u32(static_cast<std::uint32_t>(gs.copy.size()));
    for (const gcn::GsCopyOut& c : gs.copy) {
        h.u32(static_cast<std::uint32_t>(c.target) | static_cast<std::uint32_t>(c.comp) << 8 | (c.constant ? 1u << 16 : 0u));
        h.u32(c.value);
    }
    const Key key{h.a, h.b};
    gcn::LiftResult l = lift_through_cache(key, lift, kKindTessGs);
    hlsl_stage(l, &key, &o);
    return l;
}

namespace {
template <typename Lift>
gcn::LiftResult lift_through_cache(const Key& key, const Lift& lift, Kind kind) {
    const auto t0 = std::chrono::steady_clock::now();
    gcn::LiftResult l;
    if (lookup(key, [&](Reader& r) { return read_lift(r, l); })) {
        const std::uint64_t us = us_since(t0);
        g_tc.lift_hits.fetch_add(1, std::memory_order_relaxed);
        g_tc.lift_hit_us.fetch_add(us, std::memory_order_relaxed);
        g_window_lift_hits.fetch_add(1, std::memory_order_relaxed);
        g_window_hit_us.fetch_add(us, std::memory_order_relaxed);
        return l;
    }
    const auto t1 = std::chrono::steady_clock::now();
    l = lift();
    const std::uint64_t us = us_since(t1);
    g_tc.lift_misses.fetch_add(1, std::memory_order_relaxed);
    g_tc.lift_miss_us.fetch_add(us, std::memory_order_relaxed);
    g_window_lift_misses.fetch_add(1, std::memory_order_relaxed);
    g_window_miss_us.fetch_add(us, std::memory_order_relaxed);
    Writer w;
    write_lift(w, l);
    store(key, w, kind);
    return l;
}
}  // namespace

namespace {
bool file_size(std::FILE* f, std::uint64_t& size) {
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    const __int64 end = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return false;
    const off_t end = ftello(f);
#endif
    if (end < 0) return false;
    size = static_cast<std::uint64_t>(end);
    return std::fseek(f, 0, SEEK_SET) == 0;
}
}  // namespace

void translation_cache_load(const std::string& path) {
    // Once: a second device start keeps the first's slots, which lookups read
    // without a copy.
    if (g_tc_loaded.exchange(true)) return;
    g_tc.switches = gcn::translation_switches();
    g_tc.on = g_tc_enabled && !path.empty();
    if (!g_tc.on) {
        host_log("render: translation cache off (%s)", g_tc_enabled ? "no data root, or BBHOST_PIPELINE_CACHE=0" : "BBHOST_TRANSLATION_CACHE=0");
        g_tc.ready.store(true, std::memory_order_release);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // The header and the parts' indexes alone: each entry is read as it is
    // taken (lookup), from the file kept open for them.
    const std::string fingerprint = translator_fingerprint();
    std::FILE* f = open_for_reads(path);
    std::uint64_t size = 0;
    if (f && (!file_size(f, size) || size == 0)) {
        std::fclose(f);
        f = nullptr;
    }
    // The header: magic, version, then the stamp each kind of entry was made under (Kind).
    bool header = false;
    std::string theirs_translator, theirs_printer, theirs_tess_gs;
    std::uint64_t pos = 0;
    if (f) {
        std::uint8_t h[8];
        header = std::fread(h, 1, sizeof(h), f) == sizeof(h);
        std::uint32_t magic = 0, version = 0;
        if (header) {
            std::memcpy(&magic, h, 4);
            std::memcpy(&version, h + 4, 4);
        }
        header = header && magic == kMagic && version == kVersion;
        pos = 8;
        for (std::string* stamp : {&theirs_translator, &theirs_printer, &theirs_tess_gs}) {
            std::uint32_t len = 0;
            header = header && std::fread(&len, 1, 4, f) == 4 && len <= 256;
            if (!header) break;
            stamp->resize(len);
            header = std::fread(stamp->data(), 1, len, f) == len;
            pos += 4 + std::uint64_t{len};
        }
    }
    const bool same_translator = theirs_translator == gcn::kTranslatorStamp, same_printer = theirs_printer == gcn::kPrinterStamp,
               same_tess_gs = theirs_tess_gs == tess_gs_stamp();
    if (!f) {
        host_log("render: translation cache: none yet (%s); this run's translations are kept for the next start", path.c_str());
        g_tc.rewrite = true;
    } else if (!header || (!same_translator && !same_printer)) {
        host_log("render: translation cache: %s (%s), starting again with this build's translator (%s)",
                 header ? "made by another build of the translator" : "not a file of this format",
                 header ? (theirs_translator + "+" + theirs_printer).c_str() : path.c_str(), fingerprint.c_str());
        std::fclose(f);
        f = nullptr;
        g_tc.dirty = true;  // written over at the first save, even if nothing new comes
        g_tc.rewrite = true;
    } else {
        std::size_t dropped = 0, read = 0, promised = 0, other_kind[kKinds] = {};
        bool whole = true;
        [[maybe_unused]] std::uint64_t used_end = 0, first_data = 0, later = 0;  // (the read-ahead's, where there is one)
        std::vector<std::uint8_t> index;
        while (pos < size) {
            std::uint32_t ph[3] = {};
            if (pos + sizeof(ph) > size || !read_at(f, pos, reinterpret_cast<std::uint8_t*>(ph), sizeof(ph)) || ph[0] != kPartMagic ||
                ph[1] > kMaxEntries || ph[2] > ph[1] || pos + sizeof(ph) + std::uint64_t{ph[1]} * kIndexEntry > size) {
                whole = false;
                break;
            }
            const std::uint32_t n = ph[1];
            promised += n;
            index.resize(std::size_t{n} * kIndexEntry);
            if (!read_at(f, pos + sizeof(ph), index.data(), index.size())) {
                whole = false;
                break;
            }
            std::uint64_t off = pos + sizeof(ph) + index.size();
            if (g_tc.parts == 0) first_data = off;
            else if (!later) later = pos;
            for (std::uint32_t k = 0; k < n; ++k) {
                const std::uint8_t* e = index.data() + std::size_t{k} * kIndexEntry;
                Key key;
                Slot sl;
                std::memcpy(&key.a, e, 8);
                std::memcpy(&key.b, e + 8, 8);
                std::memcpy(&sl.raw, e + 16, 4);
                std::memcpy(&sl.size, e + 20, 4);
                std::memcpy(&sl.kind, e + 24, 4);
                if (off + sl.size > size) {  // past its end
                    whole = false;
                    break;
                }
                sl.off = off;
                sl.bad = sl.raw > kMaxRaw;  // a damaged length: never allocated for
                off += sl.size;
                if (g_tc.parts == 0 && k < ph[2]) used_end = off;
                ++read;
                // A kind made under another stamp: not this build's (its translations and lifts after a translator
                // change; DXC's modules stay, keyed on the lifts' own words).
                const bool same = sl.kind == kKindTranslator ? same_translator : sl.kind == kKindPrinter ? same_printer
                                  : sl.kind == kKindTessGs ? same_tess_gs : false;
                if (!same) {
                    ++other_kind[sl.kind < kKinds ? sl.kind : kKindTranslator];
                    continue;
                }
                // A key in a later part is the entry made again: it replaces the earlier.
                auto [it, fresh] = g_tc.slots.try_emplace(key, sl);
                if (!fresh) {
                    g_tc.bytes -= it->second.size;
                    it->second = sl;
                    ++dropped;
                }
                g_tc.bytes += sl.size;
            }
            if (!whole) break;
            ++g_tc.parts;
            pos = off;
        }
        if (!whole) {
            host_log("render: translation cache: the file ends early (%zu of %zu entries read); the rest are translated again", read, promised);
            g_tc.dirty = true;
            g_tc.rewrite = true;
        }
        if (dropped) g_tc.rewrite = true;  // the earlier copies written out
        if (other_kind[0] || other_kind[1] || other_kind[2]) {
            host_log("render: translation cache: left out %zu translations and lifts of translator %s, %zu DXC modules of printer %s and "
                     "%zu tessellation, geometry and export stages' of sources %s; the rest kept (DXC's modules are keyed on the lifts' own "
                     "words)",
                     other_kind[0], theirs_translator.c_str(), other_kind[1], theirs_printer.c_str(), other_kind[2],
                     theirs_tess_gs.c_str());
            g_tc.dirty = true;
            g_tc.rewrite = true;
        }
        // Another build's stamps in the header, where the file holds no entry of that kind: written again whole at the
        // next save all the same - a part added to it would be read under the old stamp.
        if (!same_translator || !same_printer || !same_tess_gs) g_tc.rewrite = true;
        g_tc.file = f;
        g_tc.file_gen = 1;
        g_tc.file_bytes = pos;
        g_tc.loaded = g_tc.slots.size();
#if defined(POSIX_FADV_WILLNEED)
        // What the last start that wrote the file whole took - its first part's front - and every part added since, asked of
        // the disk now: their stages are taken first.
        if (used_end > first_data) posix_fadvise(fileno(f), static_cast<off_t>(first_data), static_cast<off_t>(used_end - first_data), POSIX_FADV_WILLNEED);
        if (later) posix_fadvise(fileno(f), static_cast<off_t>(later), static_cast<off_t>(pos - later), POSIX_FADV_WILLNEED);
#endif
        host_log("render: translation cache: %zu translations and lifts from earlier runs (%.1f MiB in %u part%s; its indexes read in %llu ms, "
                 "each entry as it is taken); translator %s",
                 g_tc.loaded, size / 1048576.0, g_tc.parts, g_tc.parts == 1 ? "" : "s", static_cast<unsigned long long>(us_since(t0) / 1000),
                 fingerprint.c_str());
    }
    g_tc.saved = std::chrono::steady_clock::now();
    g_tc.saved_bytes = g_tc.bytes;
    g_tc.ready.store(true, std::memory_order_release);
}

namespace {
// The entries made since the last write, added to the file as a part of their
// own where it is ours and has room: the entries in it stay where they are.
// False when the part could not be written (the file is written again whole
// at the next write; what it held is untouched).
bool append_part(const std::string& path, const std::vector<std::pair<Key, Slot>>& made, std::uint64_t at) {
    Writer w;
    w.u32(kPartMagic);
    w.u32(static_cast<std::uint32_t>(made.size()));
    w.u32(static_cast<std::uint32_t>(made.size()));  // all of them this start's
    for (const auto& [key, sl] : made) {
        w.u64(key.a);
        w.u64(key.b);
        w.u32(sl.raw);
        w.u32(sl.size);
        w.u32(sl.kind);
    }
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    if (!f) return false;
    // Where the file ends as this start knows it: else another wrote it meanwhile, and it is written again whole.
    std::uint64_t size = 0;
    bool ok = file_size(f, size) && size == at;
#if defined(_WIN32)
    ok = ok && _fseeki64(f, static_cast<__int64>(at), SEEK_SET) == 0;
#else
    ok = ok && fseeko(f, static_cast<off_t>(at), SEEK_SET) == 0;
#endif
    ok = ok && std::fwrite(w.out.data(), 1, w.out.size(), f) == w.out.size();
    for (const auto& [key, sl] : made) ok = ok && std::fwrite(sl.made.get(), 1, sl.size, f) == sl.size;
    ok = ok && std::fflush(f) == 0;
#if defined(_WIN32)
    ok = ok && _commit(_fileno(f)) == 0;
#else
    ok = ok && ::fdatasync(fileno(f)) == 0;
#endif
    return std::fclose(f) == 0 && ok;
}
}  // namespace

void translation_cache_save(const std::string& path, bool force) {
    if (!g_tc.on || path.empty()) return;
    static std::mutex writing;  // the report's thread and the exit's
    std::lock_guard<std::mutex> wl(writing);
    struct Out {
        Key key;
        Slot slot;
    };
    std::vector<Out> out;
    std::vector<std::pair<Key, Slot>> made;
    std::uint64_t fresh = 0, at = 0;
    bool whole = false, have_file = false;
    {
        std::lock_guard<std::mutex> fl(g_tc.file_mu);
        have_file = file_locked() != nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        if (!save_due_locked(force)) return;
        g_hlsl_unsaved.store(0);
        g_hlsl_drained.store(false);
        g_tc.dirty = false;
        g_tc.saved = std::chrono::steady_clock::now();
        fresh = g_tc.bytes > g_tc.saved_bytes ? g_tc.bytes - g_tc.saved_bytes : 0;
        g_tc.saved_bytes = g_tc.bytes;
        std::uint64_t made_bytes = 0;
        for (const auto& [key, sl] : g_tc.slots) {
            if (sl.made && !sl.bad) {
                made.emplace_back(key, sl);
                made_bytes += sl.size + 24;
            }
        }
        // A part of its own for what is new, unless the file is to be written again whole: it is not there or not
        // whole, an entry did not read back, it has its parts' fill, or the new part would take it past the cap.
        at = g_tc.file_bytes;
        whole = g_tc.rewrite || !have_file || g_tc.parts >= kMaxParts || g_tc.file_bytes + made_bytes + 12 > g_max_bytes;
        if (whole) {
            out.reserve(g_tc.slots.size());
            for (const auto& [key, sl] : g_tc.slots) {
                if (!sl.bad) out.push_back({key, sl});
            }
            made.clear();
        } else if (made.empty()) {
            return;  // nothing new (a forced write at the exit after a part)
        }
    }
    if (!whole) {
        // In the order this start made them.
        std::sort(made.begin(), made.end(), [](const auto& x, const auto& y) { return x.second.seq < y.second.seq; });
        const auto t0 = std::chrono::steady_clock::now();
        if (!append_part(path, made, at)) {
            host_log("render: adding to the translation cache at %s failed; it is written again whole at the next save", path.c_str());
            std::lock_guard<std::mutex> lk(g_tc.mu);
            g_tc.dirty = true;
            g_tc.rewrite = true;
            return;
        }
        std::uint64_t off = at + 12 + made.size() * kIndexEntry, part = 0;
        {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            for (const auto& [key, sl] : made) {
                const auto it = g_tc.slots.find(key);
                if (it != g_tc.slots.end() && !it->second.bad && it->second.made == sl.made) {
                    it->second.off = off;
                    it->second.made.reset();
                }
                off += sl.size;
                part += sl.size;
            }
            g_tc.file_bytes = off;
            ++g_tc.parts;
        }
        host_log("render: translation cache saved: %zu translations and lifts added, %.1f MiB (the file %.1f MiB of %.0f, %u parts; written in %llu ms)",
                 made.size(), part / 1048576.0, off / 1048576.0, g_max_bytes / 1048576.0, g_tc.parts,
                 static_cast<unsigned long long>(us_since(t0) / 1000));
        return;
    }
    // What this run took or made, in the order it first did - the order the
    // next start takes them in, so that it reads the file front to back - and
    // then the rest as the file held them. Over the limits, the rest goes first.
    std::sort(out.begin(), out.end(), [](const Out& x, const Out& y) {
        if (x.slot.used != y.slot.used) return x.slot.used;
        return x.slot.used ? x.slot.seq < y.slot.seq : x.slot.off < y.slot.off;
    });
    std::size_t keep = 0, used = 0;
    std::uint64_t bytes = 0;
    while (keep < out.size() && keep < kMaxEntries && bytes + out[keep].slot.size <= g_max_bytes) {
        bytes += out[keep].slot.size;
        if (out[keep++].slot.used) ++used;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Writer head;
    head.u32(kMagic);
    head.u32(kVersion);
    head.str(gcn::kTranslatorStamp);
    head.str(gcn::kPrinterStamp);
    head.str(tess_gs_stamp());
    head.u32(kPartMagic);
    head.u32(static_cast<std::uint32_t>(keep));
    head.u32(static_cast<std::uint32_t>(used));
    for (std::size_t k = 0; k < keep; ++k) {
        head.u64(out[k].key.a);
        head.u64(out[k].key.b);
        head.u32(out[k].slot.raw);
        head.u32(out[k].slot.size);
        head.u32(out[k].slot.kind);
    }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    // A chunk at a time: written at once, its write-back held every other file
    // operation on a slow disk for as long - 1.5 s over NFS. What is in the
    // file now is read from it (only a write moves it, and this is the one).
    HostPacedFile f(path, path_tmp(path));
    bool ok = f.write(head.out.data(), head.out.size());
    std::vector<std::uint64_t> offs(keep);
    std::uint64_t off = head.out.size();
    std::vector<std::uint8_t> bytes_of;
    for (std::size_t k = 0; k < keep && ok; ++k) {
        const Slot& s = out[k].slot;
        offs[k] = off;
        off += s.size;
        if (s.made) {
            ok = f.write(s.made.get(), s.size);
            continue;
        }
        bytes_of.resize(s.size);
        {
            std::lock_guard<std::mutex> fl(g_tc.file_mu);
            ok = read_at_locked(s.off, bytes_of.data(), s.size);
        }
        ok = ok && f.write(bytes_of.data(), s.size);
    }
    // The open file is swapped for the new one, and the slots told where their
    // entries lie in it: what this run made is now read from it too. Windows
    // renames over no open file, so there it is closed for the rename.
    bool committed = false;
    {
        std::lock_guard<std::mutex> fl(g_tc.file_mu);
#if defined(_WIN32)
        if (ok) {
            if (g_tc.file) std::fclose(g_tc.file);
            committed = f.commit();
            g_tc.file = open_for_reads(path);  // the new file, or the old one when the rename failed
            if (!g_tc.file) {
                g_tc.reopen = path;
                host_log("render: the translation cache at %s could not be opened again after it was written; tried again at the next read",
                         path.c_str());
            }
        }
        const bool now = committed;  // open or not, the slots' places are the new file's
#else
        committed = ok && f.commit();
        std::FILE* now = committed ? open_for_reads(path) : nullptr;
        if (now) {
            if (g_tc.file) std::fclose(g_tc.file);
            g_tc.file = now;
        }
#endif
        if (now) {
            std::lock_guard<std::mutex> lk(g_tc.mu);
            for (std::size_t k = 0; k < keep; ++k) {
                const auto it = g_tc.slots.find(out[k].key);
                // (A slot replaced since - it did not read back and was made again - is not the one written.)
                if (it == g_tc.slots.end() || it->second.bad || it->second.made != out[k].slot.made) continue;
                it->second.off = offs[k];
                it->second.made.reset();
            }
            // What was left out of the file is gone from it: those this run made stay until a write has room.
            std::uint64_t gone = 0;
            for (std::size_t k = keep; k < out.size(); ++k) {
                const auto it = g_tc.slots.find(out[k].key);
                if (it == g_tc.slots.end() || it->second.made || it->second.bad) continue;
                gone += it->second.size;
                g_tc.slots.erase(it);
            }
            g_tc.bytes -= std::min(g_tc.bytes, gone);
            g_tc.saved_bytes -= std::min(g_tc.saved_bytes, gone);
            g_tc.file_bytes = off;
            g_tc.parts = 1;
            g_tc.rewrite = false;
            ++g_tc.file_gen;
        }
    }
    if (!committed) {
        host_log("render: saving the translation cache to %s failed", path.c_str());
        std::lock_guard<std::mutex> lk(g_tc.mu);
        g_tc.dirty = true;  // tried again at the next
        return;
    }
    host_log("render: translation cache saved whole: %zu translations and lifts, %.1f MiB (of %.0f), %.1f MiB of it new (written in %llu ms)%s", keep,
             bytes / 1048576.0, g_max_bytes / 1048576.0, fresh / 1048576.0, static_cast<unsigned long long>(us_since(t0) / 1000),
             keep < out.size() ? ", the oldest left out" : "");
}

void translation_cache_save_async(const std::string& path) {
    static std::atomic<bool> saving{false};
    if (!g_tc.on || path.empty()) return;
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        if (!save_due_locked(false)) return;
    }
    if (saving.exchange(true)) return;
    std::thread([path] {
        translation_cache_save(path, false);
        saving.store(false);
    }).detach();
}

void translation_cache_report() {
    if (hlsl_on()) {
        std::string reasons;
        {
            std::lock_guard<std::mutex> lk(g_hlsl.mu);
            for (const auto& [why, n] : g_hlsl.reasons) reasons += "; " + why + " x" + std::to_string(n);
        }
        std::string behind;
        if (hlsl_mode() == 2) {
            std::size_t waiting = 0;
            {
                std::lock_guard<std::mutex> lk(g_hlsl_behind.mu);
                waiting = g_hlsl_behind.waiting;
            }
            char b[400];
            std::snprintf(b, sizeof(b), "; %llu kept the lift for this start, their modules compiled on bb-hlsl for the next (%llu done in %.1f s - "
                                        "drawn %llu, manifests %llu, created %llu, later %llu; %llu moved up a lane; %.1f s held back by the start's "
                                        "compiles or the world - %llu of them failed, %zu waiting)",
                          static_cast<unsigned long long>(g_hlsl_behind.deferred.load()), static_cast<unsigned long long>(g_hlsl_behind.done.load()),
                          g_hlsl_behind.done_us.load() / 1e6, static_cast<unsigned long long>(g_hlsl_behind.lane_done[0].load()),
                          static_cast<unsigned long long>(g_hlsl_behind.lane_done[1].load()),
                          static_cast<unsigned long long>(g_hlsl_behind.lane_done[2].load()),
                          static_cast<unsigned long long>(g_hlsl_behind.lane_done[3].load()),
                          static_cast<unsigned long long>(g_hlsl_behind.promoted.load()), g_hlsl_behind.gated_ms.load() / 1e3,
                          static_cast<unsigned long long>(g_hlsl_behind.failed.load()), waiting);
            behind = b;
        }
        if (override_gen()) {
            char b[200];
            std::snprintf(b, sizeof(b), "; edited HLSL: %llu modules compiled and taken, %llu refused (%.1f s compiling)",
                          static_cast<unsigned long long>(g_hlsl_overrides.taken.load()),
                          static_cast<unsigned long long>(g_hlsl_overrides.refused.load()), g_hlsl_overrides.compile_us.load() / 1e6);
            behind += b;
        }
        // The pipelines a driver refused while they held DXC's modules, which
        // were built from the lifts' instead (hlsl_lift_of), by what was built.
        std::string refused;
        {
            std::lock_guard<std::mutex> lk(g_hlsl_lift_of.mu);
            for (const auto& [what, n] : g_hlsl_lift_of.refused) refused += (refused.empty() ? " (" : ", ") + what + " x" + std::to_string(n);
        }
        if (!refused.empty()) refused += ")";
        host_log("render: HLSL: %llu lifted stages took DXC's module (%llu compiled at this start in %.1f s of worker time, %llu from the "
                 "translation cache)%s; %llu kept the lifter's SPIR-V%s; the driver refused %llu pipelines holding DXC's modules%s: %llu built "
                 "from the lifts' own (%llu stages), %llu refused again; %llu stages of later pipelines took their lift's at once",
                 static_cast<unsigned long long>(g_hlsl.taken.load()), static_cast<unsigned long long>(g_hlsl.compiled.load()),
                 g_hlsl.compile_us.load() / 1e6, static_cast<unsigned long long>(g_hlsl.cached.load()), behind.c_str(),
                 static_cast<unsigned long long>(g_hlsl.kept.load()), reasons.c_str(),
                 static_cast<unsigned long long>(g_hlsl_lift_of.refusals.load()), refused.c_str(),
                 static_cast<unsigned long long>(g_hlsl_lift_of.rebuilt.load()), static_cast<unsigned long long>(g_hlsl_lift_of.stages.load()),
                 static_cast<unsigned long long>(g_hlsl_lift_of.refused_again.load()),
                 static_cast<unsigned long long>(g_hlsl_lift_of.lift_again.load()));
    }
    if (range_guards_mode() && g_range_guards.programs.load() + g_range_guards.plain.load())
        host_log("render: the local lights' programs: %llu lifts with %llu branches round what lies out of a light's range, %llu left as they were; %.0f ms",
                 static_cast<unsigned long long>(g_range_guards.programs.load()), static_cast<unsigned long long>(g_range_guards.guards.load()),
                 static_cast<unsigned long long>(g_range_guards.plain.load()), g_range_guards.us.load() / 1e3);
    for (const std::string& line : overrides_report()) host_log("%s", line.c_str());  // every edited shader and what became of it
    if (!g_tc_enabled) return;
    std::size_t entries = 0;
    std::uint64_t bytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_tc.mu);
        entries = g_tc.slots.size();
        bytes = g_tc.bytes;
    }
    host_log("render: translation cache: %llu translations taken from it (%.2f s), %llu translated (%.1f s); %llu lifts taken from it "
             "(%.2f s), %llu lifted (%.1f s); %.1f MiB read back; %llu kept for the next start (%.2f s compressing); %zu entries loaded at "
             "the start, %zu now (%.1f MiB); %llu did not read back, %llu translated before it was loaded",
             static_cast<unsigned long long>(g_tc.hits.load()), g_tc.hit_us.load() / 1e6, static_cast<unsigned long long>(g_tc.misses.load()),
             g_tc.miss_us.load() / 1e6, static_cast<unsigned long long>(g_tc.lift_hits.load()), g_tc.lift_hit_us.load() / 1e6,
             static_cast<unsigned long long>(g_tc.lift_misses.load()), g_tc.lift_miss_us.load() / 1e6, g_tc.raw_hit_bytes.load() / 1048576.0,
             static_cast<unsigned long long>(g_tc.stored.load()), g_tc.store_us.load() / 1e6, g_tc.loaded, entries, bytes / 1048576.0,
             static_cast<unsigned long long>(g_tc.bad.load()), static_cast<unsigned long long>(g_tc.early.load()));
}

std::string translation_cache_window() {
    const std::uint64_t hits = g_window_hits.exchange(0), hit_us = g_window_hit_us.exchange(0);
    const std::uint64_t misses = g_window_misses.exchange(0), miss_us = g_window_miss_us.exchange(0);
    const std::uint64_t lift_hits = g_window_lift_hits.exchange(0), lift_misses = g_window_lift_misses.exchange(0);
    if (!hits && !misses && !lift_hits && !lift_misses) return {};
    char buf[200];
    std::snprintf(buf, sizeof(buf), "translations %llu cached, %llu translated; lifts %llu cached, %llu lifted (%llu ms reading, %llu ms making)",
                  static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses), static_cast<unsigned long long>(lift_hits),
                  static_cast<unsigned long long>(lift_misses), static_cast<unsigned long long>(hit_us / 1000),
                  static_cast<unsigned long long>(miss_us / 1000));
    return buf;
}

const char* translator_fingerprint() {
    // Both stamps (gcn/stamp.h): what the translator and the HLSL printer make, not their sources' text.
    static const std::string both = std::string(gcn::kTranslatorStamp) + "+" + gcn::kPrinterStamp;
    return both.c_str();
}

void translation_cache_bounded(bool on) { t_bounded = on; }
std::uint64_t translation_cache_bounded_left_out() { return g_tc.bounded_left_out.load(std::memory_order_relaxed); }

bool translation_cache_cold() { return g_tc.ready.load(std::memory_order_acquire) && g_tc.on && g_tc.loaded == 0; }
std::uint64_t translation_cache_miss_count() {
    return g_tc.misses.load(std::memory_order_relaxed) + g_tc.lift_misses.load(std::memory_order_relaxed);
}

}  // namespace gpu
