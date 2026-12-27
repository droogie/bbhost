// host/chr_sets.h: the list of the world's characters is what the walk place by place and field by field gave, in a
// made-up memory with holes in it, and in few reads.
#include "host/chr_sets.h"

#include <cstdio>
#include <map>
#include <random>
#include <vector>

namespace {
int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAILED: %s\n", what);
}

// Memory in pages; a read that touches a page that isn't there brings nothing.
struct Memory {
    std::map<std::uint64_t, std::vector<std::uint8_t>> pages;
    std::uint64_t reads = 0;
    void put(std::uint64_t at, const void* from, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(from);
        for (std::size_t i = 0; i < n; ++i) {
            auto& p = pages[(at + i) >> 12];
            if (p.empty()) p.resize(4096);
            p[(at + i) & 4095] = b[i];
        }
    }
    template <class T>
    void put(std::uint64_t at, T v) { put(at, &v, sizeof(v)); }
    bool read(std::uint64_t at, void* out, std::size_t n) {
        ++reads;
        for (std::uint64_t p = at >> 12; n && p <= (at + n - 1) >> 12; ++p)
            if (!pages.count(p)) return false;
        auto* b = static_cast<std::uint8_t*>(out);
        for (std::size_t i = 0; i < n; ++i) b[i] = pages[(at + i) >> 12][(at + i) & 4095];
        return true;
    }
};

// As host/plugins.cpp read them before.
struct Before {
    Memory& m;
    template <class T>
    bool rd(std::uint64_t at, T* out) { return at && m.read(at, out, sizeof(T)); }
    std::uint64_t rp(std::uint64_t at) {
        std::uint64_t v = 0;
        return rd(at, &v) ? v : 0;
    }
    bool fill(std::uint64_t ins, std::uint64_t player_vtable, BbChr* c) {
        std::uint64_t vt = 0;
        if (!rd(ins, &vt) || !vt) return false;
        *c = BbChr{};
        c->ins = reinterpret_cast<void*>(static_cast<std::uintptr_t>(ins));
        rd(ins + 0x08, &c->handle);
        rd(ins + 0x78, &c->chr_type);
        rd(ins + 0x88, &c->team_type);
        c->npc_param = -1;
        if (vt != player_vtable) {
            const std::uint64_t ref = rp(ins + 0x3c8);
            std::int32_t id = -1;
            if (ref && rd(ref, &id)) c->npc_param = id;
        }
        const std::uint64_t modules = rp(ins + 0x3b0);
        const std::uint64_t data = modules ? rp(modules + 0x20) : 0;
        const std::uint64_t phys = modules ? rp(modules + 0x68) : 0;
        if (data) {
            rd(data + 0xf8, &c->hp);
            rd(data + 0xfc, &c->max_hp);
            std::uint16_t inl[8] = {};
            std::uint64_t len = 0, cap = 0;
            if (rd(data + 0x158, &inl) && rd(data + 0x168, &len) && rd(data + 0x170, &cap) && len && len <= 16) {
                std::uint16_t w[16] = {};
                bool ok = true;
                if (cap <= 7) std::memcpy(w, inl, sizeof(inl));
                else ok = m.read(rp(data + 0x158), w, len * 2);
                if (ok && w[0] == 'c') {
                    for (std::uint64_t i = 1; i < len && w[i] >= '0' && w[i] <= '9'; ++i) c->model = c->model * 10 + (w[i] - '0');
                }
            }
        }
        if (phys) rd(phys + 0x1e0, &c->pos);
        return true;
    }
    std::vector<std::uint64_t> each(std::uint64_t man) {
        std::vector<std::uint64_t> all;
        for (std::size_t i = 0; i < 0x3e; ++i) {
            const std::uint64_t set = rp(man + 0x850 + i * 8);
            std::uint32_t cap = 0;
            const std::uint64_t entries = set ? rp(set + 0x08) : 0;
            if (!entries || !rd(set, &cap) || cap > 4096) continue;
            for (std::uint32_t k = 0; k < cap; ++k)
                if (const std::uint64_t ins = rp(entries + k * 0x38)) all.push_back(ins);
        }
        return all;
    }
};

constexpr std::uint64_t kMan = 0x10000000, kPlayerVt = 0x5000000, kNpcVt = 0x5100000;

struct World {
    Memory m;
    std::vector<std::uint64_t> chrs;
};

World make(std::mt19937& gen, bool holes) {
    World w;
    const auto pick = [&](std::uint32_t n) { return static_cast<std::uint32_t>(gen() % n); };
    w.m.put(kMan + 0x850, std::vector<std::uint64_t>(0x3e).data(), 0x3e * 8);
    std::uint64_t next = 0x20000000;
    const auto room = [&](std::uint64_t n) {
        const std::uint64_t at = next;
        next += (n + 0xfff + 0x1000) & ~0xfffull;
        return at + pick(64) * 16;
    };
    const std::uint32_t n = 1 + pick(60);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint64_t ins = room(0x500 + 1024), modules = room(0x100 + 1024), data = room(0x400 + 1024), phys = room(0x300 + 1024),
                            ref = room(0x20 + 1024), name = room(0x40 + 1024);
        std::vector<std::uint8_t> body(0x500);
        for (auto& b : body) b = static_cast<std::uint8_t>(gen());
        w.m.put(ins, body.data(), body.size());
        w.m.put(ins, i == 0 ? kPlayerVt : pick(20) == 0 ? std::uint64_t{0} : kNpcVt);
        w.m.put(ins + 0x3b0, pick(12) == 0 ? std::uint64_t{0} : pick(12) == 0 ? std::uint64_t{0x7000} : modules);
        w.m.put(ins + 0x3c8, pick(8) == 0 ? std::uint64_t{0} : ref);
        w.m.put(modules, body.data(), 0x100);
        w.m.put(modules + 0x20, pick(10) == 0 ? std::uint64_t{0} : data);
        w.m.put(modules + 0x68, pick(10) == 0 ? std::uint64_t{0x9000} : phys);
        w.m.put(data, body.data(), 0x400);
        w.m.put(ref, static_cast<std::int32_t>(gen()));
        w.m.put(phys, body.data(), 0x300);
        // "c2560", in place or by a pointer; other texts and lengths too
        std::uint16_t t[16] = {'c', '2', '5', '6', '0'};
        for (int k = 1; k < 5; ++k) t[k] = static_cast<std::uint16_t>('0' + pick(10));
        if (pick(9) == 0) t[0] = 'o';
        if (pick(9) == 0) t[3] = 'x';
        const bool out = pick(3) == 0;
        const std::uint64_t len = pick(9) == 0 ? pick(20) : 5;
        if (out) w.m.put(name, t, 32), w.m.put(data + 0x158, pick(10) == 0 ? std::uint64_t{0xb000} : name);
        else w.m.put(data + 0x158, t, 16);
        w.m.put(data + 0x168, len);
        w.m.put(data + 0x170, std::uint64_t{out ? 15u : 7u});
        w.chrs.push_back(ins);
    }
    for (std::uint32_t s = 0; s < 0x3e; ++s) {
        if (pick(3) == 0) continue;
        const std::uint64_t set = room(0x18);
        const std::uint32_t places = pick(40) == 0 ? 5000 : pick(6) == 0 ? 0 : 1 + pick(400);
        const std::uint64_t at = room(places * 0x38ull + 1024);
        w.m.put(kMan + 0x850 + s * 8, set);
        w.m.put(set, places);
        w.m.put(set + 8, pick(25) == 0 ? std::uint64_t{0} : at);
        for (std::uint32_t k = 0; k < places; ++k) {
            w.m.put(at + k * 0x38ull, pick(30) == 0 ? w.chrs[pick(n)] : std::uint64_t{0});
            w.m.put(at + k * 0x38ull + 0x30, static_cast<std::uint64_t>(gen()));
        }
        if (holes && pick(4) == 0 && places) w.m.pages.erase((at + pick(places) * 0x38ull) >> 12);
    }
    return w;
}

bool same(const BbChr& a, const BbChr& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
}  // namespace

int main() {
    std::mt19937 gen(20261223);
    std::uint64_t before_reads = 0, now_reads = 0, lists = 0, chrs = 0, stopped = 0;
    for (int round = 0; round < 300; ++round) {
        World w = make(gen, round % 2 == 1);
        const auto read = [&](std::uint64_t at, void* out, std::size_t n) { return at && w.m.read(at, out, n); };
        Before old{w.m};
        w.m.reads = 0;
        const std::vector<std::uint64_t> was = old.each(kMan);
        std::vector<BbChr> was_list;
        for (const std::uint64_t ins : was) {
            BbChr c;
            if (old.fill(ins, kPlayerVt, &c)) was_list.push_back(c);
        }
        if (round % 2 == 0) before_reads += w.m.reads;
        w.m.reads = 0;
        std::vector<std::uint64_t> is;
        std::vector<BbChr> is_list;
        check(bbhost::chr_sets::each(kMan, read, [&](std::uint64_t ins) {
                  is.push_back(ins);
                  BbChr c;
                  if (bbhost::chr_sets::fill(ins, kPlayerVt, read, &c)) is_list.push_back(c);
                  return true;
              }),
              "not stopped");
        if (round % 2 == 0) now_reads += w.m.reads, ++lists, chrs += is.size();
        check(is == was, "the same characters in the same order");
        check(is_list.size() == was_list.size(), "as many of them read");
        for (std::size_t i = 0; i < is_list.size() && i < was_list.size(); ++i) check(same(is_list[i], was_list[i]), "the same fields");
        // Stopped at one: nothing after it, and it says so.
        if (!was.empty()) {
            const std::uint64_t want = was[gen() % was.size()];
            std::size_t told = 0;
            const bool all = bbhost::chr_sets::each(kMan, read, [&](std::uint64_t ins) { return ++told, ins != want; });
            check(!all && told >= 1 && was[told - 1] == want, "stopped at the one looked for");
            ++stopped;
        }
        check(bbhost::chr_sets::each(kMan, read, [&](std::uint64_t ins) { return ins != 0x1234; }), "one that isn't there is not found");
    }
    BbChr c;
    Memory none;
    const auto nothing = [&](std::uint64_t at, void* out, std::size_t n) { return none.read(at, out, n); };
    check(bbhost::chr_sets::each(kMan, nothing, [](std::uint64_t) { return false; }), "no world: nobody");
    check(bbhost::chr_sets::each(0, nothing, [](std::uint64_t) { return false; }), "no manager: nobody");
    check(!bbhost::chr_sets::fill(0x1000, kPlayerVt, nothing, &c) && !bbhost::chr_sets::fill(0, kPlayerVt, nothing, &c), "no character");
    // At most one read for the sets, two a set, and seven a character.
    check(now_reads <= lists * (1 + 2 * 0x3e) + chrs * 7, "few reads");
    check(before_reads > now_reads * 5, "a fifth of the reads or less");
    std::printf("chr_sets_test: %llu lists of %.0f characters: %.0f reads each before, %.0f now; %llu searches stopped; %s\n",
                static_cast<unsigned long long>(lists), static_cast<double>(chrs) / static_cast<double>(lists),
                static_cast<double>(before_reads) / static_cast<double>(lists), static_cast<double>(now_reads) / static_cast<double>(lists),
                static_cast<unsigned long long>(stopped), g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
