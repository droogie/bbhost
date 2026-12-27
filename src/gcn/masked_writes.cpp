// Masked register writes whose old value nobody reads: see masked_writes.h.
//
// For every value of a function, Where = the conditions that hold whenever
// something needs it. One sweep from the function's end to its start finds
// them: every use of a value stands behind the value, so all of them are seen
// first. A value needs its operands where it is needed itself; a select needs
// its first side where its condition holds as well and its second where it does
// not; a store, a branch or an operation that other lanes look into needs its
// operands wherever it runs. What several uses have in common is left.
//
// A select's readers are asked one by one: one that knows the condition is given
// its side, and once all of them do the select is gone. So with a phi, whose
// readers may know the way they came by. Those that do not know keep it, and it
// is needed for them alone.
//
// What a loop's phi brings to the next round is needed where the phi is, whose
// readers stand behind it: the sweep starts from nobody, and is made again with
// what it has found until that is all (what is needed only grows).
//
// Then, wherever a value is needed at all, each of its operands has the bits it
// had: by induction over what runs, since an operand is needed there too, and
// what was given for a select is the side it had there. Elsewhere it may have
// others, and nothing looks at them.
//
// One thing looks everywhere: a load reads by its address in a lane that throws
// the word away, too. There the address needs a value, but not the one it had
// (Need::exact); where nothing else reads the old value of the register it is
// made of, that is a 0: the front of the buffer.
#include "gcn/masked_writes.h"

#include "gcn/spirv_read.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace gcn {
namespace {

using Id = std::uint32_t;
using Word = std::uint32_t;

constexpr int kSets = 6;     // of 64 conditions each
constexpr int kDeep = 16;    // how far a condition is taken apart
constexpr int kOpen = 1;     // how many joins that do not say which way are looked through for the one value they may have
constexpr int kRounds = 12;  // sweeps of a function before all its loops carry counts as needed

struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Conditions that hold: bit i of `yes`, condition i is true; of `no`, it is false.
struct Where {
    std::uint64_t yes[kSets] = {}, no[kSets] = {};
    static Where nowhere() {
        Where w;
        std::fill(w.yes, w.yes + kSets, ~0ull);
        std::fill(w.no, w.no + kSets, ~0ull);
        return w;
    }
    void and_also(const Where& o) {
        for (int i = 0; i < kSets; ++i) yes[i] |= o.yes[i], no[i] |= o.no[i];
    }
    void or_else(const Where& o) {
        for (int i = 0; i < kSets; ++i) yes[i] &= o.yes[i], no[i] &= o.no[i];
    }
    bool never() const {
        std::uint64_t both = 0;
        for (int i = 0; i < kSets; ++i) both |= yes[i] & no[i];
        return both != 0;
    }
    bool operator==(const Where&) const = default;
};

struct Ins {
    std::uint32_t at = 0;  // its first word
    std::uint16_t op = 0;
    std::uint16_t block = 0;
};

struct Block {
    Id label = 0;
    std::uint32_t end = 0;  // the terminator's instruction
    int header = -1;        // the block whose merge this is
    bool loop = false;      // a loop's header
    std::vector<int> from;  // the blocks that branch here
    int above = 0;          // the last block every way here passes
    Where holds;            // what holds wherever it runs
};

// What holds where a value matters, and where it has to be the one it was. The
// two differ for an address: a lane that throws the loaded value away reads all
// the same, so it needs one, but the buffer's first row does as well as whatever
// the register held there.
struct Need {
    Where where, exact;
    static Need none() { return {Where::nowhere(), Where::nowhere()}; }
    void and_also(const Where& o) { where.and_also(o), exact.and_also(o); }
    void or_else(const Need& o) { where.or_else(o.where), exact.or_else(o.exact); }
};

struct Reader {
    std::uint32_t at;  // the word that names the value
    int block;         // where it is read
    int next;
    Need need;
};

class Pass {
public:
    explicit Pass(const std::vector<Word>& m) : w(m) {}

    MaskedWrites run() {
        MaskedWrites r;
        try {
            globals();
            for (std::size_t i = first_function; i < w.size();) i = function(i, r);
            if (!dropped.empty() || now != w) write(r);
        } catch (const Refused& e) {
            r = {};
            r.why = e.what();
        }
        return r;
    }

private:
    const std::vector<Word>& w;
    std::size_t first_function = 0;
    Id bound = 0, t_bool = 0;
    std::vector<std::int8_t> constant;           // a mask of the module's: its value, -1 where that is the pipeline's; -2: no such thing
    std::unordered_map<Id, Id> undefined, null;  // type -> its undefined value, its 0
    std::unordered_map<Id, Word> storage;        // a pointer's type -> what it points into
    std::unordered_map<Id, bool> negative;       // constants
    std::vector<Word> new_globals;

    std::vector<Word> now;                    // the module as it will be, but for what is gone
    std::vector<Id> instead;                  // a value that is gone -> one that may stand for it where nothing looks, 0
    std::vector<std::uint32_t> dropped;       // the first words of what is gone, function by function in no order

    // Of the function being read.
    std::vector<Ins> ins;
    std::vector<Block> blocks;
    std::vector<int> def;         // value -> its instruction
    std::vector<int> block_of;    // label -> its block
    std::vector<Id> same;         // condition -> the first one that is the same comparison
    std::vector<std::int16_t> bit;  // condition (same[]) -> its bit, -1
    std::vector<std::pair<int, Id>> often;  // the conditions that have one
    std::uint64_t both[kSets], either[kSets];  // of the bits, those of an And and of an Or,
    std::uint32_t made_at[kSets * 64];         // and the first words of these
    std::vector<Need> need;       // instruction -> where its value is needed
    std::vector<Reader> readers;  // of the selects and phis
    std::vector<int> last;        // instruction -> the last of its readers, -1

    void globals() {
        if (w.size() < 5 || w[0] != 0x07230203u) throw Refused("not a SPIR-V module");
        bound = w[3];
        constant.assign(bound, -2);
        std::size_t i = 5;
        for (; i < w.size() && (w[i] & 0xffff) != spv::OpFunction; i += w[i] >> 16) {
            const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            if (!n || i + n > w.size()) throw Refused("a malformed instruction");
            if (op == spv::OpTypeBool) t_bool = w[i + 1];
            else if (op == spv::OpUndef) undefined.emplace(w[i + 1], w[i + 2]);
            else if (op == spv::OpConstantNull) null.emplace(w[i + 1], w[i + 2]);
            else if (op == spv::OpTypePointer) storage[w[i + 1]] = w[i + 2];
            else if (op == spv::OpConstant && n == 4 && w[i + 3] >> 31) negative[w[i + 2]] = true;
            if (n > 2 && w[i + 1] == t_bool && spv::makes_value(op) && w[i + 2] < bound) constant[w[i + 2]] = op == spv::OpConstantTrue ? 1 : op == spv::OpConstantFalse ? 0 : -1;
        }
        first_function = i;
        now = w;
        instead.assign(bound, 0);
        def.assign(bound, -1);
        block_of.assign(bound, -1);
        same.resize(bound);
        for (Id v = 0; v < bound; ++v) same[v] = v;
        bit.assign(bound, -1);
    }

    std::uint32_t words_of(const Ins& in) const { return w[in.at] >> 16; }
    Id type_of(const Ins& in) const { return w[in.at + 1]; }
    Id id_of(const Ins& in) const { return w[in.at + 2]; }
    const Ins* def_of(Id v) const { return v < def.size() && def[v] >= 0 ? &ins[static_cast<std::size_t>(def[v])] : nullptr; }
    Id same_as(Id v) const { return v < same.size() ? same[v] : v; }
    int bit_of(Id c) const { return c < bit.size() ? bit[same[c]] : -1; }

    // ---- conditions ------------------------------------------------------------------

    // The parts of a condition: visit(part, whether it is the negation of it).
    // `held`: only parts that are known once the condition is `value`.
    template <class F>
    void parts(Id c, bool value, bool held, int deep, F&& visit) const {
        visit(c, value);
        const Ins* d = def_of(c);
        if (!d || deep <= 0) return;
        if (d->op == spv::OpLogicalNot) {
            parts(w[d->at + 3], !value, held, deep - 1, visit);
        } else if ((d->op == spv::OpLogicalAnd && (value || !held)) || (d->op == spv::OpLogicalOr && (!value || !held))) {
            parts(w[d->at + 3], value, held, deep - 1, visit);
            parts(w[d->at + 4], value, held, deep - 1, visit);
        }
    }
    // Whether that was news.
    bool mark(Where& to, Id c, bool value) const {
        bool news = false;
        parts(c, value, true, kDeep, [&](Id p, bool v) {
            const int b = bit_of(p);
            if (b < 0) return;
            std::uint64_t& set = (v ? to.yes : to.no)[b / 64];
            news = news || !(set >> (b % 64) & 1);
            set |= 1ull << (b % 64);
        });
        return news;
    }
    void hold(Where& to, Id c, bool value) const {
        mark(to, c, value);
        // Both are not, but this one is: the other is not.
        for (bool again = true; again;) {
            again = false;
            for (int i = 0; i < kSets; ++i) {
                for (std::uint64_t open = (to.yes[i] & either[i]) | (to.no[i] & both[i]); open; open &= open - 1) {
                    const std::uint32_t at = made_at[i * 64 + std::countr_zero(open)];
                    const bool one = (w[at] & 0xffff) == spv::OpLogicalOr;  // what one of them alone makes it
                    const int x = value_where(w[at + 3], to), y = value_where(w[at + 4], to);
                    if (x == !one && y != one) again = mark(to, w[at + 4], one) || again;
                    else if (y == !one && x != one) again = mark(to, w[at + 3], one) || again;
                }
            }
        }
    }
    // -1: not known there.
    int value_where(Id c, const Where& at, int deep = kDeep) const {
        if (c < constant.size() && constant[c] >= 0) return constant[c];
        const int b = bit_of(c);
        if (b >= 0) {
            if (at.yes[b / 64] >> (b % 64) & 1) return 1;
            if (at.no[b / 64] >> (b % 64) & 1) return 0;
        }
        const Ins* d = def_of(c);
        if (!d || deep <= 0) return -1;
        if (d->op == spv::OpLogicalNot) {
            const int v = value_where(w[d->at + 3], at, deep - 1);
            return v < 0 ? -1 : !v;
        }
        if (d->op == spv::OpLogicalAnd || d->op == spv::OpLogicalOr) {
            const int decides = d->op == spv::OpLogicalOr, x = value_where(w[d->at + 3], at, deep - 1);
            if (x == decides) return decides;
            const int y = value_where(w[d->at + 4], at, deep - 1);
            if (y == decides) return decides;
            return x < 0 || y < 0 ? -1 : !decides;
        }
        return -1;
    }

    // One bit for every condition that is asked for more than once, and for one of
    // two others: what it says of them is asked for with theirs.
    void number_conditions() {
        struct Key {
            Word op, a, b;
            bool operator==(const Key& o) const { return op == o.op && a == o.a && b == o.b; }
        };
        struct Hash {
            std::size_t operator()(const Key& k) const { return (k.a * 0x9e3779b97f4a7c15ull ^ k.b) * 0xff51afd7ed558ccdull ^ k.op; }
        };
        std::unordered_map<Key, Id, Hash> first;
        std::unordered_map<Id, int> asked;
        for (const Ins& in : ins) {
            const bool plain = in.op == spv::OpIsNan || in.op == spv::OpIsInf || (in.op >= spv::OpLogicalEqual && in.op <= spv::OpFUnordGreaterThanEqual && in.op != spv::OpSelect);
            if (plain && type_of(in) == t_bool) {
                const Word* o = &w[in.at];
                const Key k{in.op, same_as(o[3]), words_of(in) > 4 ? same_as(o[4]) : 0};
                same[id_of(in)] = first.emplace(k, id_of(in)).first->second;
            }
        }
        for (std::size_t k = ins.size(); k-- > 0;) {  // (from the end: whatever asks for a condition stands behind it)
            const Ins& in = ins[k];
            const Word* o = &w[in.at];
            if (in.op == spv::OpSelect) ++asked[same_as(o[3])];
            else if (in.op == spv::OpBranchConditional) ++asked[same_as(o[1])];
            else if ((in.op == spv::OpLogicalNot || in.op == spv::OpLogicalAnd || in.op == spv::OpLogicalOr) && asked.count(id_of(in)))
                for (std::uint32_t j = 3; j < words_of(in); ++j) ++asked[same_as(o[j])];
        }
        often.clear();
        for (const auto& [c, n] : asked) {
            const Ins* d = def_of(c);
            const bool of_two = d && (d->op == spv::OpLogicalAnd || d->op == spv::OpLogicalOr);
            if ((n > 1 || of_two) && !(c < constant.size() && constant[c] >= 0)) often.push_back({-n, c});
        }
        std::sort(often.begin(), often.end());
        if (often.size() > kSets * 64) often.resize(kSets * 64);
        for (std::size_t i = 0; i < often.size(); ++i) bit[often[i].second] = static_cast<std::int16_t>(i);
        std::fill(both, both + kSets, 0);
        std::fill(either, either + kSets, 0);
        for (const Ins& in : ins) {
            if (in.op != spv::OpLogicalAnd && in.op != spv::OpLogicalOr) continue;
            const int b = bit_of(id_of(in));
            if (b < 0) continue;
            (in.op == spv::OpLogicalAnd ? both : either)[b / 64] |= 1ull << (b % 64);
            made_at[b] = in.at;
        }
    }

    // ---- one function ------------------------------------------------------------------

    int block(Id label) const {
        if (label >= block_of.size() || block_of[label] < 0) throw Refused("a way to no block");
        return block_of[label];
    }

    // What holds on the way from block p to block b.
    Where on_the_way(int p, int b) const {
        Where r = blocks[p].holds;
        const Ins& t = ins[blocks[p].end];
        if (t.op == spv::OpBranchConditional && w[t.at + 2] != w[t.at + 3]) hold(r, w[t.at + 1], w[t.at + 2] == blocks[b].label);
        return r;
    }

    void read(std::size_t& i) {
        ins.clear();
        blocks.clear();
        for (;; i += w[i] >> 16) {
            if (i >= w.size() || !(w[i] >> 16) || i + (w[i] >> 16) > w.size()) throw Refused("a malformed instruction");
            const std::uint16_t op = static_cast<std::uint16_t>(w[i] & 0xffff);
            if (op == spv::OpFunctionEnd) break;
            const int at = static_cast<int>(ins.size());
            if (op == spv::OpLabel) {
                if (blocks.size() == 0xffff) throw Refused("too many blocks");
                block_of[w[i + 1]] = static_cast<int>(blocks.size());
                blocks.emplace_back();
                blocks.back().label = w[i + 1];
            }
            ins.push_back({static_cast<std::uint32_t>(i), op, static_cast<std::uint16_t>(blocks.empty() ? 0 : blocks.size() - 1)});
            if (spv::makes_value(op)) {
                if (w[i + 2] >= bound) throw Refused("an id past the bound");
                def[w[i + 2]] = at;
                same[w[i + 2]] = w[i + 2];
            }
            if (!blocks.empty()) blocks.back().end = static_cast<std::uint32_t>(at);
        }
        i += w[i] >> 16;
        for (int b = 0; b < static_cast<int>(blocks.size()); ++b) {
            const Ins& t = ins[blocks[b].end];
            const Word* o = &w[t.at];
            if (t.op == spv::OpBranch) {
                blocks[block(o[1])].from.push_back(b);
            } else if (t.op == spv::OpBranchConditional) {
                blocks[block(o[2])].from.push_back(b);
                if (o[3] != o[2]) blocks[block(o[3])].from.push_back(b);
            } else if (t.op == spv::OpSwitch) {
                throw Refused("a switch");
            }
            if (blocks[b].end > 0) {
                const Ins& m = ins[blocks[b].end - 1];
                if (m.op == spv::OpSelectionMerge || m.op == spv::OpLoopMerge) {
                    blocks[block(w[m.at + 1])].header = b;
                    blocks[b].loop = m.op == spv::OpLoopMerge;
                }
            }
        }
    }

    bool read_here(Id v, int b) const { return !def_of(v) || stands_over(def_of(v)->block, b); }
    // Whether what block `a` computes can be read in block `b`.
    bool stands_over(int a, int b) const {
        while (b > a) b = blocks[static_cast<std::size_t>(b)].above;
        return a == b;
    }
    void find_above() {
        for (int b = 1; b < static_cast<int>(blocks.size()); ++b) {
            int to = -1;
            for (int p : blocks[b].from) {
                if (p >= b && blocks[b].loop) continue;  // (its own rounds)
                if (p >= b) p = 0;                       // (one that stands behind it: nothing but the first is sure)
                if (to < 0) to = p;
                while (to != p) (to > p ? to : p) = blocks[static_cast<std::size_t>(std::max(to, p))].above;
            }
            blocks[b].above = std::max(to, 0);
        }
    }

    void ask(std::uint32_t at, Id v, const Need& n, int b) {
        now[at] = v;
        const int k = v < def.size() ? def[v] : -1;
        if (k < 0) return;
        need[static_cast<std::size_t>(k)].or_else(n);
        const std::uint16_t op = ins[static_cast<std::size_t>(k)].op;
        if (op != spv::OpSelect && op != spv::OpPhi) return;
        readers.push_back({at, b, last[static_cast<std::size_t>(k)], n});
        last[static_cast<std::size_t>(k)] = static_cast<int>(readers.size()) - 1;
    }

    bool is_mask(Id c) const { return def_of(c) ? type_of(*def_of(c)) == t_bool : c < constant.size() && constant[c] > -2; }

    // The one value `v` is wherever `where` holds, by the selects and phis it comes
    // from; itself where they do not say. `deep`: how many of them may be open.
    Id look(Id v, const Where& where, int deep) const {
        for (;;) {
            const Ins* d = def_of(v);
            if (!d) return v;
            const Word* o = &w[d->at];
            if (d->op == spv::OpSelect && is_mask(o[3])) {
                const int is = value_where(o[3], where);
                if (is >= 0) {
                    v = o[is ? 4 : 5];
                    continue;
                }
                if (!deep) return v;
                Where yes = where, no = where;
                hold(yes, o[3], true);
                hold(no, o[3], false);
                const Id a = look(o[4], yes, deep - 1);
                return a == look(o[5], no, deep - 1) ? a : v;
            }
            if (d->op != spv::OpPhi) return v;
            const Id one = one_way(*d, where, deep);
            return one ? one : v;
        }
    }
    // The one value that comes to a phi wherever `where` holds, 0.
    Id one_way(const Ins& in, const Where& where, int deep) const {
        const Word* o = &w[in.at];
        std::vector<std::pair<Id, Where>> ways;
        for (std::uint32_t j = 3; j + 1 < words_of(in); j += 2) {
            const int p = block(o[j + 1]);
            if (p >= in.block) return 0;
            Where both = on_the_way(p, in.block);
            both.and_also(where);
            if (!both.never()) ways.push_back({o[j], both});
        }
        const auto same_all = [&] { return std::all_of(ways.begin(), ways.end(), [&](const auto& x) { return x.first == ways[0].first; }); };
        if (ways.empty()) return 0;
        if (!same_all() && deep) {
            for (auto& [v, at] : ways) v = look(v, at, deep - 1);
        }
        return same_all() ? ways[0].first : 0;
    }

    // Gives every reader of the select or phi at instruction k its own of the
    // values that come together there. Those that have none keep it, and what they
    // need it for is left in `need`.
    template <class F>
    bool give_away(std::size_t k, F&& own) {
        std::vector<Id> to;
        bool all = true;
        for (int r = last[k]; r >= 0; r = readers[static_cast<std::size_t>(r)].next) {
            to.push_back(own(readers[static_cast<std::size_t>(r)]));
            all = all && to.back();
        }
        std::size_t n = 0;
        need[k] = Need::none();
        for (int r = last[k]; r >= 0;) {
            const Reader x = readers[static_cast<std::size_t>(r)];
            const Id v = to[n++];
            if (v) ask(x.at, v, x.need, x.block);
            else need[k].or_else(x.need);
            r = x.next;
        }
        if (all) dropped.push_back(ins[k].at);
        return all;
    }

    std::size_t function(std::size_t at, MaskedWrites& r) {
        std::size_t i = at;
        read(i);
        number_conditions();
        // Behind an if holds what held in front of it, whatever its arms did
        // (one that ends in a discard may go on as a helper pixel).
        for (int b = 0; b < static_cast<int>(blocks.size()); ++b) {
            Block& k = blocks[b];
            if (k.header >= 0) {
                if (k.header < b) k.holds = blocks[k.header].holds;
                continue;
            }
            bool first = true, unseen = false;
            for (const int p : k.from) {
                if (p >= b) {  // a loop's back edge: what held in front of the loop does in all of it
                    unseen = unseen || !k.loop;
                    continue;
                }
                const Where way_in = on_the_way(p, b);
                if (first) k.holds = way_in;
                else k.holds.or_else(way_in);
                first = false;
            }
            if (unseen) k.holds = {};
        }
        find_above();
        // What a loop carries from round to round is needed where the phi at its
        // head is, whose readers stand behind: first as if nobody needed it, then
        // as they were found to, until that is all. Only a condition from in front
        // of the loop is the same one in the next round.
        std::vector<std::size_t> carried;
        for (std::size_t k = 0; k < ins.size(); ++k) {
            if (ins[k].op == spv::OpPhi && blocks[ins[k].block].loop) carried.push_back(k);
        }
        std::vector<Need> asked(carried.size(), Need::none());
        const MaskedWrites before = r;
        const std::size_t gone_before = dropped.size();
        for (int round = 0;; ++round) {
            sweep(carried, asked, r);
            bool more = false;
            for (std::size_t c = 0; c < carried.size(); ++c) {
                Need n = need[carried[c]];
                keep_known_before(n, ins[carried[c]].block);
                if (round >= kRounds) n = {};
                more = more || !(n.where == asked[c].where && n.exact == asked[c].exact);
                asked[c] = n;
            }
            if (!more) break;
            r = before;
            dropped.resize(gone_before);
        }
        for (const auto& [n, c] : often) bit[c] = -1;  // (not the next function's)
        return i;
    }

    // Of what holds, the conditions made in front of this block.
    void keep_known_before(Need& n, int b) const {
        if (n.where.never()) return;
        for (std::size_t i = 0; i < kSets * 64; ++i) {
            const Ins* d = i < often.size() ? def_of(often[i].second) : nullptr;
            if (i < often.size() && (!d || d->block < b)) continue;
            for (Where* x : {&n.where, &n.exact}) {
                if (!x->never()) x->yes[i / 64] &= ~(1ull << (i % 64)), x->no[i / 64] &= ~(1ull << (i % 64));
            }
        }
    }

    void sweep(const std::vector<std::size_t>& carried, const std::vector<Need>& asked, MaskedWrites& r) {
        need.assign(ins.size(), Need::none());
        last.assign(ins.size(), -1);
        readers.clear();
        // Ahead of the sweep, a phi's values from further down.
        for (std::size_t c = 0; c < carried.size(); ++c) {
            const Ins& in = ins[carried[c]];
            if (asked[c].where.never()) continue;
            for (std::uint32_t j = 3; j + 1 < words_of(in); j += 2) {
                const int p = block(w[in.at + j + 1]);
                Need n = asked[c];
                n.and_also(on_the_way(p, in.block));
                ask(in.at + j, w[in.at + j], n, p);
            }
        }
        for (const Ins& in : ins) {
            if (in.op != spv::OpPhi || blocks[in.block].loop) continue;
            for (std::uint32_t j = 3; j + 1 < words_of(in); j += 2) {
                const int p = block(w[in.at + j + 1]);
                const Where way = on_the_way(p, in.block);
                if (p >= in.block) ask(in.at + j, w[in.at + j], {way, way}, p);
            }
        }
        for (std::size_t k = ins.size(); k-- > 0;) {
            const Ins in = ins[k];
            const Word* o = &w[in.at];
            const Where& here = blocks[in.block].holds;
            const auto all = [&](const Need& n) {
                if (!spv::each_read(o, [&](std::uint32_t j) { ask(in.at + j, o[j], n, in.block); })) throw Refused("operation " + std::to_string(in.op));
            };
            if (in.op == spv::OpAccessChain && bound_by_descriptor(type_of(in))) {
                all({here, need[k].exact});
                continue;
            }
            // (An address without a descriptor's bounds stays what it was in every lane.)
            if (spv::has_effect(in.op) || in.op == spv::OpAccessChain || in.op == spv::OpConvertUToPtr) {
                all({here, here});
                continue;
            }
            if (need[k].where.never()) {
                if (!spv::each_read(o, [](std::uint32_t) {})) throw Refused("operation " + std::to_string(in.op));
            } else if (spv::reads_other_lanes(in.op)) {
                all({here, here});
            } else if (in.op == spv::OpPhi) {
                phi(k, r);
            } else if (in.op == spv::OpSelect && is_mask(o[3])) {
                select(k, r);
            } else {
                Need n = need[k];
                if (!grows(in)) n.exact = n.where;
                all(n);
            }
        }
    }
    // Whether the value grows with each of its operands, as an index does that is
    // made of a row, a stride and a column: with a 0 for one of them it is in front
    // of what it was, never behind it.
    bool grows(const Ins& in) const {
        switch (in.op) {
        case spv::OpIAdd: case spv::OpIAddCarry: case spv::OpIMul: case spv::OpShiftLeftLogical:
            return !negative.count(w[in.at + 3]) && !negative.count(w[in.at + 4]);
        case spv::OpBitcast: case spv::OpCompositeExtract: return true;
        default: return false;
        }
    }
    bool bound_by_descriptor(Id pointer) const {
        const auto s = storage.find(pointer);
        return s != storage.end() && (s->second == spv::ScUniform || s->second == spv::ScStorageBuffer);
    }

    void select(std::size_t k, MaskedWrites& r) {
        const Ins in = ins[k];
        const Word* o = &w[in.at];
        const auto side = [&](const Reader& x) -> Id {
            const int is = value_where(o[3], x.need.where);
            if (is >= 0) return is ? o[4] : o[5];
            const Id v = look(id_of(in), x.need.where, kOpen);
            return v != id_of(in) && read_here(v, x.block) ? v : 0;
        };
        if (give_away(k, side)) {
            instead[id_of(in)] = o[4];
            ++r.selects;
            return;
        }
        ask(in.at + 3, o[3], {need[k].where, need[k].where}, in.block);
        for (std::uint32_t j = 4; j < 6; ++j) {
            Need n = need[k];
            hold(n.where, o[3], j == 4);
            hold(n.exact, o[3], j == 4);
            if (!n.exact.never() || !def_of(o[j])) ask(in.at + j, o[j], n, in.block);
            else now[in.at + j] = null_of(type_of(in)), ++r.zeros;
        }
    }

    void phi(std::size_t k, MaskedWrites& r) {
        const Ins in = ins[k];
        const Word* o = &w[in.at];
        const std::uint32_t n = words_of(in);
        if (blocks[in.block].loop) return;
        const auto way = [&](const Reader& x) -> Id {
            const Id v = one_way(in, x.need.where, kOpen);
            return v && read_here(v, x.block) ? v : 0;
        };
        if (give_away(k, way)) {
            instead[id_of(in)] = undefined_of(type_of(in));
            ++r.phis;
            return;
        }
        for (std::uint32_t j = 3; j + 1 < n; j += 2) {
            const int p = block(o[j + 1]);
            if (p >= in.block) continue;
            Need n = need[k];
            n.and_also(on_the_way(p, in.block));
            if (!n.exact.never() || !def_of(o[j])) {
                ask(in.at + j, o[j], n, p);
            } else if (!n.where.never()) {
                now[in.at + j] = null_of(type_of(in));
                ++r.zeros;
            } else {
                now[in.at + j] = undefined_of(type_of(in));
                ++r.ways;
            }
        }
    }

    Id undefined_of(Id type) { return global(undefined, spv::OpUndef, type); }
    Id null_of(Id type) { return global(null, spv::OpConstantNull, type); }
    Id global(std::unordered_map<Id, Id>& of, Word op, Id type) {
        const auto it = of.find(type);
        if (it != of.end()) return it->second;
        const Id id = bound++;
        instead.push_back(0);
        new_globals.insert(new_globals.end(), {3u << 16 | op, type, id});
        of.emplace(type, id);
        return id;
    }

    // ---- writing ---------------------------------------------------------------------------

    void write(MaskedWrites& r) {
        std::sort(dropped.begin(), dropped.end());
        std::vector<char> gone(bound, 0);
        for (const std::uint32_t at : dropped) gone[w[at + 2]] = 1;
        std::vector<Word>& out = r.spirv;
        out.reserve(w.size() + new_globals.size());
        out.assign(w.begin(), w.begin() + 5);
        out[3] = bound;
        std::size_t next = 0;
        for (std::size_t i = 5; i < w.size(); i += w[i] >> 16) {
            const std::uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
            if (i == first_function) out.insert(out.end(), new_globals.begin(), new_globals.end());
            if (i < first_function) {
                if ((op == spv::OpName || op == spv::OpDecorate) && gone[w[i + 1]]) continue;
            } else if (next < dropped.size() && dropped[next] == i) {
                ++next;
                continue;
            }
            const std::size_t to = out.size();
            out.insert(out.end(), now.begin() + static_cast<std::ptrdiff_t>(i), now.begin() + static_cast<std::ptrdiff_t>(i + n));
            if (i < first_function) continue;
            spv::each_read(&w[i], [&](std::uint32_t j) {
                r.reads += now[i + j] != w[i + j];
                while (gone[out[to + j]]) out[to + j] = instead[out[to + j]];  // (nothing looks at what still reads it)
            });
        }
    }
};

}  // namespace

MaskedWrites drop_masked_writes(const std::vector<std::uint32_t>& module) { return Pass(module).run(); }

}  // namespace gcn
