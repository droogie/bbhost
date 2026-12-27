// The game's message look-up, for a hook that answers it (key_prompts.cpp).
//
// MsgRepositoryImp::LookupEntry (0x136f340: repository, version, category,
// entry) finds the category's block - a message file as it lies on disc - and
// returns block + offsets[index]. The blocks come and go: menu.msgbnd is
// loaded twice in the title's first steps, and another language chosen there
// frees every block and loads them all again (0x1d53140; 0x136ea10, from the
// archive's destructor 0x180a350). So no address of the game's is kept here
// and none is written through: the hook returns a text of ours in place of
// the game's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>

namespace message_lookup {

template <class T>
T read(std::uint64_t va) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), sizeof(v));
    return v;
}

// What the look-up is about to return, by its own search; null where that
// finds nothing (and where a block's numbers make no sense: the game's search
// then has the answer).
inline const char16_t* text_of(std::uint64_t repo, std::uint32_t version, std::uint32_t category, std::uint32_t entry) {
    const std::uint64_t versions = read<std::uint64_t>(repo + 8);
    if (!versions) return nullptr;
    const std::uint64_t categories = read<std::uint64_t>(versions + std::uint64_t(version) * 8);
    if (!categories) return nullptr;
    const std::uint64_t block = read<std::uint64_t>(categories + std::uint64_t(category) * 8);
    if (!block) return nullptr;
    // Ranges of 16 bytes from +0x28: the first one's index, its first entry
    // and its last, in order.
    const std::uint32_t ranges = read<std::uint32_t>(block + 0x0c);
    if (!ranges || ranges > (1u << 20)) return nullptr;
    if (read<std::uint32_t>(block + 0x2c) > entry) return nullptr;
    std::uint32_t lo = 0, hi = ranges - 1;
    if (read<std::uint32_t>(block + std::uint64_t(hi) * 16 + 0x30) < entry) return nullptr;
    while (lo <= hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        const std::uint64_t range = block + std::uint64_t(mid) * 16;
        const std::uint32_t first = read<std::uint32_t>(range + 0x2c);
        if (read<std::uint32_t>(range + 0x30) < entry) {
            lo = mid + 1;
        } else if (first > entry) {
            if (!mid) return nullptr;
            hi = mid - 1;
        } else {
            const std::uint64_t offsets = read<std::uint64_t>(block + 0x18);
            if (!offsets) return nullptr;
            const std::uint32_t index = entry - first + read<std::uint32_t>(range + 0x28);
            const std::uint64_t text = read<std::uint64_t>(offsets + std::uint64_t(index) * 8);
            return text ? reinterpret_cast<const char16_t*>(static_cast<std::uintptr_t>(block + text)) : nullptr;
        }
    }
    return nullptr;
}

// The texts the game was given, each once. It holds on to the pointers it
// gets, so none is ever let go.
class Kept {
public:
    const char16_t* keep(const std::u16string& text, bool* fresh = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto [it, added] = texts_.insert(text);
        if (fresh) *fresh = added;
        return it->c_str();  // (a set's node stays where it is)
    }
    std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return texts_.size();
    }

private:
    mutable std::mutex mu_;
    std::unordered_set<std::u16string> texts_;
};

// The text to return in place of the game's; null: the game's own.
// `rewrite(text, out)` makes ours of a message that may hold a button - a
// button is a tag, and nearly no message has one - and says whether it did.
// `fresh`: whether ours is one the game was not given before.
template <class Rewrite>
const char16_t* answer(std::uint64_t repo, std::uint32_t version, std::uint32_t category, std::uint32_t entry, Kept& kept,
                       Rewrite&& rewrite, bool* fresh = nullptr) {
    const char16_t* const text = text_of(repo, version, category, entry);
    if (!text) return nullptr;
    const char16_t* c = text;
    while (*c && *c != u'<') ++c;
    if (!*c) return nullptr;
    std::u16string ours;
    return rewrite(text, ours) ? kept.keep(ours, fresh) : nullptr;
}

}  // namespace message_lookup
