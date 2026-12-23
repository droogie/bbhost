// Which file a plugin's name stands for, of the folders it may lie in (tests/plugin_files_test.cpp).
//
// The folders are read in their order - beside bbhost, the player's own, the data folder - and a later one's file takes
// the place of an earlier one's with the same name: a plugin somebody builds or changes themselves goes before the
// package's. One kind of copy must not: "Get the official plugins" puts the release's plugins into the player's folder,
// and after an update of bbhost they still went before the newer ones that came with it. An official copy, signed with
// the release key, stands back now when the one before it is newer.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace bbhost::plugin_files {

// "0.6.2" against "0.10": below 0 when a is the older, above 0 when it is the newer, 0 when they are the same. Number by
// number, one that is missing is 0 ("1.4" is "1.4.0"), and what follows a number up to the next dot is not looked at
// ("1.4.0-rc1"). No version at all is older than any.
inline int version_order(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return static_cast<int>(!a.empty()) - static_cast<int>(!b.empty());
    const auto next = [](std::string_view& s) {
        std::uint64_t n = 0;
        std::size_t i = 0;
        for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
            if (n < 1000000000000ull) n = n * 10 + static_cast<std::uint64_t>(s[i] - '0');
        }
        while (i < s.size() && s[i] != '.') ++i;
        s.remove_prefix(i < s.size() ? i + 1 : i);
        return n;
    };
    while (!a.empty() || !b.empty()) {
        const std::uint64_t x = next(a), y = next(b);
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

// Each name's file. `list(folder)`: the names of its plugin files. `official(path)`: signed with the release key, and
// whole. `version(path)`: what the plugin says of itself, "" when it says nothing or would not be loaded. `left(path,
// version, taken, its version)` is told of each official copy that stood back.
template <class List, class Official, class Version, class Left>
std::map<std::string, std::string> pick(const std::vector<std::string>& folders, List&& list, Official&& official,
                                        Version&& version, Left&& left) {
    std::map<std::string, std::string> files;
    for (const std::string& folder : folders) {
        for (const std::string& name : list(folder)) {
            const std::string path = folder + "/" + name;
            const auto [at, first] = files.try_emplace(name, path);
            if (first || at->second == path) continue;
            if (official(path)) {
                const std::string before = version(at->second), after = version(path);
                if (version_order(before, after) > 0) {
                    left(path, after, at->second, before);
                    continue;
                }
            }
            at->second = path;
        }
    }
    return files;
}

}  // namespace bbhost::plugin_files
