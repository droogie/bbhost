// host/plugin_files.h: which of a plugin's copies is loaded, and the order of two versions.
#include "host/plugin_files.h"

#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

using bbhost::plugin_files::pick;
using bbhost::plugin_files::version_order;

namespace {
int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAILED: %s\n", what);
}

struct File {
    bool official;
    const char* version;
};
using Folder = std::map<std::string, File>;

struct Pick {
    std::map<std::string, std::string> files;
    std::vector<std::string> left;
    int looked = 0;  // files opened for their version
};
Pick run(const std::vector<std::pair<std::string, Folder>>& folders) {
    Pick r;
    std::vector<std::string> names;
    std::map<std::string, File> all;
    std::map<std::string, std::vector<std::string>> in;
    for (const auto& [name, folder] : folders) {
        names.push_back(name);
        for (const auto& [file, f] : folder) {
            all[name + "/" + file] = f;
            in[name].push_back(file);
        }
    }
    r.files = pick(
        names, [&](const std::string& folder) { return in[folder]; }, [&](const std::string& path) { return all.at(path).official; },
        [&](const std::string& path) {
            ++r.looked;
            return std::string(all.at(path).version);
        },
        [&](const std::string& path, const std::string&, const std::string& taken, const std::string&) { r.left.push_back(path + " < " + taken); });
    return r;
}
}  // namespace

int main() {
    // Versions.
    check(version_order("0.6.2", "0.6.3") < 0 && version_order("0.6.3", "0.6.2") > 0, "0.6.2 is older than 0.6.3");
    check(version_order("0.9.0", "0.10.0") < 0, "0.9 is older than 0.10");
    check(version_order("0.3.26", "0.3.4") > 0, "0.3.26 is newer than 0.3.4");
    check(version_order("1.4", "1.4.0") == 0 && version_order("1.4.0.1", "1.4") > 0, "a missing number is 0");
    check(version_order("1.4.0-rc1", "1.4.0") == 0 && version_order("1.4.0-rc1", "1.4.1") < 0, "text behind a number is not looked at");
    check(version_order("", "0.0.0") < 0 && version_order("0", "") > 0 && version_order("", "") == 0, "no version is older than any");
    check(version_order("99999999999999999999999", "1") > 0, "a number too long for the machine is a large one");
    check(version_order("...", "0.0.0.0") == 0 && version_order("x", "0") == 0, "no number is 0");

    // A package alone: nothing is opened for it.
    Pick r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}, {"quake.so", {true, "0.3.26"}}}}, {"user", {}}, {"data", {}}});
    check(r.files.size() == 2 && r.files["lohit.so"] == "exe/lohit.so" && r.looked == 0 && r.left.empty(), "a package alone");

    // A fetched copy from before the update stands back; a fetched copy newer than the package, or the same, is taken.
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"user", {{"lohit.so", {true, "0.6.2"}}}}});
    check(r.files["lohit.so"] == "exe/lohit.so" && r.left == std::vector<std::string>{"user/lohit.so < exe/lohit.so"}, "the package's newer one");
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"user", {{"lohit.so", {true, "0.7.0"}}}}});
    check(r.files["lohit.so"] == "user/lohit.so" && r.left.empty(), "the fetched newer one");
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"user", {{"lohit.so", {true, "0.6.3"}}}}});
    check(r.files["lohit.so"] == "user/lohit.so" && r.left.empty(), "two of the same version: the later folder's");

    // A test build's plugins are not signed: the fetched older one stands back all the same.
    r = run({{"exe", {{"lohit.so", {false, "0.6.3"}}}}, {"user", {{"lohit.so", {true, "0.6.2"}}}}});
    check(r.files["lohit.so"] == "exe/lohit.so" && r.left.size() == 1, "a test build's newer one");

    // Somebody's own build goes before the package's, whatever its version.
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"data", {{"lohit.so", {false, "0.1.0"}}}}});
    check(r.files["lohit.so"] == "data/lohit.so" && r.left.empty() && r.looked == 0, "a player's own build");
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"user", {{"lohit.so", {true, "0.6.2"}}}}, {"data", {{"lohit.so", {false, ""}}}}});
    check(r.files["lohit.so"] == "data/lohit.so", "a player's own build after a fetched one");
    // ... and a fetched copy in a later folder still goes before it unless it is older, as a later folder's file does.
    r = run({{"exe", {}}, {"user", {{"lohit.so", {false, "0.1.0"}}}}, {"data", {{"lohit.so", {true, "0.6.2"}}}}});
    check(r.files["lohit.so"] == "data/lohit.so", "a later folder's official one, newer than an own build");

    // A copy that would not be loaded (its version is ""): never a reason to leave the other out.
    r = run({{"exe", {{"lohit.so", {false, ""}}}}, {"user", {{"lohit.so", {true, "0.6.2"}}}}});
    check(r.files["lohit.so"] == "user/lohit.so" && r.left.empty(), "a package's copy that would be refused");

    // One folder named twice (the data folder beside bbhost): its file is taken once, unopened.
    r = run({{"exe", {{"lohit.so", {true, "0.6.3"}}}}, {"exe", {{"lohit.so", {true, "0.6.3"}}}}});
    check(r.files["lohit.so"] == "exe/lohit.so" && r.looked == 0, "one folder twice");

    std::printf("plugin_files_test: %s\n", g_failed ? "failed" : "ok");
    return g_failed ? 1 : 0;
}
