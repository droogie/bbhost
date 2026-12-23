#include "core/settings_file.h"

#include <atomic>
#include <cerrno>
#include <filesystem>
#include <system_error>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

// A name no other save has, of this process or another's (the setup window
// open beside a running game).
std::string temporary_beside(const std::string& path) {
    static std::atomic<unsigned> n{0};
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(::getpid());
#endif
    return path + "." + std::to_string(pid) + "-" + std::to_string(n.fetch_add(1)) + ".tmp";
}

// The file a link names, through any links after it.
std::string follow_links(const std::string& path) {
    fs::path p = path;
    std::error_code ec;
    for (int hops = 0; hops < 40 && fs::is_symlink(fs::symlink_status(p, ec)); ++hops) {
        const fs::path to = fs::read_symlink(p, ec);
        if (ec) return path;
        p = to.is_absolute() ? to : p.parent_path() / to;
    }
    return p.string();
}

}  // namespace

HostSettingsFile::HostSettingsFile(const std::string& path, bool text) : path_(follow_links(path)) {
    const char* mode = text ? "w" : "wb";
    std::error_code ec;
    const fs::file_status old = fs::status(path_, ec);
    if (fs::exists(old) && !fs::is_regular_file(old)) {  // --write-config /dev/stdout
        f_ = std::fopen(path_.c_str(), mode);
        return;
    }
    tmp_ = temporary_beside(path_);
    f_ = std::fopen(tmp_.c_str(), mode);
    if (!f_) {
        const bool refused = errno == EACCES || errno == EPERM;
        tmp_.clear();
        if (refused) f_ = std::fopen(path_.c_str(), mode);
        return;
    }
#if !defined(_WIN32)  // there it is the read-only flag alone, which refuses the rename as it did the write
    // Before anything is in it: one of these files holds a sign-in's token.
    if (fs::is_regular_file(old)) fs::permissions(tmp_, old.permissions(), ec);
#endif
}

HostSettingsFile::~HostSettingsFile() {
    if (!f_) return;
    std::fclose(f_);
    std::error_code ec;
    if (!tmp_.empty()) fs::remove(tmp_, ec);
}

bool HostSettingsFile::write(const std::string& s) {
    return f_ && std::fwrite(s.data(), 1, s.size(), f_) == s.size();
}

bool HostSettingsFile::commit() {
    if (!f_) return false;
    // The stream remembers a write that failed; the close writes the rest.
    bool ok = std::ferror(f_) == 0;
    ok = std::fclose(f_) == 0 && ok;
    f_ = nullptr;
    if (tmp_.empty()) return ok;
    std::error_code ec;
    if (ok) fs::rename(tmp_, path_, ec);
    if (ok && !ec) return true;
    fs::remove(tmp_, ec);
    return false;
}
