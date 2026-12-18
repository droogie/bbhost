#include "host/shader_compile.h"

#include "bbhost_version.h"
#include "core/config.h"
#include "hle/fs.h"
#include "host/gpu.h"
#include "host/nativeplus.h"
#include "host/options.h"
#include "host/translation_cache.h"
#include "log.h"
#include "translator_fingerprint.h"

#include <SDL3/SDL.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

std::vector<std::string> g_args;  // the arguments the setup window's child is started with
std::string g_exe_name;          // this executable's file name (argv[0]'s)
std::string g_run;               // the child's: the run id it was started with (--compile-shaders=<id>), for its record

// The pretend compile (BBHOST_TEST_COMPILE) and what the self-test expects of it.
constexpr std::uint64_t kPretendStages = 12, kPretendFailed = 1, kPretendHlsl = 10, kPretendKept = 1, kPretendPipelines = 3;
constexpr const char* kPretendFailure = "pretend failure x1";
constexpr const char* kPretendLift = "pretend lift x1";

std::string data_dir(const std::string& data) {
    return (data.empty() ? config_default_data_dir() : data) + "/bbhost";
}

std::uint64_t size_of(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return ec ? 0 : static_cast<std::uint64_t>(n);
}

std::string hex(const std::uint8_t* p, std::size_t n) {
    std::string s;
    char b[3];
    for (std::size_t i = 0; i < n; ++i) {
        std::snprintf(b, sizeof(b), "%02x", p[i]);
        s += b;
    }
    return s;
}

}  // namespace

bool shader_compile_take_flag(int& argc, char** argv) {
    bool found = false;
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--compile-shaders") == 0) {
            found = true;
            continue;
        }
        if (std::strncmp(argv[i], "--compile-shaders=", 18) == 0) {
            found = true;
            const std::string id = argv[i] + 18;
            if (!id.empty() && id.size() <= 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos) g_run = id;
            continue;
        }
        // --compile-bindless=0|1 (the setup window's second pass, ShaderCompileJob): this child's descriptor mode,
        // in its own environment only - the game the window starts never sees it.
        if (std::strncmp(argv[i], "--compile-bindless=", 19) == 0) {
            const char* v = argv[i][19] == '0' ? "0" : "1";
#if defined(_WIN32)
            _putenv_s("BBHOST_BINDLESS", v);
#else
            setenv("BBHOST_BINDLESS", v, 1);
#endif
            continue;
        }
        argv[out++] = argv[i];
    }
    if (found) {
        argc = out;
        argv[argc] = nullptr;
    }
    return found;
}

void shader_compile_set_args(int argc, char** argv) {
    g_args.clear();
    if (argc > 0 && argv[0]) g_exe_name = fs::path(argv[0]).filename().string();
    for (int i = 1; i < argc; ++i) {
        // The setup window's own switches: the child says for itself.
        if (std::strcmp(argv[i], "--setup") == 0 || std::strcmp(argv[i], "--no-setup") == 0) continue;
        g_args.emplace_back(argv[i]);
    }
}

// ---- The child ----------------------------------------------------------------

int shader_compile_session() {
    const char* root = hle_fs_data_root();
    const std::string dir = std::string(root && *root ? root : ".") + "/bbhost";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string log_path = dir + "/shader-compile.log";
    // The log to its own file: stdout is the setup window's.
#if defined(_WIN32)
    std::freopen(log_path.c_str(), "w", stderr);
#else
    if (const int fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644); fd >= 0) {
        ::dup2(fd, 2);
        ::close(fd);
    }
#endif
    // BBHOST_TEST_COMPILE (bbhost --compile-selftest): a pretend compile, no
    // GPU - its lines, its record and its last line as a compile has them,
    // in a moment. "lost": its stdout lost after the device line, as when a
    // console took it over; "nonl": the last line without its newline;
    // "quiet": nothing at all, not even a record.
    const char* te = std::getenv("BBHOST_TEST_COMPILE");
    const std::string test = te && *te && std::strcmp(te, "0") != 0 ? te : "";
    if (test == "quiet") std::_Exit(0);
    host_log("compile-shaders: bbhost %s, every shader into the caches in %s", BBHOST_VERSION, dir.c_str());
    if (!test.empty()) host_log("compile-shaders: a pretend compile (BBHOST_TEST_COMPILE=%s), no GPU", test.c_str());
    const auto say = [](const std::string& line) {
        std::fputs(("compile-shaders: " + line + "\n").c_str(), stdout);
        std::fflush(stdout);
    };
    std::string device = "pretend device";
    if (test.empty()) {
        host_gpu_set_compile_session(true);
        say("phase starting the GPU");
        if (!host_gpu_init(nullptr, 0, false)) {
            say("error no Vulkan device could be started (see " + log_path + ")");
            std::fflush(stderr);
            std::_Exit(3);
        }
        device = host_gpu_device_identity();
    }
    say("device " + device);
    if (test == "lost") {
#if defined(_WIN32)
        std::freopen("NUL", "w", stdout);
#else
        std::freopen("/dev/null", "w", stdout);
#endif
    }
    // "cancel" on stdin ends it early: what has not begun is dropped, what
    // has is written. Stdin closing does not (a run from a script with no
    // input goes to its end; the setup window sends "cancel" when it closes).
    static std::atomic<bool> cancelled{false};
    std::thread([] {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.rfind("cancel", 0) == 0) {
                cancelled.store(true);
                host_gpu_compile_cancel();
                return;
            }
        }
    }).detach();
    const auto t0 = std::chrono::steady_clock::now();
    const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    say("phase compiling");
    HostShaderCompileProgress p;
    const auto progress = [&](std::uint64_t taken, std::uint64_t kept) {
        char b[240];
        std::snprintf(b, sizeof(b), "progress %llu %llu %llu %llu %llu %.1f %llu %llu", static_cast<unsigned long long>(p.done),
                      static_cast<unsigned long long>(p.total), static_cast<unsigned long long>(p.failed),
                      static_cast<unsigned long long>(taken), static_cast<unsigned long long>(kept), seconds(),
                      static_cast<unsigned long long>(p.recipes_done), static_cast<unsigned long long>(p.recipes_total));
        say(b);
    };
    std::uint64_t taken = 0, compiled = 0, kept = 0;
    std::string hlsl_reasons;
    if (test.empty()) {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            p = host_gpu_compile_progress();
            std::string reasons;
            gpu::hlsl_counts(taken, compiled, kept, reasons);
            progress(taken, kept);
            if (p.finished && (p.listed || cancelled.load())) break;
        }
        say("phase writing the caches");
        host_gpu_save_pipeline_cache_at_exit();
        gpu::hlsl_counts(taken, compiled, kept, hlsl_reasons);
    } else {
        p.total = kPretendStages;
        p.recipes_total = kPretendPipelines;
        while (p.done < p.total && !cancelled.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            ++p.done;
            progress(p.done * kPretendHlsl / kPretendStages, 0);
        }
        p.failed = kPretendFailed;
        p.recipes_done = kPretendPipelines;
        p.reasons = std::string(kPretendFailure) + "\n";
        p.listed = p.finished = true;
        say("phase writing the caches");
        taken = kPretendHlsl;
        compiled = kPretendHlsl - 1;
        kept = kPretendKept;
        hlsl_reasons = std::string(kPretendLift) + "\n";
    }
    const bool hlsl = gpu::hlsl_on();
    // One answer for the record, the last line and the exit code, whenever
    // a "cancel" comes in.
    const bool was_cancelled = cancelled.load();
    // The record the setup window reads (shader_cache_state), and takes the
    // result from when the lines below do not reach it: before them, with
    // the run id it started this child with.
    {
        std::ofstream out(dir + "/shader-compile.txt", std::ios::trunc);
        const std::time_t now = std::time(nullptr);
        char when[64];
        std::strftime(when, sizeof(when), "%Y-%m-%d %H:%M", std::localtime(&now));
        out << "result " << (was_cancelled ? "cancelled" : "done") << "\n";
        if (!g_run.empty()) out << "run " << g_run << "\n";
        out << "when " << when << "\n"
            << "bbhost " << BBHOST_VERSION << "\n"
            << "translator " << BBHOST_TRANSLATOR_FINGERPRINT << "\n"
            << "device " << device << "\n"
            << "shaders " << (hlsl ? "HLSL" : "Lifted") << "\n"
            << "stages " << p.done << " of " << p.total << ", " << p.failed << " failed\n"
            << "hlsl " << taken << " with DXC's module (" << compiled << " compiled now), " << kept << " kept the lift\n"
            << "pipelines " << p.recipes_done << " of " << p.recipes_total << " from earlier sessions and the shipped list\n"
            << "seconds " << static_cast<long long>(seconds()) << "\n";
        std::istringstream r1(p.reasons), r2(hlsl_reasons);
        for (std::string l; std::getline(r1, l);) out << "failed " << l << "\n";
        for (std::string l; std::getline(r2, l);) out << "lift " << l << "\n";
    }
    {
        std::istringstream r1(p.reasons), r2(hlsl_reasons);
        for (std::string l; std::getline(r1, l);) say("reason " + l);
        for (std::string l; std::getline(r2, l);) say("reason the lift kept: " + l);
    }
    char b[240];
    std::snprintf(b, sizeof(b), "%s %llu %llu %llu %llu %llu %.1f %llu %llu", was_cancelled ? "cancelled" : "done",
                  static_cast<unsigned long long>(p.done), static_cast<unsigned long long>(p.total), static_cast<unsigned long long>(p.failed),
                  static_cast<unsigned long long>(taken), static_cast<unsigned long long>(kept), seconds(),
                  static_cast<unsigned long long>(p.recipes_done), static_cast<unsigned long long>(p.recipes_total));
    if (test == "nonl") std::fputs((std::string("compile-shaders: ") + b).c_str(), stdout);
    else say(b);
    host_log("compile-shaders: %s", b);
    // Not fflush(nullptr): the stdin reader holds stdin's lock in getline.
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(was_cancelled ? 1 : 0);
}

// ---- The setup window's side ------------------------------------------------------

namespace {
// The setup window's GPU list is the first Vulkan instance of a start through
// it, made before gpu.cpp's layer rules (Overlays, video.obs_capture) are
// decided, so every implicit layer the PC has installed loaded into it - and
// OBS's graphics-hook64.dll stayed in the process after the instance went,
// into the game (a device loss on Kyo's Radeon 8060S, 2026-12-18, OBS not
// running). The list keeps them all out: the loader's own switch (Vulkan
// loader 1.3.234+) and the manifests' switches, put back as they were once
// the instance is made, so the game's instance is decided as before.
class NoImplicitLayers {
public:
    NoImplicitLayers() {
        for (std::size_t i = 0; i < kVars; ++i) {
            const char* v = std::getenv(kNames[i][0]);
            had_[i] = v != nullptr;
            if (v) old_[i] = v;
            set(kNames[i][0], kNames[i][1]);
        }
    }
    ~NoImplicitLayers() {
        for (std::size_t i = 0; i < kVars; ++i) set(kNames[i][0], had_[i] ? old_[i].c_str() : nullptr);
    }
    NoImplicitLayers(const NoImplicitLayers&) = delete;
    NoImplicitLayers& operator=(const NoImplicitLayers&) = delete;

private:
    static constexpr std::size_t kVars = 6;
    static constexpr const char* kNames[kVars][2] = {
        {"VK_LOADER_LAYERS_DISABLE", "~implicit~"},
        {"DISABLE_VULKAN_OBS_CAPTURE", "1"},
        {"DISABLE_RTSS_LAYER", "1"},
        {"DISABLE_VK_LAYER_reshade_1", "1"},
        {"DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1"},
        {"DISABLE_VK_LAYER_VALVE_steam_fossilize_1", "1"},
    };
    static void set(const char* name, const char* value) {
#if defined(_WIN32)
        _putenv_s(name, value ? value : "");
#else
        if (value) setenv(name, value, 1);
        else unsetenv(name);
#endif
    }
    bool had_[kVars] = {};
    std::string old_[kVars];
};
}  // namespace

std::vector<std::string> shader_vulkan_devices() {
    std::vector<std::string> out;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "bbhost launcher", 1, nullptr, 0, VK_API_VERSION_1_1};
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    {
        const NoImplicitLayers no_layers;
        if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) return out;
    }
    std::uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    if (n) vkEnumeratePhysicalDevices(inst, &n, devs.data());
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        char b[64];
        std::snprintf(b, sizeof(b), "%04x:%04x ", p.vendorID, p.deviceID);
        out.push_back(b + hex(p.pipelineCacheUUID, VK_UUID_SIZE) + " " + p.deviceName);
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

ShaderCacheState shader_cache_state(const std::string& data, const std::vector<std::string>& devices) {
    ShaderCacheState s;
    s.dir = data_dir(data);
    const fs::path d(s.dir);
    {
        std::ifstream in(d / "shader-cache-build.txt");
        std::getline(in, s.cache_translator);
    }
    s.translation_bytes = size_of(d / "translation-cache.bin");
    s.pipeline_bytes = size_of(d / "vulkan-pipeline-cache.bin");
    s.stage_manifest_bytes = size_of(d / "stage-manifest.bin");
    s.pipeline_manifest_bytes = size_of(d / "pipeline-manifest.bin");
    s.have_caches = s.translation_bytes > 0 || s.pipeline_bytes > 0;
    s.translator_current = s.cache_translator == BBHOST_TRANSLATOR_FINGERPRINT;
    // The pipeline cache's header: length, version, vendor, device, UUID.
    {
        std::ifstream in(d / "vulkan-pipeline-cache.bin", std::ios::binary);
        std::uint8_t h[32] = {};
        if (in.read(reinterpret_cast<char*>(h), sizeof(h))) {
            std::uint32_t vendor, dev;
            std::memcpy(&vendor, h + 8, 4);
            std::memcpy(&dev, h + 12, 4);
            char b[32];
            std::snprintf(b, sizeof(b), "%04x:%04x ", vendor, dev);
            s.cache_device = b + hex(h + 16, 16);
        }
    }
    if (!s.cache_device.empty() && !devices.empty()) {
        s.device_current = 0;
        for (const std::string& dv : devices) {
            if (dv.compare(0, s.cache_device.size(), s.cache_device) == 0) s.device_current = 1;
        }
    }
    {
        std::ifstream in(d / "shader-compile.txt");
        for (std::string l; std::getline(in, l);) s.last.push_back(l);
    }
    return s;
}

void* host_start_again(const char* flag, bool pipe_stdio, std::string& error, const char* extra) {
    // This executable again, by its own path.
    std::string name = g_exe_name;
#if defined(_WIN32)
    if (name.empty()) name = "bbhost.exe";
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".exe") != 0) name += ".exe";
#else
    if (name.empty()) name = "bbhost";
#endif
    const std::string exe = config_exe_dir() + "/" + name;
    std::vector<std::string> args{exe, flag};
    if (extra && *extra) args.push_back(extra);
    args.insert(args.end(), g_args.begin(), g_args.end());
    std::vector<const char*> argv;
    for (const std::string& a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);
    SDL_Process* p = SDL_CreateProcess(argv.data(), pipe_stdio);
    if (!p) error = "could not start " + exe + ": " + SDL_GetError();
    return p;
}

ShaderCompileJob::~ShaderCompileJob() {
    cancel();
    if (thread_.joinable()) thread_.join();  // the child writes what it has done first
    if (proc_) SDL_DestroyProcess(static_cast<SDL_Process*>(proc_));
}

bool ShaderCompileJob::start(const std::string& data, std::string& error) {
    if (running()) return true;
    if (thread_.joinable()) thread_.join();
    if (proc_) {
        SDL_DestroyProcess(static_cast<SDL_Process*>(proc_));
        proc_ = nullptr;
    }
    // This run's id, which the child writes in its record.
    {
        std::random_device rd;
        const std::uint64_t clock = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        const std::uint64_t r = ((static_cast<std::uint64_t>(rd()) << 32) ^ rd()) ^ (clock * 0x9e3779b97f4a7c15ull);
        char id[17];
        std::snprintf(id, sizeof(id), "%016llx", static_cast<unsigned long long>(r));
        run_ = id;
    }
    record_ = data_dir(data) + "/shader-compile.txt";
    // Both descriptor modes (render: bindless by default, a set per draw under Native+ HDR - gpu: bindless_wanted):
    // their translations and pipelines differ, and a player who turns HDR on later starts in the other. The mode
    // these settings play in first, so a cancel after it leaves the one they play compiled.
    passes_.clear();
    label_.clear();
    cancel_asked_ = false;
    if (const char* e = std::getenv("BBHOST_BINDLESS"); e && (e[0] == '0' || e[0] == '1')) {
        passes_.push_back("");
    } else {
        const bool hdr = nativeplus::wanted();
        passes_.push_back(hdr ? "--compile-bindless=0" : "--compile-bindless=1");
        passes_.push_back(hdr ? "--compile-bindless=1" : "--compile-bindless=0");
        label_ = "1 of 2: ";
    }
    auto* p = static_cast<SDL_Process*>(host_start_again(("--compile-shaders=" + run_).c_str(), true, error, passes_[0].c_str()));
    if (!p) {
        std::lock_guard<std::mutex> lk(mu_);
        v_ = View{};
        v_.failed_to_run = true;
        v_.error = error;
        return false;
    }
    proc_ = p;
    {
        std::lock_guard<std::mutex> lk(mu_);
        v_ = View{};
        v_.running = true;
        v_.phase = "starting";
    }
    host_log("setup: compile-shaders started (run %s)", run_.c_str());
    thread_ = std::thread([this] { reader(); });
    return true;
}

void ShaderCompileJob::cancel() {
    if (!running()) return;
    std::lock_guard<std::mutex> plk(mu_);
    if (!proc_) return;
    SDL_IOStream* in = SDL_GetProcessInput(static_cast<SDL_Process*>(proc_));
    if (in) {
        static const char kCancel[] = "cancel\n";
        SDL_WriteIO(in, kCancel, sizeof(kCancel) - 1);
        SDL_FlushIO(in);
    }
    v_.phase = "cancelling (writing what is done)";
    cancel_asked_ = true;
}

bool ShaderCompileJob::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    return v_.running;
}

ShaderCompileJob::View ShaderCompileJob::view() const {
    std::lock_guard<std::mutex> lk(mu_);
    return v_;
}

namespace {

// The child's stdout and process, as shader_compile_read reads them.
struct SdlCompileStream final : ShaderCompileStream {
    SDL_Process* proc = nullptr;
    SDL_IOStream* out = nullptr;
    std::string read_error, wait_error;  // SDL's words for a failed read, a failed wait
    std::size_t read(char* p, std::size_t n, Status& st) override {
        if (!out) {
            st = kEnd;
            return 0;
        }
        const std::size_t got = SDL_ReadIO(out, p, n);
        if (got == 0) {
            const SDL_IOStatus s = SDL_GetIOStatus(out);
            st = s == SDL_IO_STATUS_NOT_READY ? kNotReady : s == SDL_IO_STATUS_EOF ? kEnd : kError;
            if (st == kError) read_error = SDL_GetError();
        }
        return got;
    }
    bool exited(int& code) override {
        if (SDL_WaitProcess(proc, false, &code)) return true;
        // Still running clears SDL's error; a wait that failed sets it, and
        // then nothing more can be known of the child.
        const char* e = SDL_GetError();
        if (!e || !*e) return false;
        wait_error = e;
        code = -1;
        return true;
    }
    void pause() override { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
};

}  // namespace

void ShaderCompileJob::reader() {
    for (std::size_t k = 0; k < passes_.size(); ++k) {
        const bool more = k + 1 < passes_.size();
        read_one(more);
        if (!more) break;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!v_.running || cancel_asked_) {  // cancelled, failed or ended early: no second pass
                if (v_.running) {
                    v_.running = false;
                    v_.cancelled = true;
                    v_.phase = "cancelled";
                }
                break;
            }
        }
        std::string err;
        auto* p = static_cast<SDL_Process*>(host_start_again(("--compile-shaders=" + run_).c_str(), true, err, passes_[k + 1].c_str()));
        std::lock_guard<std::mutex> lk(mu_);
        if (!p) {
            host_log("setup: compile-shaders: the second pass (the other descriptor mode) could not start: %s", err.c_str());
            v_.running = false;
            v_.finished = true;  // the first pass's caches are written: the mode these settings play in
            break;
        }
        SDL_DestroyProcess(static_cast<SDL_Process*>(proc_));
        proc_ = p;
        label_ = "2 of 2 (for HDR): ";
        if (passes_[k + 1] == "--compile-bindless=1") label_ = "2 of 2 (without HDR): ";
        v_.phase = label_ + "starting";
        host_log("setup: compile-shaders: the second pass, %s", passes_[k + 1].c_str());
    }
}

void ShaderCompileJob::read_one(bool more) {
    SdlCompileStream s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        s.proc = static_cast<SDL_Process*>(proc_);
    }
    s.out = SDL_GetProcessOutput(s.proc);
    const int code = shader_compile_read(
        s,
        [this](const std::string& line) {
            std::lock_guard<std::mutex> lk(mu_);
            const std::string was = v_.phase;
            shader_compile_take_line(v_, line);
            if (!label_.empty() && v_.phase != was && v_.phase.rfind(label_, 0) != 0) v_.phase = label_ + v_.phase;
        },
        [&s](ShaderCompileStream::Status st) {
            host_log("setup: compile-shaders: the child's output %s while it runs%s%s; read on until it exits",
                     st == ShaderCompileStream::kEnd ? "ended" : "could not be read", s.read_error.empty() ? "" : ": ",
                     s.read_error.c_str());
        });
    host_log("setup: compile-shaders ended (exit %d)%s%s", code, s.wait_error.empty() ? "" : "; its wait failed: ",
             s.wait_error.c_str());
    // Without its last line, its record: written before it, read only then.
    bool need_record = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        need_record = !v_.finished && !v_.cancelled && v_.error.empty();
    }
    std::vector<std::string> record;
    if (need_record) {
        std::ifstream in(record_);
        for (std::string l; std::getline(in, l);) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            record.push_back(l);
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    const bool from_record = shader_compile_finish(v_, code, record, run_);
    // A clean end with a pass to follow: still running for the window, which shows the second pass next.
    if (more && v_.finished && !v_.cancelled && v_.error.empty() && !v_.failed_to_run) {
        v_.running = true;
        v_.finished = false;
    }
    if (from_record)
        host_log("setup: compile-shaders: its last line did not reach this window; the result (%s) is its record's: %s, run %s",
                 v_.finished ? "done" : "cancelled", record_.c_str(), run_.c_str());
    else if (need_record && (code == 0 || code == 1))
        host_log("setup: compile-shaders: no last line, and %s holds no record of run %s", record_.c_str(), run_.c_str());
}

// ---- The self-test -------------------------------------------------------------------

std::string shader_compile_selftest_dir(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--compile-selftest") == 0 && i + 1 < argc) return argv[i + 1];
        if (std::strncmp(argv[i], "--compile-selftest=", 19) == 0) return argv[i] + 19;
    }
    return {};
}

int shader_compile_selftest(const std::string& dir_arg) {
    std::error_code ec;
    const fs::path dir = fs::absolute(fs::path(dir_arg), ec);
    const fs::path app0 = dir / "app0", data = dir / "data", cfg = dir / "cfg";
    fs::create_directories(app0 / "dvdroot_ps4", ec);
    fs::create_directories(data, ec);
    fs::create_directories(cfg, ec);
    // Only there to be found: a pretend compile reads no game.
    { std::ofstream eboot(dir / "eboot.bin", std::ios::binary | std::ios::app); }
    const std::string toml = (dir / "bbhost.toml").generic_string();
    {
        std::ofstream t(toml, std::ios::trunc);
        // No server of anyone's: a compile goes nowhere, and its configuration names none.
        t << "[paths]\napp0 = \"" << app0.generic_string() << "\"\neboot = \"" << (dir / "eboot.bin").generic_string()
          << "\"\ndata = \"" << data.generic_string() << "\"\n\n[online]\nhost = \"127.0.0.1\"\n\n[debug]\ntooling = true\n";
    }
    std::ofstream report(dir / "selftest.txt", std::ios::trunc);
    const auto say = [&report](const std::string& s) {
        std::printf("%s\n", s.c_str());
        std::fflush(stdout);
        report << s << "\n";
        report.flush();
    };
    // The children's environment: SDL's copy of this process's, which they
    // are started with. Their own configuration folder, never the player's.
    SDL_Environment* env = SDL_GetEnvironment();
    SDL_SetEnvironmentVariable(env, "BBHOST_CONFIG_DIR", cfg.generic_string().c_str(), true);
    g_args = {"--config", toml};
    const std::vector<std::string> reasons{kPretendFailure, std::string("the lift kept: ") + kPretendLift};
    struct Round {
        const char* mode;
        const char* what;
        bool finished, from_record;
        const char* error;
    };
    static const Round kRounds[] = {
        {"1", "its lines arrive", true, false, ""},
        {"nonl", "its last line has no newline", true, false, ""},
        {"lost", "its stdout is lost after the device line", true, true, ""},
        {"quiet", "it says nothing and writes no record (the last round's is there)", false, false, "the compile ended early (exit 0)"},
    };
    int failures = 0;
    for (const Round& r : kRounds) {
        SDL_SetEnvironmentVariable(env, "BBHOST_TEST_COMPILE", r.mode, true);
        ShaderCompileJob job;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        const bool started = job.start(data.generic_string(), err);
        while (started && job.running() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60))
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const ShaderCompileView v = job.view();
        char got[320];
        std::snprintf(got, sizeof(got), "%s%s, %llu of %llu, %llu failed, %llu HLSL, %llu kept the lift, pipelines %llu of %llu, %zu reasons%s%s",
                      v.finished ? "done" : v.cancelled ? "cancelled" : "not done", v.from_record ? " (its record's)" : "",
                      static_cast<unsigned long long>(v.done), static_cast<unsigned long long>(v.total),
                      static_cast<unsigned long long>(v.failed), static_cast<unsigned long long>(v.hlsl),
                      static_cast<unsigned long long>(v.lift), static_cast<unsigned long long>(v.recipes_done),
                      static_cast<unsigned long long>(v.recipes_total), v.reasons.size(), v.error.empty() ? "" : "; ", v.error.c_str());
        std::string wrong;
        if (!started) wrong = "not started: " + err;
        else if (v.running) wrong = "still running after 60 s";
        else if (v.finished != r.finished || v.from_record != r.from_record || v.error != r.error) wrong = "a different end";
        else if (r.finished && (v.done != kPretendStages || v.total != kPretendStages || v.failed != kPretendFailed ||
                                v.hlsl != kPretendHlsl || v.lift != kPretendKept || v.recipes_done != kPretendPipelines ||
                                v.recipes_total != kPretendPipelines || v.reasons != reasons))
            wrong = "other counts or reasons";
        say(std::string(wrong.empty() ? "ok   " : "FAIL ") + r.mode + ": " + r.what + " -> " + got + (wrong.empty() ? "" : " (" + wrong + ")"));
        if (!wrong.empty()) ++failures;
    }
    say(failures ? "compile selftest: " + std::to_string(failures) + " of 4 rounds failed" : "compile selftest: ok");
    return failures ? 1 : 0;
}
