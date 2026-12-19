// host/pe_loader.h on Windows, where it can be run without a Linux machine:
// AMD's amd_fidelityfx_loader_vk.dll (from the folder given) mapped, linked
// and initialized through it, its FidelityFX API found, and a device-less
// version query answered; then a DLL outside the allowed names refused, and
// a file that is not a PE refused. The Windows build has no stand-in thread
// block (Windows' own is in GS), so AMD's upscaler DLL, which has TLS, is
// refused here by design: the loader DLL then finds no provider.
//
//   clang++ -std=c++20 -DBBHOST_PE_LOADER_TEST -I src -I third_party/fidelityfx -I <vulkan include>
//           tests/pe_loader_test.cpp src/host/pe_loader.cpp -o pe_loader_test.exe
//   pe_loader_test <folder with AMD's DLLs> <scratch folder>
#include "host/pe_loader.h"

#include "ffx_api.h"
#include "ffx_upscale.h"

#include <cstdio>
#include <fstream>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
using PeQuery = PE_ABI ffxReturnCode_t (*)(ffxContext*, ffxQueryDescHeader*);
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: pe_loader_test <folder with AMD's DLLs> <scratch folder>\n");
        return 2;
    }
    // A file that is not a PE, under an allowed name, in a folder of its own.
    {
        const std::string scratch = argv[2];
        std::ofstream(scratch + "/not_a_dll.dll", std::ios::binary) << std::string("MZ") + std::string(126, 'x');
        pe::set_root(scratch);
        pe::allow("not_a_dll.dll");
        std::string error;
        check(pe::load("not_a_dll.dll", &error) == nullptr, ("a file that is not a PE refused: " + error).c_str());
    }
    pe::set_root(argv[1]);
    pe::allow("amd_fidelityfx_loader_vk.dll");
    pe::allow("amd_fidelityfx_upscaler_vk.dll");
    std::string error;
    check(pe::load("dxcompiler.dll", &error) == nullptr, ("a DLL outside the allowed names refused: " + error).c_str());
    pe::Module* m = pe::load("amd_fidelityfx_loader_vk.dll", &error);
    check(m != nullptr, ("AMD's loader DLL loaded" + (m ? std::string() : ": " + error)).c_str());
    if (!m) return 1;
    check(pe::load("C:\\somewhere\\else\\AMD_FIDELITYFX_LOADER_VK.DLL", &error) == m, "the same module again, by any path or case");
    const char* names[] = {"ffxCreateContext", "ffxDestroyContext", "ffxConfigure", "ffxQuery", "ffxDispatch"};
    for (const char* n : names) check(pe::symbol(m, n) != nullptr, (std::string("export ") + n).c_str());
    auto query = reinterpret_cast<PeQuery>(pe::symbol(m, "ffxQuery"));
    uint64_t count = 0;
    ffxQueryDescGetVersions q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    q.outputCount = &count;
    ffxReturnCode_t rc = 99;
    const bool ran = pe::run([&] { rc = query(nullptr, &q.header); });
    check(ran, ("a version query ran to its end (" + (ran ? std::string("returned ") + std::to_string(rc) : pe::failure()) + ")").c_str());
    std::printf("     versions offered without a device: %llu\n", static_cast<unsigned long long>(count));
    check(!pe::failed(), "no fatal path reached");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
