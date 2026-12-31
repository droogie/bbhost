#pragma once
// A minimal loader for AMD's two signed FidelityFX Vulkan DLLs
// (amd_fidelityfx_loader_vk.dll and amd_fidelityfx_upscaler_vk.dll) inside
// bbhost on Linux x86-64, for FSR 4 without Wine: the DLLs' own code runs in
// bbhost's process and calls bbhost's Vulkan device. Loaded only on an AMD GPU
// with the DLLs beside bbhost (host/upscaler_ffx.cpp), and not at all with
// BBHOST_LINUX_FSR4=0 or [upscaler] linux_fsr4 = false. Run on a Steam Deck
// (RADV, December 2026); on other cards not yet.
//
// It is not a general Windows loader. What it does, and what it refuses:
//   - only the DLL names allowed (pe::allow), only from one folder (pe::set_root),
//     whatever path a DLL asks for: nothing else on the disk is ever mapped;
//   - the file is checked before anything is mapped (headers, sections,
//     relocations, imports and TLS inside the file and the image), mapped
//     read-write, relocated (DIR64 only), then each section read-only,
//     read-write or read-execute - never writable and executable at once;
//   - every import must be one this file implements (the list in pe_loader.cpp
//     is the DLLs' own import tables): one it does not know fails the load,
//     with the names in the log, rather than a stub that returns 0;
//   - no code is patched: the DLLs' reads of the thread block (gs:0x10, 0x30,
//     0x58) see a per-thread stand-in because each call into them sets the
//     thread's GS base to it and puts the caller's back after (bbhost's own
//     guest threads use GS, core/thunk.cpp);
//   - no code is generated: the Vulkan functions the DLLs ask for are
//     compiler-made Microsoft-ABI wrappers from a fixed list of names;
//   - the DLLs' fatal paths (a C++ exception, a failed security check,
//     terminate, abort, a pure virtual call) jump back to bbhost's call
//     (pe::run), which reports failure: FSR 4 goes off, the game goes on.
//
// On Windows the file builds for tests/pe_loader_test.cpp only (which loads
// AMD's loader DLL through it there): Windows' own thread block is in GS, so
// a DLL with TLS (the upscaler) is refused in that build.

#if defined(__x86_64__) && (defined(__linux__) || defined(BBHOST_PE_LOADER_TEST))
#define BBHOST_HAVE_PE_LOADER 1

#include <vulkan/vulkan.h>

#include <string>
#include <type_traits>

#define PE_ABI __attribute__((ms_abi))

namespace pe {

struct Module;

// The one folder DLLs are mapped from, and the file names allowed there
// (compared without case). A DLL's LoadLibrary of any other name gets NULL.
void set_root(const std::string& dir);
void allow(const char* file_name);

// Maps, links and initializes (DllMain) an allowed DLL from the root folder;
// the same Module on a second call. nullptr and *error on any failure.
Module* load(const char* file_name, std::string* error);
// An export by name, nullptr if none.
void* symbol(Module* m, const char* name);

// The Vulkan objects the DLLs' Vulkan calls go to: their imports from
// vulkan-1.dll and what their vkGetDeviceProcAddr returns are wrappers around
// these. `phys` is the GPU whose family and revision the adapter queries give.
// Before the first call that can reach Vulkan.
void set_vulkan(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkPhysicalDevice phys, PFN_vkGetDeviceProcAddr gdpa, VkDevice device);
// The Microsoft-ABI vkGetDeviceProcAddr to hand to the DLLs (a backend
// description's), typed as Vulkan's for the struct it goes into.
PFN_vkGetDeviceProcAddr device_proc_addr_for_dlls();

// Runs fn(user) - code that calls into the DLLs - with this thread set up
// for them. False when the DLLs reached a fatal path (failure() says which);
// after that every run returns false at once.
bool run(void (*fn)(void*), void* user);
template <class F>
bool run(F&& f) {
    using Fn = std::remove_reference_t<F>;
    return run([](void* p) { (*static_cast<Fn*>(p))(); }, static_cast<void*>(&f));
}
bool failed();
std::string failure();

}  // namespace pe

#endif
