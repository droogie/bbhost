// The translation cache's files in <data root>/bbhost (host/translation_cache.h):
// one per descriptor mode (bindless or a set per draw: Bindless descriptors, host/draw_path.h).
//
// A translation, its lift and DXC's module differ between the two modes, and
// one file's cap (256 MiB) held one mode of a few places, not both: after Old
// Yharnam, Central Yharnam and the Nightmare of Mensis, bindless took about
// 230 MiB and a set per draw about 245 MiB, so a start in the other mode than
// the last one's found most of its stages gone and compiled ~3,200 DXC modules
// behind the game again, 2-3 minutes of two threads - and "Compile shaders
// now" compiled both modes into a file that kept neither whole. So each mode
// has its own file, and a start loads only its own: the memory a start holds
// for it is one mode's, as before (the Steam Deck's included). The set per
// draw's keeps the file's old name. The pipeline cache is the driver's and
// holds both.
#pragma once

namespace shader_cache_files {

constexpr const char* kTranslationSets = "translation-cache.bin";
constexpr const char* kTranslationBindless = "translation-cache-bindless.bin";
constexpr const char* translation(bool bindless) { return bindless ? kTranslationBindless : kTranslationSets; }

}  // namespace shader_cache_files
