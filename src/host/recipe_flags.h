#pragma once
// The flags a pipeline's record begins with in the pipeline manifest and in
// the shipped list (render.cpp, recipe_file). tools/pipeline_list.py makes the
// list from manifests with the same bits; its test reads them here and
// compares the two. Every one is a bit of its own: the list sets those that
// name a program beside those the game's records carry.
#include <cstdint>

namespace recipe_flags {

inline constexpr std::uint32_t kNoFallback = 1u << 0;   // a lean variant: no translation behind its lifts
inline constexpr std::uint32_t kLayoutOnly = 1u << 1;
inline constexpr std::uint32_t kVertexInput = 1u << 2;
inline constexpr std::uint32_t kRelink = 1u << 3;       // with its first draw's specialization
inline constexpr std::uint32_t kGxBlend = 1u << 4;      // its blend, depth-stencil and rasterizer
inline constexpr std::uint32_t kGxDepth = 1u << 5;      // state from the game's descriptions
inline constexpr std::uint32_t kGxRaster = 1u << 6;
inline constexpr std::uint32_t kRect = 1u << 7;
inline constexpr std::uint32_t kVsNamed = 1u << 8;      // a list's: the program by its name, word count
inline constexpr std::uint32_t kPsNamed = 1u << 9;      // and hash instead of its words
inline constexpr std::uint32_t kLsNamed = 1u << 10;
inline constexpr std::uint32_t kHsNamed = 1u << 11;
inline constexpr std::uint32_t kStorageLean = 1u << 12; // a storage lean variant (GfxPipeline::cb_storage)
inline constexpr std::uint32_t kSceneFull = 1u << 13;   // a list's: only while Colour precision has the lit scene in
inline constexpr std::uint32_t kSceneReduced = 1u << 14;  // that format (RGBA16F, R11G11B10F); neither: with either
inline constexpr std::uint32_t kCompute = 1u << 30;     // a compute record: its program named with kVsNamed

}  // namespace recipe_flags
