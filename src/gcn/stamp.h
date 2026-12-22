// What the translator and the HLSL printer make, by name: the translation
// cache (host/translation_cache.cpp) keeps its entries by these stamps, and
// the shader caches beside it (shader-cache-build.txt) name them.
//
// - kTranslatorStamp: what gcn::translate and the lifts make, for any program
//   and options, as the cache's entries hold it (TranslateResult and
//   LiftResult, encoded). Its translations and lifts are kept under it.
// - kPrinterStamp: the HLSL gcn::emit_hlsl writes for a lift. DXC's modules are
//   keyed on the lift's own words, DXC's version and its arguments, so they are
//   kept under this one alone: a translator change that leaves a lift's words
//   as they were keeps its module.
//
// A change to what either makes moves its stamp; anything else - comments, a
// refactor, a deletion, the cache's own file - leaves both, and every player's
// caches with them. tests/translator_stamp_test.cpp is the check: it hashes
// every program of the game's shader bundles through translate, the lifts and
// the printer for two device profiles, and fails when a hash moved under the
// same stamp (tests/golden/translator_stamp.txt holds the hashes recorded
// with each stamp; BBHOST_STAMP_RECORD=1 records them).
#pragma once

namespace gcn {

inline constexpr const char* kTranslatorStamp = "t2026-12-22c";
inline constexpr const char* kPrinterStamp = "p2026-12-22b";

}  // namespace gcn
