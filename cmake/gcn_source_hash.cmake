# Writes OUT (gcn_source_hash.h): a SHA-256 over the translator's and the
# lifter's sources (src/gcn, every .cpp and .h but the HLSL printer's and those
# of the passes over a finished lift, by name and content) with their comments
# and spacing taken out - what the code is, not how it is written up. The
# translation cache keys the tessellation, geometry and export stages'
# translations and lifts by it beside the translator's stamp
# (host/translation_cache.cpp tess_gs_stamp): the stamp's
# golden check (tests/translator_stamp_test.cpp) runs no such stage, whose
# inputs come from a draw's state, so any change to the code moves theirs. A
# string literal holding two slashes or a block comment's marks would hide the
# rest of its line from this (the printer, which prints such strings, is left
# out: the golden check covers it). Rewritten only when the text changes.
file(GLOB sources ${SRC}/src/gcn/*.cpp ${SRC}/src/gcn/*.h)
list(FILTER sources EXCLUDE REGEX "/(hlsl|masked_writes|range_guards|spirv_read)\\.(cpp|h)$")
list(SORT sources)
set(all "")
foreach(f ${sources})
  file(READ ${f} text)
  string(REGEX REPLACE "/\\*([^*]|\\*+[^*/])*\\*+/" "" text "${text}")
  string(REGEX REPLACE "//[^\n]*" "" text "${text}")
  string(REGEX REPLACE "[ \t\r\n]+" "" text "${text}")
  string(SHA256 h "${text}")
  get_filename_component(n ${f} NAME)
  string(APPEND all "${n}:${h};")
endforeach()
string(SHA256 fp "${all}")
string(SUBSTRING "${fp}" 0 32 fp)
set(content "#pragma once\n#define BBHOST_GCN_SOURCE_HASH \"${fp}\"\n")
set(old "")
if(EXISTS ${OUT})
  file(READ ${OUT} old)
endif()
if(NOT old STREQUAL content)
  file(WRITE ${OUT} "${content}")
endif()
