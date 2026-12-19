// The Tracy profiler's zones, in a profiling build only (CMake
// -DBBHOST_TRACY=<Tracy's source tree>, docs/performance.md "Tracy"): each
// busy thread's loop, its waits and spins apart from its work, the draws, and
// a frame mark at each flip. In any other build every macro is nothing.
//
//   BB_ZONE("name")   a zone to the end of the enclosing scope (one a scope)
//   BB_FRAME()        a frame ends (the flip)
//   BB_PLOT("name", v)
#pragma once

#if defined(BBHOST_TRACY)
#include <tracy/Tracy.hpp>
#define BB_ZONE(name) ZoneScopedN(name)
#define BB_FRAME() FrameMark
#define BB_PLOT(name, v) TracyPlot(name, static_cast<double>(v))
#else
#define BB_ZONE(name) ((void)0)
#define BB_FRAME() ((void)0)
#define BB_PLOT(name, v) ((void)0)
#endif
