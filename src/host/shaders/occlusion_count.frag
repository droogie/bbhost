#version 460
// The fragment stage of a counted draw (host/occlusion.cpp, "counted by
// fragments"): in place of the pixel shader of a draw that writes nothing - one
// of the game's occlusion culling proxies, a box drawn depth-tested with no
// colour, no depth write and no stencil - so that the samples that pass can be
// read as a pipeline-statistics query's fragment shader invocations, where a
// driver does not complete occlusion queries (AMD's own, while the desktop is
// composited: a window, an unfocused one, a headless run beside other windows).
//
// The depth test comes first (early_fragment_tests), so a fragment is shaded
// only when it passed; the store is there so that every such fragment is - a
// stage with no output and no side effect need not run at all. Where it goes
// is a word nothing reads (occlusion.cpp's State::pad), its device address the
// stage's specialization constants.
//
// Compiled offline (tools/build_shaders.sh) into occlusion_count_frag.spv.h.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(early_fragment_tests) in;

layout(constant_id = 0) const uint kSinkLow = 0u;
layout(constant_id = 1) const uint kSinkHigh = 0u;

layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer Sink { uint v; };

void main() { Sink(uvec2(kSinkLow, kSinkHigh)).v = 1u; }
