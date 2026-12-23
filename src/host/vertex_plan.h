#pragma once
// What a vertex input plan's identity is made of, where a pipeline recorded in
// one run must find the stage a draw of another builds (render.cpp
// plan_vertex_input, pack_vertex_input, replan_recorded_vertex_input,
// vs_stage_key), and how a draw's elements become its bindings: pure
// functions, unit-tested without a GPU (tests/vertex_plan_test.cpp).
#include "gcn/translate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

namespace gpu {

// Vulkan vertex input: the unsigned format that holds a V# data format's raw
// components (packed formats as one dword), so the vertex shader converts them
// as the fetch shader did; UNDEFINED for unknown formats. One component a
// channel: an element pack_vertex_input packs arrives instead as an R16, R32
// or R32G32 UINT attribute (gcn::VertexElement::packed).
inline VkFormat vertex_format(std::uint32_t dfmt) {
    switch (dfmt) {
        case 1: return VK_FORMAT_R8_UINT;
        case 3: return VK_FORMAT_R8G8_UINT;
        case 10: return VK_FORMAT_R8G8B8A8_UINT;
        case 2: return VK_FORMAT_R16_UINT;
        case 5: return VK_FORMAT_R16G16_UINT;
        case 12: return VK_FORMAT_R16G16B16A16_UINT;
        case 4: return VK_FORMAT_R32_UINT;
        case 11: return VK_FORMAT_R32G32_UINT;
        case 13: return VK_FORMAT_R32G32B32_UINT;
        case 14: return VK_FORMAT_R32G32B32A32_UINT;
        case 6: case 7: case 8: case 9: return VK_FORMAT_R32_UINT;
        default: return VK_FORMAT_UNDEFINED;
    }
}
inline std::uint32_t vertex_format_bytes(std::uint32_t dfmt) {
    switch (dfmt) {
        case 1: return 1;
        case 2: case 3: return 2;
        case 11: case 12: return 8;
        case 13: return 12;
        case 14: return 16;
        default: return 4;
    }
}

// The word a vertex shader stage's key holds for an element (vs_stage_key):
// none where its formats come from the params (the descriptor there says how
// it arrives), else its word 3 - and, with `key_packing`, how it arrives in
// the bits word 3 leaves free (24 up), since a translation that takes it
// packed reads its attribute's dwords apart and one that takes it one
// component a channel does not. An unpacked element's word is its word 3
// alone, as before.
inline std::uint32_t vertex_stage_key_word(const gcn::VertexElement& el, bool formats_from_params, bool key_packing) {
    if (formats_from_params) return 0;
    return el.w3 | (key_packing ? el.packed << 24 : 0u);
}

// A plan's packed elements taken apart again, one component a channel, as a
// draw that does not pack plans them: each element's packing cleared and its
// attribute given vertex_format's format. True when one was packed.
inline bool unpack_vertex_attributes(std::vector<gcn::VertexElement>& elements, std::vector<VkVertexInputAttributeDescription>& attributes) {
    bool any = false;
    for (VkVertexInputAttributeDescription& a : attributes) {
        if (a.location >= elements.size()) continue;
        gcn::VertexElement& el = elements[a.location];
        if (!el.packed) continue;
        el.packed = 0;
        a.format = vertex_format((el.w3 >> 15) & 0xf);
        any = true;
    }
    return any;
}

// How a vertex record's bytes reach the GPU (by element: render.cpp's VertexInputPlan::served).
enum VertexServed : std::uint8_t {
    kServedUnknown,
    kServedHandle,    // a GX buffer's device-local copy, by handle (GX on Vulkan)
    kServedHeap,      // GX's upload heap, in place (stage 1c: the copy holds the bytes until the GPU is done)
    kServedVersion,   // a copy version (a renamed buffer's copy)
    kServedWindow,    // the draw's CPU-written window, copied as the draw records
    kServedMirror,    // the buffer shadow's device-local mirror
    kServedSnapshot,  // a snapshot of a ring the game rewrites, copied as the draw records
    kServedStaged,    // copied into device memory for this draw
    kServedInPlace,   // read in place from guest memory
    kServedRecorded,  // copied as the draw records, as GX's data that changes (host/vertex_recorded.h)
    kServedKinds
};
inline const char* vertex_served_name(int k) {
    static const char* const names[kServedKinds] = {"unknown", "handle", "heap", "copy version", "window", "mirror", "snapshot", "staged", "in place",
                                                    "as recorded"};
    return k >= 0 && k < kServedKinds ? names[k] : "?";
}

// Whether an element served this way lies where guest memory's layout puts it -
// a GX buffer's device-local copy by handle, GX's upload heap in place, the
// buffer shadow's mirror (pages at their own offsets), an import: elements of
// several records there sit at the distances their records keep in memory.
// Any other way is a copy that a ring or an arena placed - a snapshot, a copy
// as recorded, a staging copy, the draw pool's copy, a copy version, a
// window's copy - and the distance between two records' copies is wherever the
// ring put them. A kind not named here is a copy.
inline bool vertex_served_in_layout(int served) {
    return served == kServedHandle || served == kServedHeap || served == kServedMirror || served == kServedInPlace;
}

// The bytes a ring skips before a copy of guest memory at `va` when its next
// free byte is `at`: the copy then starts at an offset whose low byte is va's
// own (the ring's takes are on 256-byte lines), so each element keeps the
// alignment pack_vertex_elements packs by - and a draw bound from copies is
// planned as guest memory's layout plans it, wherever the copies landed.
inline std::uint64_t vertex_copy_pad(std::uint64_t at, std::uint64_t va) { return (va - at) & 255; }

// An element as placed for its draw (render.cpp plan_vertex_input): the buffer
// and offset its bytes are bound at, its record's stride, its attribute's
// format, the guest address it reads at vertex 0, and the copy it lies in -
// 1 + its record's index among the draw's records when it is bound from a copy
// (vertex_served_in_layout false), 0 where it lies in guest memory's layout.
struct PlacedElement {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    std::uint32_t stride = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::uint64_t va = 0;
    std::uint64_t group = 0;
};

// A draw's `n` placed elements as the plan's bindings and attributes. Every
// element reads address + v0 * stride, so elements in one buffer with one
// stride can share a binding at their lowest offset with the rest as attribute
// offsets, as a D3D11 stream holds its elements at AlignedByteOffset - within
// one group: a binding across two records' copies would take its attribute
// offsets from the ring's placement, a plan (and a pipeline) for each
// placement, and the pool's copies (placed alike) never meeting the command
// processor's. False when an offset passes 2047, what every device allows:
// the caller binds each element on its own (`per_element`). `ends`: each
// element's last byte's end in guest memory; `binding_of`: each element's
// binding. Plan: render.cpp's VertexInputPlan (bindings, attributes and by
// binding buffer, offset, va and bytes).
template <class Plan>
bool bind_vertex_elements(Plan& q, const PlacedElement* pl, const std::uint64_t* ends, std::size_t n, bool per_element,
                          std::uint32_t* binding_of) {
    std::uint64_t group_of[16] = {};
    q.bindings.clear();
    q.attributes.clear();
    for (std::size_t e = 0; e < n; ++e) {
        binding_of[e] = UINT32_MAX;
        for (std::uint32_t k = 0; !per_element && k < q.bindings.size(); ++k) {
            if (q.buffer[k] == pl[e].buffer && group_of[k] == pl[e].group && q.bindings[k].stride == pl[e].stride) binding_of[e] = k;
        }
        if (binding_of[e] == UINT32_MAX) {
            binding_of[e] = static_cast<std::uint32_t>(q.bindings.size());
            q.bindings.push_back({binding_of[e], pl[e].stride, VK_VERTEX_INPUT_RATE_VERTEX});
            group_of[binding_of[e]] = pl[e].group;
            q.buffer[binding_of[e]] = pl[e].buffer;
            q.offset[binding_of[e]] = pl[e].offset;
            q.va[binding_of[e]] = pl[e].va;
        } else if (pl[e].offset < q.offset[binding_of[e]]) {
            q.offset[binding_of[e]] = pl[e].offset;
            q.va[binding_of[e]] = pl[e].va;
        }
    }
    for (std::size_t e = 0; e < n; ++e) {
        const VkDeviceSize rel = pl[e].offset - q.offset[binding_of[e]];
        if (rel > 2047) return false;
        q.attributes.push_back({static_cast<std::uint32_t>(e), binding_of[e], pl[e].format, static_cast<std::uint32_t>(rel)});
    }
    for (std::uint32_t k = 0; k < q.bindings.size(); ++k) q.bytes[k] = 0;
    for (std::size_t e = 0; e < n; ++e) {
        const std::uint32_t k = binding_of[e];
        if (ends[e] > q.va[k]) q.bytes[k] = std::max<std::uint64_t>(q.bytes[k], ends[e] - q.va[k]);
    }
    return true;
}

// BBHOST_VERTEX_PACK (render.cpp pack_vertex_input): an element of 8- or
// 16-bit components whose address and stride allow it arrives packed, as the
// record holds it, in an R16_UINT, R32_UINT or R32G32_UINT attribute that the
// vertex shader takes apart. `usable(format)`: the device takes the format as
// vertex input. True when one was packed.
template <class Plan, class Usable>
bool pack_vertex_elements(Plan& p, Usable&& usable) {
    bool any = false;
    for (VkVertexInputAttributeDescription& a : p.attributes) {
        if (a.location >= p.elements.size() || a.binding >= p.bindings.size()) continue;
        gcn::VertexElement& el = p.elements[a.location];
        const std::uint32_t dfmt = (el.w3 >> 15) & 0xf, bits = gcn::vertex_packed_bits(dfmt);
        if (!bits) continue;
        const std::uint32_t bytes = vertex_format_bytes(dfmt);  // 2, 4 or 8
        const VkFormat f = bytes == 2 ? VK_FORMAT_R16_UINT : bytes == 4 ? VK_FORMAT_R32_UINT : VK_FORMAT_R32G32_UINT;
        const VkDeviceSize align = bytes == 2 ? 2 : 4;  // the packed format's component
        if ((p.offset[a.binding] + a.offset) % align || p.bindings[a.binding].stride % align || !usable(f)) continue;
        a.format = f;
        el.packed = bits;
        any = true;
    }
    return any;
}

}  // namespace gpu
