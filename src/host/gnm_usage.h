// A Gnm shader's input-usage slots in GX's descriptor dialect (stage 7: the
// middleware's draws as GX-native draws).
//
// Every shader the console runs carries a table of input-usage slots, one
// dword each - {usage type, API slot, first user-data register, flags} - that
// says what its user-data SGPRs hold: a T#, an S#, a V#, a pointer to a table
// of them, the fetch shader, the extended user data. GX converts each of its
// shaders' tables into a dialect of its own when it creates the shader object
// (0x25754e0, read in Binary Ninja: the object's +0xe0 list, +0xe8 count, and
// the three masks at +0x0/+0x8/+0x10), and the renderer builds a GX-native
// draw's user data and tables from that dialect and the draw's records
// (render.cpp build_gx_user_data, gx_object_record, plan_binding). YEBIS's and
// Scaleform's shaders are Gnm shaders too, and their objects keep the Gnm
// table itself; this converts it the way GX's creator does, so their draws can
// carry GX's records:
//
//   Gnm type (startReg < 16 / >= 16, the extended user data)   GX type
//   0x00 resource (T#), flags bit 0 = eight dwords             0x0 / 0xd, 0x1 / 0xe
//   0x01 sampler (S#)                                          0x4 / 0x11  (GX's sampler cache)
//   0x02 constant buffer (V#)                                  0x5 / 0x12
//   0x03 vertex buffer (V#)                                    none (the vertex table is the draw's)
//   0x04 read-write resource, flags bit 0 = eight dwords       0x2 / 0xf, 0x3 / 0x10
//   0x07 GDS counter range                                     0x6 / 0x13
//   0x1a internal global table (pointer)                       0x7 / 0x14  (GX's 0xc0-byte context block)
//   0x13 resource table (pointer)                              0x8 / 0x15
//   0x15 sampler table                                         0xa / 0x17
//   0x16 constant-buffer table                                 0xb / 0x18
//   0x17 vertex-buffer table                                   none (vtx_ud)
//   0x18 stream-out buffer table                               0xc / 0x19
//   0x19 read-write resource table                             0x9 / 0x16
//   0x1b extended user data (pointer)                          0x1a, its first extended dword and count
//   0x12 fetch shader (pointer)                                none (fetch_ud)
// GX's creator drops 0x05/0x06 (ALU constants) and 0x14 (the internal
// resource table) without a word; a draw that names them has user data GX's
// dialect cannot carry, so the conversion refuses it (`refused`) and the
// caller keeps its draw on today's path. GX sorts its list afterwards; the
// order does not change what build_gx_user_data writes, so it is kept as
// converted (the list's fingerprint keys the binding plans either way).
//
// Masks, as GX's creator sets them: textures 0-127 in mask[0..1] (resources
// and the resource table's slots), and in mask[2] the samplers (bits 0-15),
// constant buffers (16 + slot), read-write resources (0x24 + slot) and the
// GDS range (0x38 + slot). The slots a table covers are not in a Gnm table -
// GX takes them from the shader binary's own metadata - so `tables` says which
// tables the shader reads, and the caller adds the slots its library bound.
#pragma once

#include <cstdint>

namespace gnm_usage {

enum : std::uint8_t {
    kImmResource = 0x00,
    kImmSampler = 0x01,
    kImmConstBuffer = 0x02,
    kImmVertexBuffer = 0x03,
    kImmRwResource = 0x04,
    kImmAluFloatConst = 0x05,
    kImmAluBool32Const = 0x06,
    kImmGdsCounterRange = 0x07,
    kSubPtrFetchShader = 0x12,
    kPtrResourceTable = 0x13,
    kPtrInternalResourceTable = 0x14,
    kPtrSamplerTable = 0x15,
    kPtrConstBufferTable = 0x16,
    kPtrVertexBufferTable = 0x17,
    kPtrSoBufferTable = 0x18,
    kPtrRwResourceTable = 0x19,
    kPtrInternalGlobalTable = 0x1a,
    kPtrExtendedUserData = 0x1b,
};

// What a table descriptor is: the bits of `Converted::tables`.
enum : std::uint8_t { kTableResource = 1, kTableSampler = 2, kTableConstBuffer = 4, kTableRw = 8 };

struct Converted {
    std::uint32_t ndesc = 0;
    std::uint32_t desc[64] = {};  // GX's dwords: type | user-data slot << 8 | resource slot << 16 | extra << 24
    std::uint64_t mask[3] = {};   // as GX's shader object holds them (above)
    std::uint8_t tables = 0;      // the tables the shader reads (kTable*)
    std::uint8_t vtx_ud = 0xff;   // the vertex-buffer table's user-data slot (0xff: none)
    std::uint8_t fetch_ud = 0xff; // the fetch shader's (0xff: none)
    bool ctx_block = false;       // the internal global table: GX's 0xc0-byte context block
    std::uint8_t refused = 0;     // the first usage type GX's dialect has no form for, + 1 (0: none)
};

// The dword a converted descriptor is.
constexpr std::uint32_t gx_desc(std::uint32_t type, std::uint32_t ud, std::uint32_t slot, std::uint32_t extra = 0) {
    return (type & 0xff) | (ud & 0xff) << 8 | (slot & 0xff) << 16 | (extra & 0xff) << 24;
}

// `usage`: `count` Gnm input-usage dwords ({type, API slot, start register,
// flags} from the low byte up). False (with `refused` set) when one names
// what GX's dialect cannot carry, or the list is longer than GX's 64.
inline bool convert(const std::uint32_t* usage, std::uint32_t count, Converted& out) {
    out = Converted{};
    if (count > 64) {
        out.refused = 0xff;
        return false;
    }
    std::uint32_t ext_lo = 0xffffffffu, ext_end = 0;  // the extended dwords the list's entries take
    const auto ext = [&](std::uint32_t ud, std::uint32_t dwords) {
        if (ud < 16) return;
        if (ud < ext_lo) ext_lo = ud;
        if (ud + dwords > ext_end) ext_end = ud + dwords;
    };
    const auto put = [&](std::uint32_t d) {
        if (out.ndesc < 64) out.desc[out.ndesc++] = d;
    };
    const auto refuse = [&](std::uint32_t type) {
        if (!out.refused) out.refused = static_cast<std::uint8_t>(type + 1);
    };
    // GX's first pass: the immediates and the internal global table's pointer.
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t type = usage[i] & 0xff, slot = (usage[i] >> 8) & 0xff, ud = (usage[i] >> 16) & 0xff;
        const bool wide = ((usage[i] >> 24) & 1) != 0;
        const bool in_ext = ud >= 16;
        switch (type) {
            case kImmResource:
                put(gx_desc(in_ext ? (wide ? 0xe : 0xd) : (wide ? 0x1 : 0x0), ud, slot));
                ext(ud, wide ? 8 : 4);
                if (slot < 128) out.mask[slot >> 6] |= 1ull << (slot & 63);
                break;
            case kImmSampler:
                put(gx_desc(in_ext ? 0x11 : 0x4, ud, slot));
                ext(ud, 4);
                if (slot < 16) out.mask[2] |= 1ull << slot;
                break;
            case kImmConstBuffer:
                put(gx_desc(in_ext ? 0x12 : 0x5, ud, slot));
                ext(ud, 4);
                if (slot < 20) out.mask[2] |= 1ull << (slot + 16);
                break;
            case kImmVertexBuffer:
                ext(ud, 4);  // no descriptor of GX's: only the extended block's extent
                break;
            case kImmRwResource:
                put(gx_desc(in_ext ? (wide ? 0x10 : 0xf) : (wide ? 0x3 : 0x2), ud, slot));
                ext(ud, wide ? 8 : 4);
                if (slot < 16) out.mask[2] |= 1ull << (slot + 0x24);
                break;
            case kImmGdsCounterRange:
                put(gx_desc(in_ext ? 0x13 : 0x6, ud, slot));
                ext(ud, 1);
                if (slot < 8) out.mask[2] |= 1ull << (slot + 0x38);
                break;
            case kPtrInternalGlobalTable:
                put(gx_desc(in_ext ? 0x14 : 0x7, ud, slot));
                ext(ud, 2);
                out.ctx_block = true;
                break;
            case kImmAluFloatConst: case kImmAluBool32Const: case kPtrInternalResourceTable:
                refuse(type);  // GX's creator drops them: the user data they name would be missing
                break;
            case kSubPtrFetchShader:
                out.fetch_ud = static_cast<std::uint8_t>(ud);
                break;
            default:
                break;  // the tables: the second pass
        }
    }
    // GX's second pass: the tables and the extended user data's pointer.
    int ext_desc = -1;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t type = usage[i] & 0xff, slot = (usage[i] >> 8) & 0xff, ud = (usage[i] >> 16) & 0xff;
        const bool in_ext = ud >= 16;
        switch (type) {
            case kPtrResourceTable:
                put(gx_desc(in_ext ? 0x15 : 0x8, ud, slot));
                ext(ud, 2);
                out.tables |= kTableResource;
                break;
            case kPtrSamplerTable:
                put(gx_desc(in_ext ? 0x17 : 0xa, ud, slot));
                ext(ud, 2);
                out.tables |= kTableSampler;
                break;
            case kPtrConstBufferTable:
                put(gx_desc(in_ext ? 0x18 : 0xb, ud, slot));
                ext(ud, 2);
                out.tables |= kTableConstBuffer;
                break;
            case kPtrVertexBufferTable:
                out.vtx_ud = static_cast<std::uint8_t>(ud);
                ext(ud, 2);
                break;
            case kPtrSoBufferTable:
                put(gx_desc(in_ext ? 0x19 : 0xc, ud, slot));
                ext(ud, 2);
                refuse(type);  // GX's dialect has the descriptor, its user-data builder no table for it
                break;
            case kPtrRwResourceTable:
                put(gx_desc(in_ext ? 0x16 : 0x9, ud, slot));
                ext(ud, 2);
                out.tables |= kTableRw;
                break;
            case kPtrExtendedUserData:
                ext_desc = static_cast<int>(out.ndesc);
                put(gx_desc(0x1a, ud, 0));
                break;
            default:
                break;
        }
    }
    // The extended block's pointer copies the dwords the list's entries take
    // there: its resource slot is the first of them past 16, its extra byte
    // their count (0x25754e0's fix-up after the sort).
    if (ext_desc >= 0 && ext_desc < static_cast<int>(out.ndesc)) {
        const std::uint32_t lo = ext_lo == 0xffffffffu ? 16 : ext_lo;
        const std::uint32_t n = ext_end > lo ? ext_end - lo : 0;
        out.desc[ext_desc] = gx_desc(0x1a, (out.desc[ext_desc] >> 8) & 0xff, lo - 16, n);
    }
    return out.refused == 0;
}

// The descriptors' fingerprint, as GX's draw records take it (gx_trace.cpp
// snapshot_records: what keys the renderer's binding plans).
inline std::uint64_t fingerprint(const Converted& c) {
    std::uint64_t fp = 1469598103934665603ull ^ c.ndesc;
    for (std::uint32_t i = 0; i < c.ndesc; ++i) fp = (fp ^ c.desc[i]) * 1099511628211ull;
    return c.ndesc ? fp | 1 : 0;
}

}  // namespace gnm_usage
