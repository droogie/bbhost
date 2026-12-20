// Gnm input-usage slots in GX's descriptor dialect (host/gnm_usage.h): every
// usage type GX's own shader creation converts (0x25754e0), the extended
// block's pointer and its extent, the masks, and the types it refuses.
#include "host/gnm_usage.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failed = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failed;
    }
}

// {type, API slot, start register, flags}
constexpr std::uint32_t usage(std::uint32_t type, std::uint32_t slot, std::uint32_t ud, std::uint32_t flags = 0) {
    return type | slot << 8 | ud << 16 | flags << 24;
}

bool has(const gnm_usage::Converted& c, std::uint32_t d) {
    for (std::uint32_t i = 0; i < c.ndesc; ++i)
        if (c.desc[i] == d) return true;
    return false;
}

}  // namespace

int main() {
    using namespace gnm_usage;
    // The immediates, in user data and in the extended block.
    {
        const std::uint32_t u[] = {
            usage(kSubPtrFetchShader, 0, 0),         // s[0:1]
            usage(kImmResource, 3, 4, 1),            // an eight-dword T# at s[4:11]
            usage(kImmSampler, 0, 12),               // an S# at s[12:15]
            usage(kImmConstBuffer, 2, 16),           // a V# in the extended block, dwords 0-3
            usage(kImmResource, 5, 20, 0),           // a four-dword T# there, dwords 4-7
            usage(kImmRwResource, 1, 24, 1),         // an eight-dword RW T# there, dwords 8-15
            usage(kPtrExtendedUserData, 0, 2),       // the block's pointer at s[2:3]
        };
        Converted c;
        check(convert(u, sizeof(u) / 4, c), "the immediates convert");
        check(c.fetch_ud == 0, "the fetch shader's slot");
        check(has(c, gx_desc(0x1, 4, 3)), "an eight-dword T# in user data is GX's 0x1");
        check(has(c, gx_desc(0x4, 12, 0)), "a sampler is GX's sampler cache 0x4");
        check(has(c, gx_desc(0x12, 16, 2)), "a constant buffer in the block is GX's 0x12");
        check(has(c, gx_desc(0xd, 20, 5)), "a four-dword T# in the block is GX's 0xd");
        check(has(c, gx_desc(0x10, 24, 1)), "an eight-dword RW resource in the block is GX's 0x10");
        check(has(c, gx_desc(0x1a, 2, 0, 16)), "the block's pointer: dwords 0-15 of it");
        check(c.mask[0] == ((1ull << 3) | (1ull << 5)), "the texture mask");
        check(c.mask[2] == ((1ull << 0) | (1ull << (16 + 2)) | (1ull << (0x24 + 1))), "sampler, constant-buffer and RW bits");
        check(c.ndesc == 6, "six GX descriptors (no fetch shader's)");
        // The block's pointer comes after the immediates (GX's second pass).
        check((c.desc[c.ndesc - 1] & 0xff) == 0x1a, "the block's pointer last");
    }
    // The tables, the vertex table, the context block.
    {
        const std::uint32_t u[] = {
            usage(kPtrResourceTable, 0, 2),     // s[2:3]
            usage(kPtrSamplerTable, 0, 4),      // s[4:5]
            usage(kPtrConstBufferTable, 0, 6),  // s[6:7]
            usage(kPtrRwResourceTable, 0, 8),   // s[8:9]
            usage(kPtrVertexBufferTable, 0, 10),
            usage(kPtrInternalGlobalTable, 0, 12),
            usage(kImmGdsCounterRange, 0, 14),
        };
        Converted c;
        check(convert(u, sizeof(u) / 4, c), "the tables convert");
        check(has(c, gx_desc(0x8, 2, 0)), "the resource table is GX's 0x8");
        check(has(c, gx_desc(0xa, 4, 0)), "the sampler table is GX's 0xa (sixteen-byte S#s)");
        check(has(c, gx_desc(0xb, 6, 0)), "the constant-buffer table is GX's 0xb");
        check(has(c, gx_desc(0x9, 8, 0)), "the RW table is GX's 0x9 (32-byte records)");
        check(has(c, gx_desc(0x7, 12, 0)) && c.ctx_block, "the internal global table is GX's context block 0x7");
        check(has(c, gx_desc(0x6, 14, 0)), "the GDS range is GX's 0x6");
        check(c.vtx_ud == 10, "the vertex table's slot");
        check(c.tables == (kTableResource | kTableSampler | kTableConstBuffer | kTableRw), "the tables read");
        check(c.ndesc == 6, "six GX descriptors (no vertex table's)");
    }
    // Tables in the extended block take GX's extended codes.
    {
        const std::uint32_t u[] = {usage(kPtrResourceTable, 0, 16), usage(kPtrConstBufferTable, 0, 18), usage(kPtrExtendedUserData, 0, 0)};
        Converted c;
        check(convert(u, sizeof(u) / 4, c), "extended tables convert");
        check(has(c, gx_desc(0x15, 16, 0)) && has(c, gx_desc(0x18, 18, 0)), "GX's 0x15 and 0x18");
        check(has(c, gx_desc(0x1a, 0, 0, 4)), "the block covers both pointers");
    }
    // What GX's dialect cannot carry.
    {
        const std::uint32_t alu[] = {usage(kImmResource, 0, 4), usage(kImmAluFloatConst, 0, 8)};
        Converted c;
        check(!convert(alu, 2, c) && c.refused == kImmAluFloatConst + 1, "an ALU constant refuses");
        const std::uint32_t irt[] = {usage(kPtrInternalResourceTable, 0, 2)};
        check(!convert(irt, 1, c) && c.refused == kPtrInternalResourceTable + 1, "the internal resource table refuses");
        const std::uint32_t so[] = {usage(kPtrSoBufferTable, 0, 2)};
        check(!convert(so, 1, c) && c.refused == kPtrSoBufferTable + 1, "a stream-out table refuses");
        std::uint32_t many[65] = {};
        check(!convert(many, 65, c), "more than GX's 64 refuses");
    }
    // The fingerprint is snapshot_records' formula.
    {
        const std::uint32_t u[] = {usage(kImmResource, 0, 4)};
        Converted c;
        convert(u, 1, c);
        std::uint64_t fp = 1469598103934665603ull ^ 1;
        fp = (fp ^ gx_desc(0x0, 4, 0)) * 1099511628211ull;
        check(fingerprint(c) == (fp | 1), "the fingerprint");
        Converted none;
        check(fingerprint(none) == 0, "no descriptors: no fingerprint");
    }
    if (g_failed) {
        std::printf("gnm_usage_test: %d failed\n", g_failed);
        return 1;
    }
    std::printf("gnm_usage_test: ok\n");
    return 0;
}
