// The buffer shadow's mirror-page copies in one recording's upload commands
// (host/shadow_copy_order.h): a page copied twice waits behind a barrier
// between the two copies, so the later copy's bytes are the ones it keeps
// however the GPU orders the transfers between barriers; and the barrier that
// ends the upload commands orders the copies before the shaders' reads of
// the mirrors as well as vertex input's.
#include "host/shadow_copy_order.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

using shadow_copy_order::CopiedPages;
using shadow_copy_order::page_key;

// An upload command buffer as the copy loop records it: page copies, and the
// barriers CopiedPages asks for.
struct Op {
    bool barrier;
    std::uint64_t page;
    int bytes;  // which copy's bytes (the order they were asked for)
};

struct Recording {
    std::vector<Op> ops;
    CopiedPages pages;
    int waits = 0;
    bool ordered = true;  // false: record the copies without asking (as before the fix)
    void begin() {
        ops.clear();
        pages.reset();  // (upload_cmd_locked: its opening barrier orders it after earlier ones)
    }
    void copy(std::uint64_t page, int bytes) {
        if (ordered && pages.copied(page)) {
            ops.push_back({true, 0, 0});
            pages.reset();
            ++waits;
        }
        pages.note(page);
        ops.push_back({false, page, bytes});
    }
};

// The GPU at its least kind: between two barriers it may run the transfers in
// any order, so run them last first. What each page holds afterwards.
std::map<std::uint64_t, int> run_worst_order(const std::vector<Op>& ops) {
    std::map<std::uint64_t, int> held;
    std::size_t at = 0;
    while (at < ops.size()) {
        std::size_t end = at;
        while (end < ops.size() && !ops[end].barrier) ++end;
        for (std::size_t k = end; k > at; --k) held[ops[k - 1].page] = ops[k - 1].bytes;
        at = end + 1;
    }
    return held;
}

// What each page should hold: the bytes of the last copy asked for it.
std::map<std::uint64_t, int> asked_last(const std::vector<Op>& ops) {
    std::map<std::uint64_t, int> want;
    for (const Op& o : ops)
        if (!o.barrier) want[o.page] = o.bytes;
    return want;
}

void test_second_copy_waits() {
    Recording r;
    r.begin();
    const std::uint64_t a = page_key(1, 381), b = page_key(1, 382);
    r.copy(a, 1);
    r.copy(b, 2);
    r.copy(a, 3);  // told written after its first copy: copied again in the same recording
    CHECK(r.waits == 1);
    CHECK(r.ops.size() == 4);
    CHECK(r.ops[2].barrier);  // between the two copies into page a
    CHECK(run_worst_order(r.ops) == asked_last(r.ops));
    CHECK(run_worst_order(r.ops)[a] == 3);

    // Without the barrier the earlier copy can land last: the hazard itself.
    Recording u;
    u.ordered = false;
    u.begin();
    u.copy(a, 1);
    u.copy(b, 2);
    u.copy(a, 3);
    CHECK(u.ops.size() == 3);
    CHECK(run_worst_order(u.ops)[a] == 1);
}

void test_distinct_pages_need_none() {
    Recording r;
    r.begin();
    for (std::uint32_t p = 0; p < 64; ++p) r.copy(page_key(0, p), static_cast<int>(p));
    r.copy(page_key(1, 0), 100);  // the same page index in another chunk is another page
    CHECK(r.waits == 0);
    CHECK(run_worst_order(r.ops) == asked_last(r.ops));
}

void test_barrier_resets() {
    Recording r;
    r.begin();
    const std::uint64_t a = page_key(2, 7), b = page_key(2, 8);
    r.copy(a, 1);
    r.copy(b, 2);
    r.copy(a, 3);  // waits
    r.copy(b, 4);  // ordered after b's first by that barrier: no second one
    CHECK(r.waits == 1);
    r.copy(a, 5);  // a again since the barrier: waits
    CHECK(r.waits == 2);
    CHECK(run_worst_order(r.ops) == asked_last(r.ops));
}

void test_new_buffer_starts_clean() {
    Recording r;
    r.begin();
    r.copy(page_key(3, 1), 1);
    r.begin();  // the next recording's upload commands
    r.copy(page_key(3, 1), 2);
    CHECK(r.waits == 0);
    CHECK(r.pages.size() == 1);
}

void test_end_barrier_covers_shader_reads() {
    const VkMemoryBarrier mb = shadow_copy_order::end_barrier();
    CHECK(mb.sType == VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    CHECK(mb.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
    CHECK(shadow_copy_order::kEndSrc == VK_PIPELINE_STAGE_TRANSFER_BIT);
    // Every later command waits, not only vertex input.
    CHECK(shadow_copy_order::kEndDst == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    const VkAccessFlags reads[] = {VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, VK_ACCESS_INDEX_READ_BIT, VK_ACCESS_UNIFORM_READ_BIT,
                                   VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    for (const VkAccessFlags f : reads) CHECK((mb.dstAccessMask & f) == f);
    const VkMemoryBarrier w = shadow_copy_order::copy_wait_barrier();
    CHECK(w.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && w.dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
    CHECK(shadow_copy_order::kCopyWaitSrc == VK_PIPELINE_STAGE_TRANSFER_BIT && shadow_copy_order::kCopyWaitDst == VK_PIPELINE_STAGE_TRANSFER_BIT);
}

}  // namespace

int main() {
    test_second_copy_waits();
    test_distinct_pages_need_none();
    test_barrier_resets();
    test_new_buffer_starts_clean();
    test_end_barrier_covers_shader_reads();
    if (g_fail) {
        std::printf("shadow_copy_order_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("shadow_copy_order_test: ok\n");
    return 0;
}
