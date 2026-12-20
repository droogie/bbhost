#pragma once
// The order of the buffer shadow's mirror-page copies in a recording's upload
// commands (buffer_shadow.cpp), and the barrier that ends them.
//
// Two copies into one mirror page in one command buffer, with no barrier
// between them, are two transfer writes to the same bytes in no set order:
// the GPU may land the earlier one last, and the page then holds what it held
// before the later copy was asked for. A page copied, then told written (its
// write watch, GX's calls) and copied again within the same recording did
// that. CopiedPages says when a copy has to wait for one before it.
//
// The upload commands run before the recording's draws, and end with a
// barrier between their copies and every later read of the mirrors: the
// vertex attribute and index reads, and also the shaders' reads of data bound
// from a mirror, which a barrier into the vertex input stage alone (with only
// those two reads in its access mask) left unordered.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <unordered_set>

namespace shadow_copy_order {

// A mirror page's key: its chunk and its page in the chunk.
constexpr std::uint64_t page_key(std::uint32_t chunk, std::uint32_t page) { return (static_cast<std::uint64_t>(chunk) << 32) | page; }

// The pages the upload commands have copied into since their last barrier
// between copies (or since they began).
class CopiedPages {
public:
    // A copy into `key` is about to be recorded: true when one recorded since
    // the last barrier already writes that page - record a barrier between
    // the transfers first (copy_wait_barrier), then reset().
    bool copied(std::uint64_t key) const { return pages_.count(key) != 0; }
    void note(std::uint64_t key) { pages_.insert(key); }
    // After such a barrier, and when a recording's upload commands begin.
    void reset() { pages_.clear(); }
    std::size_t size() const { return pages_.size(); }

private:
    std::unordered_set<std::uint64_t> pages_;
};

// The barrier a second copy into a page waits behind: the copies before it
// have written before it writes.
inline VkMemoryBarrier copy_wait_barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    return mb;
}
constexpr VkPipelineStageFlags kCopyWaitSrc = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkPipelineStageFlags kCopyWaitDst = VK_PIPELINE_STAGE_TRANSFER_BIT;

// The upload commands' last barrier: every later command waits for their
// copies, and whatever reads the mirrors after it - vertex input, any shader
// stage, a copy - reads what they wrote.
inline VkMemoryBarrier end_barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
    return mb;
}
constexpr VkPipelineStageFlags kEndSrc = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkPipelineStageFlags kEndDst = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

}  // namespace shadow_copy_order
