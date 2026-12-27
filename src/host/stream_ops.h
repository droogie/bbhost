#pragma once
// The command stream's op records (recorder.cpp's header describes the
// stream).
//
// A block of the stream is an arena of 8-byte words. Each record is a Header
// followed by its plain struct and then its arrays, every part 8-byte
// aligned, and `bytes` covers the whole record. A record holds values only:
// handles, flags, the arrays it was given copied in - never a pointer into
// the caller's memory, which is gone (or reused) by the time the recorder
// replays it. The structs are trivially copyable, which the static_asserts
// below keep so.

#include <cstdint>
#include <type_traits>

#include <vulkan/vulkan.h>

namespace gpu::stream {

enum class Op : std::uint16_t {
    kBegin,              // vkBeginCommandBuffer: the recorder's command buffer from here
    kEndSubmit,          // vkEndCommandBuffer, then the submission handed to bb-submit (a kick)
    kForeignSubmit,      // another thread's command buffer, submitted in stream order (the presenter's blit; a kick)
    kDrawState,          // a draw packet replayed here (its descriptor writes, pass changes, binds, draw)
    kBarrier,            // vkCmdPipelineBarrier over copied arrays
    kTransferBarrier,    // record_transfer_barrier
    kCopyOrderBarrier,   // record_copy_order_barrier
    kEndRendering,       // record_end_rendering
    kBeginRendering,     // vkCmdBeginRendering, its attachments copied
    kFill,               // vkCmdFillBuffer
    kCopyBuffer,         // vkCmdCopyBuffer
    kCopyBufferToImage,  // vkCmdCopyBufferToImage
    kCopyImageToBuffer,  // vkCmdCopyImageToBuffer
    kClearColor,         // vkCmdClearColorImage
    kResetQueries,       // vkCmdResetQueryPool
    kBeginQuery,         // vkCmdBeginQuery
    kEndQuery,           // vkCmdEndQuery
    kCopyQueryResults,   // vkCmdCopyQueryPoolResults
    kTimestamp,          // vkCmdWriteTimestamp
    kBindPipeline,       // vkCmdBindPipeline
    kBindSets,           // vkCmdBindDescriptorSets
    kPushConstants,      // vkCmdPushConstants
    kUpdateSets,         // vkUpdateDescriptorSets at its place in the stream
    kDispatch,           // vkCmdDispatch
    kClearDepth,         // vkCmdClearDepthStencilImage
    kCopyImage,          // vkCmdCopyImage
    kDispatchIndirect,   // vkCmdDispatchIndirect
    kMarker,             // AMD's buffer markers around what follows (gpu_write_markers)
    kPushBuffers,        // vkCmdPushDescriptorSetKHR of storage buffers (a dispatch's)
    kListDraw,           // a draw packet a pool thread committed ahead (stage 4b.1b), replayed here
    kListRun,            // a segment's list packets replayed here one after another (stage 4b.2, inline)
    kUpdateBuffer,       // vkCmdUpdateBuffer, its data copied (at most 64 KiB)
    kMarkerWindow,       // the markers' window begins or ends here: a loading screen's (host/gpu_markers.h; a Marker)
    kHeldDraw,           // the draw call of the packet replayed just before, kept back until now (DrawCmds::draw_held)
    kHostDraw,           // vkCmdDraw of the host's own, one instance, behind the viewport and the scissor it draws with
    kCut,                // the recording goes on in another command buffer, with the walls of the pass to come between (host/depth_first.h)
    kCount
};

const char* op_name(Op op);

struct Header {
    Op kind;
    std::uint16_t site;   // 0, or an index into the census table (BBHOST_CMD_CENSUS)
    std::uint32_t bytes;  // the whole record, this header included; a multiple of 8
};
static_assert(sizeof(Header) == 8, "a record's header is one word");

struct Begin {
    VkCommandBuffer cmd;
};
// A submission's command buffers at most: the buffer shadow's uploads, and the recording's - one, or, cut (kCut), four with those
// between its two parts.
constexpr std::uint32_t kMostCmds = 5;
struct EndSubmit {
    VkCommandBuffer cmds[kMostCmds];  // in their order; the last is the one still recorded into, the others are ended
    std::uint32_t ncmds, items;
    VkSemaphore wait;  // the buffer shadow's sparse bind, or null
    VkPipelineStageFlags wait_stage;
    std::uint32_t pad;
    VkFence fence;
    std::uint64_t serial;  // Gpu::flushes of this submission
    VkCommandBuffer xfer;   // the staged rings' copies for the transfer queue (ended on the command processor), or null
    std::uint64_t ring_wait;  // the ring timeline's value its work waits for, 0 none
    std::uint64_t wait_value;  // not 0: `wait` is a timeline semaphore, waited for until it has this value
};
struct ForeignSubmit {
    VkCommandBuffer cmd;
    VkSemaphore wait;
    VkPipelineStageFlags wait_stage;
    std::uint32_t pad;
    VkSemaphore signal;
    VkFence fence;
    std::uint64_t id;  // what host_gpu_wait_submitted waits for
    // Not null: called with `hold_arg` by the thread that submits it, just before it does (host/gpu.h PresenterHold).
    void (*hold)(std::uint64_t);
    std::uint64_t hold_arg;
};
struct DrawState {
    std::uint64_t packet;  // the packet's number (recorder.cpp's packet ring)
};
// Stage 4b.1b: the list packet at `index` (recorder.cpp's list packets, one a
// token slot), committed for GX-native draw token `id`. Not a pointer: the
// packet lives in the recorder's own array until the token's slot comes round
// again, which the pool waits for the recorder to have replayed it.
struct ListDraw {
    std::uint64_t index, id;
    // The op before it in the stream is the list packet spliced just before it,
    // with nothing recorded in place between: the recorder leaves out the binds
    // that one already made (recorder.cpp replay_packet's `prev`).
    std::uint32_t chained;
    std::uint32_t whole;  // its draw is drawn whole, though it was cut down to what may be on the screen (host/draw_runs.h)
};
// Stage 4b.2: a segment's list packets, each chained to the one before, with
// its dynamic offsets.
struct ListRun {
    std::uint32_t n, pad;
    // + ListRunDraw[n]
};
struct ListRunDraw {
    std::uint32_t index, whole;  // the list packet; ListDraw::whole
    std::uint64_t id;            // the token it was spliced for
    std::uint32_t dyn[2];
};
// A plain direct or indexed draw, no query around it: what the packet before it bound is still bound.
struct HeldDraw {
    std::uint32_t indexed, count, instances;
    std::int32_t vertex_offset;
};
// `head`, recorded into until now, is ended and `rest` begun, which takes the pass to come and all behind it. `front`, which goes
// between them, is the walls' (recorder.cpp, "the walls of a pass first"); and `whole`, or null, ahead of that one, the pass once
// more as it is without them, to compare, into the images of `job` (host/front_compare.h).
struct Cut {
    VkCommandBuffer head, whole, front, rest;
    std::uint64_t job;
};
struct HostDraw {
    VkViewport viewport;
    VkRect2D area;  // its scissor
    std::uint32_t vertices, pad;
};
struct Barrier {
    VkPipelineStageFlags src, dst;
    VkDependencyFlags dep;
    std::uint32_t nmem, nbuf, nimg;
    // + VkMemoryBarrier[nmem], VkBufferMemoryBarrier[nbuf], VkImageMemoryBarrier[nimg]
};
struct Flag {
    std::uint32_t value;  // kTransferBarrier: begin; kEndRendering: barrier
    std::uint32_t pad;
};
struct BeginRendering {
    VkRenderingFlags flags;
    std::uint32_t layers, view_mask, ncolor;
    VkRect2D area;
    std::uint32_t has_depth, has_stencil;
    // + VkRenderingAttachmentInfo[ncolor], then depth, then stencil (when present)
};
struct Fill {
    VkBuffer buffer;
    VkDeviceSize offset, size;
    std::uint32_t data, pad;
};
struct CopyBuffer {
    VkBuffer src, dst;
    std::uint32_t n, pad;
    // + VkBufferCopy[n]
};
struct CopyBufferToImage {
    VkBuffer buffer;
    VkImage image;
    VkImageLayout layout;
    std::uint32_t n;
    // + VkBufferImageCopy[n]
};
struct CopyImageToBuffer {
    VkImage image;
    VkBuffer buffer;
    VkImageLayout layout;
    std::uint32_t n;
    // + VkBufferImageCopy[n]
};
struct ClearColor {
    VkImage image;
    VkImageLayout layout;
    std::uint32_t n;
    VkClearColorValue color;
    // + VkImageSubresourceRange[n]
};
struct Queries {
    VkQueryPool pool;
    std::uint32_t first, count;  // kBeginQuery / kEndQuery: first is the query
    VkQueryControlFlags flags;   // kBeginQuery
    std::uint32_t pad;
};
struct CopyQueryResults {
    VkQueryPool pool;
    std::uint32_t first, count;
    VkBuffer dst;
    VkDeviceSize offset, stride;
    VkQueryResultFlags flags;
    std::uint32_t pad;
};
struct Timestamp {
    VkQueryPool pool;
    VkPipelineStageFlagBits stage;
    std::uint32_t query;
};
struct BindPipeline {
    VkPipeline pipeline;
    VkPipelineBindPoint bind_point;
    std::uint32_t pad;
};
struct BindSets {
    VkPipelineLayout layout;
    VkPipelineBindPoint bind_point;
    std::uint32_t first, n, ndynamic;
    // + VkDescriptorSet[n], then std::uint32_t dynamic offsets[ndynamic]
};
struct PushConstants {
    VkPipelineLayout layout;
    VkShaderStageFlags stages;
    std::uint32_t offset, size, pad;
    // + size bytes
};
struct UpdateBuffer {
    VkBuffer buffer;
    VkDeviceSize offset, size;
    // + size bytes
};
struct UpdateSets {
    std::uint32_t n, nbuffers, nimages, pad;
    // + VkWriteDescriptorSet[n] (pBufferInfo / pImageInfo null), then
    // std::int32_t first_buffer[n], std::int32_t first_image[n] (-1: none),
    // then VkDescriptorBufferInfo[nbuffers], VkDescriptorImageInfo[nimages]
};
struct Dispatch {
    std::uint32_t x, y, z, pad;
};
struct ClearDepth {
    VkImage image;
    VkImageLayout layout;
    std::uint32_t n;
    VkClearDepthStencilValue value;
    // + VkImageSubresourceRange[n]
};
struct CopyImage {
    VkImage src, dst;
    VkImageLayout src_layout, dst_layout;
    std::uint32_t n;
    std::uint32_t blit;  // 1: vkCmdBlitImage of the same regions (nearest), between formats (Native+'s chain)
    // + VkImageCopy[n]
};
struct DispatchIndirect {
    VkBuffer buffer;
    VkDeviceSize offset;
};
struct Marker {
    std::uint32_t value, pad;  // gpu_marker_value; kMarkerWindow: gpu_markers::window_value
};
struct PushBuffers {
    VkPipelineLayout layout;
    VkPipelineBindPoint bind_point;
    std::uint32_t set, n, pad;
    // + std::uint32_t bindings[n], then VkDescriptorBufferInfo[n]
};

template <class T> constexpr bool kRecordable = std::is_trivially_copyable_v<T> && alignof(T) <= 8;
static_assert(kRecordable<Begin> && kRecordable<EndSubmit> && kRecordable<ForeignSubmit> && kRecordable<DrawState> && kRecordable<ListDraw> &&
                  kRecordable<ListRun> && kRecordable<ListRunDraw> && kRecordable<Barrier> &&
                  kRecordable<Flag> && kRecordable<BeginRendering> && kRecordable<Fill> && kRecordable<CopyBuffer> &&
                  kRecordable<CopyBufferToImage> && kRecordable<CopyImageToBuffer> && kRecordable<ClearColor> && kRecordable<Queries> &&
                  kRecordable<CopyQueryResults> && kRecordable<Timestamp> && kRecordable<BindPipeline> && kRecordable<BindSets> &&
                  kRecordable<PushConstants> && kRecordable<UpdateSets> && kRecordable<Dispatch> && kRecordable<ClearDepth> &&
                  kRecordable<CopyImage> && kRecordable<DispatchIndirect> && kRecordable<Marker> && kRecordable<PushBuffers> &&
                  kRecordable<UpdateBuffer> && kRecordable<HeldDraw> && kRecordable<HostDraw> && kRecordable<Cut>,
              "op records are plain values");
static_assert(kRecordable<VkMemoryBarrier> && kRecordable<VkBufferMemoryBarrier> && kRecordable<VkImageMemoryBarrier> &&
                  kRecordable<VkBufferCopy> && kRecordable<VkBufferImageCopy> && kRecordable<VkImageSubresourceRange> &&
                  kRecordable<VkRenderingAttachmentInfo> && kRecordable<VkWriteDescriptorSet> && kRecordable<VkDescriptorBufferInfo> &&
                  kRecordable<VkDescriptorImageInfo>,
              "the arrays records carry are plain values");

}  // namespace gpu::stream
