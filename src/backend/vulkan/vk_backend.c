#include "vk_backend_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "conv_comp_spv.h"
#include "conv_tiled_comp_spv.h"
#include "conv_dil_comp_spv.h"
#include "conv_tiled_f16_comp_spv.h"
#include "conv_f16_direct_comp_spv.h"
#include "conv_int4_comp_spv.h"
#include "conv_int8w_comp_spv.h"
#include "gemm_coop_f16_comp_spv.h"
#include "gemm_coop_f16_tiled_comp_spv.h"
#include "gemm_coop_f16_tiled64_comp_spv.h"
#include "gemm_coop_f16_tiled64k128_comp_spv.h"
#include "gemm_coop_f16_bn128_comp_spv.h"
#include "gemm_coop_f16_tile128_comp_spv.h"
#include "gemm_int4_coop_tiled64_comp_spv.h"
#include "gemm_conv_f16_tiled64_comp_spv.h"
#include "gemm_int4_conv_tiled64_comp_spv.h"
#include "gemm_int8_conv_tiled64_comp_spv.h"
#include "gemm_int8_conv_w32_comp_spv.h"
#include "gemm_conv_f16_w32_comp_spv.h"
#include "gemm_int4_conv_w32_comp_spv.h"
#include "sgemm_conv_tiled64_comp_spv.h"
#include "sgemm_conv_tiled128_comp_spv.h"
#include "dequant_i32_comp_spv.h"
#include "pixelshuffle_comp_spv.h"
#include "relu_comp_spv.h"
#include "add_comp_spv.h"
#include "mul_comp_spv.h"
#include "clamp_comp_spv.h"
#include "bias_add_comp_spv.h"
#include "act_comp_spv.h"
#include "pool_comp_spv.h"
#include "softmax_ch_comp_spv.h"
#include "channel_affine_comp_spv.h"
#include "resize_comp_spv.h"
#include "transpose_comp_spv.h"
#include "linear_comp_spv.h"
#include "sub_comp_spv.h"
#include "div_comp_spv.h"
#include "binary_bcast_comp_spv.h"
#include "slice_ch_comp_spv.h"
#include "channel_shuffle_comp_spv.h"
#include "elementwise4_comp_spv.h"
#include "gap_reduce_comp_spv.h"
#include "layernorm_ch_comp_spv.h"
#include "convert_f32_to_f16_comp_spv.h"
#include "convert_f16_to_f32_comp_spv.h"
#include "convert_i8_to_f32_comp_spv.h"
#include "dequant_weights_comp_spv.h"
#include "reduce_partials_comp_spv.h"
#include "convert_f32_to_i8_comp_spv.h"
#include "gradw_gemm_f16_tiled64_comp_spv.h"
#include "gradx_gemm_f16_tiled64_comp_spv.h"
#include "gradw_gemm_f16_w32_comp_spv.h"
#include "gradx_gemm_f16_w32_comp_spv.h"
#include "col2im_comp_spv.h"
#include "reduce_bias_grad_comp_spv.h"
#include "gradw_sgemm_comp_spv.h"
#include "winograd_wtransform_comp_spv.h"
#include "winograd_dtransform_comp_spv.h"
#include "winograd_gemm_comp_spv.h"
#include "winograd_inverse_comp_spv.h"
#include "gradx_sgemm_comp_spv.h"
#include "reduce_bias_grad_f32_comp_spv.h"

typedef struct blk_free { size_t offset, size; struct blk_free* next; } blk_free_t;
struct vk_block {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t cap;
    blk_free_t* free_list; /* sorted by offset, coalesced */
    vk_block* next;
};

struct vk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkPipelineCache pipe_cache;
    VkPipeline pipe_conv, pipe_conv_tiled, pipe_conv_dil, pipe_conv_tiled_f16, pipe_conv_f16_direct, pipe_conv_int4, pipe_conv_int8w, pipe_gemm_coop, pipe_gemm_coop_tiled, pipe_gemm_coop_tiled64, pipe_gemm_coop_k128, pipe_gemm_bn128, pipe_gemm_tile128, pipe_gemm_int4, pipe_conv_gemm_f16, pipe_conv_gemm_f16_w32, pipe_conv_gemm_int4, pipe_conv_gemm_int4_w32, pipe_conv_gemm_int8, pipe_conv_gemm_int8_w32, pipe_sgemm, pipe_sgemm128, pipe_gradw, pipe_gradw_w32, pipe_gradw_s, pipe_gradx, pipe_gradx_w32, pipe_gradx_s, pipe_wino_wt, pipe_wino_dt, pipe_wino_gemm, pipe_wino_inv, pipe_col2im, pipe_gbias, pipe_gbias32, pipe_dequant, pipe_convert32, pipe_convert16, pipe_ci8f, pipe_cf8i, pipe_deq_w, pipe_redpart, pipe_ps, pipe_relu, pipe_add, pipe_mul, pipe_clamp, pipe_bias, pipe_act, pipe_pool, pipe_softmax, pipe_caffine, pipe_resize, pipe_transpose, pipe_linear, pipe_sub, pipe_div, pipe_bbcast, pipe_slice_ch, pipe_chshuffle, pipe_ew4, pipe_gap, pipe_ln;
    int has_coop_matrix;
    int has_subgroup_size_control;
    int force_wave32_ok; /* driver allows requiredSubgroupSize=32 for compute */
    uint32_t subgroup_size;
    VkQueryPool time_pool;
    float timestamp_period_ns;
    double last_gpu_ms;    /* accumulated across batch flushes within one execute */
    double segment_gpu_ms;
    VkPipelineLayout layout;
    vk_buffer* all; /* every allocation ever made (freelist = !in_use entries) */
    vk_block* blocks; /* sub-allocator blocks for <=64MB allocations */
    /* Batched recording: when batching, uploads/dispatches record into
       batch_cmd and a single submit+wait happens at vk_batch_end. */
    VkCommandBuffer batch_cmd;
    int batching;
    VkBuffer* pend_bufs;        /* staging buffers to destroy at batch end */
    VkDeviceMemory* pend_mems;
    uint32_t pend_count, pend_cap;
    /* Persistent host-visible staging ring: avoids a buffer+memory alloc
       per transfer (multi-ms on some drivers). Batched uploads rotate slots;
       if a batch would wrap the ring, it flushes (async submit, no wait)
       and starts a fresh batch. */
    VkBuffer stg_buf[64];
    VkDeviceMemory stg_mem[64];
    void* stg_ptr[64]; /* permanently mapped at creation (host-coherent) */
    size_t stg_cap_bytes[64];
    /* Async batch pipeline: flushed batches submit without waiting (bounded
       depth 4) so CPU recording overlaps GPU execution. Deferred cleanup
       (timestamps, cmd buffers, descriptor reset, retire sweep) happens in
       pending_wait_all once the queue is idle. */
    VkCommandBuffer pend_cmds[4];
    VkFence pend_fence[4];
    uint32_t pend_qslot[4];
    uint32_t pend_seq[4];
    uint64_t pend_stg_start[4]; /* stg_total when that batch began */
    uint32_t pending_count;
    VkFence fences[8];          /* round-robin by batch_seq; pending depth 4 < 8 */
    VkFence wait_fence;         /* reusable fence for fence-based submit_wait */
    /* Hazard-tracked barriers: buffers written since the last barrier in the
       current batch. A dispatch only records a pipeline barrier when it
       actually reads a dirty buffer (replaces barrier-per-dispatch). */
    vk_buffer* dirty[128];
    uint32_t dirty_count;
    int transfer_dirty; /* an upload/copy landed since the last barrier (needs TRANSFER->COMPUTE) */
    /* Descriptor ring: sets pre-allocated in bulk at batch_begin (when the
       pool was just reset) instead of one vkAllocateDescriptorSets per
       dispatch. Invalidated whenever the descriptor pool is reset. */
    VkDescriptorSet desc_ring[512];
    uint32_t desc_ring_count, desc_ring_pos;
    uint32_t batch_seq;         /* incremented at every vk_batch_begin */
    uint32_t cur_batch_seq;
    uint32_t time_slot;         /* next timestamp pair to hand out (0..7) */
    uint32_t batch_qslot;
    uint64_t batch_stg_start;
    uint64_t stg_total;         /* monotonic staging acquisitions */
    uint32_t stg_next;
    uint32_t uploads_in_batch;
    /* Dedicated HOST_CACHED download staging: reading WC/uncached host
       memory measured ~11ms/4MB; cached BAR memory is ~50x faster to read. */
    VkBuffer dl_buf;
    VkDeviceMemory dl_mem;
    void* dl_ptr;
    size_t dl_cap_bytes;
};

static uint32_t find_memory(VkPhysicalDevice phys, uint32_t filter, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((filter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    return UINT32_MAX;
}
static vk_buffer* buffer_create(vk_ctx* c, size_t bytes) {
    vk_buffer* b = (vk_buffer*)calloc(1, sizeof(vk_buffer));
    if (!b) return NULL;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c->device, &bi, NULL, &b->buffer) != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkCreateBuffer failed: bytes=%zu\n", bytes); free(b); return NULL; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b->buffer, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &b->memory) != VK_SUCCESS) {
        fprintf(stderr, "[lecnn-vk] buffer alloc failed: bytes=%zu memtype=%u\n", bytes, ai.memoryTypeIndex);
        vkDestroyBuffer(c->device, b->buffer, NULL); free(b); return NULL;
    }
    vkBindBufferMemory(c->device, b->buffer, b->memory, 0);
    b->size = bytes; b->in_use = 1; b->next_free = c->all; c->all = b;
    return b;
}
static void buffer_destroy(vk_ctx* c, vk_buffer* b);
/* ---- block sub-allocator (<=64MB allocations carve from 256MB blocks) ---- */
static vk_block* block_create(vk_ctx* c, size_t cap) {
    vk_block* bl = (vk_block*)calloc(1, sizeof(vk_block));
    if (!bl) return NULL;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = cap;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c->device, &bi, NULL, &bl->buffer) != VK_SUCCESS) { free(bl); return NULL; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, bl->buffer, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &bl->memory) != VK_SUCCESS) {
        vkDestroyBuffer(c->device, bl->buffer, NULL); free(bl); return NULL;
    }
    vkBindBufferMemory(c->device, bl->buffer, bl->memory, 0);
    bl->cap = cap;
    blk_free_t* f = (blk_free_t*)malloc(sizeof(blk_free_t));
    if (!f) { vkDestroyBuffer(c->device, bl->buffer, NULL); vkFreeMemory(c->device, bl->memory, NULL); free(bl); return NULL; }
    f->offset = 0; f->size = cap; f->next = NULL;
    bl->free_list = f;
    bl->next = c->blocks; c->blocks = bl;
    return bl;
}
static void block_free_chunk(vk_block* bl, size_t off, size_t sz) {
    blk_free_t* node = (blk_free_t*)malloc(sizeof(blk_free_t));
    if (!node) return; /* leak chunk on OOM of tiny host alloc (should not happen) */
    node->offset = off; node->size = sz;
    blk_free_t** pp = &bl->free_list;
    while (*pp && (*pp)->offset < off) pp = &(*pp)->next;
    node->next = *pp; *pp = node;
    /* coalesce with next */
    if (node->next && node->offset + node->size == node->next->offset) {
        blk_free_t* nx = node->next;
        node->size += nx->size; node->next = nx->next; free(nx);
    }
    /* coalesce with prev */
    blk_free_t* prev = NULL;
    for (blk_free_t* f = bl->free_list; f && f != node; f = f->next) prev = f;
    if (prev && prev->offset + prev->size == node->offset) {
        prev->size += node->size; prev->next = node->next; free(node);
    }
}
static void suballoc_return(vk_ctx* c, vk_buffer* b) {
    block_free_chunk(b->blk, b->offset, b->size);
    vk_buffer** pp = &c->all;
    while (*pp && *pp != b) pp = &(*pp)->next_free;
    if (*pp == b) *pp = b->next_free;
    free(b);
}
#define LECNN_POOL_RETIRE_BYTES (256u * 1024u * 1024u)
static void pool_trim_large_free_above(vk_ctx* c, size_t min_bytes) {
    vk_buffer* b = c->all;
    while (b) {
        vk_buffer* nx = b->next_free;
        if (!b->in_use && !b->blk && b->size > min_bytes) buffer_destroy(c, b);
        b = nx;
    }
}
static void pool_trim_large_free(vk_ctx* c) { pool_trim_large_free_above(c, LECNN_POOL_RETIRE_BYTES); }
/* Destroy fully-free sub-allocator blocks (free_list coalesced to one chunk
   covering the block). Safe even with async batches pending: a chunk only
   re-enters the free list via the retire sweep after its batch completed,
   so a fully-free block is unreferenced by any submitted command. Returns
   bytes freed. Lets the OOM path recover without draining the GPU queue. */
static size_t pool_trim_blocks(vk_ctx* c) {
    size_t freed = 0;
    vk_block** pp = &c->blocks;
    while (*pp) {
        vk_block* bl = *pp;
        if (bl->free_list && !bl->free_list->next && bl->free_list->size == bl->cap) {
            freed += bl->cap;
            *pp = bl->next;
            vkDestroyBuffer(c->device, bl->buffer, NULL);
            vkFreeMemory(c->device, bl->memory, NULL);
            free(bl->free_list); free(bl);
            continue;
        }
        pp = &bl->next;
    }
    return freed;
}
static lecnn_status pending_wait_all(vk_ctx* c, int full); /* defined with batch code below */
static lecnn_status pending_wait_oldest(vk_ctx* c);
vk_buffer* vk_buffer_acquire(vk_ctx* c, size_t bytes) {
    /* Two tiers:
     * - dedicated buffers (exact-size cache, >64MB or fallback): historical
     *   path; >256MB retired to the driver at batch end.
     * - sub-allocations carving 256MB blocks (<=64MB): fast, bounded memory,
     *   freed chunks quarantined until batch end (never reused sight-unseen
     *   within the batch that recorded readers of the previous contents). */
    for (vk_buffer* b = c->all; b; b = b->next_free)
        if (!b->in_use && !b->blk && b->size == bytes) { b->in_use = 1; return b; }
    if (bytes <= 64u * 1024u * 1024u) {
        size_t need = (bytes + 255) & ~(size_t)255;
        for (vk_block* bl = c->blocks; bl; bl = bl->next) {
            for (blk_free_t** pp = &bl->free_list; *pp; pp = &(*pp)->next) {
                blk_free_t* f = *pp;
                if (f->size < need) continue;
                vk_buffer* b = (vk_buffer*)calloc(1, sizeof(vk_buffer));
                if (!b) return NULL;
                b->buffer = bl->buffer; b->memory = bl->memory;
                b->offset = f->offset; b->size = need; b->blk = bl; b->in_use = 1;
                if (f->size == need) { *pp = f->next; free(f); }
                else { f->offset += need; f->size -= need; }
                b->next_free = c->all; c->all = b;
                return b;
            }
        }
        vk_block* bl = block_create(c, need > (256u * 1024u * 1024u) ? need : (256u * 1024u * 1024u));
        if (bl) return vk_buffer_acquire(c, bytes); /* retry now that a block exists */
        /* block creation failed (OOM): flush/trim/retry via dedicated path below */
    }
    vk_buffer* nb = buffer_create(c, bytes);
    if (!nb) {
        /* OOM recovery, cheapest first: drop fully-free sub-allocator blocks
           (no GPU wait needed), retry; then wait only for the OLDEST pending
           batch at a time (its fence + retire sweep reclaim its buffers),
           keeping younger batches running on the GPU. */
        if (pool_trim_blocks(c) > 0) nb = buffer_create(c, bytes);
        if (!nb) { pool_trim_large_free(c); nb = buffer_create(c, bytes); } /* cached-but-idle large buffers: safe to destroy anytime */
        while (!nb && c->pending_count > 0) {
            if (pending_wait_oldest(c) != LECNN_OK) break;
            /* the sweep may have returned an exact-fit buffer to the cache */
            for (vk_buffer* b = c->all; b && !nb; b = b->next_free)
                if (!b->in_use && !b->blk && b->size == bytes) { b->in_use = 1; nb = b; }
            if (!nb) nb = buffer_create(c, bytes);
        }
    }
    if (!nb) { /* last resort: full drain as before */
        if (c->batching) vk_batch_end(c);
        else pending_wait_all(c, 1);
        pool_trim_large_free(c);
        pool_trim_blocks(c);
        nb = buffer_create(c, bytes);
        if (!nb && bytes <= 64u * 1024u * 1024u) {
            vk_block* bl = block_create(c, 256u * 1024u * 1024u);
            if (bl) nb = vk_buffer_acquire(c, bytes);
        }
    }
    return nb;
}
/* Large buffers are retired, not cached: the exact-fit pool otherwise
 * retains every distinct activation size forever (RRDB at 720p exhausted
 * VRAM). Retired buffers are destroyed at batch end (no pending commands
 * can reference them after submit+wait). */
static void buffer_destroy(vk_ctx* c, vk_buffer* b) {
    /* unlink from all-list */
    vk_buffer** pp = &c->all;
    while (*pp && *pp != b) pp = &(*pp)->next_free;
    if (*pp == b) *pp = b->next_free;
    vkDestroyBuffer(c->device, b->buffer, NULL);
    vkFreeMemory(c->device, b->memory, NULL);
    free(b);
}
void vk_buffer_release(vk_ctx* c, vk_buffer* b) {
    if (!b) return;
    if (b->blk) {
        if (c->batching || c->pending_count) { b->retired = 2; b->retire_batch = c->batching ? c->cur_batch_seq : c->batch_seq; return; }
        suballoc_return(c, b);
        return;
    }
    if (b->size > LECNN_POOL_RETIRE_BYTES) {
        if (c->batching || c->pending_count) { b->retired = 1; b->retire_batch = c->batching ? c->cur_batch_seq : c->batch_seq; return; }
        buffer_destroy(c, b);
        return;
    }
    /* <=256MB dedicated: reusable immediately (queue order: any later use is
       recorded after the last recorded use), matching the original pool. */
    b->in_use = 0;
}
/* Reclaim buffers retired by batches with seq <= upto_seq. A buffer's
   retire_batch is the batch recording its last use, so once that batch's
   fence has signalled, its memory can be destroyed/reused even while later
   batches are still pending or being recorded (queue order guarantees the
   completed batch ran first). */
static void sweep_retired_up_to(vk_ctx* c, uint32_t upto_seq) {
    vk_buffer* b = c->all;
    while (b) {
        vk_buffer* nx = b->next_free;
        if (b->retired && b->retire_batch <= upto_seq) {
            if (b->retired == 1) buffer_destroy(c, b);
            else suballoc_return(c, b);
        }
        b = nx;
    }
}
static void retire_sweep(vk_ctx* c) { sweep_retired_up_to(c, UINT32_MAX); }
void vk_buffer_free_all(vk_ctx* c) {
    if (!c) return;
    vk_buffer* b = c->all;
    while (b) {
        vk_buffer* nx = b->next_free;
        if (!b->blk) { vkDestroyBuffer(c->device, b->buffer, NULL); vkFreeMemory(c->device, b->memory, NULL); }
        free(b); b = nx;
    }
    c->all = NULL;
    vk_block* bl = c->blocks;
    while (bl) {
        vk_block* nx = bl->next;
        while (bl->free_list) { blk_free_t* f = bl->free_list; bl->free_list = f->next; free(f); }
        vkDestroyBuffer(c->device, bl->buffer, NULL);
        vkFreeMemory(c->device, bl->memory, NULL);
        free(bl); bl = nx;
    }
    c->blocks = NULL;
}
static VkCommandBuffer begin_cmd(vk_ctx* c) {
    VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    ai.commandPool = c->cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(c->device, &ai, &cmd) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}
static lecnn_status submit_wait(vk_ctx* c, VkCommandBuffer cmd) {
    VkResult er = vkEndCommandBuffer(cmd);
    if (er != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkEndCommandBuffer failed: %d\n", (int)er); return LECNN_ERR_BACKEND; }
    if (!c->wait_fence) {
        VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(c->device, &fi, NULL, &c->wait_fence) != VK_SUCCESS) return LECNN_ERR_BACKEND;
    }
    vkResetFences(c->device, 1, &c->wait_fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, c->wait_fence);
    if (sr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkQueueSubmit failed: %d\n", (int)sr); return LECNN_ERR_BACKEND; }
    /* Fence wait is much cheaper than vkQueueWaitIdle on WDDM/AMDVLK. */
    VkResult wr = vkWaitForFences(c->device, 1, &c->wait_fence, VK_TRUE, UINT64_MAX);
    if (wr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkWaitForFences failed: %d\n", (int)wr); return LECNN_ERR_BACKEND; }
    vkFreeCommandBuffers(c->device, c->cmd_pool, 1, &cmd);
    return LECNN_OK;
}
/* --- batched recording --- */
static int pend_push(vk_ctx* c, VkBuffer b, VkDeviceMemory m) {
    if (c->pend_count == c->pend_cap) {
        uint32_t nc = c->pend_cap ? c->pend_cap * 2 : 16;
        VkBuffer* nb = (VkBuffer*)realloc(c->pend_bufs, nc * sizeof(VkBuffer));
        VkDeviceMemory* nm = (VkDeviceMemory*)realloc(c->pend_mems, nc * sizeof(VkDeviceMemory));
        if (!nb || !nm) return 0;
        c->pend_bufs = nb; c->pend_mems = nm; c->pend_cap = nc;
    }
    c->pend_bufs[c->pend_count] = b; c->pend_mems[c->pend_count] = m; c->pend_count++;
    return 1;
}
static void pend_destroy_all(vk_ctx* c) {
    for (uint32_t i = 0; i < c->pend_count; i++) {
        vkDestroyBuffer(c->device, c->pend_bufs[i], NULL);
        vkFreeMemory(c->device, c->pend_mems[i], NULL);
    }
    c->pend_count = 0;
}
/* Submit without waiting: recording of the next batch overlaps GPU work. */
static lecnn_status submit_async(vk_ctx* c, VkCommandBuffer cmd, VkFence fence) {
    VkResult er = vkEndCommandBuffer(cmd);
    if (er != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkEndCommandBuffer failed: %d\n", (int)er); return LECNN_ERR_BACKEND; }
    vkResetFences(c->device, 1, &fence); /* previous use of this slot was reaped (depth 4 < 8 slots) */
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, fence);
    if (sr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkQueueSubmit failed: %d\n", (int)sr); return LECNN_ERR_BACKEND; }
    return LECNN_OK;
}
static void reap_one_ts(vk_ctx* c, uint32_t qslot) {
    if (c->time_pool && c->timestamp_period_ns > 0) {
        uint64_t ts[2] = { 0, 0 };
        double seg = 0; /* never accumulate a stale segment on read failure */
        if (vkGetQueryPoolResults(c->device, c->time_pool, qslot * 2, 2, sizeof(ts), ts,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS && ts[1] >= ts[0])
            seg = (double)(ts[1] - ts[0]) * c->timestamp_period_ns / 1e6;
        c->segment_gpu_ms = seg;
        c->last_gpu_ms += seg;
    }
}
/* Wait for only the oldest pending batch, reap it, and reclaim buffers it
   retired. Safe mid-batch (see sweep_retired_up_to). Younger pending batches
   keep running on the GPU while recording resumes. */
static lecnn_status pending_wait_oldest(vk_ctx* c) {
    if (!c || !c->pending_count) return LECNN_OK;
    VkFence f = c->pend_fence[0];
    if (vkWaitForFences(c->device, 1, &f, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return LECNN_ERR_BACKEND;
    reap_one_ts(c, c->pend_qslot[0]);
    vkFreeCommandBuffers(c->device, c->cmd_pool, 1, &c->pend_cmds[0]);
    uint32_t seqdone = c->pend_seq[0];
    for (uint32_t i = 1; i < c->pending_count; i++) {
        c->pend_cmds[i - 1] = c->pend_cmds[i];
        c->pend_fence[i - 1] = c->pend_fence[i];
        c->pend_qslot[i - 1] = c->pend_qslot[i];
        c->pend_seq[i - 1] = c->pend_seq[i];
        c->pend_stg_start[i - 1] = c->pend_stg_start[i];
    }
    c->pending_count--;
    sweep_retired_up_to(c, seqdone);
    pool_trim_blocks(c);
    return LECNN_OK;
}
/* Reap finished pending batches (caller has idled the queue). Timestamps and
   cmd buffers are always safe to reclaim. Descriptor-pool reset and the
   retire sweep are NOT safe mid-batch (the in-progress batch_cmd already
   recorded descriptor sets / may still reference quarantined buffers), so
   those only run on a full reap while not batching. */
static void pending_reap(vk_ctx* c, int full) {
    for (uint32_t i = 0; i < c->pending_count; i++) {
        reap_one_ts(c, c->pend_qslot[i]);
        vkFreeCommandBuffers(c->device, c->cmd_pool, 1, &c->pend_cmds[i]);
    }
    c->pending_count = 0;
    if (full) {
        pend_destroy_all(c);
        vkResetDescriptorPool(c->device, c->desc_pool, 0);
        c->desc_ring_count = 0; c->desc_ring_pos = 0; /* ring sets died with the pool reset */
        retire_sweep(c);
        pool_trim_blocks(c); /* hand fully-free blocks' VRAM back to the driver */
        pool_trim_large_free_above(c, LECNN_POOL_RETIRE_BYTES); /* bound cross-execute retention of huge buffers */
    }
}
static lecnn_status pending_wait_all(vk_ctx* c, int full) {
    if (!c) return LECNN_ERR_BACKEND;
    if (c->pending_count) {
        /* Wait on the batches' own fences (cheaper than vkQueueWaitIdle) */
        if (vkWaitForFences(c->device, c->pending_count, c->pend_fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
            return LECNN_ERR_BACKEND;
    }
    pending_reap(c, full);
    return LECNN_OK;
}
lecnn_status vk_batch_begin(vk_ctx* c) {
    if (!c || c->batching) return LECNN_ERR_BACKEND;
    if (c->pending_count >= 4) { /* defensive bound (flush enforces depth 2) */
        lecnn_status st = pending_wait_oldest(c);
        if (st != LECNN_OK) return st;
    }
    if (!c->pending_count) {
        vkResetDescriptorPool(c->device, c->desc_pool, 0); /* no live cmd references sets now */
        /* bulk-allocate the descriptor ring for this batch */
        extern VkDescriptorSetLayout g_set_layout;
        VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dai.descriptorPool = c->desc_pool; dai.descriptorSetCount = 512;
        VkDescriptorSetLayout set_layouts[512];
        for (uint32_t i = 0; i < 512; i++) set_layouts[i] = g_set_layout;
        dai.pSetLayouts = set_layouts;
        c->desc_ring_count = 0; /* ring disabled: bulk-alloc path crashes AMDVLK on ESRGAN (bisected); per-dispatch alloc retained */
        c->desc_ring_pos = 0;
    }
    c->dirty_count = 0;
    c->transfer_dirty = 0;
    c->batch_cmd = begin_cmd(c);
    if (!c->batch_cmd) return LECNN_ERR_BACKEND;
    c->batching = 1;
    c->uploads_in_batch = 0;
    c->cur_batch_seq = ++c->batch_seq;
    c->batch_qslot = c->time_slot;
    c->time_slot = (c->time_slot + 1) % 8;
    c->batch_stg_start = c->stg_total;
    if (c->time_pool) vkCmdResetQueryPool(c->batch_cmd, c->time_pool, c->batch_qslot * 2, 2);
    if (c->time_pool) vkCmdWriteTimestamp(c->batch_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->time_pool, c->batch_qslot * 2);
    return LECNN_OK;
}
/* Submit the in-progress batch async and move it to the pending queue. */
static lecnn_status submit_current_batch(vk_ctx* c) {
    if (c->pending_count >= 1) { /* depth 1: deeper pipelines pin too much VRAM at 720p (OOM drains) */
        lecnn_status st = pending_wait_oldest(c);
        if (st != LECNN_OK) return st;
    }
    if (c->time_pool) vkCmdWriteTimestamp(c->batch_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->time_pool, c->batch_qslot * 2 + 1);
    VkFence fence = c->fences[c->cur_batch_seq & 7];
    lecnn_status st = submit_async(c, c->batch_cmd, fence);
    if (st != LECNN_OK) return st;
    c->pend_cmds[c->pending_count] = c->batch_cmd;
    c->pend_fence[c->pending_count] = fence;
    c->pend_qslot[c->pending_count] = c->batch_qslot;
    c->pend_seq[c->pending_count] = c->cur_batch_seq;
    c->pend_stg_start[c->pending_count] = c->batch_stg_start;
    c->pending_count++;
    c->batch_cmd = VK_NULL_HANDLE;
    c->batching = 0;
    c->uploads_in_batch = 0;
    return LECNN_OK;
}
/* End the current batch and submit it async, then immediately begin a new
   batch so host recording overlaps GPU execution of the flushed work. */
static lecnn_status batch_flush_async(vk_ctx* c) {
    lecnn_status st = submit_current_batch(c);
    if (st != LECNN_OK) return st;
    return vk_batch_begin(c);
}
lecnn_status vk_batch_end(vk_ctx* c) {
    if (!c) return LECNN_ERR_BACKEND;
    lecnn_status st = LECNN_OK;
    if (c->batching) st = submit_current_batch(c);
    lecnn_status wst = pending_wait_all(c, 1); /* final wait: readback may follow */
    return st != LECNN_OK ? st : wst;
}
double vk_last_gpu_ms(vk_ctx* c) { return c ? c->last_gpu_ms : 0.0; }
void vk_timing_reset(vk_ctx* c) { if (c) c->last_gpu_ms = 0.0; }
static VkCommandBuffer record_cmd(vk_ctx* c) { return c->batching ? c->batch_cmd : begin_cmd(c); }
static lecnn_status finish_cmd(vk_ctx* c, VkCommandBuffer cmd) {
    if (c->batching) return LECNN_OK; /* submitted together at batch end */
    return submit_wait(c, cmd);
}
static void dirty_add(vk_ctx* c, vk_buffer* b) {
    if (!b) return;
    for (uint32_t i = 0; i < c->dirty_count; i++) if (c->dirty[i] == b) return;
    if (c->dirty_count < 128) c->dirty[c->dirty_count++] = b;
}
static int dirty_contains(vk_ctx* c, const vk_buffer* b) {
    if (!b) return 0;
    for (uint32_t i = 0; i < c->dirty_count; i++) if (c->dirty[i] == b) return 1;
    return 0;
}
static void batch_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL);
}
/* Returns a mapped staging slot with capacity >= bytes (grows on demand). */
#define LECNN_STG_RING 64
static void* staging_acquire(vk_ctx* c, uint32_t* slot_out, size_t bytes) {
    /* Host-write hazard: a slot used by a still-running async batch must not
       be overwritten (memcpy below races the GPU's reads of the copy source).
       Reuse only happens after RING acquisitions; wait for just the oldest
       pending batches (fence + per-batch retire sweep, safe mid-batch). */
    while (c->pending_count && (c->stg_total - c->pend_stg_start[0] >= LECNN_STG_RING)) {
        if (pending_wait_oldest(c) != LECNN_OK) break;
    }
    uint32_t slot = (uint32_t)(c->stg_total++ % LECNN_STG_RING);
    c->stg_next = (uint32_t)c->stg_total;
    *slot_out = slot;
    if (c->stg_cap_bytes[slot] < bytes) {
        if (c->stg_buf[slot]) { vkUnmapMemory(c->device, c->stg_mem[slot]); vkDestroyBuffer(c->device, c->stg_buf[slot], NULL); vkFreeMemory(c->device, c->stg_mem[slot], NULL); c->stg_buf[slot] = VK_NULL_HANDLE; c->stg_ptr[slot] = NULL; }
        VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bi.size = bytes; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(c->device, &bi, NULL, &c->stg_buf[slot]) != VK_SUCCESS) return NULL;
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->device, c->stg_buf[slot], &mr);
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &c->stg_mem[slot]) != VK_SUCCESS) return NULL;
        vkBindBufferMemory(c->device, c->stg_buf[slot], c->stg_mem[slot], 0);
        if (vkMapMemory(c->device, c->stg_mem[slot], 0, VK_WHOLE_SIZE, 0, &c->stg_ptr[slot]) != VK_SUCCESS) return NULL;
        c->stg_cap_bytes[slot] = bytes;
    }
    return c->stg_ptr[slot];
}
lecnn_status vk_upload(vk_ctx* c, vk_buffer* dst, const void* host, size_t bytes) {
    if (!bytes) return LECNN_OK;
    if (c->batching && c->uploads_in_batch >= 32) { /* async flush; recording continues in a fresh batch */
        lecnn_status bst = batch_flush_async(c);
        if (bst != LECNN_OK) return bst;
    }
    uint32_t slot;
    void* p = staging_acquire(c, &slot, bytes);
    if (!p) return LECNN_ERR_BACKEND;
    memcpy(p, host, bytes);
    VkCommandBuffer cmd = record_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    VkBufferCopy region = { 0, dst->offset, bytes };
    vkCmdCopyBuffer(cmd, c->stg_buf[slot], dst->buffer, 1, &region);
    if (c->batching) { c->uploads_in_batch++; dirty_add(c, dst); c->transfer_dirty = 1; return LECNN_OK; }
    return submit_wait(c, cmd);
}
lecnn_status vk_copy_device(vk_ctx* c, vk_buffer* dst, const vk_buffer* src, size_t bytes) {
    return vk_copy_region(c, dst, 0, src, 0, bytes);
}
lecnn_status vk_copy_region(vk_ctx* c, vk_buffer* dst, size_t dst_off, const vk_buffer* src, size_t src_off, size_t bytes) {
    VkCommandBuffer cmd = record_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    if (c->batching) { batch_barrier(cmd); c->dirty_count = 0; } /* TEMP bisect: always barrier */
    VkBufferCopy region = { src_off + src->offset, dst_off + dst->offset, bytes };
    vkCmdCopyBuffer(cmd, src->buffer, dst->buffer, 1, &region);
    if (c->batching) { dirty_add(c, dst); c->transfer_dirty = 1; }
    return finish_cmd(c, cmd);
}
lecnn_status vk_download(vk_ctx* c, const vk_buffer* src, void* host, size_t bytes) {
    if (c->batching) { /* host readback requires completed submission */
        lecnn_status bst = vk_batch_end(c);
        if (bst != LECNN_OK) return bst;
    } else if (c->pending_count) {
        lecnn_status bst = pending_wait_all(c, 1);
        if (bst != LECNN_OK) return bst;
    }
    if (!bytes) return LECNN_OK;
    if (c->dl_cap_bytes < bytes) {
        if (c->dl_buf) { vkUnmapMemory(c->device, c->dl_mem); vkDestroyBuffer(c->device, c->dl_buf, NULL); vkFreeMemory(c->device, c->dl_mem, NULL); c->dl_buf = VK_NULL_HANDLE; }
        VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bi.size = bytes; bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(c->device, &bi, NULL, &c->dl_buf) != VK_SUCCESS) return LECNN_ERR_BACKEND;
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->device, c->dl_buf, &mr);
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &c->dl_mem) != VK_SUCCESS) { vkDestroyBuffer(c->device, c->dl_buf, NULL); c->dl_buf = VK_NULL_HANDLE; return LECNN_ERR_BACKEND; }
        vkBindBufferMemory(c->device, c->dl_buf, c->dl_mem, 0);
        if (vkMapMemory(c->device, c->dl_mem, 0, VK_WHOLE_SIZE, 0, &c->dl_ptr) != VK_SUCCESS) return LECNN_ERR_BACKEND;
        c->dl_cap_bytes = bytes;
    }
    VkMappedMemoryRange range = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, c->dl_mem, 0, bytes };
    vkFlushMappedMemoryRanges(c->device, 1, &range); /* harmless if already coherent */
    VkCommandBuffer cmd = begin_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    VkBufferCopy region = { src->offset, 0, bytes };
    vkCmdCopyBuffer(cmd, src->buffer, c->dl_buf, 1, &region);
    lecnn_status st = submit_wait(c, cmd);
    if (st == LECNN_OK) {
        vkInvalidateMappedMemoryRanges(c->device, 1, &range);
        memcpy(host, c->dl_ptr, bytes);
    }
    return st;
}
lecnn_status vk_download_many(vk_ctx* c, const vk_buffer** srcs, const size_t* sizes, uint32_t n, void* host) {
    if (c->batching) {
        lecnn_status bst = vk_batch_end(c);
        if (bst != LECNN_OK) return bst;
    } else if (c->pending_count) {
        lecnn_status bst = pending_wait_all(c, 1);
        if (bst != LECNN_OK) return bst;
    }
    size_t total = 0;
    for (uint32_t i = 0; i < n; i++) total += sizes[i];
    if (!total) return LECNN_OK;
    if (c->dl_cap_bytes < total) {
        if (c->dl_buf) { vkUnmapMemory(c->device, c->dl_mem); vkDestroyBuffer(c->device, c->dl_buf, NULL); vkFreeMemory(c->device, c->dl_mem, NULL); c->dl_buf = VK_NULL_HANDLE; }
        VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        bi.size = total; bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(c->device, &bi, NULL, &c->dl_buf) != VK_SUCCESS) return LECNN_ERR_BACKEND;
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->device, c->dl_buf, &mr);
        VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &c->dl_mem) != VK_SUCCESS) { vkDestroyBuffer(c->device, c->dl_buf, NULL); c->dl_buf = VK_NULL_HANDLE; return LECNN_ERR_BACKEND; }
        vkBindBufferMemory(c->device, c->dl_buf, c->dl_mem, 0);
        if (vkMapMemory(c->device, c->dl_mem, 0, VK_WHOLE_SIZE, 0, &c->dl_ptr) != VK_SUCCESS) return LECNN_ERR_BACKEND;
        c->dl_cap_bytes = total;
    }
    VkCommandBuffer cmd = begin_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    size_t off = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!sizes[i]) continue;
        VkBufferCopy region = { srcs[i]->offset, off, sizes[i] };
        vkCmdCopyBuffer(cmd, srcs[i]->buffer, c->dl_buf, 1, &region);
        off += sizes[i];
    }
    lecnn_status st = submit_wait(c, cmd);
    if (st == LECNN_OK) {
        VkMappedMemoryRange range = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, c->dl_mem, 0, total };
        vkInvalidateMappedMemoryRanges(c->device, 1, &range);
        memcpy(host, c->dl_ptr, total);
    }
    return st;
}
static lecnn_status dispatch(vk_ctx* c, VkPipeline pipe, vk_buffer* b0, vk_buffer* b1, vk_buffer* b2, vk_buffer* b3, vk_buffer* b4,
                             const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    extern VkDescriptorSetLayout g_set_layout;
    VkDescriptorSet ds;
    if (c->batching && c->desc_ring_pos < c->desc_ring_count) {
        ds = c->desc_ring[c->desc_ring_pos++];
    } else {
        VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dai.descriptorPool = c->desc_pool; dai.descriptorSetCount = 1;
        VkDescriptorSetLayout set_layouts[1];
        set_layouts[0] = g_set_layout;
        dai.pSetLayouts = set_layouts;
        VkResult dar = vkAllocateDescriptorSets(c->device, &dai, &ds);
        if (dar != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkAllocateDescriptorSets failed: %d\n", (int)dar); return LECNN_ERR_BACKEND; }
    }
    vk_buffer* bufs[5] = { b0, b1, b2, b3, b4 };
    VkDescriptorBufferInfo binfos[5]; VkWriteDescriptorSet writes[5]; uint32_t nw = 0;
    for (uint32_t i = 0; i < 5; i++) {
        if (!bufs[i]) continue;
        binfos[i] = (VkDescriptorBufferInfo){ bufs[i]->buffer, bufs[i]->offset, bufs[i]->size };
        writes[nw] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[nw].dstSet = ds; writes[nw].dstBinding = i; writes[nw].descriptorCount = 1;
        writes[nw].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[nw].pBufferInfo = &binfos[i];
        nw++;
    }
    vkUpdateDescriptorSets(c->device, nw, writes, 0, NULL);
    VkCommandBuffer cmd = record_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    if (c->batching) {
        if (c->transfer_dirty) {
            batch_barrier(cmd);
            c->transfer_dirty = 0;
        } else {
            VkMemoryBarrier mb2 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb2, 0, NULL, 0, NULL);
        }
        c->dirty_count = 0;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    vkCmdDispatch(cmd, gx, gy, gz);
    if (c->batching) {
        dirty_add(c, b3 ? b3 : b0);
        return LECNN_OK; /* descriptor pool reset at batch end */
    }
    lecnn_status st = submit_wait(c, cmd);
    /* queue is idle now, so any async-pending batches are done too: full reap
       (incl. descriptor-pool reset) is safe here. */
    pending_wait_all(c, 1);
    return st;
}
VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
static VkPipeline make_pipeline_ss(vk_ctx* c, const uint32_t* spv, size_t words, uint32_t required_subgroup_size) {
    VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    sci.codeSize = words * 4; sci.pCode = spv;
    VkShaderModule mod; if (vkCreateShaderModule(c->device, &sci, NULL, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = mod; stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT };
    req.requiredSubgroupSize = required_subgroup_size;
    if (required_subgroup_size) stage.pNext = &req;
    VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage = stage; pci.layout = c->layout; pci.basePipelineHandle = VK_NULL_HANDLE;
    VkPipeline pipe;
    VkResult r = vkCreateComputePipelines(c->device, c->pipe_cache, 1, &pci, NULL, &pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    return r == VK_SUCCESS ? pipe : VK_NULL_HANDLE;
}
static VkPipeline make_pipeline(vk_ctx* c, const uint32_t* spv, size_t words) {
    return make_pipeline_ss(c, spv, words, 0);
}
typedef struct { uint32_t n, cin, h, w, cout, kh, kw, sh, sw; int32_t ph, pw; uint32_t relu; uint32_t groups; uint32_t ocb; } conv_push_t;
typedef struct { uint32_t n, cin, h, w, r, cout; } ps_push_t;
typedef struct { uint32_t count; float alpha; } relu_push_t;
typedef struct { uint32_t count; } add_push_t;
typedef struct { uint32_t count; float lo; float hi; } clamp_push_t;

typedef struct { uint32_t cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw; int32_t ph, pw; } conv_gemm_push_t;
typedef struct { conv_gemm_push_t g; float act_scale; uint32_t relu; } conv_gemm_fused_push_t;
lecnn_status vk_dispatch_conv(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                              uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                              uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, uint32_t relu, uint32_t groups) {
    uint32_t grp = groups ? groups : 1;
    conv_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, grp, 0 };
    uint32_t hout = (h + 2u * (uint32_t)ph - kh) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - kw) / sw + 1;
    /* SGEMM implicit GEMM for dense stride-1 shapes (n==1); bounds-guarded
       tiles + ceil grids handle any cout/HWout/ktot. */
    if (grp == 1 && sh == 1 && sw == 1 && n == 1 && bias && cin >= 16 && cout >= 32) {
        typedef struct { conv_gemm_push_t g; uint32_t relu; uint32_t grid_m, grid_n; } sgemm_push_t;
        if (c->pipe_sgemm128 && cout % 128 == 0) {
            sgemm_push_t sp = { { cout, hout * wout, cin * kh * kw, cin, h, wd, hout, wout, kh, kw, ph, pw }, relu,
                                cout / 128, ((hout * wout) + 63) / 64 };
            return dispatch(c, c->pipe_sgemm128, w, in, bias, out, NULL, &sp, sizeof(sp),
                            (cout / 128) * (((hout * wout) + 63) / 64), 1, 1);
        }
        if (c->pipe_sgemm) {
            sgemm_push_t sp = { { cout, hout * wout, cin * kh * kw, cin, h, wd, hout, wout, kh, kw, ph, pw }, relu,
                                (cout + 63) / 64, ((hout * wout) + 63) / 64 };
            return dispatch(c, c->pipe_sgemm, w, in, bias, out, NULL, &sp, sizeof(sp),
                            ((cout + 63) / 64) * (((hout * wout) + 63) / 64), 1, 1);
        }
    }
    /* NOTE: the shared-memory tiled kernel (pipe_conv_tiled) is DISABLED:
       on AMDVLK it deterministically corrupts outputs for oc-groups >= 1 in
       partial edge workgroups (wout%16!=0) — verified vs CPU on ResNet-18
       shapes. The direct OCB kernel below is correct; re-enable only with a
       fixed shader + odd-size regression tests. */
    /* Output-channel blocking x4 reuses each input load for 4 output channels.
       Only valid for dense conv (single group, one thread never crosses groups). */
    uint32_t ocb = (grp == 1 && cout % 4 == 0) ? 4 : 1;
    p.ocb = ocb;
    return dispatch(c, c->pipe_conv, in, w, bias, out, NULL, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / ocb));
}
typedef struct { uint32_t cout, cin, count; } wino_wt_push_t;
typedef struct { uint32_t cin, hin, win, hout, wout; int32_t ph, pw; uint32_t tiles_w; } wino_dt_push_t;
typedef struct { uint32_t cout, tiles, cin; uint32_t grid_m, grid_n; } wino_gemm_push_t;
typedef struct { uint32_t cout, hout, wout, tiles_w, relu; } wino_inv_push_t;
/* Winograd F(2,3) FP32 conv (dense, k=3x3, stride 1, dilation 1, n==1).
 * Workspace: U (16*cout*cin), D (16*cin*tiles), M (16*cout*tiles) floats. */
lecnn_status vk_dispatch_conv_winograd(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                       uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                       uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                       uint32_t relu, uint32_t groups, uint32_t dil_h, uint32_t dil_w) {
    if (!c->pipe_wino_wt || !c->pipe_wino_dt || !c->pipe_wino_gemm || !c->pipe_wino_inv) return LECNN_ERR_UNSUPPORTED;
    if (n != 1 || kh != 3 || kw != 3 || sh != 1 || sw != 1 || (groups ? groups : 1) != 1 || dil_h != 1 || dil_w != 1 || !bias)
        return LECNN_ERR_UNSUPPORTED;
    uint32_t hout = h + 2u * (uint32_t)ph - kh + 1;
    uint32_t wout = wd + 2u * (uint32_t)pw - kw + 1;
    uint32_t th = (hout + 1) / 2, tw = (wout + 1) / 2;
    uint32_t tiles = th * tw;
    vk_buffer* ubuf = vk_buffer_acquire(c, (size_t)16 * cout * cin * 4);
    vk_buffer* dbuf = vk_buffer_acquire(c, (size_t)16 * cin * tiles * 4);
    vk_buffer* mbuf = vk_buffer_acquire(c, (size_t)16 * cout * tiles * 4);
    if (!ubuf || !dbuf || !mbuf) {
        if (ubuf) vk_buffer_release(c, ubuf);
        if (dbuf) vk_buffer_release(c, dbuf);
        if (mbuf) vk_buffer_release(c, mbuf);
        return LECNN_ERR_UNSUPPORTED;
    }
    lecnn_status st;
    {   /* weight transform */
        wino_wt_push_t p = { cout, cin, cout * cin };
        st = dispatch(c, c->pipe_wino_wt, w, NULL, NULL, ubuf, NULL, &p, sizeof(p),
                      ((cout * cin) + 255) / 256, 1, 1);
    }
    if (st == LECNN_OK) { /* input transform */
        wino_dt_push_t p = { cin, h, wd, hout, wout, ph, pw, tw };
        uint32_t cnt = cin * tiles;
        st = dispatch(c, c->pipe_wino_dt, in, NULL, NULL, dbuf, NULL, &p, sizeof(p), (cnt + 255) / 256, 1, 1);
    }
    if (st == LECNN_OK) { /* batched GEMM over xi */
        uint32_t gm = (cout + 63) / 64, gn = (tiles + 63) / 64;
        wino_gemm_push_t p = { cout, tiles, cin, gm, gn };
        st = dispatch(c, c->pipe_wino_gemm, ubuf, dbuf, NULL, mbuf, NULL, &p, sizeof(p), gm * gn, 1, 16);
    }
    if (st == LECNN_OK) { /* inverse transform + bias/relu */
        wino_inv_push_t p = { cout, hout, wout, tw, relu };
        uint32_t cnt = cout * tiles;
        st = dispatch(c, c->pipe_wino_inv, mbuf, bias, NULL, out, NULL, &p, sizeof(p), (cnt + 255) / 256, 1, 1);
    }
    vk_buffer_release(c, ubuf);
    vk_buffer_release(c, dbuf);
    vk_buffer_release(c, mbuf);
    return st;
}
typedef struct { uint32_t n, cin, h, w, cout, kh, kw, sh, sw; int32_t ph, pw; uint32_t relu; uint32_t groups; uint32_t ocb; uint32_t dil_h, dil_w; } conv_dil_push_t;
lecnn_status vk_dispatch_conv_dil(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                 uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                 uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                 uint32_t relu, uint32_t groups, uint32_t dil_h, uint32_t dil_w) {
    if (!c->pipe_conv_dil) return LECNN_ERR_UNSUPPORTED;
    uint32_t grp = groups ? groups : 1;
    uint32_t ocb = (grp == 1 && cout % 4 == 0) ? 4 : 1;
    conv_dil_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, grp, ocb, dil_h, dil_w };
    uint32_t hout = (h + 2u * (uint32_t)ph - ((kh - 1) * dil_h + 1)) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - ((kw - 1) * dil_w + 1)) / sw + 1;
    return dispatch(c, c->pipe_conv_dil, in, w, bias, out, NULL, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / ocb));
}
lecnn_status vk_dispatch_conv_tiled_f16(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                        uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                        uint32_t kh, uint32_t kw, int32_t ph, int32_t pw, uint32_t relu) {
    if (!c->pipe_conv_tiled_f16) { fprintf(stderr, "[lecnn-vk] tiled_f16 pipeline is NULL (creation failed?)\n"); return LECNN_ERR_UNSUPPORTED; }
    if (kh > 5 || kw > 5 || cout % 4) return LECNN_ERR_UNSUPPORTED;
    conv_push_t p = { n, cin, h, wd, cout, kh, kw, 1, 1, ph, pw, relu, 1, 4 };
    uint32_t hout = (h + 2u * (uint32_t)ph - kh) + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - kw) + 1;
    lecnn_status st = dispatch(c, c->pipe_conv_tiled_f16, in, w, bias, out, NULL, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / 4));
    if (st != LECNN_OK) fprintf(stderr, "[lecnn-vk] tiled_f16 dispatch failed status=%d cout=%u kh=%u kw=%u\n", (int)st, cout, kh, kw);
    return st;
}
lecnn_status vk_dispatch_conv_f16_direct(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                         uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                         uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                                         int32_t ph, int32_t pw, uint32_t relu, uint32_t groups) {
    if (!c->pipe_conv_f16_direct) return LECNN_ERR_UNSUPPORTED;
    conv_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, groups ? groups : 1, 1 };
    uint32_t hout = (h + 2u * (uint32_t)ph - kh) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - kw) / sw + 1;
    return dispatch(c, c->pipe_conv_f16_direct, in, w, bias, out, NULL, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * cout);
}
lecnn_status vk_dispatch_conv_int4(vk_ctx* c, vk_buffer* in, vk_buffer* wpacked, vk_buffer* scales,
                                   vk_buffer* bias, vk_buffer* out,
                                   uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                   uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                   uint32_t relu, uint32_t dil_h, uint32_t dil_w) {
    if (!c->pipe_conv_int4) return LECNN_ERR_UNSUPPORTED;
    uint32_t ocb = (cout % 4 == 0) ? 4 : 1;
    conv_dil_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, 1, ocb, dil_h, dil_w };
    uint32_t hout = (h + 2u * (uint32_t)ph - ((kh - 1) * dil_h + 1)) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - ((kw - 1) * dil_w + 1)) / sw + 1;
    return dispatch(c, c->pipe_conv_int4, in, wpacked, scales, bias, out, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / ocb));
}
lecnn_status vk_dispatch_conv_int8w(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* scales,
                                    vk_buffer* bias, vk_buffer* out,
                                    uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                    uint32_t relu, uint32_t groups, uint32_t dil_h, uint32_t dil_w) {
    if (!c->pipe_conv_int8w) return LECNN_ERR_UNSUPPORTED;
    uint32_t grp = groups ? groups : 1;
    uint32_t ocb = (grp == 1 && cout % 4 == 0) ? 4 : 1;
    conv_dil_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, grp, ocb, dil_h, dil_w };
    uint32_t hout = (h + 2u * (uint32_t)ph - ((kh - 1) * dil_h + 1)) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - ((kw - 1) * dil_w + 1)) / sw + 1;
    return dispatch(c, c->pipe_conv_int8w, in, w, scales, bias, out, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / ocb));
}
typedef struct { uint32_t M, N, K; uint32_t grid_m, grid_n; } gemm_push_t;
int vk_has_coop_matrix(vk_ctx* c) { return c && c->has_coop_matrix && c->pipe_gemm_coop != VK_NULL_HANDLE; }
int vk_subgroup_size(vk_ctx* c) { return c ? (int)c->subgroup_size : 0; }
typedef struct { conv_gemm_push_t g; uint32_t relu; } conv_gemm_relu_push_t;
lecnn_status vk_dispatch_conv_gemm_f16_fused(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias,
                                             vk_buffer* out, uint32_t cin, uint32_t hin, uint32_t win,
                                             uint32_t cout, uint32_t kh, uint32_t kw,
                                             int32_t ph, int32_t pw, uint32_t relu) {
    uint32_t hout = hin + 2u * (uint32_t)ph - kh + 1;
    uint32_t wout = win + 2u * (uint32_t)pw - kw + 1;
    uint32_t ktot = cin * kh * kw;
    uint32_t hwout = hout * wout;
    if ((cout % 64) || (hwout % 64) || (ktot % 16)) return LECNN_ERR_UNSUPPORTED;
    conv_gemm_relu_push_t p = { { cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw, ph, pw }, relu };
    if (c->force_wave32_ok && c->pipe_conv_gemm_f16_w32)
        return dispatch(c, c->pipe_conv_gemm_f16_w32, w, in, bias, out, NULL, &p, sizeof(p),
                        (cout / 64), (hwout / 64), 1);
    if (!c->pipe_conv_gemm_f16 || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    return dispatch(c, c->pipe_conv_gemm_f16, w, in, bias, out, NULL, &p, sizeof(p),
                    (cout / 64), (hwout / 64), 1);
}
lecnn_status vk_dispatch_gradw_gemm_f16(vk_ctx* c, vk_buffer* gout, vk_buffer* x, vk_buffer* gw,
                                        uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                        uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw) {
    uint32_t ktot = cin * kh * kw, hwout = hout * wout;
    if ((cout % 64) || (ktot % 64) || (hwout % 64)) return LECNN_ERR_UNSUPPORTED;
    conv_gemm_push_t p = { cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw, ph, pw };
    if (c->force_wave32_ok && c->pipe_gradw_w32)
        return dispatch(c, c->pipe_gradw_w32, gout, x, NULL, gw, NULL, &p, sizeof(p), (cout / 64), (ktot / 64), 1);
    if (!c->pipe_gradw || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    return dispatch(c, c->pipe_gradw, gout, x, NULL, gw, NULL, &p, sizeof(p), (cout / 64), (ktot / 64), 1);
}
lecnn_status vk_dispatch_gradx_gemm_f16(vk_ctx* c, vk_buffer* w, vk_buffer* gout, vk_buffer* gimg,
                                        uint32_t cout, uint32_t ktot, uint32_t hwout) {
    if ((cout % 64) || (ktot % 64) || (hwout % 64)) return LECNN_ERR_UNSUPPORTED;
    gemm_push_t p = { ktot, hwout, cout };
    if (c->force_wave32_ok && c->pipe_gradx_w32)
        return dispatch(c, c->pipe_gradx_w32, w, gout, NULL, gimg, NULL, &p, sizeof(p), (ktot / 64), (hwout / 64), 1);
    if (!c->pipe_gradx || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    return dispatch(c, c->pipe_gradx, w, gout, NULL, gimg, NULL, &p, sizeof(p), (ktot / 64), (hwout / 64), 1);
}
typedef struct { conv_gemm_push_t g; uint32_t nchunks; } gradw_push_t;
lecnn_status vk_dispatch_gradw_sgemm(vk_ctx* c, vk_buffer* gout, vk_buffer* x, vk_buffer* gw,
                                     uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                     uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw) {
    if (!c->pipe_gradw_s) return LECNN_ERR_UNSUPPORTED;
    uint32_t ktot = cin * kh * kw, hwout = hout * wout;
    uint32_t gm = (cout + 63) / 64, gn = (ktot + 63) / 64;
    /* Split-K over HW: gradW grids are tiny (cout x ktot tiles); parallelize
       the long HW reduction across chunks, then reduce partials. */
    uint32_t tiles = gm * gn;
    uint32_t chunks = 512 / (tiles ? tiles : 1);
    if (chunks > 16) chunks = 16;
    if (chunks > hwout / 16) chunks = hwout / 16 ? hwout / 16 : 1;
    if (chunks <= 1 || !c->pipe_redpart) {
        gradw_push_t p = { { cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw, ph, pw }, 1 };
        return dispatch(c, c->pipe_gradw_s, gout, x, NULL, gw, NULL, &p, sizeof(p), gm, gn, 1);
    }
    vk_buffer* part = vk_buffer_acquire(c, (size_t)chunks * cout * ktot * 4);
    if (!part) return LECNN_ERR_UNSUPPORTED;
    gradw_push_t p = { { cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw, ph, pw }, chunks };
    lecnn_status st = dispatch(c, c->pipe_gradw_s, gout, x, NULL, part, NULL, &p, sizeof(p), gm, gn, chunks);
    if (st == LECNN_OK) {
        typedef struct { uint32_t count; uint32_t chunks; } redpart_push_t;
        redpart_push_t rp = { cout * ktot, chunks };
        uint64_t cnt = (uint64_t)cout * ktot;
        st = dispatch(c, c->pipe_redpart, part, NULL, NULL, gw, NULL, &rp, sizeof(rp),
                      (uint32_t)((cnt + 255) / 256), 1, 1);
    }
    vk_buffer_release(c, part);
    return st;
}
lecnn_status vk_dispatch_gradx_sgemm(vk_ctx* c, vk_buffer* w, vk_buffer* gout, vk_buffer* gimg,
                                     uint32_t cout, uint32_t ktot, uint32_t hwout) {
    if (!c->pipe_gradx_s) return LECNN_ERR_UNSUPPORTED;
    gemm_push_t p = { ktot, hwout, cout };
    uint32_t gx = (ktot + 63) / 64, gy = (hwout + 63) / 64;
    return dispatch(c, c->pipe_gradx_s, w, gout, NULL, gimg, NULL, &p, sizeof(p), gx, gy, 1);
}
typedef struct { uint32_t count; uint32_t hw; } bias_push_t_early;
lecnn_status vk_dispatch_reduce_bias_grad_f32(vk_ctx* c, vk_buffer* gout, vk_buffer* gb, uint32_t cout, uint32_t hw) {
    if (!c->pipe_gbias32) return LECNN_ERR_UNSUPPORTED;
    bias_push_t_early p = { cout, hw };
    return dispatch(c, c->pipe_gbias32, gout, NULL, NULL, gb, NULL, &p, sizeof(p), cout, 1, 1);
}
typedef struct { uint32_t cin, hin, win, hout, wout, kh, kw; int32_t ph, pw; uint32_t count; } col2im_push_t;
lecnn_status vk_dispatch_col2im(vk_ctx* c, vk_buffer* gimg, vk_buffer* gx,
                                uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                uint32_t kh, uint32_t kw, int32_t ph, int32_t pw) {
    if (!c->pipe_col2im) return LECNN_ERR_UNSUPPORTED;
    uint32_t count = cin * hin * win;
    col2im_push_t p = { cin, hin, win, hout, wout, kh, kw, ph, pw, count };
    return dispatch(c, c->pipe_col2im, gimg, NULL, NULL, gx, NULL, &p, sizeof(p), (count + 255) / 256, 1, 1);
}
typedef struct { uint32_t count; uint32_t hw; } bias_push_t;
lecnn_status vk_dispatch_reduce_bias_grad(vk_ctx* c, vk_buffer* gout, vk_buffer* gb, uint32_t cout, uint32_t hw) {
    if (!c->pipe_gbias) return LECNN_ERR_UNSUPPORTED;
    bias_push_t p = { cout, hw };
    return dispatch(c, c->pipe_gbias, gout, NULL, NULL, gb, NULL, &p, sizeof(p), (cout + 63) / 64, 1, 1);
}
typedef struct { uint32_t count; } convert_push_t;
lecnn_status vk_dispatch_convert_f32_to_f16(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count) {
    if (!c->pipe_convert32) return LECNN_ERR_UNSUPPORTED;
    convert_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_convert32, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_convert_f16_to_f32(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count) {
    if (!c->pipe_convert16) return LECNN_ERR_UNSUPPORTED;
    convert_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_convert16, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
typedef struct { uint32_t count; float scale; } qconvert_push_t;
lecnn_status vk_dispatch_convert_i8_to_f32(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count, float scale) {
    if (!c->pipe_ci8f) return LECNN_ERR_UNSUPPORTED;
    qconvert_push_t p = { (uint32_t)count, scale };
    return dispatch(c, c->pipe_ci8f, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_convert_f32_to_i8(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count, float scale) {
    if (!c->pipe_cf8i) return LECNN_ERR_UNSUPPORTED;
    qconvert_push_t p = { (uint32_t)count, scale };
    return dispatch(c, c->pipe_cf8i, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
typedef struct { uint32_t count; uint32_t per_oc; uint32_t mode; } deqw_push_t;
lecnn_status vk_dispatch_dequant_weights(vk_ctx* c, vk_buffer* src, vk_buffer* scales, vk_buffer* out,
                                         uint64_t count, uint32_t per_oc, uint32_t mode) {
    if (!c->pipe_deq_w) return LECNN_ERR_UNSUPPORTED;
    deqw_push_t p = { (uint32_t)count, per_oc, mode };
    return dispatch(c, c->pipe_deq_w, src, scales, NULL, out, NULL, &p, sizeof(p),
                    (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_conv_gemm_int8(vk_ctx* c, vk_buffer* w, vk_buffer* act, vk_buffer* outI32,
                                        uint32_t cin, uint32_t hin, uint32_t win,
                                        uint32_t cout, uint32_t kh, uint32_t kw,
                                        int32_t ph, int32_t pw) {
    if (!c->pipe_conv_gemm_int8 || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    uint32_t hout = hin + 2u * (uint32_t)ph - kh + 1;
    uint32_t wout = win + 2u * (uint32_t)pw - kw + 1;
    uint32_t ktot = cin * kh * kw;
    uint32_t hwout = hout * wout;
    if ((cout % 64) || (hwout % 64) || (ktot % 16)) return LECNN_ERR_UNSUPPORTED;
    conv_gemm_push_t p = { cout, hwout, ktot, cin, hin, win, hout, wout, kh, kw, ph, pw };
    return dispatch(c, c->pipe_conv_gemm_int8, w, act, NULL, outI32, NULL, &p, sizeof(p),
                    (cout / 64), (hwout / 64), 1);
}
lecnn_status vk_dispatch_conv_gemm_int4_fused(vk_ctx* c, vk_buffer* packedW, vk_buffer* act,
                                              vk_buffer* wscales, vk_buffer* bias, vk_buffer* out,
                                              uint32_t cin, uint32_t hin, uint32_t win,
                                              uint32_t cout, uint32_t kh, uint32_t kw,
                                              int32_t ph, int32_t pw, float act_scale, uint32_t relu) {
    uint32_t hout = hin + 2u * (uint32_t)ph - kh + 1;
    uint32_t wout = win + 2u * (uint32_t)pw - kw + 1;
    uint32_t ktot = cin * kh * kw;
    uint32_t hwout = hout * wout;
    /* bounds-guarded tiles: any cout/hwout/ktot eligible (ceil grids) */ (void)0;
    conv_gemm_fused_push_t p;
    p.g.cout = cout; p.g.hwout = hwout; p.g.ktot = ktot; p.g.cin = cin;
    p.g.hin = hin; p.g.win = win; p.g.hout = hout; p.g.wout = wout;
    p.g.kh = kh; p.g.kw = kw; p.g.ph = ph; p.g.pw = pw;
    p.act_scale = act_scale; p.relu = relu;
    if (c->force_wave32_ok && c->pipe_conv_gemm_int4_w32)
        return dispatch(c, c->pipe_conv_gemm_int4_w32, packedW, act, wscales, bias, out, &p, sizeof(p),
                        ((cout + 63) / 64), ((hwout + 63) / 64), 1);
    if (!c->pipe_conv_gemm_int4 || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    return dispatch(c, c->pipe_conv_gemm_int4, packedW, act, wscales, bias, out, &p, sizeof(p),
                    ((cout + 63) / 64), ((hwout + 63) / 64), 1);
}
lecnn_status vk_dispatch_conv_gemm_int8_fused(vk_ctx* c, vk_buffer* w, vk_buffer* act,
                                              vk_buffer* wscales, vk_buffer* bias, vk_buffer* out,
                                              uint32_t cin, uint32_t hin, uint32_t win,
                                              uint32_t cout, uint32_t kh, uint32_t kw,
                                              int32_t ph, int32_t pw, float act_scale, uint32_t relu) {
    uint32_t hout = hin + 2u * (uint32_t)ph - kh + 1;
    uint32_t wout = win + 2u * (uint32_t)pw - kw + 1;
    uint32_t ktot = cin * kh * kw;
    uint32_t hwout = hout * wout;
    /* bounds-guarded tiles: any cout/hwout/ktot eligible (ceil grids) */ (void)0;
    conv_gemm_fused_push_t p;
    p.g.cout = cout; p.g.hwout = hwout; p.g.ktot = ktot; p.g.cin = cin;
    p.g.hin = hin; p.g.win = win; p.g.hout = hout; p.g.wout = wout;
    p.g.kh = kh; p.g.kw = kw; p.g.ph = ph; p.g.pw = pw;
    p.act_scale = act_scale; p.relu = relu;
    if (c->force_wave32_ok && c->pipe_conv_gemm_int8_w32)
        return dispatch(c, c->pipe_conv_gemm_int8_w32, w, act, wscales, bias, out, &p, sizeof(p),
                        ((cout + 63) / 64), ((hwout + 63) / 64), 1);
    if (!c->pipe_conv_gemm_int8 || c->subgroup_size != 64) return LECNN_ERR_UNSUPPORTED;
    return dispatch(c, c->pipe_conv_gemm_int8, w, act, wscales, bias, out, &p, sizeof(p),
                    ((cout + 63) / 64), ((hwout + 63) / 64), 1);
}
typedef struct { uint32_t count; uint32_t hw; float act_scale; uint32_t relu; } dequant_push_t;
lecnn_status vk_dispatch_dequant_i32(vk_ctx* c, vk_buffer* acc, vk_buffer* wscales, vk_buffer* bias,
                                     vk_buffer* out, uint64_t count, uint32_t hw, float act_scale, uint32_t relu) {
    if (!c->pipe_dequant) return LECNN_ERR_UNSUPPORTED;
    dequant_push_t p = { (uint32_t)count, hw, act_scale, relu };
    return dispatch(c, c->pipe_dequant, acc, wscales, bias, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_gemm_coop_f16(vk_ctx* c, vk_buffer* A, vk_buffer* B, vk_buffer* C,
                                       uint32_t M, uint32_t N, uint32_t K) {
    if (!vk_has_coop_matrix(c) || (M % 16) || (N % 16) || (K % 16)) return LECNN_ERR_UNSUPPORTED;
    gemm_push_t p = { M, N, K };
    if (c->force_wave32_ok && c->pipe_gemm_coop_tiled && M % 64 == 0 && N % 64 == 0 && K % 32 == 0) {
        gemm_push_t pr = { M, N, K, M / 64, N / 64 };
        return dispatch(c, c->pipe_gemm_coop_tiled, A, B, NULL, C, NULL, &pr, sizeof(pr), (M / 64) * (N / 64), 1, 1);
    }
    if (c->subgroup_size >= 64 && c->pipe_gemm_tile128 && M % 128 == 0 && N % 128 == 0 && K % 64 == 0)
        return dispatch(c, c->pipe_gemm_tile128, A, B, NULL, C, NULL, &p, sizeof(p), (M / 128), (N / 128), 1);
    if (c->subgroup_size >= 64 && c->pipe_gemm_bn128 && M % 64 == 0 && N % 128 == 0 && K % 64 == 0)
        return dispatch(c, c->pipe_gemm_bn128, A, B, NULL, C, NULL, &p, sizeof(p), (M / 64), (N / 128), 1);
    /* BK64 preferred over BK128 variant: measured within clock variance
       on this machine (2.6-7.4 TFLOPS run-to-run); kept for future tuning. */
    if (c->subgroup_size >= 64 && c->pipe_gemm_coop_tiled64 && M % 64 == 0 && N % 64 == 0 && K % 16 == 0) {
        gemm_push_t pr = { M, N, K, M / 64, N / 64 };
        return dispatch(c, c->pipe_gemm_coop_tiled64, A, B, NULL, C, NULL, &pr, sizeof(pr), (M / 64) * (N / 64), 1, 1);
    }
    if (c->pipe_gemm_coop_tiled && M % 64 == 0 && N % 64 == 0 && K % 32 == 0)
        return dispatch(c, c->pipe_gemm_coop_tiled, A, B, NULL, C, NULL, &p, sizeof(p), (M / 64), (N / 64), 1);
    return dispatch(c, c->pipe_gemm_coop, A, B, NULL, C, NULL, &p, sizeof(p), (M / 16), (N / 16), 1);
}
lecnn_status vk_dispatch_pixelshuffle(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint32_t n, uint32_t cin,
                                      uint32_t h, uint32_t w, uint32_t r, uint32_t cout) {
    ps_push_t p = { n, cin, h, w, r, cout };
    return dispatch(c, c->pipe_ps, in, NULL, NULL, out, NULL, &p, sizeof(p),
                    ((w * r + 7) / 8), ((h * r + 7) / 8), n * cout);
}
typedef struct { uint32_t count4; uint32_t mode; float alpha; float beta; } ew4_push_t;
lecnn_status vk_dispatch_ew4(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count, uint32_t mode, float alpha, float beta) {
    if (!c->pipe_ew4 || (count & 3)) return LECNN_ERR_UNSUPPORTED;
    ew4_push_t p = { (uint32_t)(count / 4), mode, alpha, beta };
    return dispatch(c, c->pipe_ew4, a, b ? b : a, NULL, out, NULL, &p, sizeof(p), (uint32_t)(((count / 4) + 255) / 256), 1, 1);
}
typedef struct { uint32_t cin; uint32_t hw; } gap_push_t;
lecnn_status vk_dispatch_gap(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint32_t n, uint32_t cin, uint32_t hw) {
    if (!c->pipe_gap) return LECNN_ERR_UNSUPPORTED;
    gap_push_t p = { cin, hw };
    return dispatch(c, c->pipe_gap, in, NULL, NULL, out, NULL, &p, sizeof(p), 1, 1, n * cin);
}
typedef struct { uint32_t count; uint32_t cin; uint32_t hw; float eps; } ln_push_t;
lecnn_status vk_dispatch_layernorm_ch(vk_ctx* c, vk_buffer* in, vk_buffer* gamma, vk_buffer* beta, vk_buffer* out,
                                      uint64_t count, uint32_t cin, uint32_t hw, float eps) {
    if (!c->pipe_ln) return LECNN_ERR_UNSUPPORTED;
    ln_push_t p = { (uint32_t)count, cin, hw, eps };
    return dispatch(c, c->pipe_ln, in, gamma, beta, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_relu(vk_ctx* c, vk_buffer* buf, uint64_t count, float alpha) {
    lecnn_status st = vk_dispatch_ew4(c, buf, NULL, buf, count, alpha == 0.0f ? 4 : 5, alpha, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    relu_push_t p = { (uint32_t)count, alpha };
    return dispatch(c, c->pipe_relu, buf, NULL, NULL, NULL, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_add(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    lecnn_status st = vk_dispatch_ew4(c, a, b, out, count, 0, 0.0f, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_add, a, b, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_mul(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    lecnn_status st = vk_dispatch_ew4(c, a, b, out, count, 1, 0.0f, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_mul, a, b, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_clamp(vk_ctx* c, vk_buffer* buf, uint64_t count, float lo, float hi) {
    lecnn_status st = vk_dispatch_ew4(c, buf, NULL, buf, count, 6, lo, hi);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    clamp_push_t p = { (uint32_t)count, lo, hi };
    return dispatch(c, c->pipe_clamp, buf, NULL, NULL, NULL, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
typedef struct { uint32_t count; uint32_t mode; } act_push_t;
typedef struct { uint32_t cin, hin, win, hout, wout, kh, kw, sh, sw; int32_t pad_h, pad_w; uint32_t mode; } pool_push_t;
typedef struct { uint32_t count; uint32_t cin; uint32_t hw; } softmax_push_t;
typedef struct { uint32_t count; uint32_t hw; uint32_t cin; } caffine_push_t;
typedef struct { uint32_t cin, hin, win, hout, wout, mode; } resize_push_t;
typedef struct { uint32_t count; uint32_t i0, i1, i2, i3; uint32_t p0, p1, p2, p3; } transpose_push_t;
typedef struct { uint32_t bsz, m, k; int32_t has_bias; } linear_push_t;
lecnn_status vk_dispatch_sub(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    lecnn_status st = vk_dispatch_ew4(c, a, b, out, count, 2, 0.0f, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    if (!c->pipe_sub) return LECNN_ERR_UNSUPPORTED;
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_sub, a, b, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_div(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    lecnn_status st = vk_dispatch_ew4(c, a, b, out, count, 3, 0.0f, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    if (!c->pipe_div) return LECNN_ERR_UNSUPPORTED;
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_div, a, b, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
typedef struct { uint32_t count; uint32_t mode; uint32_t on, oc, oh, ow; uint32_t an, ac, ah, aw; uint32_t bn, bc, bh, bw; } bbcast_push_t;
lecnn_status vk_dispatch_binary_bcast(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint32_t mode,
                                      const int64_t* ashape, int32_t adims, const int64_t* bshape, int32_t bdims,
                                      const int64_t* oshape, int32_t odims) {
    if (!c->pipe_bbcast) return LECNN_ERR_UNSUPPORTED;
    uint32_t A[4] = {1, 1, 1, 1}, B[4] = {1, 1, 1, 1}, O[4] = {1, 1, 1, 1};
    for (int k = 0; k < adims; k++) A[4 - adims + k] = (uint32_t)ashape[k];
    for (int k = 0; k < bdims; k++) B[4 - bdims + k] = (uint32_t)bshape[k];
    for (int k = 0; k < odims; k++) O[4 - odims + k] = (uint32_t)oshape[k];
    uint64_t count = (uint64_t)O[0] * O[1] * O[2] * O[3];
    bbcast_push_t p = { (uint32_t)count, mode, O[0], O[1], O[2], O[3], A[0], A[1], A[2], A[3], B[0], B[1], B[2], B[3] };
    return dispatch(c, c->pipe_bbcast, a, b, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
typedef struct { uint32_t cin, h, w, cout, c0; } slice_push_t;
typedef struct { uint32_t n, c, h, w, g; } chshuffle_push_t;
lecnn_status vk_dispatch_slice_ch(vk_ctx* c, vk_buffer* in, vk_buffer* out,
                                  uint32_t n, uint32_t cin, uint32_t h, uint32_t w, uint32_t cout, uint32_t c0) {
    if (!c->pipe_slice_ch) return LECNN_ERR_UNSUPPORTED;
    slice_push_t p = { cin, h, w, cout, c0 };
    return dispatch(c, c->pipe_slice_ch, in, NULL, NULL, out, NULL, &p, sizeof(p), (w + 7) / 8, (h + 7) / 8, n * cout);
}
lecnn_status vk_dispatch_channel_shuffle(vk_ctx* c, vk_buffer* in, vk_buffer* out,
                                         uint32_t n, uint32_t channels, uint32_t h, uint32_t w, uint32_t g) {
    if (!c->pipe_chshuffle) return LECNN_ERR_UNSUPPORTED;
    chshuffle_push_t p = { n, channels, h, w, g };
    return dispatch(c, c->pipe_chshuffle, in, NULL, NULL, out, NULL, &p, sizeof(p), (w + 7) / 8, (h + 7) / 8, n * channels);
}
lecnn_status vk_dispatch_act(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count, uint32_t mode) {
    /* act modes 0..7 (sigmoid,spin...) map to ew4 modes 10..17 */
    lecnn_status st = vk_dispatch_ew4(c, in, NULL, out, count, 10 + mode, 0.0f, 0.0f);
    if (st != LECNN_ERR_UNSUPPORTED) return st;
    if (!c->pipe_act) return LECNN_ERR_UNSUPPORTED;
    act_push_t p = { (uint32_t)count, mode };
    return dispatch(c, c->pipe_act, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_pool(vk_ctx* c, vk_buffer* in, vk_buffer* out,
                             uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                             uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, uint32_t n, uint32_t mode) {
    if (!c->pipe_pool) return LECNN_ERR_UNSUPPORTED;
    pool_push_t p = { cin, hin, win, hout, wout, kh, kw, sh, sw, ph, pw, mode };
    return dispatch(c, c->pipe_pool, in, NULL, NULL, out, NULL, &p, sizeof(p),
                    (wout + 7) / 8, (hout + 7) / 8, n * cin);
}
lecnn_status vk_dispatch_softmax_ch(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint32_t cin, uint32_t hw, uint32_t n) {
    if (!c->pipe_softmax) return LECNN_ERR_UNSUPPORTED;
    uint64_t count = (uint64_t)n * hw;
    softmax_push_t p = { (uint32_t)count, cin, hw };
    return dispatch(c, c->pipe_softmax, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_channel_affine(vk_ctx* c, vk_buffer* in, vk_buffer* scale, vk_buffer* shift, vk_buffer* out,
                                       uint64_t count, uint32_t cin, uint32_t hw) {
    if (!c->pipe_caffine) return LECNN_ERR_UNSUPPORTED;
    caffine_push_t p = { (uint32_t)count, hw, cin };
    return dispatch(c, c->pipe_caffine, in, scale, shift, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_resize(vk_ctx* c, vk_buffer* in, vk_buffer* out,
                               uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout, uint32_t n, uint32_t mode) {
    if (!c->pipe_resize) return LECNN_ERR_UNSUPPORTED;
    resize_push_t p = { cin, hin, win, hout, wout, mode };
    return dispatch(c, c->pipe_resize, in, NULL, NULL, out, NULL, &p, sizeof(p), (wout + 7) / 8, (hout + 7) / 8, n * cin);
}
lecnn_status vk_dispatch_transpose(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint64_t count,
                                   const uint32_t* idim, const uint32_t* perm) {
    if (!c->pipe_transpose) return LECNN_ERR_UNSUPPORTED;
    transpose_push_t p = { (uint32_t)count, idim[0], idim[1], idim[2], idim[3], perm[0], perm[1], perm[2], perm[3] };
    return dispatch(c, c->pipe_transpose, in, NULL, NULL, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_linear(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                uint32_t bsz, uint32_t m, uint32_t k) {
    if (!c->pipe_linear) return LECNN_ERR_UNSUPPORTED;
    linear_push_t p = { bsz, m, k, bias ? 1 : 0 };
    uint64_t count = (uint64_t)bsz * m;
    return dispatch(c, c->pipe_linear, in, w, bias, out, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_bias_add(vk_ctx* c, vk_buffer* data, vk_buffer* bias, uint64_t count, uint32_t hw) {
    bias_push_t p = { (uint32_t)count, hw };
    return dispatch(c, c->pipe_bias, data, bias, NULL, NULL, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
vk_ctx* vk_create_ctx(char* name_out, size_t name_cap) {
    vk_ctx* c = (vk_ctx*)calloc(1, sizeof(vk_ctx));
    if (!c) return NULL;
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "lecnn"; app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkResult ir = vkCreateInstance(&ici, NULL, &c->instance);
    if (ir != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkCreateInstance failed: %d\n", (int)ir); free(c); return NULL; }
    uint32_t nphys = 0; vkEnumeratePhysicalDevices(c->instance, &nphys, NULL);
    if (nphys == 0) { vkDestroyInstance(c->instance, NULL); free(c); return NULL; }
    VkPhysicalDevice* phys = (VkPhysicalDevice*)malloc(nphys * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(c->instance, &nphys, phys);
    VkPhysicalDevice chosen = VK_NULL_HANDLE; uint32_t qfam = 0; int best = -1;
    for (uint32_t i = 0; i < nphys; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys[i], &pr);
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, NULL);
        VkQueueFamilyProperties* qs = (VkQueueFamilyProperties*)malloc(nq * sizeof(VkQueueFamilyProperties));
        vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, qs);
        for (uint32_t q = 0; q < nq; q++) if (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            int score = pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 :
                        pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
            if (score > best) { best = score; chosen = phys[i]; qfam = q; }
            break;
        }
        free(qs);
    }
    free(phys);
    if (chosen == VK_NULL_HANDLE) { fprintf(stderr, "[lecnn-vk] no compute-capable physical device found\n"); vkDestroyInstance(c->instance, NULL); free(c); return NULL; }
    c->physical = chosen; c->queue_family = qfam;
    c->subgroup_size = 32;
    {   /* AMD's Vulkan driver often reports subgroupSize=64 (Wave64) even on
           Wave32-native RDNA3 — kernel variants must match (see tiled64). */
        VkPhysicalDeviceSubgroupProperties sp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
        VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        props2.pNext = &sp;
        vkGetPhysicalDeviceProperties2(chosen, &props2);
        if (sp.subgroupSize && sp.supportedStages) c->subgroup_size = sp.subgroupSize;
        fprintf(stderr, "[lecnn-vk] subgroup query: size=%u stages=0x%x ops=0x%x\n", sp.subgroupSize, sp.supportedStages, sp.supportedOperations);
        fprintf(stderr, "[lecnn-vk] subgroupSize=%u\n", c->subgroup_size);
    }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(chosen, &props);
    if (name_out && name_cap) snprintf(name_out, name_cap, "%s (Vulkan %u.%u)", props.deviceName,
                                       VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
    /* Probe FP16 shader arithmetic + cooperative matrix (RDNA3 WMMA) support,
       and enable shaderFloat16 when available for FP16 kernels. */
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR f16feats = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    VkPhysicalDevice16BitStorageFeatures sup16bit = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    f16feats.pNext = &sup16bit;
    VkPhysicalDeviceFeatures2 feats2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feats2.pNext = &f16feats;
    vkGetPhysicalDeviceFeatures2(chosen, &feats2);
    int has_fp16 = f16feats.shaderFloat16 ? 1 : 0;
    int has_16bit_storage = sup16bit.storageBuffer16BitAccess ? 1 : 0;
    int has_int8 = f16feats.shaderInt8 ? 1 : 0;
    uint32_t next = 0; vkEnumerateDeviceExtensionProperties(chosen, NULL, &next, NULL);
    VkExtensionProperties* exts = (VkExtensionProperties*)malloc(next * sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(chosen, NULL, &next, exts);
    int has_coop = 0, has_coop2 = 0, has_sgsize = 0, has_maint1 = 0, has_intdot = 0;
    for (uint32_t i = 0; i < next; i++) {
        if (!strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix")) has_coop = 1;
        if (!strcmp(exts[i].extensionName, "VK_NV_cooperative_matrix2")) has_coop2 = 1;
        if (!strcmp(exts[i].extensionName, "VK_EXT_subgroup_size_control")) has_sgsize = 1;
        if (!strcmp(exts[i].extensionName, "VK_EXT_cooperative_matrix_maintenance1")) has_maint1 = 1;
        if (!strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product")) has_intdot = 1;
    }
    free(exts);
    fprintf(stderr, "[lecnn-vk] ext: subgroup_size_control=%d coop_maint1=%d int_dot_product=%d\n",
            has_sgsize, has_maint1, has_intdot);
    c->has_subgroup_size_control = has_sgsize;
    fprintf(stderr, "[lecnn-vk] %s: shaderFloat16=%d shaderInt8=%d cooperative_matrix=%d coop_matrix2=%d\n",
            props.deviceName, has_fp16, has_int8, has_coop, has_coop2);
    /* Query supported cooperative-matrix shapes (M,N,K, component types, subgroup). */
    if (has_coop) {
        /* Resolve via proc-addr: not present in older loader import libs. */
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfn_coop_props =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(c->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t nmp = 0;
        VkResult qr = pfn_coop_props ? pfn_coop_props(chosen, &nmp, NULL) : VK_ERROR_EXTENSION_NOT_PRESENT;
        if (qr == VK_SUCCESS && nmp) {
            VkCooperativeMatrixPropertiesKHR* mp = (VkCooperativeMatrixPropertiesKHR*)calloc(nmp, sizeof(VkCooperativeMatrixPropertiesKHR));
            for (uint32_t i = 0; i < nmp; i++) { mp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; mp[i].pNext = NULL; }
            if (pfn_coop_props && pfn_coop_props(chosen, &nmp, mp) == VK_SUCCESS && getenv("LECNN_PROFILE")) {
                for (uint32_t i = 0; i < nmp; i++)
                    fprintf(stderr, "[lecnn-vk] coopmat[%u]: M=%u N=%u K=%u Atype=%d Btype=%d Ctype=%d ResultType=%d scope=%d\n",
                            i, mp[i].MSize, mp[i].NSize, mp[i].KSize, (int)mp[i].AType, (int)mp[i].BType,
                            (int)mp[i].CType, (int)mp[i].ResultType, (int)mp[i].scope);
            }
            free(mp);
        }
    }
    /* subgroup-size-control: can we force wave32 (native RDNA wave) pipelines? */
    if (has_sgsize) {
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sgprops = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT };
        VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        props2.pNext = &sgprops;
        vkGetPhysicalDeviceProperties2(chosen, &props2);
        fprintf(stderr, "[lecnn-vk] subgroup_size_control: min=%u max=%u stages=0x%x\n",
                sgprops.minSubgroupSize, sgprops.maxSubgroupSize, sgprops.requiredSubgroupSizeStages);
        if (sgprops.minSubgroupSize <= 32 && sgprops.maxSubgroupSize >= 32 &&
            (sgprops.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
            c->force_wave32_ok = 1;
    }
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR enable16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR };
    enable16.shaderFloat16 = has_fp16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enablecoop = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    enablecoop.cooperativeMatrix = has_coop ? VK_TRUE : VK_FALSE;
    VkPhysicalDevice16BitStorageFeatures enable16bit = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    enable16bit.storageBuffer16BitAccess = (has_fp16 && has_16bit_storage) ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT enabless = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT };
    enabless.subgroupSizeControl = has_sgsize ? VK_TRUE : VK_FALSE;
    const char* dev_exts[2];
    uint32_t n_ext = 0;
    if (has_coop) dev_exts[n_ext++] = "VK_KHR_cooperative_matrix";
    if (has_sgsize) dev_exts[n_ext++] = "VK_EXT_subgroup_size_control";
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    {
        void* chain = NULL;
        if (has_sgsize) { enabless.pNext = NULL; chain = &enabless; }
        if (has_fp16 && has_16bit_storage) { enable16bit.pNext = chain; chain = &enable16bit; }
        if (has_coop) { enablecoop.pNext = chain; chain = &enablecoop; }
        if (has_fp16) { enable16.pNext = chain; chain = &enable16; }
        dci.pNext = chain;
    }
    dci.enabledExtensionCount = n_ext; dci.ppEnabledExtensionNames = dev_exts;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkResult dr = vkCreateDevice(chosen, &dci, NULL, &c->device);
    if (dr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkCreateDevice failed: %d\n", (int)dr); vkDestroyInstance(c->instance, NULL); free(c); return NULL; }
    vkGetDeviceQueue(c->device, qfam, 0, &c->queue);
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = qfam; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(c->device, &cpi, NULL, &c->cmd_pool);
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 8192; dpi.poolSizeCount = 1; dpi.pPoolSizes = &dps; /* async batches defer resets: sets accumulate across pending batches */
    if (vkCreateDescriptorPool(c->device, &dpi, NULL, &c->desc_pool) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    for (uint32_t i = 0; i < 8; i++) {
        VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(c->device, &fi, NULL, &c->fences[i]) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    }
    VkDescriptorSetLayoutBinding binds[5];
    for (uint32_t i = 0; i < 5; i++) {
        binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 5; dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &g_set_layout) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 }; /* >= largest push struct (conv_dil 64B); 128 is spec-guaranteed */
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &g_set_layout;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(c->device, &plci, NULL, &c->layout) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    VkPipelineCacheCreateInfo cci = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    vkCreatePipelineCache(c->device, &cci, NULL, &c->pipe_cache);
    c->pipe_conv = make_pipeline(c, conv_comp_spv, sizeof(conv_comp_spv) / 4);
    c->pipe_conv_tiled = make_pipeline(c, conv_tiled_comp_spv, sizeof(conv_tiled_comp_spv) / 4);
    c->pipe_conv_dil = make_pipeline(c, conv_dil_comp_spv, sizeof(conv_dil_comp_spv) / 4);
    c->pipe_sgemm = make_pipeline(c, sgemm_conv_tiled64_comp_spv, sizeof(sgemm_conv_tiled64_comp_spv) / 4);
    c->pipe_sgemm128 = make_pipeline(c, sgemm_conv_tiled128_comp_spv, sizeof(sgemm_conv_tiled128_comp_spv) / 4);
    if (has_fp16) c->pipe_conv_tiled_f16 = make_pipeline(c, conv_tiled_f16_comp_spv, sizeof(conv_tiled_f16_comp_spv) / 4);
    if (has_fp16) c->pipe_conv_f16_direct = make_pipeline(c, conv_f16_direct_comp_spv, sizeof(conv_f16_direct_comp_spv) / 4);
    c->pipe_conv_int4 = make_pipeline(c, conv_int4_comp_spv, sizeof(conv_int4_comp_spv) / 4);
    c->pipe_conv_int8w = make_pipeline(c, conv_int8w_comp_spv, sizeof(conv_int8w_comp_spv) / 4);
    c->has_coop_matrix = has_coop;
    if (has_coop) {
        c->pipe_gemm_coop = make_pipeline(c, gemm_coop_f16_comp_spv, sizeof(gemm_coop_f16_comp_spv) / 4);
        c->pipe_gemm_coop_tiled = make_pipeline_ss(c, gemm_coop_f16_tiled_comp_spv, sizeof(gemm_coop_f16_tiled_comp_spv) / 4,
                                               c->force_wave32_ok ? 32 : 0);
        c->pipe_gemm_coop_tiled64 = make_pipeline(c, gemm_coop_f16_tiled64_comp_spv, sizeof(gemm_coop_f16_tiled64_comp_spv) / 4);
        c->pipe_gemm_coop_k128 = make_pipeline(c, gemm_coop_f16_tiled64k128_comp_spv, sizeof(gemm_coop_f16_tiled64k128_comp_spv) / 4);
        c->pipe_gemm_bn128 = make_pipeline(c, gemm_coop_f16_bn128_comp_spv, sizeof(gemm_coop_f16_bn128_comp_spv) / 4);
        c->pipe_gemm_tile128 = make_pipeline(c, gemm_coop_f16_tile128_comp_spv, sizeof(gemm_coop_f16_tile128_comp_spv) / 4);
    }
    c->pipe_ps = make_pipeline(c, pixelshuffle_comp_spv, sizeof(pixelshuffle_comp_spv) / 4);
    c->pipe_relu = make_pipeline(c, relu_comp_spv, sizeof(relu_comp_spv) / 4);
    c->pipe_add = make_pipeline(c, add_comp_spv, sizeof(add_comp_spv) / 4);
    c->pipe_mul = make_pipeline(c, mul_comp_spv, sizeof(mul_comp_spv) / 4);
    c->pipe_clamp = make_pipeline(c, clamp_comp_spv, sizeof(clamp_comp_spv) / 4);
    c->pipe_bias = make_pipeline(c, bias_add_comp_spv, sizeof(bias_add_comp_spv) / 4);
    c->pipe_act = make_pipeline(c, act_comp_spv, sizeof(act_comp_spv) / 4);
    c->pipe_pool = make_pipeline(c, pool_comp_spv, sizeof(pool_comp_spv) / 4);
    c->pipe_softmax = make_pipeline(c, softmax_ch_comp_spv, sizeof(softmax_ch_comp_spv) / 4);
    c->pipe_caffine = make_pipeline(c, channel_affine_comp_spv, sizeof(channel_affine_comp_spv) / 4);
    c->pipe_resize = make_pipeline(c, resize_comp_spv, sizeof(resize_comp_spv) / 4);
    c->pipe_transpose = make_pipeline(c, transpose_comp_spv, sizeof(transpose_comp_spv) / 4);
    c->pipe_linear = make_pipeline(c, linear_comp_spv, sizeof(linear_comp_spv) / 4);
    c->pipe_sub = make_pipeline(c, sub_comp_spv, sizeof(sub_comp_spv) / 4);
    c->pipe_div = make_pipeline(c, div_comp_spv, sizeof(div_comp_spv) / 4);
    c->pipe_bbcast = make_pipeline(c, binary_bcast_comp_spv, sizeof(binary_bcast_comp_spv) / 4);
    c->pipe_slice_ch = make_pipeline(c, slice_ch_comp_spv, sizeof(slice_ch_comp_spv) / 4);
    c->pipe_chshuffle = make_pipeline(c, channel_shuffle_comp_spv, sizeof(channel_shuffle_comp_spv) / 4);
    c->pipe_ew4 = make_pipeline(c, elementwise4_comp_spv, sizeof(elementwise4_comp_spv) / 4);
    c->pipe_gap = make_pipeline(c, gap_reduce_comp_spv, sizeof(gap_reduce_comp_spv) / 4);
    c->pipe_ln = make_pipeline(c, layernorm_ch_comp_spv, sizeof(layernorm_ch_comp_spv) / 4);
    if (has_coop) c->pipe_gemm_int4 = make_pipeline(c, gemm_int4_coop_tiled64_comp_spv, sizeof(gemm_int4_coop_tiled64_comp_spv) / 4);
    if (has_coop && has_fp16) c->pipe_conv_gemm_f16 = make_pipeline(c, gemm_conv_f16_tiled64_comp_spv, sizeof(gemm_conv_f16_tiled64_comp_spv) / 4);
    if (has_coop && has_fp16 && c->force_wave32_ok) c->pipe_conv_gemm_f16_w32 = make_pipeline_ss(c, gemm_conv_f16_w32_comp_spv, sizeof(gemm_conv_f16_w32_comp_spv) / 4, 32);
    if (has_coop && c->force_wave32_ok) c->pipe_conv_gemm_int4_w32 = make_pipeline_ss(c, gemm_int4_conv_w32_comp_spv, sizeof(gemm_int4_conv_w32_comp_spv) / 4, 32);
    if (has_coop) c->pipe_conv_gemm_int4 = make_pipeline(c, gemm_int4_conv_tiled64_comp_spv, sizeof(gemm_int4_conv_tiled64_comp_spv) / 4);
    if (has_coop) c->pipe_conv_gemm_int8 = make_pipeline(c, gemm_int8_conv_tiled64_comp_spv, sizeof(gemm_int8_conv_tiled64_comp_spv) / 4);
    if (has_coop && c->force_wave32_ok) c->pipe_conv_gemm_int8_w32 = make_pipeline_ss(c, gemm_int8_conv_w32_comp_spv, sizeof(gemm_int8_conv_w32_comp_spv) / 4, 32);
    if (has_coop && has_fp16) {
        c->pipe_gradw = make_pipeline(c, gradw_gemm_f16_tiled64_comp_spv, sizeof(gradw_gemm_f16_tiled64_comp_spv) / 4);
        c->pipe_gradx = make_pipeline(c, gradx_gemm_f16_tiled64_comp_spv, sizeof(gradx_gemm_f16_tiled64_comp_spv) / 4);
        if (c->force_wave32_ok) {
            c->pipe_gradw_w32 = make_pipeline_ss(c, gradw_gemm_f16_w32_comp_spv, sizeof(gradw_gemm_f16_w32_comp_spv) / 4, 32);
            c->pipe_gradx_w32 = make_pipeline_ss(c, gradx_gemm_f16_w32_comp_spv, sizeof(gradx_gemm_f16_w32_comp_spv) / 4, 32);
        }
        c->pipe_col2im = make_pipeline(c, col2im_comp_spv, sizeof(col2im_comp_spv) / 4);
        c->pipe_gbias = make_pipeline(c, reduce_bias_grad_comp_spv, sizeof(reduce_bias_grad_comp_spv) / 4);
    c->pipe_gradw_s = make_pipeline(c, gradw_sgemm_comp_spv, sizeof(gradw_sgemm_comp_spv) / 4);
    c->pipe_wino_wt = make_pipeline(c, winograd_wtransform_comp_spv, sizeof(winograd_wtransform_comp_spv) / 4);
    c->pipe_wino_dt = make_pipeline(c, winograd_dtransform_comp_spv, sizeof(winograd_dtransform_comp_spv) / 4);
    c->pipe_wino_gemm = make_pipeline(c, winograd_gemm_comp_spv, sizeof(winograd_gemm_comp_spv) / 4);
    c->pipe_wino_inv = make_pipeline(c, winograd_inverse_comp_spv, sizeof(winograd_inverse_comp_spv) / 4);
    c->pipe_gradx_s = make_pipeline(c, gradx_sgemm_comp_spv, sizeof(gradx_sgemm_comp_spv) / 4);
    c->pipe_gbias32 = make_pipeline(c, reduce_bias_grad_f32_comp_spv, sizeof(reduce_bias_grad_f32_comp_spv) / 4);
    }
    if (has_fp16) {
        c->pipe_convert32 = make_pipeline(c, convert_f32_to_f16_comp_spv, sizeof(convert_f32_to_f16_comp_spv) / 4);
        c->pipe_convert16 = make_pipeline(c, convert_f16_to_f32_comp_spv, sizeof(convert_f16_to_f32_comp_spv) / 4);
    c->pipe_ci8f = make_pipeline(c, convert_i8_to_f32_comp_spv, sizeof(convert_i8_to_f32_comp_spv) / 4);
    c->pipe_deq_w = make_pipeline(c, dequant_weights_comp_spv, sizeof(dequant_weights_comp_spv) / 4);
    c->pipe_redpart = make_pipeline(c, reduce_partials_comp_spv, sizeof(reduce_partials_comp_spv) / 4);
    c->pipe_cf8i = make_pipeline(c, convert_f32_to_i8_comp_spv, sizeof(convert_f32_to_i8_comp_spv) / 4);
    }
    c->pipe_dequant = make_pipeline(c, dequant_i32_comp_spv, sizeof(dequant_i32_comp_spv) / 4);
    if (!c->pipe_conv || !c->pipe_ps || !c->pipe_relu || !c->pipe_add || !c->pipe_mul || !c->pipe_clamp || !c->pipe_bias) { fprintf(stderr, "[lecnn-vk] pipeline creation failed (conv/ps/relu/add/mul/clamp/bias)\n"); vk_destroy_ctx(c); return NULL; }
    {   /* GPU timestamp queries for honest kernel-time measurement */
        VkQueryPoolCreateInfo qci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP; qci.queryCount = 16; /* 8 start/stop pairs for async batches */
        if (vkCreateQueryPool(c->device, &qci, NULL, &c->time_pool) == VK_SUCCESS)
            c->timestamp_period_ns = props.limits.timestampPeriod;
    }
    return c;
}
void vk_destroy_ctx(vk_ctx* c) {
    if (!c) return;
    if (c->batching) vk_batch_end(c);
    else pending_wait_all(c, 1);
    if (c->dl_buf) { vkUnmapMemory(c->device, c->dl_mem); vkDestroyBuffer(c->device, c->dl_buf, NULL); vkFreeMemory(c->device, c->dl_mem, NULL); }
    for (uint32_t i = 0; i < LECNN_STG_RING; i++)
        if (c->stg_buf[i]) { vkUnmapMemory(c->device, c->stg_mem[i]); vkDestroyBuffer(c->device, c->stg_buf[i], NULL); vkFreeMemory(c->device, c->stg_mem[i], NULL); }
    pend_destroy_all(c);
    free(c->pend_bufs); free(c->pend_mems);
    if (c->device) vkDeviceWaitIdle(c->device);
    vk_buffer_free_all(c);
    for (uint32_t i = 0; i < 8; i++) if (c->fences[i]) vkDestroyFence(c->device, c->fences[i], NULL);
    if (c->wait_fence) vkDestroyFence(c->device, c->wait_fence, NULL);
    if (c->time_pool) vkDestroyQueryPool(c->device, c->time_pool, NULL);
    if (c->pipe_conv) vkDestroyPipeline(c->device, c->pipe_conv, NULL);
    if (c->pipe_conv_tiled) vkDestroyPipeline(c->device, c->pipe_conv_tiled, NULL);
    if (c->pipe_conv_dil) vkDestroyPipeline(c->device, c->pipe_conv_dil, NULL);
    if (c->pipe_sgemm) vkDestroyPipeline(c->device, c->pipe_sgemm, NULL);
    if (c->pipe_sgemm128) vkDestroyPipeline(c->device, c->pipe_sgemm128, NULL);
    if (c->pipe_conv_tiled_f16) vkDestroyPipeline(c->device, c->pipe_conv_tiled_f16, NULL);
    if (c->pipe_conv_f16_direct) vkDestroyPipeline(c->device, c->pipe_conv_f16_direct, NULL);
    if (c->pipe_conv_int4) vkDestroyPipeline(c->device, c->pipe_conv_int4, NULL);
    if (c->pipe_conv_int8w) vkDestroyPipeline(c->device, c->pipe_conv_int8w, NULL);
    if (c->pipe_gemm_coop) vkDestroyPipeline(c->device, c->pipe_gemm_coop, NULL);
    if (c->pipe_gemm_coop_tiled) vkDestroyPipeline(c->device, c->pipe_gemm_coop_tiled, NULL);
    if (c->pipe_gemm_coop_tiled64) vkDestroyPipeline(c->device, c->pipe_gemm_coop_tiled64, NULL);
    if (c->pipe_gemm_coop_k128) vkDestroyPipeline(c->device, c->pipe_gemm_coop_k128, NULL);
    if (c->pipe_gemm_bn128) vkDestroyPipeline(c->device, c->pipe_gemm_bn128, NULL);
    if (c->pipe_gemm_tile128) vkDestroyPipeline(c->device, c->pipe_gemm_tile128, NULL);
    if (c->pipe_ps) vkDestroyPipeline(c->device, c->pipe_ps, NULL);
    if (c->pipe_relu) vkDestroyPipeline(c->device, c->pipe_relu, NULL);
    if (c->pipe_add) vkDestroyPipeline(c->device, c->pipe_add, NULL);
    if (c->pipe_mul) vkDestroyPipeline(c->device, c->pipe_mul, NULL);
    if (c->pipe_clamp) vkDestroyPipeline(c->device, c->pipe_clamp, NULL);
    if (c->pipe_bias) vkDestroyPipeline(c->device, c->pipe_bias, NULL);
    if (c->pipe_act) vkDestroyPipeline(c->device, c->pipe_act, NULL);
    if (c->pipe_pool) vkDestroyPipeline(c->device, c->pipe_pool, NULL);
    if (c->pipe_softmax) vkDestroyPipeline(c->device, c->pipe_softmax, NULL);
    if (c->pipe_caffine) vkDestroyPipeline(c->device, c->pipe_caffine, NULL);
    if (c->pipe_resize) vkDestroyPipeline(c->device, c->pipe_resize, NULL);
    if (c->pipe_transpose) vkDestroyPipeline(c->device, c->pipe_transpose, NULL);
    if (c->pipe_linear) vkDestroyPipeline(c->device, c->pipe_linear, NULL);
    if (c->pipe_sub) vkDestroyPipeline(c->device, c->pipe_sub, NULL);
    if (c->pipe_div) vkDestroyPipeline(c->device, c->pipe_div, NULL);
    if (c->pipe_bbcast) vkDestroyPipeline(c->device, c->pipe_bbcast, NULL);
    if (c->pipe_slice_ch) vkDestroyPipeline(c->device, c->pipe_slice_ch, NULL);
    if (c->pipe_chshuffle) vkDestroyPipeline(c->device, c->pipe_chshuffle, NULL);
    if (c->pipe_ew4) vkDestroyPipeline(c->device, c->pipe_ew4, NULL);
    if (c->pipe_gap) vkDestroyPipeline(c->device, c->pipe_gap, NULL);
    if (c->pipe_ln) vkDestroyPipeline(c->device, c->pipe_ln, NULL);
    if (c->pipe_gemm_int4) vkDestroyPipeline(c->device, c->pipe_gemm_int4, NULL);
    if (c->pipe_conv_gemm_f16) vkDestroyPipeline(c->device, c->pipe_conv_gemm_f16, NULL);
    if (c->pipe_conv_gemm_f16_w32) vkDestroyPipeline(c->device, c->pipe_conv_gemm_f16_w32, NULL);
    if (c->pipe_conv_gemm_int4_w32) vkDestroyPipeline(c->device, c->pipe_conv_gemm_int4_w32, NULL);
    if (c->pipe_conv_gemm_int4) vkDestroyPipeline(c->device, c->pipe_conv_gemm_int4, NULL);
    if (c->pipe_conv_gemm_int8) vkDestroyPipeline(c->device, c->pipe_conv_gemm_int8, NULL);
    if (c->pipe_conv_gemm_int8_w32) vkDestroyPipeline(c->device, c->pipe_conv_gemm_int8_w32, NULL);
    if (c->pipe_gradw) vkDestroyPipeline(c->device, c->pipe_gradw, NULL);
    if (c->pipe_gradw_w32) vkDestroyPipeline(c->device, c->pipe_gradw_w32, NULL);
    if (c->pipe_gradx_w32) vkDestroyPipeline(c->device, c->pipe_gradx_w32, NULL);
    if (c->pipe_gradx) vkDestroyPipeline(c->device, c->pipe_gradx, NULL);
    if (c->pipe_col2im) vkDestroyPipeline(c->device, c->pipe_col2im, NULL);
    if (c->pipe_gbias) vkDestroyPipeline(c->device, c->pipe_gbias, NULL);
    if (c->pipe_gradw_s) vkDestroyPipeline(c->device, c->pipe_gradw_s, NULL);
    if (c->pipe_wino_wt) vkDestroyPipeline(c->device, c->pipe_wino_wt, NULL);
    if (c->pipe_wino_dt) vkDestroyPipeline(c->device, c->pipe_wino_dt, NULL);
    if (c->pipe_wino_gemm) vkDestroyPipeline(c->device, c->pipe_wino_gemm, NULL);
    if (c->pipe_wino_inv) vkDestroyPipeline(c->device, c->pipe_wino_inv, NULL);
    if (c->pipe_gradx_s) vkDestroyPipeline(c->device, c->pipe_gradx_s, NULL);
    if (c->pipe_gbias32) vkDestroyPipeline(c->device, c->pipe_gbias32, NULL);
    if (c->pipe_convert32) vkDestroyPipeline(c->device, c->pipe_convert32, NULL);
    if (c->pipe_convert16) vkDestroyPipeline(c->device, c->pipe_convert16, NULL);
    if (c->pipe_ci8f) vkDestroyPipeline(c->device, c->pipe_ci8f, NULL);
    if (c->pipe_deq_w) vkDestroyPipeline(c->device, c->pipe_deq_w, NULL);
    if (c->pipe_redpart) vkDestroyPipeline(c->device, c->pipe_redpart, NULL);
    if (c->pipe_cf8i) vkDestroyPipeline(c->device, c->pipe_cf8i, NULL);
    if (c->pipe_dequant) vkDestroyPipeline(c->device, c->pipe_dequant, NULL);
    if (c->pipe_cache) vkDestroyPipelineCache(c->device, c->pipe_cache, NULL);
    if (c->layout) vkDestroyPipelineLayout(c->device, c->layout, NULL);
    if (g_set_layout) { vkDestroyDescriptorSetLayout(c->device, g_set_layout, NULL); g_set_layout = VK_NULL_HANDLE; }
    if (c->desc_pool) vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
    if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
    if (c->device) vkDestroyDevice(c->device, NULL);
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}
