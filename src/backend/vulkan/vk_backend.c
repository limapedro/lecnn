#include "vk_backend_internal.h"
#include <stdio.h>
#include <string.h>
#include "conv_comp_spv.h"
#include "pixelshuffle_comp_spv.h"
#include "relu_comp_spv.h"
#include "add_comp_spv.h"
#include "mul_comp_spv.h"
#include "clamp_comp_spv.h"

struct vk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkPipelineCache pipe_cache;
    VkPipeline pipe_conv, pipe_ps, pipe_relu, pipe_add, pipe_mul, pipe_clamp;
    VkPipelineLayout layout;
    vk_buffer* all; /* every allocation ever made (freelist = !in_use entries) */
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
    if (vkCreateBuffer(c->device, &bi, NULL, &b->buffer) != VK_SUCCESS) { free(b); return NULL; }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b->buffer, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &b->memory) != VK_SUCCESS) {
        vkDestroyBuffer(c->device, b->buffer, NULL); free(b); return NULL;
    }
    vkBindBufferMemory(c->device, b->buffer, b->memory, 0);
    b->size = bytes; b->in_use = 1; b->next_free = c->all; c->all = b;
    return b;
}
vk_buffer* vk_buffer_acquire(vk_ctx* c, size_t bytes) {
    for (vk_buffer* b = c->all; b; b = b->next_free)
        if (!b->in_use && b->size == bytes) { b->in_use = 1; return b; }
    return buffer_create(c, bytes);
}
void vk_buffer_release(vk_ctx* c, vk_buffer* b) { (void)c; if (b) b->in_use = 0; }
void vk_buffer_free_all(vk_ctx* c) {
    if (!c) return;
    vk_buffer* b = c->all;
    while (b) { vk_buffer* nx = b->next_free; vkDestroyBuffer(c->device, b->buffer, NULL); vkFreeMemory(c->device, b->memory, NULL); free(b); b = nx; }
    c->all = NULL;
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
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
    if (sr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkQueueSubmit failed: %d\n", (int)sr); return LECNN_ERR_BACKEND; }
    VkResult wr = vkQueueWaitIdle(c->queue);
    if (wr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkQueueWaitIdle failed: %d\n", (int)wr); return LECNN_ERR_BACKEND; }
    vkFreeCommandBuffers(c->device, c->cmd_pool, 1, &cmd);
    return LECNN_OK;
}
lecnn_status vk_upload(vk_ctx* c, vk_buffer* dst, const void* host, size_t bytes) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer staging; if (vkCreateBuffer(c->device, &bi, NULL, &staging) != VK_SUCCESS) return LECNN_ERR_BACKEND;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->device, staging, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory mem;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &mem) != VK_SUCCESS) { vkDestroyBuffer(c->device, staging, NULL); return LECNN_ERR_BACKEND; }
    void* p; vkMapMemory(c->device, mem, 0, bytes, 0, &p); memcpy(p, host, bytes); vkUnmapMemory(c->device, mem);
    vkBindBufferMemory(c->device, staging, mem, 0);
    VkCommandBuffer cmd = begin_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    VkBufferCopy region = { 0, 0, bytes };
    vkCmdCopyBuffer(cmd, staging, dst->buffer, 1, &region);
    lecnn_status st = submit_wait(c, cmd);
    vkDestroyBuffer(c->device, staging, NULL); vkFreeMemory(c->device, mem, NULL);
    return st;
}
lecnn_status vk_download(vk_ctx* c, const vk_buffer* src, void* host, size_t bytes) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer staging; if (vkCreateBuffer(c->device, &bi, NULL, &staging) != VK_SUCCESS) return LECNN_ERR_BACKEND;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c->device, staging, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_memory(c->physical, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory mem;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, NULL, &mem) != VK_SUCCESS) { vkDestroyBuffer(c->device, staging, NULL); return LECNN_ERR_BACKEND; }
    vkBindBufferMemory(c->device, staging, mem, 0);
    VkCommandBuffer cmd = begin_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    VkBufferCopy region = { 0, 0, bytes };
    vkCmdCopyBuffer(cmd, src->buffer, staging, 1, &region);
    lecnn_status st = submit_wait(c, cmd);
    if (st == LECNN_OK) { void* p; vkMapMemory(c->device, mem, 0, bytes, 0, &p); memcpy(host, p, bytes); vkUnmapMemory(c->device, mem); }
    vkDestroyBuffer(c->device, staging, NULL); vkFreeMemory(c->device, mem, NULL);
    return st;
}
static lecnn_status dispatch(vk_ctx* c, VkPipeline pipe, vk_buffer* b0, vk_buffer* b1, vk_buffer* b2, vk_buffer* b3,
                             const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    extern VkDescriptorSetLayout g_set_layout;
    VkDescriptorSet ds;
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dai.descriptorPool = c->desc_pool; dai.descriptorSetCount = 1;
    VkDescriptorSetLayout set_layouts[1];
    set_layouts[0] = g_set_layout;
    dai.pSetLayouts = set_layouts;
    VkResult dar = vkAllocateDescriptorSets(c->device, &dai, &ds);
    if (dar != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkAllocateDescriptorSets failed: %d\n", (int)dar); return LECNN_ERR_BACKEND; }
    vk_buffer* bufs[4] = { b0, b1, b2, b3 };
    VkDescriptorBufferInfo binfos[4]; VkWriteDescriptorSet writes[4]; uint32_t nw = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (!bufs[i]) continue;
        binfos[i] = (VkDescriptorBufferInfo){ bufs[i]->buffer, 0, VK_WHOLE_SIZE };
        writes[nw] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[nw].dstSet = ds; writes[nw].dstBinding = i; writes[nw].descriptorCount = 1;
        writes[nw].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[nw].pBufferInfo = &binfos[i];
        nw++;
    }
    vkUpdateDescriptorSets(c->device, nw, writes, 0, NULL);
    VkCommandBuffer cmd = begin_cmd(c); if (!cmd) return LECNN_ERR_BACKEND;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    vkCmdDispatch(cmd, gx, gy, gz);
    lecnn_status st = submit_wait(c, cmd);
    vkResetDescriptorPool(c->device, c->desc_pool, 0);
    return st;
}
VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
static VkPipeline make_pipeline(vk_ctx* c, const uint32_t* spv, size_t words) {
    VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    sci.codeSize = words * 4; sci.pCode = spv;
    VkShaderModule mod; if (vkCreateShaderModule(c->device, &sci, NULL, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = mod; stage.pName = "main";
    VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage = stage; pci.layout = c->layout; pci.basePipelineHandle = VK_NULL_HANDLE;
    VkPipeline pipe;
    VkResult r = vkCreateComputePipelines(c->device, c->pipe_cache, 1, &pci, NULL, &pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    return r == VK_SUCCESS ? pipe : VK_NULL_HANDLE;
}
typedef struct { uint32_t n, cin, h, w, cout, kh, kw, sh, sw; int32_t ph, pw; uint32_t relu; uint32_t groups; uint32_t ocb; } conv_push_t;
typedef struct { uint32_t n, cin, h, w, r, cout; } ps_push_t;
typedef struct { uint32_t count; float alpha; } relu_push_t;
typedef struct { uint32_t count; } add_push_t;
typedef struct { uint32_t count; float lo; float hi; } clamp_push_t;

lecnn_status vk_dispatch_conv(vk_ctx* c, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                              uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                              uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, uint32_t relu, uint32_t groups) {
    uint32_t grp = groups ? groups : 1;
    /* Output-channel blocking x4 reuses each input load for 4 output channels.
       Only valid for dense conv (single group, one thread never crosses groups). */
    uint32_t ocb = (grp == 1 && cout % 4 == 0) ? 4 : 1;
    conv_push_t p = { n, cin, h, wd, cout, kh, kw, sh, sw, ph, pw, relu, grp, ocb };
    uint32_t hout = (h + 2u * (uint32_t)ph - kh) / sh + 1;
    uint32_t wout = (wd + 2u * (uint32_t)pw - kw) / sw + 1;
    return dispatch(c, c->pipe_conv, in, w, bias, out, &p, sizeof(p),
                    (wout + 15) / 16, (hout + 7) / 8, n * (cout / ocb));
}
lecnn_status vk_dispatch_pixelshuffle(vk_ctx* c, vk_buffer* in, vk_buffer* out, uint32_t n, uint32_t cin,
                                      uint32_t h, uint32_t w, uint32_t r, uint32_t cout) {
    ps_push_t p = { n, cin, h, w, r, cout };
    return dispatch(c, c->pipe_ps, in, NULL, NULL, out, &p, sizeof(p),
                    ((w * r + 7) / 8), ((h * r + 7) / 8), n * cout);
}
lecnn_status vk_dispatch_relu(vk_ctx* c, vk_buffer* buf, uint64_t count, float alpha) {
    relu_push_t p = { (uint32_t)count, alpha };
    return dispatch(c, c->pipe_relu, buf, NULL, NULL, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_add(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_add, a, b, NULL, out, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_mul(vk_ctx* c, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count) {
    add_push_t p = { (uint32_t)count };
    return dispatch(c, c->pipe_mul, a, b, NULL, out, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
lecnn_status vk_dispatch_clamp(vk_ctx* c, vk_buffer* buf, uint64_t count, float lo, float hi) {
    clamp_push_t p = { (uint32_t)count, lo, hi };
    return dispatch(c, c->pipe_clamp, buf, NULL, NULL, NULL, &p, sizeof(p), (uint32_t)((count + 255) / 256), 1, 1);
}
vk_ctx* vk_create_ctx(char* name_out, size_t name_cap) {
    vk_ctx* c = (vk_ctx*)calloc(1, sizeof(vk_ctx));
    if (!c) return NULL;
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "lecnn"; app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_0;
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
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(chosen, &props);
    if (name_out && name_cap) snprintf(name_out, name_cap, "%s (Vulkan %u.%u)", props.deviceName,
                                       VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkResult dr = vkCreateDevice(chosen, &dci, NULL, &c->device);
    if (dr != VK_SUCCESS) { fprintf(stderr, "[lecnn-vk] vkCreateDevice failed: %d\n", (int)dr); vkDestroyInstance(c->instance, NULL); free(c); return NULL; }
    vkGetDeviceQueue(c->device, qfam, 0, &c->queue);
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = qfam; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(c->device, &cpi, NULL, &c->cmd_pool);
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 64; dpi.poolSizeCount = 1; dpi.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(c->device, &dpi, NULL, &c->desc_pool) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    VkDescriptorSetLayoutBinding binds[4];
    for (uint32_t i = 0; i < 4; i++) {
        binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 4; dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &g_set_layout) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(conv_push_t) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &g_set_layout;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(c->device, &plci, NULL, &c->layout) != VK_SUCCESS) { vk_destroy_ctx(c); return NULL; }
    VkPipelineCacheCreateInfo cci = { VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    vkCreatePipelineCache(c->device, &cci, NULL, &c->pipe_cache);
    c->pipe_conv = make_pipeline(c, conv_comp_spv, sizeof(conv_comp_spv) / 4);
    c->pipe_ps = make_pipeline(c, pixelshuffle_comp_spv, sizeof(pixelshuffle_comp_spv) / 4);
    c->pipe_relu = make_pipeline(c, relu_comp_spv, sizeof(relu_comp_spv) / 4);
    c->pipe_add = make_pipeline(c, add_comp_spv, sizeof(add_comp_spv) / 4);
    c->pipe_mul = make_pipeline(c, mul_comp_spv, sizeof(mul_comp_spv) / 4);
    c->pipe_clamp = make_pipeline(c, clamp_comp_spv, sizeof(clamp_comp_spv) / 4);
    if (!c->pipe_conv || !c->pipe_ps || !c->pipe_relu || !c->pipe_add || !c->pipe_mul || !c->pipe_clamp) { fprintf(stderr, "[lecnn-vk] pipeline creation failed conv=%p ps=%p relu=%p add=%p mul=%p clamp=%p\n", (void*)c->pipe_conv, (void*)c->pipe_ps, (void*)c->pipe_relu, (void*)c->pipe_add, (void*)c->pipe_mul, (void*)c->pipe_clamp); vk_destroy_ctx(c); return NULL; }
    return c;
}
void vk_destroy_ctx(vk_ctx* c) {
    if (!c) return;
    if (c->device) vkDeviceWaitIdle(c->device);
    vk_buffer_free_all(c);
    if (c->pipe_conv) vkDestroyPipeline(c->device, c->pipe_conv, NULL);
    if (c->pipe_ps) vkDestroyPipeline(c->device, c->pipe_ps, NULL);
    if (c->pipe_relu) vkDestroyPipeline(c->device, c->pipe_relu, NULL);
    if (c->pipe_add) vkDestroyPipeline(c->device, c->pipe_add, NULL);
    if (c->pipe_mul) vkDestroyPipeline(c->device, c->pipe_mul, NULL);
    if (c->pipe_clamp) vkDestroyPipeline(c->device, c->pipe_clamp, NULL);
    if (c->pipe_cache) vkDestroyPipelineCache(c->device, c->pipe_cache, NULL);
    if (c->layout) vkDestroyPipelineLayout(c->device, c->layout, NULL);
    if (g_set_layout) { vkDestroyDescriptorSetLayout(c->device, g_set_layout, NULL); g_set_layout = VK_NULL_HANDLE; }
    if (c->desc_pool) vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
    if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
    if (c->device) vkDestroyDevice(c->device, NULL);
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}
