/* Probe accumulator fragment mapping for coopmat INT8 on AMDVLK:
 * runs probe_accmap{32,64}.spv and prints (lane,comp) -> (row,col).
 * Build: cl probe_accmap.c vulkan-1.lib (SDK). Run from repo root. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t* read_file(const char* path, long* sz) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); *sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t* b = malloc(*sz);
    if (fread(b, 1, *sz, f) != (size_t)*sz) { fclose(f); free(b); return NULL; }
    fclose(f);
    return b;
}
static VkBuffer make_buf(VkDevice dev, VkPhysicalDevice phys, size_t bytes, void** mapped, VkDeviceMemory* mem_out) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    if (vkCreateBuffer(dev, &bi, NULL, &buf) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = type;
    if (vkAllocateMemory(dev, &ai, NULL, mem_out) != VK_SUCCESS) { vkDestroyBuffer(dev, buf, NULL); return VK_NULL_HANDLE; }
    vkBindBufferMemory(dev, buf, *mem_out, 0);
    vkMapMemory(dev, *mem_out, 0, bytes, 0, mapped);
    return buf;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    (void)argc; (void)argv;
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "accmap"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 3;
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice* phys = malloc(n * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(inst, &n, phys);
    VkPhysicalDevice chosen = VK_NULL_HANDLE; uint32_t qfam = 0;
    for (uint32_t i = 0; i < n && !chosen; i++) {
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, NULL);
        VkQueueFamilyProperties* qs = malloc(nq * sizeof(VkQueueFamilyProperties));
        vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &nq, qs);
        for (uint32_t q = 0; q < nq; q++)
            if (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { chosen = phys[i]; qfam = q; break; }
        free(qs);
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    feat.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sgfeat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT };
    sgfeat.subgroupSizeControl = VK_TRUE;
    feat.pNext = &sgfeat;
    const char* exts[] = { "VK_KHR_cooperative_matrix", "VK_EXT_subgroup_size_control" };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &feat;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    VkResult r = vkCreateDevice(chosen, &dci, NULL, &dev);
    if (r != VK_SUCCESS) { printf("vkCreateDevice=%d\n", (int)r); return 3; }
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    /* input matrices */
    int8_t hA[256], hB1[256], hB2[256];
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) {
            hA[i * 16 + j] = (i == j) ? 1 : 0;
            hB1[i * 16 + j] = (int8_t)i;
            hB2[i * 16 + j] = (int8_t)j;
        }
    void *pa, *pb1, *pb2, *po;
    VkDeviceMemory ma, mb1, mb2, mo;
    VkBuffer ba = make_buf(dev, chosen, 256, &pa, &ma);
    VkBuffer bb1 = make_buf(dev, chosen, 256, &pb1, &mb1);
    VkBuffer bb2 = make_buf(dev, chosen, 256, &pb2, &mb2);
    VkBuffer bo = make_buf(dev, chosen, 64 * 8 * 2 * 4, &po, &mo);
    memcpy(pa, hA, 256); memcpy(pb1, hB1, 256); memcpy(pb2, hB2, 256); memset(po, 0, 64 * 8 * 2 * 4);

    VkDescriptorSetLayoutBinding binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 4; dslci.pBindings = binds;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout layout; vkCreatePipelineLayout(dev, &plci, NULL, &layout);
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &dps;
    VkDescriptorPool pool; vkCreateDescriptorPool(dev, &dpi, NULL, &pool);
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &dai, &ds);
    VkBuffer bufs[4] = {ba, bb1, bb2, bo};
    VkDescriptorBufferInfo infos[4];
    VkWriteDescriptorSet writes[4];
    for (int i = 0; i < 4; i++) {
        infos[i] = (VkDescriptorBufferInfo){bufs[i], 0, VK_WHOLE_SIZE};
        writes[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[i].dstSet = ds; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = qfam;
    VkCommandPool cmdpool; vkCreateCommandPool(dev, &cpi, NULL, &cmdpool);

    const char* files[2] = { "benchmarks/probe_accmap64.spv", "benchmarks/probe_accmap32.spv" };
    const char* labels[2] = { "default subgroup (64)", "forced subgroupSize=32" };
    for (int variant = 0; variant < 2; variant++) {
        long sz = 0;
        uint8_t* code = read_file(files[variant], &sz);
        if (!code) { printf("cannot read %s\n", files[variant]); return 2; }
        VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        sci.codeSize = (size_t)sz; sci.pCode = code;
        VkShaderModule mod;
        r = vkCreateShaderModule(dev, &sci, NULL, &mod);
        if (r != VK_SUCCESS) { printf("module %s = %d\n", files[variant], (int)r); continue; }
        VkPipelineShaderStageCreateInfo stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = mod; stage.pName = "main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT };
        req.requiredSubgroupSize = variant == 1 ? 32 : 0;
        if (variant == 1) stage.pNext = &req;
        VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pci.stage = stage; pci.layout = layout;
        VkPipeline pipe;
        r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe);
        printf("pipeline [%s] = %d\n", labels[variant], (int)r);
        if (r != VK_SUCCESS) continue;
        memset(po, 0, 64 * 8 * 2 * 4);
        VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cai.commandPool = cmdpool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
        VkCommandBuffer cmd; vkAllocateCommandBuffers(dev, &cai, &cmd);
        VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cmd, &cbbi);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
        vkCmdDispatch(cmd, 1, 1, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        int* O = (int*)po;
        printf(" mapping [%s] (lane,comp)->(row,col):\n", labels[variant]);
        int lanes = variant == 0 ? 64 : 32;
        for (int lane = 0; lane < lanes; lane++) {
            printf("  lane %2d:", lane);
            for (int i = 0; i < 8; i++)
                printf(" (%d,%d)", O[(lane * 8 + i) * 2 + 0], O[(lane * 8 + i) * 2 + 1]);
            printf("\n");
        }
        vkDestroyPipeline(dev, pipe, NULL);
        vkDestroyShaderModule(dev, mod, NULL);
        free(code);
        /* zero output for next variant writes beyond 32 lanes */
        memset(po, 0, 64 * 8 * 2 * 4);
    }
    return 0;
}
