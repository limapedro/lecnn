/* Falsification probe: does AMDVLK accept AND EXECUTE SPV_INTEL_int4
 * cooperative-matrix SPIR-V in the Vulkan environment?
 * (see docs/hardware/INT4_VULKAN.md §8.3; assembled by spirv-as from
 *  benchmarks/int4_kernel.spvasm)
 * Build: cl spirv_int4_probe.c vulkan-1.lib (SDK Lib on path).
 * Run:   spirv_int4_probe.exe benchmarks\int4_kernel.spv
 * Exit 0 + C all-16s => native INT4 WMMA reachable via hand-written SPIR-V. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static VkBuffer make_buf(VkDevice dev, VkPhysicalDevice phys, size_t bytes, void** mapped) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    if (vkCreateBuffer(dev, &bi, NULL, &buf) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
    if (type == UINT32_MAX) { vkDestroyBuffer(dev, buf, NULL); return VK_NULL_HANDLE; }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = type;
    VkDeviceMemory mem;
    if (vkAllocateMemory(dev, &ai, NULL, &mem) != VK_SUCCESS) { vkDestroyBuffer(dev, buf, NULL); return VK_NULL_HANDLE; }
    vkBindBufferMemory(dev, buf, mem, 0);
    /* stash mem in buffer's user data via map result side-channel: store in global arrays */
    extern VkDeviceMemory g_mems[8]; extern int g_nmems;
    g_mems[g_nmems++] = mem;
    vkMapMemory(dev, mem, 0, bytes, 0, mapped);
    return buf;
}
VkDeviceMemory g_mems[8];
int g_nmems = 0;

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* path = argc > 1 ? argv[1] : "benchmarks/int4_kernel.spv";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 2; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    void* code = malloc(sz);
    if (fread(code, 1, sz, f) != (size_t)sz) { printf("read failed\n"); return 2; }
    fclose(f);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "int4probe"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("no instance\n"); return 3; }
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
    if (!chosen) { printf("no compute device\n"); return 3; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(chosen, &props);
    printf("device: %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    feat.cooperativeMatrix = VK_TRUE;
    const char* exts[] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &feat;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    VkResult r = vkCreateDevice(chosen, &dci, NULL, &dev);
    if (r != VK_SUCCESS) { printf("vkCreateDevice=%d\n", (int)r); return 3; }
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    sci.codeSize = (size_t)sz; sci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    printf("creating shader module (%ld bytes)...\n", sz); fflush(stdout);
    r = vkCreateShaderModule(dev, &sci, NULL, &mod);
    printf("vkCreateShaderModule = %d\n", (int)r);
    if (r != VK_SUCCESS) return (int)r;

    /* buffers: A/B packed nibbles (0x11 = all ones), C int32 */
    void *pa, *pb, *pc;
    VkBuffer ba = make_buf(dev, chosen, 256, &pa);
    VkBuffer bb = make_buf(dev, chosen, 256, &pb);
    VkBuffer bc = make_buf(dev, chosen, 256 * 4, &pc);
    memset(pa, 0x11, 256); memset(pb, 0x11, 256); memset(pc, 0, 256 * 4);

    VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 3; dslci.pBindings = binds;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl);
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout layout;
    vkCreatePipelineLayout(dev, &plci, NULL, &layout);
    VkPipelineShaderStageCreateInfo stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = mod; stage.pName = "main";
    VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage = stage; pci.layout = layout;
    VkPipeline pipe = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe);
    printf("vkCreateComputePipelines = %d\n", (int)r);
    if (r != VK_SUCCESS) return (int)r;

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &dps;
    VkDescriptorPool pool; vkCreateDescriptorPool(dev, &dpi, NULL, &pool);
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dai.descriptorPool = pool; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &dai, &ds);
    VkDescriptorBufferInfo infos[3] = { {ba, 0, VK_WHOLE_SIZE}, {bb, 0, VK_WHOLE_SIZE}, {bc, 0, VK_WHOLE_SIZE} };
    VkWriteDescriptorSet writes[3];
    uint32_t bnd[3] = {0, 1, 3};
    for (int i = 0; i < 3; i++) {
        writes[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        writes[i].dstSet = ds; writes[i].dstBinding = bnd[i]; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = qfam;
    VkCommandPool cmdpool; vkCreateCommandPool(dev, &cpi, NULL, &cmdpool);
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
    r = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    printf("vkQueueSubmit = %d\n", (int)r);
    vkQueueWaitIdle(queue);
    int32_t* C = (int32_t*)pc;
    long long sum = 0; int mn = C[0], mx = C[0];
    for (int i = 0; i < 256; i++) { sum += C[i]; if (C[i] < mn) mn = C[i]; if (C[i] > mx) mx = C[i]; }
    printf("C: min=%d max=%d sum=%lld first8=[%d %d %d %d %d %d %d %d]\n", mn, mx, sum,
           C[0], C[1], C[2], C[3], C[4], C[5], C[6], C[7]);
    printf("%s\n", (mn == 16 && mx == 16) ? "INT4 EXECUTION CORRECT (all outputs = 16 = sum of 16 ones)" : "INT4 executed but values unexpected (see above)");
    return 0;
}
