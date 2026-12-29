#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CK(x) do { \
    VkResult r_ = (x); \
    if (r_ != VK_SUCCESS) { \
        fprintf(stderr, "VK FAIL %s = %d at line %d\n", #x, r_, __LINE__); \
        exit(2); \
    } \
} while (0)

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t *slurp_u32(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint32_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read %s\n", path);
        exit(2);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

struct GpuCtx {
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties mp;
    char name[256];
    PFN_vkGetMemoryFdKHR pfnGetMemoryFd;
    PFN_vkGetMemoryFdPropertiesKHR pfnGetMemoryFdProps;
    VkCommandPool pool;
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t type_bits,
                              VkMemoryPropertyFlags req,
                              VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0)
            return i;
    }
    return ~0u;
}

static void init_gpu(VkPhysicalDevice phys, struct GpuCtx *g) {
    memset(g, 0, sizeof(*g));
    g->phys = phys;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    snprintf(g->name, sizeof(g->name), "%s", props.deviceName);
    vkGetPhysicalDeviceMemoryProperties(phys, &g->mp);

    uint32_t nq = 16;
    VkQueueFamilyProperties qp[16];
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qp);
    g->qfam = ~0u;
    for (uint32_t i = 0; i < nq; i++) {
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g->qfam = i; break; }
    }
    if (g->qfam == ~0u) { fprintf(stderr, "No compute queue\n"); exit(2); }

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g->qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = exts,
    };
    CK(vkCreateDevice(phys, &dci, NULL, &g->dev));
    vkGetDeviceQueue(g->dev, g->qfam, 0, &g->queue);
    g->pfnGetMemoryFd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdKHR");
    g->pfnGetMemoryFdProps = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdPropertiesKHR");
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g->qfam,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    CK(vkCreateCommandPool(g->dev, &cpci, NULL, &g->pool));
}

static void bench_direction(const char *label, struct GpuCtx *prod, struct GpuCtx *cons,
                            const uint32_t *spv, size_t spv_sz,
                            uint64_t bytes, int iters, uint32_t seed) {
    /* 1. Producer allocates exportable DEVICE_LOCAL GDDR7 VRAM buffer (filled via vkCmdFillBuffer) */
    VkExternalMemoryBufferCreateInfo exp_bci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo pbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &exp_bci,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer pbuf;
    CK(vkCreateBuffer(prod->dev, &pbci, NULL, &pbuf));
    VkMemoryRequirements pmr;
    vkGetBufferMemoryRequirements(prod->dev, pbuf, &pmr);
    uint32_t pmt = find_mem_type(&prod->mp, pmr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (pmt == ~0u) pmt = find_mem_type(&prod->mp, pmr.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    VkExportMemoryAllocateInfo emai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkMemoryAllocateInfo pmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &emai,
        .allocationSize = pmr.size,
        .memoryTypeIndex = pmt,
    };
    VkDeviceMemory pmem;
    CK(vkAllocateMemory(prod->dev, &pmai, NULL, &pmem));
    CK(vkBindBufferMemory(prod->dev, pbuf, pmem, 0));

    /* Fill producer VRAM with known pattern */
    VkCommandBuffer pcmd;
    VkCommandBufferAllocateInfo pcbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = prod->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    CK(vkAllocateCommandBuffers(prod->dev, &pcbai, &pcmd));
    VkCommandBufferBeginInfo cbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(pcmd, &cbi));
    vkCmdFillBuffer(pcmd, pbuf, 0, bytes, 0xa5a50000u | (seed & 0xffffu));
    CK(vkEndCommandBuffer(pcmd));
    VkSubmitInfo psi = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &pcmd,
    };
    CK(vkQueueSubmit(prod->queue, 1, &psi, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(prod->queue));
    vkFreeCommandBuffers(prod->dev, prod->pool, 1, &pcmd);

    VkMemoryGetFdInfoKHR gfdi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = pmem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    int dmabuf_fd = -1;
    CK(prod->pfnGetMemoryFd(prod->dev, &gfdi, &dmabuf_fd));

    /* 2. Consumer imports peer VRAM_BAR1 dma-buf */
    VkExternalMemoryBufferCreateInfo imp_bci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo cbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &imp_bci,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    VkBuffer csrc;
    CK(vkCreateBuffer(cons->dev, &cbci, NULL, &csrc));
    VkMemoryRequirements cmr;
    vkGetBufferMemoryRequirements(cons->dev, csrc, &cmr);
    VkMemoryFdPropertiesKHR fdprops = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    CK(cons->pfnGetMemoryFdProps(cons->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                 dmabuf_fd, &fdprops));
    uint32_t cmt = find_mem_type(&cons->mp, cmr.memoryTypeBits & fdprops.memoryTypeBits, 0, 0);
    if (cmt == ~0u) { fprintf(stderr, "No compatible import mem type\n"); exit(2); }
    VkImportMemoryFdInfoKHR imfi = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = dmabuf_fd,
    };
    VkMemoryAllocateInfo cmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imfi,
        .allocationSize = cmr.size,
        .memoryTypeIndex = cmt,
    };
    VkDeviceMemory csrc_mem;
    CK(vkAllocateMemory(cons->dev, &cmai, NULL, &csrc_mem));
    CK(vkBindBufferMemory(cons->dev, csrc, csrc_mem, 0));

    /* 3. Consumer local DEVICE_LOCAL output buffer + 4 KiB readback buffer */
    VkBufferCreateInfo dbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
    VkBuffer cdst;
    CK(vkCreateBuffer(cons->dev, &dbci, NULL, &cdst));
    VkMemoryRequirements dmr;
    vkGetBufferMemoryRequirements(cons->dev, cdst, &dmr);
    uint32_t dmt = find_mem_type(&cons->mp, dmr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (dmt == ~0u) dmt = find_mem_type(&cons->mp, dmr.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    VkMemoryAllocateInfo dmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = dmr.size,
        .memoryTypeIndex = dmt,
    };
    VkDeviceMemory cdst_mem;
    CK(vkAllocateMemory(cons->dev, &dmai, NULL, &cdst_mem));
    CK(vkBindBufferMemory(cons->dev, cdst, cdst_mem, 0));

    VkBufferCreateInfo rbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 4096,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer crb;
    CK(vkCreateBuffer(cons->dev, &rbci, NULL, &crb));
    VkMemoryRequirements rmr;
    vkGetBufferMemoryRequirements(cons->dev, crb, &rmr);
    uint32_t rmt = find_mem_type(&cons->mp, rmr.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo rmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = rmr.size,
        .memoryTypeIndex = rmt,
    };
    VkDeviceMemory crb_mem;
    CK(vkAllocateMemory(cons->dev, &rmai, NULL, &crb_mem));
    CK(vkBindBufferMemory(cons->dev, crb, crb_mem, 0));

    /* 4. Consumer compute pipeline */
    VkDescriptorSetLayoutBinding bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(cons->dev, &dslci, NULL, &dsl));
    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 8 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(cons->dev, &plci, NULL, &pl));
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz,
        .pCode = spv,
    };
    VkShaderModule sm;
    CK(vkCreateShaderModule(cons->dev, &smci, NULL, &sm));
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe;
    CK(vkCreateComputePipelines(cons->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(cons->dev, &dpci, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(cons->dev, &dsai, &ds));
    VkDescriptorBufferInfo dbis[2] = {
        { .buffer = csrc, .offset = 0, .range = bytes },
        { .buffer = cdst, .offset = 0, .range = bytes },
    };
    VkWriteDescriptorSet wds[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] },
    };
    vkUpdateDescriptorSets(cons->dev, 2, wds, 0, NULL);

    /* Record compute dispatch command buffer */
    VkCommandBuffer ccmd;
    VkCommandBufferAllocateInfo ccbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cons->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    CK(vkAllocateCommandBuffers(cons->dev, &ccbai, &ccmd));
    uint32_t count_vec4 = (uint32_t)(bytes / 16);
    uint32_t groups = (count_vec4 + 255) / 256;
    if (groups > 4096) groups = 4096;
    uint32_t pc[2] = { count_vec4, seed };

    CK(vkBeginCommandBuffer(ccmd, &cbi));
    vkCmdBindPipeline(ccmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(ccmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(ccmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatch(ccmd, groups, 1, 1);
    CK(vkEndCommandBuffer(ccmd));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CK(vkCreateFence(cons->dev, &fci, NULL, &fence));
    VkSubmitInfo csi = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ccmd,
    };

    /* 3 warmups */
    for (int i = 0; i < 3; i++) {
        CK(vkResetFences(cons->dev, 1, &fence));
        CK(vkQueueSubmit(cons->queue, 1, &csi, fence));
        CK(vkWaitForFences(cons->dev, 1, &fence, VK_TRUE, 10000000000ULL));
    }

    /* Timed runs */
    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; i++) {
        CK(vkResetFences(cons->dev, 1, &fence));
        CK(vkQueueSubmit(cons->queue, 1, &csi, fence));
        CK(vkWaitForFences(cons->dev, 1, &fence, VK_TRUE, 10000000000ULL));
    }
    uint64_t dt = now_ns() - t0;

    /* Verify first 2 KiB + last 2 KiB of cdst */
    VkCommandBuffer vcmd;
    CK(vkAllocateCommandBuffers(cons->dev, &ccbai, &vcmd));
    CK(vkBeginCommandBuffer(vcmd, &cbi));
    VkBufferCopy regions[2] = {
        { .srcOffset = 0, .dstOffset = 0, .size = 2048 },
        { .srcOffset = bytes - 2048, .dstOffset = 2048, .size = 2048 },
    };
    vkCmdCopyBuffer(vcmd, cdst, crb, 2, regions);
    CK(vkEndCommandBuffer(vcmd));
    VkSubmitInfo vsi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &vcmd };
    CK(vkQueueSubmit(cons->queue, 1, &vsi, VK_NULL_HANDLE));
    CK(vkQueueWaitIdle(cons->queue));
    vkFreeCommandBuffers(cons->dev, cons->pool, 1, &vcmd);

    void *mapped = NULL;
    CK(vkMapMemory(cons->dev, crb_mem, 0, 4096, 0, &mapped));
    const uint32_t *got = (const uint32_t *)mapped;
    uint32_t pat = 0xa5a50000u | (seed & 0xffffu);
    uint32_t exp[4] = {
        pat ^ seed,
        pat ^ (seed ^ 0x55555555u),
        pat ^ (seed ^ 0xaaaaaaaau),
        pat ^ (seed + 1u),
    };
    int mism = 0;
    for (int i = 0; i < 1024; i++) {
        if (got[i] != exp[i & 3]) mism++;
    }
    vkUnmapMemory(cons->dev, crb_mem);

    double avg_us = ((double)dt / (double)iters) / 1000.0;
    double gbps = ((double)bytes / (avg_us * 1e-6)) / 1e9;
    printf("P2P_BW dir=%s size_kib=%llu iters=%d avg_us=%.2f p2p_read_gbps=%.3f mismatches=%d\n",
           label, (unsigned long long)(bytes >> 10), iters, avg_us, gbps, mism);
    if (mism != 0) {
        fprintf(stderr, "FAIL: %d mismatches in %s\n", mism, label);
        exit(1);
    }

    vkDestroyFence(cons->dev, fence, NULL);
    vkFreeCommandBuffers(cons->dev, cons->pool, 1, &ccmd);
    vkDestroyDescriptorPool(cons->dev, dp, NULL);
    vkDestroyPipeline(cons->dev, pipe, NULL);
    vkDestroyShaderModule(cons->dev, sm, NULL);
    vkDestroyPipelineLayout(cons->dev, pl, NULL);
    vkDestroyDescriptorSetLayout(cons->dev, dsl, NULL);
    vkDestroyBuffer(cons->dev, crb, NULL);
    vkFreeMemory(cons->dev, crb_mem, NULL);
    vkDestroyBuffer(cons->dev, cdst, NULL);
    vkFreeMemory(cons->dev, cdst_mem, NULL);
    vkDestroyBuffer(cons->dev, csrc, NULL);
    vkFreeMemory(cons->dev, csrc_mem, NULL);
    vkDestroyBuffer(prod->dev, pbuf, NULL);
    vkFreeMemory(prod->dev, pmem, NULL);
}

int main(int argc, char **argv) {
    const char *spv_path = argc > 1 ? argv[1] : "shaders/p2p_bw.spv";
    size_t spv_sz = 0;
    uint32_t *spv = slurp_u32(spv_path, &spv_sz);

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk_p2p_bw_bench",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst;
    CK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 8;
    VkPhysicalDevice devs[8];
    CK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    if (ndev < 2) {
        fprintf(stderr, "Need >=2 Vulkan devices, got %u\n", ndev);
        return 2;
    }

    struct GpuCtx g0, g1;
    init_gpu(devs[0], &g0);
    init_gpu(devs[1], &g1);
    printf("P2P_DEVS gpu0=\"%s\" gpu1=\"%s\"\n", g0.name, g1.name);

    const uint64_t sizes[] = {
        64ULL << 10,
        1ULL << 20,
        16ULL << 20,
        64ULL << 20,
    };
    const int iters[] = { 100, 50, 20, 10 };

    for (size_t s = 0; s < sizeof(sizes)/sizeof(sizes[0]); s++) {
        bench_direction("0c_to_0d", &g0, &g1, spv, spv_sz, sizes[s], iters[s], 0x11110000u + (uint32_t)s);
        bench_direction("0d_to_0c", &g1, &g0, spv, spv_sz, sizes[s], iters[s], 0x22220000u + (uint32_t)s);
    }

    vkDestroyCommandPool(g0.dev, g0.pool, NULL);
    vkDestroyCommandPool(g1.dev, g1.pool, NULL);
    vkDestroyDevice(g0.dev, NULL);
    vkDestroyDevice(g1.dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(spv);
    printf("NVK_P2P_BW_BENCH_PASS\n");
    return 0;
}
