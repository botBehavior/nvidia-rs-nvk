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

#define NUM_ELEMS 16384u
#define BUF_BYTES (NUM_ELEMS * sizeof(uint32_t)) /* 64 KiB */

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
    g->pfnGetMemoryFd = (PFN_vkGetMemoryFdKHR)
        vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdKHR");
    g->pfnGetMemoryFdProps = (PFN_vkGetMemoryFdPropertiesKHR)
        vkGetDeviceProcAddr(g->dev, "vkGetMemoryFdPropertiesKHR");
    if (!g->pfnGetMemoryFd || !g->pfnGetMemoryFdProps) {
        fprintf(stderr, "Missing external_memory_fd entrypoints\n");
        exit(2);
    }
}

static void run_compute_1buf(struct GpuCtx *g, const uint32_t *spv, size_t spv_sz,
                             VkBuffer buf0, uint32_t seed) {
    VkDescriptorSetLayoutBinding b = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &b,
    };
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(g->dev, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 4,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(g->dev, &plci, NULL, &pl));

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz, .pCode = spv,
    };
    VkShaderModule sm;
    CK(vkCreateShaderModule(g->dev, &smci, NULL, &sm));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm, .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe;
    CK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps,
    };
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(g->dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(g->dev, &dsai, &ds));

    VkDescriptorBufferInfo dbi = { buf0, 0, BUF_BYTES };
    VkWriteDescriptorSet w = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(g->dev, 1, &w, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g->qfam,
    };
    VkCommandPool cmdp;
    CK(vkCreateCommandPool(g->dev, &cmdpci, NULL, &cmdp));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(g->dev, &cbai, &cb));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &seed);
    vkCmdDispatch(cb, NUM_ELEMS / 64u, 1, 1);
    CK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CK(vkCreateFence(g->dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    CK(vkQueueSubmit(g->queue, 1, &si, fence));
    CK(vkWaitForFences(g->dev, 1, &fence, VK_TRUE, 5000000000ULL));

    vkDestroyFence(g->dev, fence, NULL);
    vkDestroyCommandPool(g->dev, cmdp, NULL);
    vkDestroyDescriptorPool(g->dev, dp, NULL);
    vkDestroyPipeline(g->dev, pipe, NULL);
    vkDestroyShaderModule(g->dev, sm, NULL);
    vkDestroyPipelineLayout(g->dev, pl, NULL);
    vkDestroyDescriptorSetLayout(g->dev, dsl, NULL);
}

static void run_compute_2buf(struct GpuCtx *g, const uint32_t *spv, size_t spv_sz,
                             VkBuffer src_p2p, VkBuffer dst_local) {
    VkDescriptorSetLayoutBinding b[2] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = b,
    };
    VkDescriptorSetLayout dsl;
    CK(vkCreateDescriptorSetLayout(g->dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl;
    CK(vkCreatePipelineLayout(g->dev, &plci, NULL, &pl));

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz, .pCode = spv,
    };
    VkShaderModule sm;
    CK(vkCreateShaderModule(g->dev, &smci, NULL, &sm));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm, .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe;
    CK(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps,
    };
    VkDescriptorPool dp;
    CK(vkCreateDescriptorPool(g->dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    CK(vkAllocateDescriptorSets(g->dev, &dsai, &ds));

    VkDescriptorBufferInfo dbi[2] = {
        { src_p2p, 0, BUF_BYTES },
        { dst_local, 0, BUF_BYTES },
    };
    VkWriteDescriptorSet w[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi[0],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds, .dstBinding = 1, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi[1],
        },
    };
    vkUpdateDescriptorSets(g->dev, 2, w, 0, NULL);

    VkCommandPoolCreateInfo cmdpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = g->qfam,
    };
    VkCommandPool cmdp;
    CK(vkCreateCommandPool(g->dev, &cmdpci, NULL, &cmdp));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmdp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb;
    CK(vkAllocateCommandBuffers(g->dev, &cbai, &cb));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cb, NUM_ELEMS / 64u, 1, 1);
    CK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CK(vkCreateFence(g->dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cb,
    };
    CK(vkQueueSubmit(g->queue, 1, &si, fence));
    CK(vkWaitForFences(g->dev, 1, &fence, VK_TRUE, 5000000000ULL));

    vkDestroyFence(g->dev, fence, NULL);
    vkDestroyCommandPool(g->dev, cmdp, NULL);
    vkDestroyDescriptorPool(g->dev, dp, NULL);
    vkDestroyPipeline(g->dev, pipe, NULL);
    vkDestroyShaderModule(g->dev, sm, NULL);
    vkDestroyPipelineLayout(g->dev, pl, NULL);
    vkDestroyDescriptorSetLayout(g->dev, dsl, NULL);
}

static void test_direction(struct GpuCtx *prod, struct GpuCtx *cons,
                           const char *label, uint32_t seed,
                           const uint32_t *write_spv, size_t write_sz,
                           const uint32_t *read_spv, size_t read_sz) {
    uint64_t t0 = now_ns();

    /* 1. Producer allocates exportable DEVICE_LOCAL (GDDR7 VRAM) buffer */
    VkExternalMemoryBufferCreateInfo ext_buf = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_buf,
        .size = BUF_BYTES,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer prod_buf;
    CK(vkCreateBuffer(prod->dev, &bci, NULL, &prod_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(prod->dev, prod_buf, &mr);

    uint32_t vram_mt = find_mem_type(&prod->mp, mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (vram_mt == ~0u) {
        fprintf(stderr, "%s: no DEVICE_LOCAL memory type\n", label);
        exit(2);
    }

    VkMemoryDedicatedAllocateInfo ded_exp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = prod_buf,
    };
    VkExportMemoryAllocateInfo exp_ai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &ded_exp,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exp_ai,
        .allocationSize = mr.size,
        .memoryTypeIndex = vram_mt,
    };
    VkDeviceMemory prod_mem;
    CK(vkAllocateMemory(prod->dev, &mai, NULL, &prod_mem));
    CK(vkBindBufferMemory(prod->dev, prod_buf, prod_mem, 0));

    /* 2. Producer compute shader populates GDDR7 VRAM directly on GPU A */
    run_compute_1buf(prod, write_spv, write_sz, prod_buf, seed);

    /* 3. Export dma-buf fd (VRAM_BAR1) from GPU A */
    VkMemoryGetFdInfoKHR get_fd = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = prod_mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    int dmabuf_fd = -1;
    CK(prod->pfnGetMemoryFd(prod->dev, &get_fd, &dmabuf_fd));
    if (dmabuf_fd < 0) { fprintf(stderr, "%s: bad dmabuf fd\n", label); exit(2); }

    /* 4. Consumer imports dma-buf fd into GPU B's Blackwell MMU page tables */
    VkBuffer cons_p2p_buf;
    CK(vkCreateBuffer(cons->dev, &bci, NULL, &cons_p2p_buf));
    VkMemoryRequirements cmr;
    vkGetBufferMemoryRequirements(cons->dev, cons_p2p_buf, &cmr);

    VkMemoryFdPropertiesKHR fd_props = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    };
    CK(cons->pfnGetMemoryFdProps(cons->dev,
                                 VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                 dmabuf_fd, &fd_props));
    uint32_t imp_bits = cmr.memoryTypeBits & fd_props.memoryTypeBits;
    uint32_t imp_mt = find_mem_type(&cons->mp, imp_bits, 0, 0);
    if (imp_mt == ~0u) {
        fprintf(stderr, "%s: no compatible import memType (buf=0x%x fd=0x%x)\n",
                label, cmr.memoryTypeBits, fd_props.memoryTypeBits);
        exit(2);
    }

    VkMemoryDedicatedAllocateInfo ded_imp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = cons_p2p_buf,
    };
    VkImportMemoryFdInfoKHR imp_fi = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = &ded_imp,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = dmabuf_fd,
    };
    VkMemoryAllocateInfo imp_ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imp_fi,
        .allocationSize = cmr.size,
        .memoryTypeIndex = imp_mt,
    };
    VkDeviceMemory cons_p2p_mem;
    CK(vkAllocateMemory(cons->dev, &imp_ai, NULL, &cons_p2p_mem));
    CK(vkBindBufferMemory(cons->dev, cons_p2p_buf, cons_p2p_mem, 0));

    /* 5. Consumer allocates host-visible output buffer on GPU B */
    VkBufferCreateInfo out_bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = BUF_BYTES,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer cons_out_buf;
    CK(vkCreateBuffer(cons->dev, &out_bci, NULL, &cons_out_buf));
    VkMemoryRequirements omr;
    vkGetBufferMemoryRequirements(cons->dev, cons_out_buf, &omr);
    uint32_t host_mt = find_mem_type(&cons->mp, omr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo out_ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = omr.size,
        .memoryTypeIndex = host_mt,
    };
    VkDeviceMemory cons_out_mem;
    CK(vkAllocateMemory(cons->dev, &out_ai, NULL, &cons_out_mem));
    CK(vkBindBufferMemory(cons->dev, cons_out_buf, cons_out_mem, 0));

    /* 6. Consumer SM shader reads directly from GPU A's GDDR7 VRAM over PCIe BAR1! */
    run_compute_2buf(cons, read_spv, read_sz, cons_p2p_buf, cons_out_buf);

    /* 7. Verify all 16,384 dwords bit-exact */
    uint32_t *out_ptr = NULL;
    CK(vkMapMemory(cons->dev, cons_out_mem, 0, BUF_BYTES, 0, (void **)&out_ptr));
    uint32_t mismatches = 0;
    uint32_t fnv = 2166136261u;
    for (uint32_t i = 0; i < NUM_ELEMS; i++) {
        uint32_t prod_val = (i * 0x9e3779b1u) ^ seed;
        uint32_t expect = prod_val * 3u + 0x1337u;
        uint32_t got = out_ptr[i];
        fnv ^= got;
        fnv *= 16777619u;
        if (got != expect) {
            if (mismatches < 5)
                fprintf(stderr, "%s MISMATCH[%u]: got=0x%08x expect=0x%08x\n",
                        label, i, got, expect);
            mismatches++;
        }
    }
    vkUnmapMemory(cons->dev, cons_out_mem);

    uint64_t elapsed_us = (now_ns() - t0) / 1000ULL;
    printf("P2P_SHADER %s prod_mt=%u(flags=0x%x) imp_mt=%u(flags=0x%x) elems=%u mismatches=%u fnv1a=0x%08x us=%llu\n",
           label, vram_mt, prod->mp.memoryTypes[vram_mt].propertyFlags,
           imp_mt, cons->mp.memoryTypes[imp_mt].propertyFlags,
           NUM_ELEMS, mismatches, fnv, (unsigned long long)elapsed_us);
    fflush(stdout);

    vkDestroyBuffer(cons->dev, cons_out_buf, NULL);
    vkFreeMemory(cons->dev, cons_out_mem, NULL);
    vkDestroyBuffer(cons->dev, cons_p2p_buf, NULL);
    vkFreeMemory(cons->dev, cons_p2p_mem, NULL);
    vkDestroyBuffer(prod->dev, prod_buf, NULL);
    vkFreeMemory(prod->dev, prod_mem, NULL);

    if (mismatches != 0)
        exit(3);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s write.spv read.spv\n", argv[0]);
        return 1;
    }
    size_t write_sz = 0, read_sz = 0;
    uint32_t *write_spv = slurp_u32(argv[1], &write_sz);
    uint32_t *read_spv = slurp_u32(argv[2], &read_sz);

    VkApplicationInfo ai = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &ai,
    };
    VkInstance inst;
    CK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t n = 8;
    VkPhysicalDevice pds[8];
    CK(vkEnumeratePhysicalDevices(inst, &n, pds));
    printf("Vulkan physical devices found: %u\n", n);
    if (n < 2) {
        fprintf(stderr, "Need >=2 Vulkan GPUs for cross-GPU P2P shader test\n");
        return 2;
    }

    struct GpuCtx g0, g1;
    init_gpu(pds[0], &g0);
    init_gpu(pds[1], &g1);
    printf("GPU0: %s\nGPU1: %s\n", g0.name, g1.name);

    test_direction(&g0, &g1, "GPU0_TO_GPU1_VRAM_BAR1", 0x5a5a1234u,
                   write_spv, write_sz, read_spv, read_sz);
    test_direction(&g1, &g0, "GPU1_TO_GPU0_VRAM_BAR1", 0xcafe4321u,
                   write_spv, write_sz, read_spv, read_sz);

    vkDestroyDevice(g0.dev, NULL);
    vkDestroyDevice(g1.dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(write_spv);
    free(read_spv);
    puts("NVK_P2P_VRAM_BAR1_SHADER_PASS");
    return 0;
}
