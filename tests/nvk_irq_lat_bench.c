#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 500;
    if (iters < 10) iters = 10;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk_irq_lat_bench",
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
    if (ndev == 0) { fprintf(stderr, "No Vulkan devices\n"); return 2; }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devs[0], &props);

    uint32_t nq = 16;
    VkQueueFamilyProperties qp[16];
    vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &nq, qp);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < nq; i++) {
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev;
    CK(vkCreateDevice(devs[0], &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    /* Allocate a 4 KiB DEVICE_LOCAL buffer for minimal vkCmdFillBuffer work */
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 4096,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer buf;
    CK(vkCreateBuffer(dev, &bci, NULL, &buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(devs[0], &mp);
    uint32_t mt = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mt = i; break;
        }
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem;
    CK(vkAllocateMemory(dev, &mai, NULL, &mem));
    CK(vkBindBufferMemory(dev, buf, mem, 0));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool pool;
    CK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    CK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    CK(vkBeginCommandBuffer(cmd, &cbi));
    vkCmdFillBuffer(cmd, buf, 0, 256, 0x12345678u);
    CK(vkEndCommandBuffer(cmd));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    CK(vkCreateFence(dev, &fci, NULL, &fence));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };

    /* Warmup */
    for (int i = 0; i < 50; i++) {
        CK(vkResetFences(dev, 1, &fence));
        CK(vkQueueSubmit(queue, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
    }

    uint64_t *samples = calloc((size_t)iters, sizeof(uint64_t));
    uint64_t t_all0 = now_ns();
    for (int i = 0; i < iters; i++) {
        uint64_t t0 = now_ns();
        CK(vkResetFences(dev, 1, &fence));
        CK(vkQueueSubmit(queue, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
        samples[i] = now_ns() - t0;
    }
    uint64_t t_all1 = now_ns();

    qsort(samples, (size_t)iters, sizeof(uint64_t), cmp_u64);
    double sum = 0.0;
    for (int i = 0; i < iters; i++) sum += (double)samples[i];
    double mean_us = (sum / (double)iters) / 1000.0;
    double min_us  = (double)samples[0] / 1000.0;
    double p50_us  = (double)samples[iters / 2] / 1000.0;
    double p95_us  = (double)samples[(iters * 95) / 100] / 1000.0;
    double p99_us  = (double)samples[(iters * 99) / 100] / 1000.0;
    double max_us  = (double)samples[iters - 1] / 1000.0;
    double rate    = (double)iters / ((double)(t_all1 - t_all0) / 1e9);

    printf("IRQ_LAT_BENCH dev=\"%s\" iters=%d min_us=%.2f p50_us=%.2f mean_us=%.2f p95_us=%.2f p99_us=%.2f max_us=%.2f submits_per_s=%.1f\n",
           props.deviceName, iters, min_us, p50_us, mean_us, p95_us, p99_us, max_us, rate);

    free(samples);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyBuffer(dev, buf, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
