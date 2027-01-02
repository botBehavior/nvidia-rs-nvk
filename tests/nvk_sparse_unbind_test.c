// SPDX-License-Identifier: MIT
/*
 * Pages of a sparse buffer must read as zero before they are bound and again
 * after vkQueueBindSparse unbinds them. NVK unbinds with a plain VM_BIND UNMAP
 * and relies on the kernel to put the sparse PTEs back; without that the GPU
 * faults on the read and the device is lost.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
	printf("NVK_SPARSE_UNBIND_FAIL %s: %s = %d\n", step, #x, r_); exit(1); } } while (0)

enum { PAGES = 4 };
static const char *step = "setup";
static VkDevice dev;
static VkQueue queue;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkCommandBuffer cb;
static VkFence fence;
static VkBuffer sparse, host;
static uint32_t *map;
static VkDeviceSize page;

static VkDeviceMemory alloc(VkMemoryRequirements req, VkMemoryPropertyFlags want)
{
	for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
		if (!(req.memoryTypeBits & (1u << i)) ||
		    (mem_props.memoryTypes[i].propertyFlags & want) != want)
			continue;
		VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
					   .allocationSize = req.size, .memoryTypeIndex = i};
		VkDeviceMemory m;
		VK(vkAllocateMemory(dev, &ai, NULL, &m));
		return m;
	}
	printf("NVK_SPARSE_UNBIND_FAIL no memory type\n");
	exit(1);
}

static void wait_idle(void)
{
	VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30000000000ull));
	VK(vkResetFences(dev, 1, &fence));
}

static void bind_page(uint32_t index, VkDeviceMemory mem)
{
	VkSparseMemoryBind b = {.resourceOffset = index * page, .size = page, .memory = mem};
	VkSparseBufferMemoryBindInfo bb = {.buffer = sparse, .bindCount = 1, .pBinds = &b};
	VkBindSparseInfo bi = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
			       .bufferBindCount = 1, .pBufferBinds = &bb};
	VK(vkQueueBindSparse(queue, 1, &bi, fence));
	wait_idle();
}

/* Fills page `fill` (if >= 0) on the GPU, then copies the whole buffer out. */
static void run(int fill, uint32_t value)
{
	VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT};
	VkPipelineStageFlags xfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
	VkBufferCopy copy = {.size = PAGES * page};

	memset(map, 0xee, PAGES * page);
	VK(vkBeginCommandBuffer(cb, &bi));
	if (fill >= 0)
		vkCmdFillBuffer(cb, sparse, fill * page, page, value);
	vkCmdPipelineBarrier(cb, xfer, xfer, 0, 1, &mb, 0, NULL, 0, NULL);
	vkCmdCopyBuffer(cb, sparse, host, 1, &copy);
	vkCmdPipelineBarrier(cb, xfer, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
	VK(vkEndCommandBuffer(cb));
	VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			   .commandBufferCount = 1, .pCommandBuffers = &cb};
	VK(vkQueueSubmit(queue, 1, &si, fence));
	wait_idle();
}

static void expect(int bound, uint32_t value)
{
	for (uint32_t p = 0; p < PAGES; p++) {
		uint32_t want = (int)p == bound ? value : 0;
		for (VkDeviceSize i = 0; i < page / 4; i++) {
			uint32_t got = map[p * (page / 4) + i];
			if (got != want) {
				printf("NVK_SPARSE_UNBIND_FAIL %s: page %u word %llu = %08x, want %08x\n",
				       step, p, (unsigned long long)i, got, want);
				exit(1);
			}
		}
	}
	printf("ok: %s\n", step);
}

int main(void)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
				 .apiVersion = VK_API_VERSION_1_1};
	VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
				    .pApplicationInfo = &app};
	VkInstance inst;
	VkPhysicalDevice pd;
	uint32_t n = 1;
	VK(vkCreateInstance(&ici, NULL, &inst));
	VkResult e = vkEnumeratePhysicalDevices(inst, &n, &pd);
	if ((e != VK_SUCCESS && e != VK_INCOMPLETE) || !n) {
		printf("NVK_SPARSE_UNBIND_FAIL no device\n");
		return 1;
	}
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(pd, &props);
	printf("device: %s\n", props.deviceName);
	vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);

	VkQueueFamilyProperties qf[16];
	uint32_t qn = 16, family = ~0u;
	vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf);
	for (uint32_t i = 0; i < qn; i++)
		if (family == ~0u && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
		    (qf[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT))
			family = i;
	if (family == ~0u) {
		printf("NVK_SPARSE_UNBIND_FAIL no sparse graphics queue\n");
		return 1;
	}
	float prio = 1;
	VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
				      .queueFamilyIndex = family, .queueCount = 1,
				      .pQueuePriorities = &prio};
	VkPhysicalDeviceFeatures feat = {.sparseBinding = VK_TRUE, .sparseResidencyBuffer = VK_TRUE};
	VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
				 .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
				 .pEnabledFeatures = &feat};
	VK(vkCreateDevice(pd, &di, NULL, &dev));
	vkGetDeviceQueue(dev, family, 0, &queue);

	VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VK(vkCreateFence(dev, &fi, NULL, &fence));
	VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
				      .queueFamilyIndex = family};
	VkCommandPool pool;
	VK(vkCreateCommandPool(dev, &pi, NULL, &pool));
	VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
					   .commandPool = pool, .commandBufferCount = 1};
	VK(vkAllocateCommandBuffers(dev, &cai, &cb));

	VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				  .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
					   VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
				  .size = 1 << 20,
				  .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
					   VK_BUFFER_USAGE_TRANSFER_DST_BIT};
	VkMemoryRequirements req;
	VK(vkCreateBuffer(dev, &bci, NULL, &sparse));
	vkGetBufferMemoryRequirements(dev, sparse, &req);
	page = req.alignment > 65536 ? req.alignment : 65536;
	req.size = page;
	VkDeviceMemory mem = alloc(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	bci.flags = 0;
	bci.size = PAGES * page;
	VK(vkCreateBuffer(dev, &bci, NULL, &host));
	vkGetBufferMemoryRequirements(dev, host, &req);
	VkDeviceMemory hm = alloc(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
				       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	VK(vkBindBufferMemory(dev, host, hm, 0));
	VK(vkMapMemory(dev, hm, 0, VK_WHOLE_SIZE, 0, (void **)&map));

	step = "never bound reads zero";
	run(-1, 0);
	expect(-1, 0);
	for (int i = 0; i < 2; i++) {
		step = i ? "rebound page reads its data" : "bound page reads its data";
		bind_page(1, mem);
		run(1, 0x5a5a0001 + i);
		expect(1, 0x5a5a0001 + i);
		step = i ? "unbound again reads zero" : "unbound page reads zero";
		bind_page(1, VK_NULL_HANDLE);
		run(-1, 0);
		expect(-1, 0);
	}
	printf("NVK_SPARSE_UNBIND_PASS\n");
	return 0;
}
