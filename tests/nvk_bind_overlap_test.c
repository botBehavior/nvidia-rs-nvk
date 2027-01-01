/*
 * Synchronous VM_BIND vs. a queued async VM_BIND that is waiting on GPU work.
 *
 * A host semaphore acquire holds an EXEC open until the CPU releases it, and an
 * async VM_BIND waits on that EXEC. Meanwhile a synchronous VM_BIND of
 *   1. a disjoint range must complete without waiting for the release;
 *   2. the same range must not complete before it.
 *   3. The held EXEC must also be fenced on a BO that was exported as a dma-buf
 *      only after it was mapped and used.
 * The release is on a timer, so a driver that drains every async bind fails
 * check 1 instead of hanging.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/nouveau_drm.h>

#define RELEASE_MS 600
#define SEM_PAYLOAD 0x1000u
#define CHECK(x) do { int r_ = (x); if (r_) { \
	fprintf(stderr, "FAIL line %d: rc=%d\n", __LINE__, r_); return 2; } } while (0)

static uint64_t mono_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int vm_init(int fd)
{
	struct drm_nouveau_vm_init req = {
		.kernel_managed_addr = 0x8000000000ULL,
		.kernel_managed_size = 0x8000000000ULL,
	};
	return ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &req) < 0 ? -errno : 0;
}

static int chan_alloc(int fd, uint32_t engine_mask, uint32_t *out_chan)
{
	struct drm_nouveau_channel_alloc req;
	memset(&req, 0, sizeof(req));
	req.tt_ctxdma_handle = engine_mask;
	if (ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &req) < 0)
		return -errno;
	*out_chan = req.channel;
	return 0;
}

static int syncobj_create(int fd, uint32_t *out)
{
	struct drm_syncobj_create req = { 0 };
	if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &req) < 0)
		return -errno;
	*out = req.handle;
	return 0;
}

static int syncobj_wait(int fd, uint32_t h, uint64_t timeout_ms)
{
	struct drm_syncobj_wait req = {
		.handles = (uint64_t)(uintptr_t)&h,
		.timeout_nsec = (int64_t)(mono_ns() + timeout_ms * 1000000ULL),
		.count_handles = 1,
		.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
	};
	return ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, &req) < 0 ? -errno : 0;
}

static int gem_new(int fd, uint32_t domain, uint64_t size, uint32_t align,
		   uint32_t *out_handle, uint64_t *out_map_handle, uint64_t *out_off)
{
	struct drm_nouveau_gem_new req;
	memset(&req, 0, sizeof(req));
	req.info.domain = domain;
	req.info.size = size;
	req.align = align;
	if (ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &req) < 0)
		return -errno;
	*out_handle = req.info.handle;
	if (out_map_handle) *out_map_handle = req.info.map_handle;
	if (out_off) *out_off = req.info.offset;
	return 0;
}

static int exec_submit(int fd, uint32_t chan,
		       const struct drm_nouveau_exec_push *pushes, uint32_t push_count,
		       uint32_t sig_handle, uint64_t sig_point)
{
	struct drm_nouveau_sync sig = {
		.flags = sig_point ? DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ
				   : DRM_NOUVEAU_SYNC_SYNCOBJ,
		.handle = sig_handle,
		.timeline_value = sig_point,
	};
	struct drm_nouveau_exec req;
	memset(&req, 0, sizeof(req));
	req.channel = chan;
	req.push_count = push_count;
	req.push_ptr = (uint64_t)(uintptr_t)pushes;
	if (sig_handle) {
		req.sig_count = 1;
		req.sig_ptr = (uint64_t)(uintptr_t)&sig;
	}
	return ioctl(fd, DRM_IOCTL_NOUVEAU_EXEC, &req) < 0 ? -errno : 0;
}

static uint32_t method_inc(uint32_t subch, uint32_t reg, uint32_t count)
{
	return (1u << 29) | (count << 16) | (subch << 13) | (reg >> 2);
}

static volatile uint32_t *sem;
static uint64_t released_ns;

static void *release_thread(void *arg)
{
	(void)arg;
	usleep(RELEASE_MS * 1000);
	released_ns = mono_ns();
	__sync_synchronize();
	*sem = SEM_PAYLOAD;
	return NULL;
}

static int bind_map(int fd, uint32_t handle, uint64_t va, uint64_t range,
		    uint32_t wait_handle)
{
	struct drm_nouveau_vm_bind_op op = {
		.op = DRM_NOUVEAU_VM_BIND_OP_MAP,
		.handle = handle,
		.addr = va,
		.range = range,
	};
	struct drm_nouveau_sync wait = {
		.flags = DRM_NOUVEAU_SYNC_SYNCOBJ,
		.handle = wait_handle,
	};
	struct drm_nouveau_vm_bind req = {
		.op_count = 1,
		.op_ptr = (uint64_t)(uintptr_t)&op,
	};
	if (wait_handle) {
		req.flags = DRM_NOUVEAU_VM_BIND_RUN_ASYNC;
		req.wait_count = 1;
		req.wait_ptr = (uint64_t)(uintptr_t)&wait;
	}
	return ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &req) < 0 ? -errno : 0;
}

static int cpu_prep_nowait(int fd, uint32_t handle)
{
	struct drm_nouveau_gem_cpu_prep req = {
		.handle = handle,
		.flags = NOUVEAU_GEM_CPU_PREP_WRITE | NOUVEAU_GEM_CPU_PREP_NOWAIT,
	};
	return ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_CPU_PREP, &req) < 0 ? -errno : 0;
}

int main(int argc, char **argv)
{
	const char *dev = argc > 1 ? argv[1] : "/dev/dri/renderD128";
	const uint64_t pb_va = 0x30000000ULL, sem_va = pb_va + 4096;
	const uint64_t async_va = 0x40000000ULL, free_va = 0x50000000ULL;
	const uint64_t early_va = 0x60000000ULL;
	const uint64_t size = 65536;
	uint32_t chan = 0, sync = 0, pb_bo = 0, bo = 0;
	uint64_t map_h = 0;
	int fd = open(dev, O_RDWR | O_CLOEXEC);

	if (fd < 0) { perror("open"); return 2; }
	CHECK(vm_init(fd));
	CHECK(chan_alloc(fd, 0x1, &chan));
	CHECK(syncobj_create(fd, &sync));
	CHECK(gem_new(fd, NOUVEAU_GEM_DOMAIN_GART, 8192, 4096, &pb_bo, &map_h, NULL));
	CHECK(gem_new(fd, NOUVEAU_GEM_DOMAIN_VRAM, size, 65536, &bo, NULL, NULL));
	CHECK(bind_map(fd, pb_bo, pb_va, 8192, 0));

	uint32_t *pb = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map_h);
	if (pb == MAP_FAILED) { perror("mmap"); return 2; }
	memset(pb, 0, 8192);
	sem = pb + 1024;
	pb[0] = method_inc(0, 0x5c, 5);
	pb[1] = (uint32_t)sem_va;
	pb[2] = (uint32_t)(sem_va >> 32);
	pb[3] = SEM_PAYLOAD;
	pb[4] = 0;
	pb[5] = 3u | (1u << 12); /* ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN */
	__sync_synchronize();

	CHECK(bind_map(fd, bo, early_va, size, 0));
	CHECK(exec_submit(fd, chan, NULL, 0, sync, 0));
	CHECK(syncobj_wait(fd, sync, 5000));
	struct drm_prime_handle ph = { .handle = bo, .flags = DRM_CLOEXEC | DRM_RDWR };
	CHECK(ioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph));

	struct drm_nouveau_exec_push push = { .va = pb_va, .va_len = 24 };
	CHECK(exec_submit(fd, chan, &push, 1, sync, 0));
	CHECK(bind_map(fd, bo, async_va, size, sync));

	int prep_held = cpu_prep_nowait(fd, bo);
	pthread_t th;
	CHECK(pthread_create(&th, NULL, release_thread, NULL));
	uint64_t t0 = mono_ns();
	int rc_free = bind_map(fd, bo, free_va, size, 0);
	uint64_t t_free = mono_ns();
	int rc_same = bind_map(fd, bo, async_va, size, 0);
	uint64_t t_same = mono_ns();
	pthread_join(th, NULL);
	int rc_exec = syncobj_wait(fd, sync, 5000);

	int prep_done = cpu_prep_nowait(fd, bo);
	int fenced_ok = prep_held == -EBUSY && prep_done == 0;
	int disjoint_ok = !rc_free && t_free < released_ns;
	int overlap_ok = !rc_same && t_same >= released_ns;
	printf("disjoint_ms=%.3f overlap_ms=%.3f release_ms=%.3f rc=%d/%d/%d\n",
	       (t_free - t0) / 1e6, (t_same - t0) / 1e6, (released_ns - t0) / 1e6,
	       rc_free, rc_same, rc_exec);
	munmap(pb, 8192);
	close(ph.fd);
	close(fd);
	if (rc_exec || !disjoint_ok || !overlap_ok || !fenced_ok) {
		printf("NVK_BIND_OVERLAP_FAIL disjoint_ok=%d overlap_ok=%d prep=%d/%d\n",
		       disjoint_ok, overlap_ok, prep_held, prep_done);
		return 1;
	}
	printf("NVK_BIND_OVERLAP_PASS dev=%s\n", dev);
	return 0;
}
