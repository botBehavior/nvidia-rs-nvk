#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/nouveau_drm.h>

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



#define STEP 65536ULL
#define REPS 200

static int bind(int fd, uint32_t op_type, uint32_t handle, uint64_t va)
{
	struct drm_nouveau_vm_bind_op op = {
		.op = op_type, .handle = handle, .addr = va, .range = STEP,
	};
	struct drm_nouveau_vm_bind req = {
		.op_count = 1, .op_ptr = (uint64_t)(uintptr_t)&op,
	};
	return ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &req) < 0 ? -errno : 0;
}

static int cmp(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return (x > y) - (x < y);
}

static void report(const char *what, uint32_t live, uint64_t *ns)
{
	qsort(ns, REPS, sizeof(*ns), cmp);
	printf("%-6s live=%-6u p10_us=%.1f p50_us=%.1f p90_us=%.1f\n", what, live,
	       ns[REPS / 10] / 1e3, ns[REPS / 2] / 1e3, ns[REPS * 9 / 10] / 1e3);
}

/* Cost of one single-op bind, unbind and empty EXEC against the number of live mappings. */
int main(int argc, char **argv)
{
	const char *dev = argc > 1 ? argv[1] : "/dev/dri/renderD128";
	static const uint32_t steps[] = { 0, 1000, 4000, 16000 };
	const uint64_t base = 0x100000000ULL, probe = 0x80000000ULL;
	static uint64_t m[REPS], u[REPS], x[REPS];
	uint32_t bo = 0, chan = 0, sync = 0, live = 0;
	int fd = open(dev, O_RDWR | O_CLOEXEC);

	if (fd < 0) { perror("open"); return 2; }
	CHECK(vm_init(fd));
	CHECK(chan_alloc(fd, 0x1, &chan));
	struct drm_syncobj_create sc = { 0 };
	CHECK(ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc));
	sync = sc.handle;
	CHECK(gem_new(fd, NOUVEAU_GEM_DOMAIN_VRAM, STEP, 65536, &bo, NULL, NULL));
	CHECK(exec_submit(fd, chan, NULL, 0, sync, 0));
	CHECK(syncobj_wait(fd, sync, 5000));
	for (unsigned s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
		for (; live < steps[s]; live++)
			CHECK(bind(fd, DRM_NOUVEAU_VM_BIND_OP_MAP, bo, base + live * STEP));
		for (int i = 0; i < REPS; i++) {
			uint64_t t0 = mono_ns();
			CHECK(bind(fd, DRM_NOUVEAU_VM_BIND_OP_MAP, bo, probe));
			uint64_t t1 = mono_ns();
			CHECK(bind(fd, DRM_NOUVEAU_VM_BIND_OP_UNMAP, 0, probe));
			uint64_t t2 = mono_ns();
			CHECK(exec_submit(fd, chan, NULL, 0, sync, 0));
			uint64_t t3 = mono_ns();
			CHECK(syncobj_wait(fd, sync, 5000));
			m[i] = t1 - t0; u[i] = t2 - t1; x[i] = t3 - t2;
		}
		report("map", live, m);
		report("unmap", live, u);
		report("exec", live, x);
		fflush(stdout);
	}
	close(fd);
	return 0;
}
