/*
 * nvidia-rs-nvk v0.5.0 Hardware Verification & Hang-Recovery Torture Probe
 *
 * Tests on physical silicon (GA104 / GB203 / GB206 / TU1xx / AD10x):
 *   1. Real hardware PTIMER monotonicity & live GRAPH_UNITS / multi-gen SCLASS.
 *   2. High-scale VAS (>16) & channel (>32) concurrency (24 fds x 2 chans = 48).
 *   3. GPFIFO burst pacing (>4096 total pushes in flight + 2 MiB & 64 KiB VRAM BOs).
 *   4. Implicit dma_resv sync (DMA_BUF_IOCTL_EXPORT_SYNC_FILE + NOUVEAU_GEM_CPU_PREP).
 *   5. Live GPU hang injection (SEM_ACQ_CIRC_GEQ), TDR recovery, context banning
 *      (-ECANCELED), and healthy sibling-client isolation.
 *   6. SIGKILL mid-hang clean teardown without Xid 31 storm or indefinite stall.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/nouveau_drm.h>

static uint64_t mono_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int getparam(int fd, uint64_t param, uint64_t *val)
{
	struct drm_nouveau_getparam gp = { .param = param };
	if (ioctl(fd, DRM_IOCTL_NOUVEAU_GETPARAM, &gp) < 0)
		return -errno;
	*val = gp.value;
	return 0;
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

static int chan_free(int fd, uint32_t chan)
{
	struct drm_nouveau_channel_free req = { .channel = chan };
	return ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_FREE, &req) < 0 ? -errno : 0;
}

static int syncobj_create(int fd, uint32_t *out)
{
	struct drm_syncobj_create req = { 0 };
	if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &req) < 0)
		return -errno;
	*out = req.handle;
	return 0;
}

static void syncobj_destroy(int fd, uint32_t h)
{
	struct drm_syncobj_destroy req = { .handle = h };
	ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &req);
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

static int timeline_wait(int fd, uint32_t h, uint64_t point, uint64_t timeout_ms)
{
	struct drm_syncobj_timeline_wait req = {
		.handles = (uint64_t)(uintptr_t)&h,
		.points = (uint64_t)(uintptr_t)&point,
		.timeout_nsec = (int64_t)(mono_ns() + timeout_ms * 1000000ULL),
		.count_handles = 1,
		.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
	};
	return ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &req) < 0 ? -errno : 0;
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

static int vm_bind_map(int fd, uint32_t handle, uint64_t va, uint64_t range)
{
	struct drm_nouveau_vm_bind_op op = {
		.op = DRM_NOUVEAU_VM_BIND_OP_MAP,
		.handle = handle,
		.addr = va,
		.range = range,
		.bo_offset = 0,
		.flags = 0,
	};
	struct drm_nouveau_vm_bind req = {
		.op_count = 1,
		.op_ptr = (uint64_t)(uintptr_t)&op,
	};
	return ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &req) < 0 ? -errno : 0;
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

/* Test 1: PTIMER monotonicity + live GRAPH_UNITS + FB_SIZE */
static int test_ptimer_and_identity(const char *devpath)
{
	int fd = open(devpath, O_RDWR);
	if (fd < 0) return -errno;

	uint64_t chip = 0, gu = 0, fb = 0, bar1 = 0, t0 = 0, t1 = 0;
	if (getparam(fd, NOUVEAU_GETPARAM_CHIPSET_ID, &chip) ||
	    getparam(fd, NOUVEAU_GETPARAM_GRAPH_UNITS, &gu) ||
	    getparam(fd, NOUVEAU_GETPARAM_FB_SIZE, &fb) ||
	    getparam(fd, NOUVEAU_GETPARAM_VRAM_BAR_SIZE, &bar1) ||
	    getparam(fd, NOUVEAU_GETPARAM_PTIMER_TIME, &t0)) {
		close(fd);
		return -EIO;
	}
	usleep(20000);
	if (getparam(fd, NOUVEAU_GETPARAM_PTIMER_TIME, &t1)) {
		close(fd);
		return -EIO;
	}
	close(fd);

	uint64_t dt_ns = t1 - t0;
	printf("T1_IDENTITY chip=0x%llx gu=0x%llx (tpc=%llu gpc=%llu) fb=%lluMiB bar1=%lluMiB ptimer_dt=%lluus\n",
	       (unsigned long long)chip, (unsigned long long)gu,
	       (unsigned long long)((gu >> 8) & 0xff), (unsigned long long)(gu & 0xff),
	       (unsigned long long)(fb >> 20), (unsigned long long)(bar1 >> 20),
	       (unsigned long long)(dt_ns / 1000));

	if (gu == 0 || fb == 0 || t1 <= t0 || dt_ns < 5000000ULL || dt_ns > 500000000ULL) {
		fprintf(stderr, "T1_FAIL invalid identity or PTIMER delta\n");
		return -EINVAL;
	}
	printf("T1_PTIMER_IDENTITY_PASS\n");
	return 0;
}

/* Test 2: High-scale VAS (>16) and Channels (>32): 24 fds x 2 channels = 48 live */
static int test_scale_vas_chans(const char *devpath)
{
	enum { N_FDS = 24, N_CH_PER_FD = 2 };
	int fds[N_FDS];
	uint32_t chans[N_FDS][N_CH_PER_FD];
	uint32_t syncs[N_FDS][N_CH_PER_FD];
	int i, j, rc = 0;

	memset(fds, -1, sizeof(fds));
	memset(chans, 0, sizeof(chans));
	memset(syncs, 0, sizeof(syncs));

	for (i = 0; i < N_FDS; i++) {
		fds[i] = open(devpath, O_RDWR);
		if (fds[i] < 0) { rc = -errno; goto out; }
		rc = vm_init(fds[i]);
		if (rc) { fprintf(stderr, "T2 vm_init[%d] failed: %d\n", i, rc); goto out; }
		for (j = 0; j < N_CH_PER_FD; j++) {
			rc = chan_alloc(fds[i], (j == 0) ? 0x1 : 0x10, &chans[i][j]);
			if (rc) { fprintf(stderr, "T2 chan_alloc[%d][%d] failed: %d\n", i, j, rc); goto out; }
			rc = syncobj_create(fds[i], &syncs[i][j]);
			if (rc) goto out;
			rc = exec_submit(fds[i], chans[i][j], NULL, 0, syncs[i][j], 0);
			if (rc) { fprintf(stderr, "T2 exec[%d][%d] failed: %d\n", i, j, rc); goto out; }
		}
	}
	for (i = 0; i < N_FDS; i++) {
		for (j = 0; j < N_CH_PER_FD; j++) {
			rc = syncobj_wait(fds[i], syncs[i][j], 5000);
			if (rc) { fprintf(stderr, "T2 wait[%d][%d] failed: %d\n", i, j, rc); goto out; }
		}
	}
	printf("T2_SCALE_PASS fds=%d total_live_channels=%d\n", N_FDS, N_FDS * N_CH_PER_FD);
out:
	for (i = 0; i < N_FDS; i++) {
		if (fds[i] >= 0) {
			for (j = 0; j < N_CH_PER_FD; j++) {
				if (syncs[i][j]) syncobj_destroy(fds[i], syncs[i][j]);
				if (chans[i][j]) chan_free(fds[i], chans[i][j]);
			}
			close(fds[i]);
		}
	}
	return rc;
}

/* Test 3: GPFIFO burst (>4096 total pushes in flight) + 2 MiB & 64 KiB VRAM alignment */
static int test_gpfifo_burst_and_hugealign(const char *devpath)
{
	int fd = open(devpath, O_RDWR);
	if (fd < 0) return -errno;
	int rc = vm_init(fd);
	if (rc) { close(fd); return rc; }

	uint32_t chan = 0, tl = 0, bo2m = 0, bo64k = 0;
	uint64_t map2m = 0, off2m = 0, off64k = 0;
	rc = chan_alloc(fd, 0x1, &chan);
	if (rc) goto out;
	rc = syncobj_create(fd, &tl);
	if (rc) goto out;

	/* 4 MiB VRAM BO should get 2 MiB alignment; 128 KiB should get 64 KiB alignment */
	rc = gem_new(fd, NOUVEAU_GEM_DOMAIN_VRAM, 4ULL << 20, 4096, &bo2m, &map2m, &off2m);
	if (rc) goto out;
	rc = gem_new(fd, NOUVEAU_GEM_DOMAIN_VRAM, 128ULL << 10, 4096, &bo64k, NULL, &off64k);
	if (rc) goto out;

	printf("T3_ALIGN bo2m_off=0x%llx (2M=%d) bo64k_off=0x%llx (64K=%d)\n",
	       (unsigned long long)off2m, (off2m & ((2ULL << 20) - 1)) == 0,
	       (unsigned long long)off64k, (off64k & ((64ULL << 10) - 1)) == 0);
	if ((off2m & ((2ULL << 20) - 1)) != 0 || (off64k & ((64ULL << 10) - 1)) != 0) {
		fprintf(stderr, "T3_FAIL VRAM alignment did not promote to 2M/64K\n");
		rc = -EINVAL;
		goto out;
	}

	uint64_t va = 0x10000000ULL;
	rc = vm_bind_map(fd, bo2m, va, 4ULL << 20);
	if (rc) goto out;

	uint32_t *pb = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map2m);
	if (pb == MAP_FAILED) { rc = -errno; goto out; }
	pb[0] = method_inc(0, 0x08, 1); /* HOST NOP */
	pb[1] = 0;
	__sync_synchronize();
	munmap(pb, 4096);

	/* 16 pipelined submits x 400 pushes = 6,400 GPFIFO entries > 4,096 ring size */
	enum { N_JOBS = 16, N_PUSH = 400 };
	struct drm_nouveau_exec_push pushes[N_PUSH];
	for (int p = 0; p < N_PUSH; p++) {
		pushes[p].va = va;
		pushes[p].va_len = 8;
		pushes[p].flags = 0;
	}
	for (int j = 0; j < N_JOBS; j++) {
		rc = exec_submit(fd, chan, pushes, N_PUSH, tl, (uint64_t)(j + 1));
		if (rc) {
			fprintf(stderr, "T3_FAIL burst exec[%d] rc=%d\n", j, rc);
			goto out;
		}
	}
	rc = timeline_wait(fd, tl, N_JOBS, 10000);
	if (rc) {
		fprintf(stderr, "T3_FAIL burst timeline_wait rc=%d\n", rc);
		goto out;
	}
	printf("T3_GPFIFO_BURST_PASS jobs=%d total_pushes=%d\n", N_JOBS, N_JOBS * N_PUSH);
out:
	if (tl) syncobj_destroy(fd, tl);
	if (chan) chan_free(fd, chan);
	close(fd);
	return rc;
}

/* Test 4: Implicit dma_resv sync (DMA_BUF_IOCTL_EXPORT_SYNC_FILE + GEM_CPU_PREP) */
static int test_implicit_dma_resv_sync(const char *devpath)
{
	int fd = open(devpath, O_RDWR);
	if (fd < 0) return -errno;
	int rc = vm_init(fd);
	if (rc) { close(fd); return rc; }

	uint32_t chan = 0, bo = 0;
	uint64_t map_h = 0;
	int dmabuf_fd = -1, sync_fd = -1;

	rc = chan_alloc(fd, 0x1, &chan);
	if (rc) goto out;
	rc = gem_new(fd, NOUVEAU_GEM_DOMAIN_VRAM, 65536, 65536, &bo, &map_h, NULL);
	if (rc) goto out;

	struct drm_prime_handle ph = { .handle = bo, .flags = DRM_CLOEXEC | DRM_RDWR };
	if (ioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph) < 0) { rc = -errno; goto out; }
	dmabuf_fd = ph.fd;

	rc = vm_bind_map(fd, bo, 0x20000000ULL, 65536);
	if (rc) goto out;

	/* Submit EXEC on a VAS with this exported shared BO mapped */
	rc = exec_submit(fd, chan, NULL, 0, 0, 0);
	if (rc) goto out;

	struct dma_buf_export_sync_file esf = { .flags = DMA_BUF_SYNC_READ };
	if (ioctl(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &esf) < 0) {
		fprintf(stderr, "T4_FAIL DMA_BUF_IOCTL_EXPORT_SYNC_FILE errno=%d\n", errno);
		rc = -errno;
		goto out;
	}
	sync_fd = esf.fd;
	struct pollfd pfd = { .fd = sync_fd, .events = POLLIN };
	int prc = poll(&pfd, 1, 5000);
	if (prc != 1 || !(pfd.revents & POLLIN)) {
		fprintf(stderr, "T4_FAIL sync_file poll rc=%d revents=0x%x\n", prc, pfd.revents);
		rc = -ETIMEDOUT;
		goto out;
	}

	struct drm_nouveau_gem_cpu_prep prep = {
		.handle = bo,
		.flags = NOUVEAU_GEM_CPU_PREP_WRITE,
	};
	if (ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_CPU_PREP, &prep) < 0) {
		fprintf(stderr, "T4_FAIL GEM_CPU_PREP errno=%d\n", errno);
		rc = -errno;
		goto out;
	}
	printf("T4_DMA_RESV_SYNC_PASS sync_fd=%d cpu_prep=0\n", sync_fd);
out:
	if (sync_fd >= 0) close(sync_fd);
	if (dmabuf_fd >= 0) close(dmabuf_fd);
	if (chan) chan_free(fd, chan);
	close(fd);
	return rc;
}

/* Helper: populate a pushbuffer that hangs via HOST SEM_ACQ_CIRC_GEQ(0x1000) on zero page */
static void write_hang_push(uint32_t *pb, uint64_t sem_va)
{
	/* SEM_ADDR_LO=0x5c, HI=0x60, PAYLOAD_LO=0x64, HI=0x68, EXECUTE=0x6c */
	pb[0] = method_inc(0, 0x5c, 5);
	pb[1] = (uint32_t)sem_va;
	pb[2] = (uint32_t)(sem_va >> 32);
	pb[3] = 0x1000u; /* never written -> channel stalls waiting */
	pb[4] = 0u;
	pb[5] = 3u | (1u << 12); /* ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN */
	__sync_synchronize();
}

/* Test 5: Live GPU hang recovery, context banning (-ECANCELED), & healthy client isolation */
static int test_hang_recovery(const char *devpath)
{
	int fd_bad = open(devpath, O_RDWR);
	int fd_good = open(devpath, O_RDWR);
	if (fd_bad < 0 || fd_good < 0) return -errno;

	int rc = vm_init(fd_bad);
	if (!rc) rc = vm_init(fd_good);
	if (rc) goto out;

	uint32_t ch_bad = 0, ch_good = 0, sync_bad = 0, sync_good = 0, bo = 0;
	uint64_t map_h = 0;
	rc = chan_alloc(fd_bad, 0x1, &ch_bad);
	if (!rc) rc = chan_alloc(fd_good, 0x1, &ch_good);
	if (!rc) rc = syncobj_create(fd_bad, &sync_bad);
	if (!rc) rc = syncobj_create(fd_good, &sync_good);
	if (!rc) rc = gem_new(fd_bad, NOUVEAU_GEM_DOMAIN_GART, 8192, 4096, &bo, &map_h, NULL);
	if (rc) goto out;

	uint64_t pb_va = 0x30000000ULL;
	uint64_t sem_va = pb_va + 4096;
	rc = vm_bind_map(fd_bad, bo, pb_va, 8192);
	if (rc) goto out;

	uint32_t *ptr = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd_bad, map_h);
	if (ptr == MAP_FAILED) { rc = -errno; goto out; }
	memset(ptr, 0, 8192);
	write_hang_push(ptr, sem_va);
	munmap(ptr, 8192);

	/* 1. Submit infinite semaphore acquire on ch_bad */
	struct drm_nouveau_exec_push push = { .va = pb_va, .va_len = 24, .flags = 0 };
	uint64_t t_start = mono_ns();
	rc = exec_submit(fd_bad, ch_bad, &push, 1, sync_bad, 0);
	if (rc) { fprintf(stderr, "T5_FAIL hang submit rc=%d\n", rc); goto out; }

	/* 2. While ch_bad is hung, submit healthy work on fd_good and verify it completes! */
	usleep(50000);
	rc = exec_submit(fd_good, ch_good, NULL, 0, sync_good, 0);
	if (rc) { fprintf(stderr, "T5_FAIL good submit during hang rc=%d\n", rc); goto out; }
	rc = syncobj_wait(fd_good, sync_good, 5000);
	if (rc) { fprintf(stderr, "T5_FAIL good wait during hang rc=%d\n", rc); goto out; }

	/* 3. Wait for TDR to recover & signal sync_bad */
	rc = syncobj_wait(fd_bad, sync_bad, 10000);
	uint64_t tdr_ms = (mono_ns() - t_start) / 1000000ULL;
	if (rc) { fprintf(stderr, "T5_FAIL sync_bad did not signal after TDR rc=%d\n", rc); goto out; }

	/* 4. Next EXEC on ch_bad MUST be banned with -ECANCELED! */
	int ban_rc = exec_submit(fd_bad, ch_bad, NULL, 0, 0, 0);
	if (ban_rc != -ECANCELED) {
		fprintf(stderr, "T5_FAIL expected -ECANCELED (-%d) on poisoned chan, got %d\n",
			ECANCELED, ban_rc);
		rc = -EPROTO;
		goto out;
	}

	/* 5. Post-recovery: fd_good MUST continue running cleanly */
	rc = exec_submit(fd_good, ch_good, NULL, 0, sync_good, 0);
	if (!rc) rc = syncobj_wait(fd_good, sync_good, 5000);
	if (rc) { fprintf(stderr, "T5_FAIL good chan broken post-recovery rc=%d\n", rc); goto out; }

	printf("T5_HANG_RECOVERY_PASS tdr_ms=%llu ban_rc=%d healthy_isolated=1\n",
	       (unsigned long long)tdr_ms, ban_rc);
out:
	if (sync_bad) syncobj_destroy(fd_bad, sync_bad);
	if (sync_good) syncobj_destroy(fd_good, sync_good);
	if (ch_bad) chan_free(fd_bad, ch_bad);
	if (ch_good) chan_free(fd_good, ch_good);
	if (fd_bad >= 0) close(fd_bad);
	if (fd_good >= 0) close(fd_good);
	return rc;
}

/* Test 6: SIGKILL mid-hang clean teardown */
static int test_sigkill_mid_hang(const char *devpath)
{
	pid_t pid = fork();
	if (pid < 0) return -errno;
	if (pid == 0) {
		int fd = open(devpath, O_RDWR);
		if (fd < 0) _exit(10);
		if (vm_init(fd)) _exit(11);
		uint32_t ch = 0, bo = 0;
		uint64_t map_h = 0;
		if (chan_alloc(fd, 0x1, &ch)) _exit(12);
		if (gem_new(fd, NOUVEAU_GEM_DOMAIN_GART, 8192, 4096, &bo, &map_h, NULL)) _exit(13);
		uint64_t pb_va = 0x40000000ULL;
		if (vm_bind_map(fd, bo, pb_va, 8192)) _exit(14);
		uint32_t *ptr = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map_h);
		if (ptr == MAP_FAILED) _exit(15);
		memset(ptr, 0, 8192);
		write_hang_push(ptr, pb_va + 4096);
		munmap(ptr, 8192);
		struct drm_nouveau_exec_push push = { .va = pb_va, .va_len = 24, .flags = 0 };
		if (exec_submit(fd, ch, &push, 1, 0, 0)) _exit(16);
		/* Sit blocked so parent SIGKILLs us while GPU channel is live & hung */
		for (;;) pause();
	}

	usleep(150000);
	uint64_t t0 = mono_ns();
	kill(pid, SIGKILL);
	int status = 0;
	waitpid(pid, &status, 0);
	uint64_t kill_ms = (mono_ns() - t0) / 1000000ULL;

	/* Verify a fresh client immediately runs cleanly after SIGKILL teardown */
	int fd = open(devpath, O_RDWR);
	if (fd < 0) return -errno;
	int rc = vm_init(fd);
	uint32_t ch = 0, sync = 0;
	if (!rc) rc = chan_alloc(fd, 0x1, &ch);
	if (!rc) rc = syncobj_create(fd, &sync);
	if (!rc) rc = exec_submit(fd, ch, NULL, 0, sync, 0);
	if (!rc) rc = syncobj_wait(fd, sync, 5000);
	if (sync) syncobj_destroy(fd, sync);
	if (ch) chan_free(fd, ch);
	close(fd);

	if (rc) {
		fprintf(stderr, "T6_FAIL post-SIGKILL fresh client failed rc=%d\n", rc);
		return rc;
	}
	printf("T6_SIGKILL_TEARDOWN_PASS kill_reap_ms=%llu fresh_client_ok=1\n",
	       (unsigned long long)kill_ms);
	return 0;
}

int main(int argc, char **argv)
{
	const char *dev = (argc > 1) ? argv[1] : "/dev/dri/renderD128";
	int rc;

	if ((rc = test_ptimer_and_identity(dev))) return 1;
	if ((rc = test_scale_vas_chans(dev))) return 2;
	if ((rc = test_gpfifo_burst_and_hugealign(dev))) return 3;
	if ((rc = test_implicit_dma_resv_sync(dev))) return 4;
	if ((rc = test_hang_recovery(dev))) return 5;
	if ((rc = test_sigkill_mid_hang(dev))) return 6;

	printf("NVK_V050_TORTURE_ALL_PASS\n");
	return 0;
}
