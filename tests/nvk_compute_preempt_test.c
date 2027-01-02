// SPDX-License-Identifier: MIT
/* The PREEMPTS_GROUPS parameter: 0 without a graphics channel, 1 while every one the GPU has
 * lets compute be switched out between thread groups. NVK_EXPECT=0 is for an nvidia_rs that
 * never asks the firmware for it. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

#define PREEMPTS_GROUPS 0x50564708ULL

static long long preempts(int fd)
{
	struct drm_nouveau_getparam gp = { .param = PREEMPTS_GROUPS };

	return ioctl(fd, DRM_IOCTL_NOUVEAU_GETPARAM, &gp) ? -1 : (long long)gp.value;
}

static int channel(int fd, uint32_t engines)
{
	struct drm_nouveau_channel_alloc req = { .tt_ctxdma_handle = engines };

	if (ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &req)) {
		perror("CHANNEL_ALLOC");
		exit(2);
	}
	/* The bridge makes the hardware channel on first use. */
	struct drm_nouveau_exec exec = { .channel = req.channel };

	if (ioctl(fd, DRM_IOCTL_NOUVEAU_EXEC, &exec)) {
		perror("EXEC");
		exit(2);
	}
	return req.channel;
}

static void channel_free(int fd, int id)
{
	struct drm_nouveau_channel_free req = { .channel = id };

	if (ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_FREE, &req)) {
		perror("CHANNEL_FREE");
		exit(2);
	}
}

static int check(const char *when, long long got, long long want)
{
	printf("%s %-28s got %lld want %lld\n", got == want ? "PASS" : "FAIL", when, got, want);
	return got != want;
}

int main(int argc, char **argv)
{
	const char *want_env = getenv("NVK_EXPECT");
	const long long want = want_env ? atoll(want_env) : 1;
	struct drm_nouveau_vm_init vi = {
		.kernel_managed_addr = 0x8000000000ULL,
		.kernel_managed_size = 0x8000000000ULL,
	};
	int fd = open(argc > 1 ? argv[1] : "/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	int bad = 0, copy, gr[2];

	if (fd < 0 || ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &vi)) {
		perror("open or VM_INIT");
		return 2;
	}
	bad += check("no channel", preempts(fd), 0);
	copy = channel(fd, 0x30);
	bad += check("copy channel only", preempts(fd), 0);
	gr[0] = channel(fd, 0x1);
	bad += check("graphics channel", preempts(fd), want);
	gr[1] = channel(fd, 0x1);
	bad += check("two graphics channels", preempts(fd), want);
	channel_free(fd, gr[0]);
	bad += check("one freed", preempts(fd), want);
	channel_free(fd, gr[1]);
	bad += check("both freed", preempts(fd), 0);
	channel_free(fd, copy);
	close(fd);
	return bad != 0;
}
