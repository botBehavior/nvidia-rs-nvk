#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <drm/drm.h>
#include <drm/nouveau_drm.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int create_syncobj(int fd, uint32_t flags, uint32_t *out) {
    struct drm_syncobj_create req = { .flags = flags };
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &req) < 0)
        return -errno;
    *out = req.handle;
    return 0;
}

static int wait_timeline(int fd, uint32_t handle, uint64_t point, int64_t timeout_ms) {
    struct drm_syncobj_timeline_wait req = {
        .handles = (uintptr_t)&handle,
        .points = (uintptr_t)&point,
        .timeout_nsec = (int64_t)(now_ns() + (uint64_t)timeout_ms * 1000000ULL),
        .count_handles = 1,
        .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
    };
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &req) < 0)
        return -errno;
    return 0;
}

static int query_timeline(int fd, uint32_t handle, uint64_t *out_point) {
    uint64_t pt = 0;
    struct drm_syncobj_timeline_array req = {
        .handles = (uintptr_t)&handle,
        .points = (uintptr_t)&pt,
        .count_handles = 1,
    };
    if (ioctl(fd, DRM_IOCTL_SYNCOBJ_QUERY, &req) < 0)
        return -errno;
    *out_point = pt;
    return 0;
}

int main(int argc, char **argv) {
    const char *dev = (argc > 1) ? argv[1] : "/dev/dri/renderD128";
    int fd = open(dev, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        perror("open");
        return 1;
    }

    struct drm_nouveau_vm_init vminit = {
        .kernel_managed_addr = 0x8000000000ULL,
        .kernel_managed_size = 0x100000000ULL,
    };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &vminit) < 0) {
        perror("VM_INIT");
        return 1;
    }

    /* Allocate 1 VRAM BO + 1 GART BO for async VM_BIND */
    struct drm_nouveau_gem_new bo_vram = {
        .info = { .domain = NOUVEAU_GEM_DOMAIN_VRAM, .size = 65536 },
        .align = 65536,
    };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &bo_vram) < 0) {
        perror("GEM_NEW vram");
        return 1;
    }
    struct drm_nouveau_gem_new bo_gart = {
        .info = { .domain = NOUVEAU_GEM_DOMAIN_GART, .size = 65536 },
        .align = 4096,
    };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &bo_gart) < 0) {
        perror("GEM_NEW gart");
        return 1;
    }

    uint32_t tl_bind = 0, tl_exec = 0, bin_sig = 0;
    if (create_syncobj(fd, 0, &tl_bind) ||
        create_syncobj(fd, 0, &tl_exec) ||
        create_syncobj(fd, 0, &bin_sig)) {
        perror("SYNCOBJ_CREATE");
        return 1;
    }

    /* 1. Async VM_BIND mapping both BOs and signaling tl_bind@1 */
    struct drm_nouveau_vm_bind_op bind_ops[2] = {
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
            .flags = 0,
            .handle = bo_vram.info.handle,
            .addr = 0x100000000ULL,
            .bo_offset = 0,
            .range = 65536,
        },
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
            .flags = 0,
            .handle = bo_gart.info.handle,
            .addr = 0x100100000ULL,
            .bo_offset = 0,
            .range = 65536,
        },
    };
    struct drm_nouveau_sync bind_sig = {
        .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
        .handle = tl_bind,
        .timeline_value = 1,
    };
    struct drm_nouveau_vm_bind bind_req = {
        .op_count = 2,
        .flags = DRM_NOUVEAU_VM_BIND_RUN_ASYNC,
        .sig_count = 1,
        .sig_ptr = (uintptr_t)&bind_sig,
        .op_ptr = (uintptr_t)bind_ops,
    };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &bind_req) < 0) {
        perror("VM_BIND async");
        return 1;
    }

    /* 2. Allocate 2 channels and pipeline 16 async EXECs chained via timeline syncobj */
    struct drm_nouveau_channel_alloc ch0 = { .tt_ctxdma_handle = 0x1 };
    struct drm_nouveau_channel_alloc ch1 = { .tt_ctxdma_handle = 0x4 };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &ch0) < 0 ||
        ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC, &ch1) < 0) {
        perror("CHANNEL_ALLOC");
        return 1;
    }

    /* First EXEC on ch0 waits on tl_bind@1, signals tl_exec@1 */
    uint64_t t0 = now_ns();
    for (uint64_t step = 1; step <= 16; step++) {
        struct drm_nouveau_sync wait_s = {
            .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
            .handle = (step == 1) ? tl_bind : tl_exec,
            .timeline_value = (step == 1) ? 1 : (step - 1),
        };
        struct drm_nouveau_sync sig_s[2] = {
            {
                .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
                .handle = tl_exec,
                .timeline_value = step,
            },
            {
                .flags = DRM_NOUVEAU_SYNC_SYNCOBJ,
                .handle = bin_sig,
                .timeline_value = 0,
            },
        };
        struct drm_nouveau_exec exec_req = {
            .channel = (step & 1) ? ch0.channel : ch1.channel,
            .push_count = 0,
            .wait_count = 1,
            .sig_count = (step == 16) ? 2 : 1,
            .wait_ptr = (uintptr_t)&wait_s,
            .sig_ptr = (uintptr_t)sig_s,
        };
        if (ioctl(fd, DRM_IOCTL_NOUVEAU_EXEC, &exec_req) < 0) {
            fprintf(stderr, "EXEC step %llu failed: %s\n",
                    (unsigned long long)step, strerror(errno));
            return 1;
        }
    }
    uint64_t submit_us = (now_ns() - t0) / 1000ULL;

    /* 3. Async UNMAP waiting on tl_exec@16, signaling tl_bind@2 */
    struct drm_nouveau_vm_bind_op unmap_ops[2] = {
        { .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP, .addr = 0x100000000ULL, .range = 65536 },
        { .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP, .addr = 0x100100000ULL, .range = 65536 },
    };
    struct drm_nouveau_sync unmap_wait = {
        .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
        .handle = tl_exec,
        .timeline_value = 16,
    };
    struct drm_nouveau_sync unmap_sig = {
        .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
        .handle = tl_bind,
        .timeline_value = 2,
    };
    struct drm_nouveau_vm_bind unmap_req = {
        .op_count = 2,
        .flags = DRM_NOUVEAU_VM_BIND_RUN_ASYNC,
        .wait_count = 1,
        .sig_count = 1,
        .wait_ptr = (uintptr_t)&unmap_wait,
        .sig_ptr = (uintptr_t)&unmap_sig,
        .op_ptr = (uintptr_t)unmap_ops,
    };
    if (ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &unmap_req) < 0) {
        perror("VM_BIND async unmap");
        return 1;
    }

    if (wait_timeline(fd, tl_bind, 2, 5000) < 0) {
        perror("SYNCOBJ_TIMELINE_WAIT tl_bind@2");
        return 1;
    }
    uint64_t total_us = (now_ns() - t0) / 1000ULL;

    uint64_t q_bind = 0, q_exec = 0;
    query_timeline(fd, tl_bind, &q_bind);
    query_timeline(fd, tl_exec, &q_exec);

    printf("NVK_ASYNC_SCHED_PASS dev=%s pipelined_execs=16 submit_us=%llu total_us=%llu tl_bind=%llu tl_exec=%llu\n",
           dev, (unsigned long long)submit_us, (unsigned long long)total_us,
           (unsigned long long)q_bind, (unsigned long long)q_exec);

    struct drm_nouveau_channel_free f0 = { .channel = ch0.channel };
    struct drm_nouveau_channel_free f1 = { .channel = ch1.channel };
    ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_FREE, &f0);
    ioctl(fd, DRM_IOCTL_NOUVEAU_CHANNEL_FREE, &f1);
    close(fd);
    return (q_bind == 2 && q_exec == 16) ? 0 : 1;
}
