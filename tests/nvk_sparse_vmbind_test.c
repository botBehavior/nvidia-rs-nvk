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

#define DIE(msg) do { perror(msg); exit(2); } while (0)

static int drm_ioctl(int fd, unsigned long req, void *arg) {
    int r;
    do { r = ioctl(fd, req, arg); } while (r < 0 && (errno == EINTR || errno == EAGAIN));
    return r;
}

static uint32_t gem_new_vram(int fd, uint64_t size) {
    struct drm_nouveau_gem_new req = {0};
    req.info.size = size;
    req.info.domain = NOUVEAU_GEM_DOMAIN_VRAM;
    req.align = 4096;
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_GEM_NEW, &req) < 0) DIE("GEM_NEW");
    return req.info.handle;
}

static void gem_close(int fd, uint32_t handle) {
    struct drm_gem_close req = { .handle = handle };
    drm_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &req);
}

static void vm_bind_sync(int fd, struct drm_nouveau_vm_bind_op *ops, uint32_t count) {
    struct drm_nouveau_vm_bind req = {0};
    req.op_count = count;
    req.op_ptr = (uint64_t)(uintptr_t)ops;
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &req) < 0) DIE("VM_BIND");
}

int main(int argc, char **argv) {
    const char *dev = argc > 1 ? argv[1] : "/dev/dri/renderD128";
    int fd = open(dev, O_RDWR | O_CLOEXEC);
    if (fd < 0) DIE("open");

    struct drm_nouveau_vm_init vi = {
        .kernel_managed_addr = 0x8000000000ULL,
        .kernel_managed_size = 0x8000000000ULL,
    };
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_VM_INIT, &vi) < 0) DIE("VM_INIT");

    /* Verify live GET_ZCULL_INFO */
    struct drm_nouveau_get_zcull_info zc = {0};
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_GET_ZCULL_INFO, &zc) < 0) DIE("GET_ZCULL_INFO");
    printf("ZCULL_LIVE w=%u h=%u pix_per_aliq=%u aliquots=%u mult=%u hdr=%u/%u subr=%u ctxsw=%u/%u\n",
           zc.width_align_pixels, zc.height_align_pixels, zc.pixel_squares_by_aliquots,
           zc.aliquot_total, zc.zcull_region_byte_multiplier, zc.zcull_region_header_size,
           zc.zcull_subregion_header_size, zc.subregion_count, zc.ctxsw_size, zc.ctxsw_align);
    if (zc.width_align_pixels == 0 || zc.aliquot_total == 0 || zc.ctxsw_size == 0) {
        fprintf(stderr, "FAIL: zero ZCULL fields\n");
        return 1;
    }

    uint32_t bo_a = gem_new_vram(fd, 256 * 1024);
    uint32_t bo_b = gem_new_vram(fd, 256 * 1024);
    const uint64_t base = 0x100000000ULL; /* 4 GiB */

    /* 1. Map 1 MiB sparse region [base, base + 1M) */
    struct drm_nouveau_vm_bind_op op1 = {
        .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
        .flags = DRM_NOUVEAU_VM_BIND_SPARSE,
        .handle = 0,
        .addr = base,
        .range = 1024 * 1024,
    };
    vm_bind_sync(fd, &op1, 1);

    /* 2. Overlay BO_A into middle [base+64K, base+320K) -> splits sparse into 3 */
    struct drm_nouveau_vm_bind_op op2 = {
        .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
        .flags = 0,
        .handle = bo_a,
        .addr = base + 64 * 1024,
        .range = 256 * 1024,
        .bo_offset = 0,
    };
    vm_bind_sync(fd, &op2, 1);

    /* 3. Overlay BO_B into middle of BO_A [base+128K, base+256K) -> splits BO_A into 3 */
    struct drm_nouveau_vm_bind_op op3 = {
        .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
        .flags = 0x06, /* BlockLinear PTE kind */
        .handle = bo_b,
        .addr = base + 128 * 1024,
        .range = 128 * 1024,
        .bo_offset = 64 * 1024,
    };
    vm_bind_sync(fd, &op3, 1);

    /* 4. Partial unmap straddling BO_B right edge + BO_A right half; the region stays sparse */
    struct drm_nouveau_vm_bind_op op4 = {
        .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
        .flags = 0,
        .addr = base + 192 * 1024,
        .range = 128 * 1024,
    };
    vm_bind_sync(fd, &op4, 1);

    /* 5. Left-trim + right-trim across remaining fragments */
    struct drm_nouveau_vm_bind_op ops5[2] = {
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
            .flags = 0,
            .addr = base,
            .range = 96 * 1024,
        },
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
            .flags = 0,
            .addr = base + 512 * 1024,
            .range = 512 * 1024,
        },
    };
    vm_bind_sync(fd, ops5, 2);

    /* SPARSE on an unmap removes the region, and only the whole of it. */
    struct drm_nouveau_vm_bind_op part = {
        .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
        .flags = DRM_NOUVEAU_VM_BIND_SPARSE,
        .addr = base,
        .range = 512 * 1024,
    };
    struct drm_nouveau_vm_bind bad = { .op_count = 1, .op_ptr = (uint64_t)(uintptr_t)&part };
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &bad) == 0 || errno != ENOENT) {
        fprintf(stderr, "FAIL: partial sparse-region unmap was not refused with ENOENT\n");
        return 1;
    }

    /* 6. Async batched remap + timeline syncobj wait + full teardown */
    struct drm_syncobj_create sc = {0};
    if (drm_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) < 0) DIE("SYNCOBJ_CREATE");
    struct drm_nouveau_sync sig = {
        .flags = DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ,
        .handle = sc.handle,
        .timeline_value = 1,
    };
    struct drm_nouveau_vm_bind_op ops6[2] = {
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
            .flags = 0,
            .handle = bo_a,
            .addr = base + 96 * 1024,
            .range = 64 * 1024,
            .bo_offset = 0,
        },
        {
            .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
            .flags = 0,
            .addr = base,
            .range = 1024 * 1024,
        },
    };
    struct drm_nouveau_vm_bind async_bind = {
        .flags = DRM_NOUVEAU_VM_BIND_RUN_ASYNC,
        .op_count = 2,
        .op_ptr = (uint64_t)(uintptr_t)ops6,
        .sig_count = 1,
        .sig_ptr = (uint64_t)(uintptr_t)&sig,
    };
    if (drm_ioctl(fd, DRM_IOCTL_NOUVEAU_VM_BIND, &async_bind) < 0) DIE("ASYNC_VM_BIND");

    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t abs_timeout = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec + 5000000000ULL;
    uint64_t pt = 1;
    struct drm_syncobj_timeline_wait tw = {
        .handles = (uint64_t)(uintptr_t)&sc.handle,
        .points = (uint64_t)(uintptr_t)&pt,
        .timeout_nsec = (int64_t)abs_timeout,
        .count_handles = 1,
        .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
    };
    if (drm_ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) < 0) DIE("TIMELINE_WAIT");

    struct drm_nouveau_vm_bind_op whole = part;
    whole.range = 1024 * 1024;
    vm_bind_sync(fd, &whole, 1);
    vm_bind_sync(fd, &op1, 1); /* the range is free for a new region */
    vm_bind_sync(fd, &whole, 1);

    struct drm_syncobj_destroy sd = { .handle = sc.handle };
    drm_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
    gem_close(fd, bo_b);
    gem_close(fd, bo_a);
    close(fd);
    printf("NVK_SPARSE_VMBIND_PASS dev=%s\n", dev);
    return 0;
}
