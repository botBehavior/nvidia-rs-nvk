#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

static int test_prime_dir(const char *src_node, const char *dst_node, uint32_t domain, const char *label) {
    int fd0 = open(src_node, O_RDWR | O_CLOEXEC);
    int fd1 = open(dst_node, O_RDWR | O_CLOEXEC);
    if (fd0 < 0 || fd1 < 0) {
        fprintf(stderr, "FAIL [%s] open(%s,%s): %s\n", label, src_node, dst_node, strerror(errno));
        if (fd0 >= 0) close(fd0);
        if (fd1 >= 0) close(fd1);
        return 1;
    }

    struct drm_nouveau_vm_init vi = {
        .kernel_managed_addr = 0x8000000000ULL,
        .kernel_managed_size = 0x8000000000ULL,
    };
    if (ioctl(fd0, DRM_IOCTL_NOUVEAU_VM_INIT, &vi) != 0 ||
        ioctl(fd1, DRM_IOCTL_NOUVEAU_VM_INIT, &vi) != 0) {
        fprintf(stderr, "FAIL [%s] VM_INIT: %s\n", label, strerror(errno));
        close(fd0); close(fd1);
        return 2;
    }

    struct drm_nouveau_gem_new gn = {0};
    gn.info.domain = domain;
    gn.info.size = 65536;
    gn.align = 4096;
    if (ioctl(fd0, DRM_IOCTL_NOUVEAU_GEM_NEW, &gn) != 0) {
        fprintf(stderr, "FAIL [%s] GEM_NEW: %s\n", label, strerror(errno));
        close(fd0); close(fd1);
        return 3;
    }

    void *map = mmap(NULL, gn.info.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd0, gn.info.map_handle);
    if (map == MAP_FAILED) {
        fprintf(stderr, "FAIL [%s] mmap: %s\n", label, strerror(errno));
        close(fd0); close(fd1);
        return 4;
    }
    uint32_t *p = (uint32_t *)map;
    for (size_t i = 0; i < gn.info.size / 4; i++) p[i] = 0xcafeb000u + (uint32_t)i;
    munmap(map, gn.info.size);

    struct drm_prime_handle ph = { .handle = gn.info.handle, .flags = DRM_CLOEXEC | DRM_RDWR };
    if (ioctl(fd0, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph) != 0 || ph.fd < 0) {
        fprintf(stderr, "FAIL [%s] PRIME_HANDLE_TO_FD: %s\n", label, strerror(errno));
        close(fd0); close(fd1);
        return 5;
    }
    int dmabuf_fd = ph.fd;

    struct drm_prime_handle imp = { .fd = dmabuf_fd };
    if (ioctl(fd1, DRM_IOCTL_PRIME_FD_TO_HANDLE, &imp) != 0 || imp.handle == 0) {
        fprintf(stderr, "FAIL [%s] PRIME_FD_TO_HANDLE: %s\n", label, strerror(errno));
        close(dmabuf_fd); close(fd0); close(fd1);
        return 6;
    }

    struct drm_nouveau_vm_bind_op op_map = {
        .op = DRM_NOUVEAU_VM_BIND_OP_MAP,
        .flags = 0,
        .handle = imp.handle,
        .addr = 0x100000000ULL,
        .bo_offset = 0,
        .range = gn.info.size,
    };
    struct drm_nouveau_vm_bind vb = {
        .op_count = 1,
        .op_ptr = (uint64_t)(uintptr_t)&op_map,
    };
    if (ioctl(fd1, DRM_IOCTL_NOUVEAU_VM_BIND, &vb) != 0) {
        fprintf(stderr, "FAIL [%s] VM_BIND(imported): %s\n", label, strerror(errno));
        close(dmabuf_fd); close(fd0); close(fd1);
        return 7;
    }

    struct drm_nouveau_vm_bind_op op_unmap = {
        .op = DRM_NOUVEAU_VM_BIND_OP_UNMAP,
        .addr = 0x100000000ULL,
        .range = gn.info.size,
    };
    vb.op_ptr = (uint64_t)(uintptr_t)&op_unmap;
    if (ioctl(fd1, DRM_IOCTL_NOUVEAU_VM_BIND, &vb) != 0) {
        fprintf(stderr, "FAIL [%s] VM_BIND(unmap): %s\n", label, strerror(errno));
        close(dmabuf_fd); close(fd0); close(fd1);
        return 8;
    }

    printf("NVK_PRIME_PASS [%s] %s -> %s handle=%u dmabuf_fd=%d imp_handle=%u mapped_64k_ok\n",
           label, src_node, dst_node, gn.info.handle, dmabuf_fd, imp.handle);
    close(dmabuf_fd);
    close(fd0);
    close(fd1);
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_prime_dir("/dev/dri/renderD128", "/dev/dri/renderD129", NOUVEAU_GEM_DOMAIN_GART, "GART_0_to_1");
    rc |= test_prime_dir("/dev/dri/renderD129", "/dev/dri/renderD128", NOUVEAU_GEM_DOMAIN_GART, "GART_1_to_0");
    rc |= test_prime_dir("/dev/dri/renderD128", "/dev/dri/renderD129", NOUVEAU_GEM_DOMAIN_VRAM, "VRAM_BAR1_0_to_1");
    rc |= test_prime_dir("/dev/dri/renderD129", "/dev/dri/renderD128", NOUVEAU_GEM_DOMAIN_VRAM, "VRAM_BAR1_1_to_0");
    return rc;
}
