// SPDX-License-Identifier: MIT
/*
 * Decoupled NVK (Nouveau 1.4.3 VM_BIND / EXEC / NVIF / PRIME) companion DRM
 * bridge for nvdriver (nvidia_rs.ko).
 *
 * Phases 1–4 Hardware Implementation:
 *   - Discovers live GPUs from nvidia_rs.ko via nv_rs_modeset_* exports.
 *   - Registers a render-capable DRM device ("nouveau" 1.4.3 by default) with
 *     DRIVER_GEM | DRIVER_RENDER | DRIVER_SYNCOBJ | DRIVER_SYNCOBJ_TIMELINE.
 *   - VM_INIT -> real FERMI_VASPACE_A (0x90f1) + Blackwell MMU v3 page tables
 *     via nv_rs_nvk_vas_create/destroy.
 *   - GEM_NEW / GEM_INFO / mmap -> physical VRAM (nv_rs_modeset_vram_alloc +
 *     BAR1 map) or DMA-mapped GART sysmem pages (dma_map_page).
 *   - VM_BIND -> live hardware GMMU PTEs (VRAM with pte_kind 0x00/0x06, GART
 *     sysmem, sparse zero-reads, unmap + TLB invalidate).
 *   - CHANNEL_ALLOC / NVIF NEW -> real 0xa06c TSG + 0xca6f GPFIFO channel +
 *     Blackwell 0xce97/0xcec0/0xcab5/0x902d/0xcd40 engine objects (with full
 *     GR0 golden context & context-buffer promotion).
 *   - EXEC -> drm_syncobj waits, GPFIFO ring writes, host WFI + SYS_MEMBAR +
 *     32-bit semaphore release, BAR0 VF_DOORBELL kick, hardware completion
 *     wait, and binary + timeline drm_syncobj signaling.
 *   - PRIME dma-buf -> cross-GPU & cross-vendor export/import via scatterlist
 *     (BAR1 phys for VRAM or sysmem pages for GART).
 */

#include <linux/atomic.h>
#include <linux/bitmap.h>
#include <linux/delay.h>
#include <linux/dma-buf.h>
#include <linux/dma-fence.h>
#include <linux/dma-fence-chain.h>
#include <linux/dma-mapping.h>
#include <linux/dma-resv.h>
#include <linux/highmem.h>
#include <linux/interval_tree_generic.h>
#include <linux/io.h>
#include <linux/iosys-map.h>
#include <linux/idr.h>
#include <linux/ktime.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/sched/signal.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>

#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>
#include <drm/drm_ioctl.h>
#include <drm/drm_prime.h>
#include <drm/drm_syncobj.h>
#include <drm/gpu_scheduler.h>
#include <uapi/drm/nouveau_drm.h>

#include "nv_rs_kms_abi.h"

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#else
MODULE_IMPORT_NS(DMA_BUF);
#endif

/* Exported by nvidia_rs.ko (kernel-open/nvidia/modeset_iface_exports.c). */
extern int  nv_rs_modeset_alloc_stack(void **sp);
extern void nv_rs_modeset_free_stack(void *sp);
extern u32  nv_rs_modeset_enumerate_gpus(void *gpu_info);
extern int  nv_rs_modeset_open_gpu(u32 gpu_id, void *sp);
extern void nv_rs_modeset_close_gpu(u32 gpu_id, void *sp);
extern int  nv_rs_modeset_query_gpu_caps(u32 gpu_id, void *out_caps);
extern int  nv_rs_modeset_vram_alloc(u32 gpu_id, u64 size, u64 align, u32 flags,
				     struct nv_rs_modeset_vram_alloc *out);
extern void nv_rs_modeset_vram_free(u32 gpu_id, u64 token);
extern int  nv_rs_modeset_bar1_map(u32 gpu_id, u64 vram_offset, u64 size,
				   u64 *out_bar1_phys, u64 *out_cookie);
extern void nv_rs_modeset_bar1_unmap(u32 gpu_id, u64 cookie);

/* Exported by nvidia_rs.ko (src/nvidia/kernel/nvk_ffi.rs). */
struct nv_rs_nvk_push {
	u64 va;
	u32 va_len;
	u32 flags;
};

struct nv_rs_nvk_gpu_info {
	u64 vram_total;
	u64 vram_usable;
	u32 graph_units;
	u32 class_gpfifo;
	u32 class_3d;
	u32 class_compute;
	u32 class_copy;
	u32 class_i2m;
	u32 class_2d;
	u8  generic_page_kind;
	u8  mmu_v3;
	u8  is_gsp_rm;
	u8  reserved;
};

#define NVK_MAX_HW_CHANS     256
#define NVK_MAX_VM_BIND_OPS  65536
#define NVK_MAX_SYNCOBJS     1024
#define NVK_EXEC_CREDIT_LIMIT 2048

extern int nv_rs_nvk_vas_create(u32 gpu_id, u32 *out_vas_id);
extern int nv_rs_nvk_vas_destroy(u32 gpu_id, u32 vas_id);
extern int nv_rs_nvk_vas_map_vram(u32 gpu_id, u32 vas_id, u64 va,
				  u64 vram_phys, u64 size, u8 pte_kind);
extern int nv_rs_nvk_vas_map_sys(u32 gpu_id, u32 vas_id, u64 va,
				 const u64 *dma_addrs, u64 page_count,
				 u8 pte_kind);
extern int nv_rs_nvk_vas_map_sparse(u32 gpu_id, u32 vas_id, u64 va, u64 size);
extern int nv_rs_nvk_vas_unmap_sparse(u32 gpu_id, u32 vas_id, u64 va,
				      u64 size) __weak;
extern int nv_rs_nvk_vas_unmap(u32 gpu_id, u32 vas_id, u64 va, u64 size,
			       u8 restore_sparse);
extern int nv_rs_nvk_chan_create(u32 gpu_id, u32 vas_id, u32 engine_mask,
				 u32 *out_chan_id);
extern int nv_rs_nvk_chan_destroy(u32 gpu_id, u32 chan_id);
extern int nv_rs_nvk_chan_alloc_obj(u32 gpu_id, u32 chan_id, u32 oclass);
extern int nv_rs_nvk_chan_exec(u32 gpu_id, u32 chan_id,
			       const struct nv_rs_nvk_push *pushes,
			       u32 push_count, u32 *out_seq);
extern int nv_rs_nvk_chan_wait(u32 gpu_id, u32 chan_id, u32 seq,
			       u32 timeout_ms);
extern int nv_rs_nvk_chan_poll(u32 gpu_id, u32 chan_id, u32 seq);
extern u32 nv_rs_nvk_chan_seq_read(u32 gpu_id, u32 chan_id);
extern u32 nv_rs_nvk_chan_gp_get(u32 gpu_id, u32 chan_id);
extern int nv_rs_nvk_chan_recover(u32 gpu_id, u32 chan_id);
/* Weak: an nvidia_rs without it still loads this module and reports 0. */
extern int nv_rs_nvk_compute_preempts(u32 gpu_id) __weak;
extern int nv_rs_nvk_irq_register(u32 gpu_id,
				  void (*cb)(void *ctx, u32 engine_slots),
				  void *ctx);
extern int nv_rs_nvk_get_zcull_info(u32 gpu_id, u32 *out_u32x12);
extern int nv_rs_nvk_get_gpu_info(u32 gpu_id, struct nv_rs_nvk_gpu_info *out);
extern u64 nv_rs_nvk_read_ptimer(u32 gpu_id);

static bool compat_nouveau_name = true;
module_param(compat_nouveau_name, bool, 0444);
MODULE_PARM_DESC(compat_nouveau_name,
		 "Report DRM driver name \"nouveau\" 1.4.3 for Mesa NVK discovery (default 1)");

static bool irq_driven_fences = true;
module_param(irq_driven_fences, bool, 0644);
MODULE_PARM_DESC(irq_driven_fences,
		 "Signal async drm_sched fences from GPU non-stall IRQs (default 1; 0 forces poll_wq A/B)");

static unsigned int job_timeout_ms = 5000;
module_param(job_timeout_ms, uint, 0644);
MODULE_PARM_DESC(job_timeout_ms,
		 "GPU job hang-recovery timeout in milliseconds (default 5000)");

static bool trace_ioctls;
module_param(trace_ioctls, bool, 0644);
MODULE_PARM_DESC(trace_ioctls, "Log NVK bridge ioctl calls to dmesg (default 0)");

static char *only_bdf;
module_param(only_bdf, charp, 0444);
MODULE_PARM_DESC(only_bdf,
		 "Optional comma-separated PCI BDF allowlist (e.g. \"0000:0d:00.0\" or \"0c:00.0,0d:00.0\"); empty binds all GPUs");

#define NVK_LOG(fmt, ...) \
	do { if (trace_ioctls) pr_info("nvidia_rs_nvk: " fmt, ##__VA_ARGS__); } while (0)

/* NVIF wire protocol constants (verified live on GB203 / Mesa 26.3.2). */
#define NVIF_IOCTL_V0_SCLASS 0x01
#define NVIF_IOCTL_V0_NEW    0x02
#define NVIF_IOCTL_V0_DEL    0x03
#define NVIF_IOCTL_V0_MTHD   0x04

#define NVIF_CLASS_NV_DEVICE   0x0080
#define NV_DEVICE_V0_INFO      0x00
#define NV_DEVICE_INFO_V0_PCIE 0x03

struct nvif_ioctl_v0_hdr {
	u8  version;
	u8  type;
	u8  pad02[4];
	u8  owner;
	u8  route;
	u64 token;
	u64 object;
} __packed;

struct nvif_ioctl_sclass_v0_hdr {
	u8 version;
	u8 count;
	u8 pad02[6];
} __packed;

struct nvif_ioctl_sclass_oclass_v0 {
	s32 oclass;
	s16 minver;
	s16 maxver;
} __packed;

struct nvif_ioctl_new_v0_hdr {
	u8  version;
	u8  pad01[6];
	u8  route;
	u64 token;
	u64 object;
	u32 handle;
	s32 oclass;
} __packed;

struct nvif_ioctl_mthd_v0_hdr {
	u8 version;
	u8 method;
	u8 pad02[6];
} __packed;

struct nv_device_info_v0_reply {
	u8  version;
	u8  platform;
	u16 chipset;
	u8  revision;
	u8  family;
	u8  pad06[2];
	u64 ram_size;
	u64 ram_user;
	char chip[16];
	char name[64];
} __packed;

struct nv_rs_nvk_dev {
	struct list_head link;
	struct drm_device *drm;
	struct pci_dev *pdev;
	u32 gpu_id;
	struct nv_rs_kms_gpu_caps caps;
	struct nv_rs_nvk_gpu_info info;
	bool info_live;
	u16 chipset;
	u8  revision;
	u8  nvif_family;
	char chip_name[16];
	u64 vram_total;
	atomic64_t vram_used;
	atomic_t shared_gen; /* counts dma-buf exports; see nvk_refresh_shared_vmas() */
	bool gpu_opened;
	struct drm_gpu_scheduler exec_sched;
	struct drm_gpu_scheduler bind_sched;
	bool exec_sched_ready;
	bool bind_sched_ready;
	struct workqueue_struct *poll_wq;
	spinlock_t fence_lock;
	struct list_head pending_fences;
	struct delayed_work watchdog_work;
	DECLARE_BITMAP(poisoned_chans, NVK_MAX_HW_CHANS);
	bool irq_registered;
	atomic64_t irq_events;
	atomic64_t irq_signals;
	atomic64_t fast_signals;
	atomic64_t watchdog_signals;
	atomic64_t poll_signals;
	atomic64_t hang_recoveries;
	struct drm_nouveau_get_zcull_info zcull;
	bool zcull_live;
	u64 fence_ctx;
	atomic64_t fence_seqno;
};

struct nvk_hw_fence {
	struct dma_fence base;
	spinlock_t lock;
	struct work_struct wait_work;
	struct list_head pending_link;
	struct nv_rs_nvk_dev *ndev;
	u32 hw_chan_id;
	u32 hw_seq;
	u64 deadline_ns;
	atomic_t cancelled;
};

struct nvk_sched_job {
	struct drm_sched_job base;
	bool is_bind;
	struct nv_rs_nvk_dev *ndev;
	struct nv_rs_nvk_file *fpriv;
	u32 hw_chan_id;
	struct nv_rs_nvk_push *pushes;
	u32 push_count;
	struct drm_nouveau_vm_bind_op *bind_ops;
	struct drm_gem_object **bind_objs;
	u32 bind_op_count;
	struct nvk_hw_fence *hw_fence;
};

/* Optional BO domain-placement ioctl/getparam ABI (version 3, up to 32 BOs). */
#ifndef NOUVEAU_GETPARAM_GEM_PLACE
#define NOUVEAU_GETPARAM_GEM_PLACE       0x50564701ULL
#define NOUVEAU_GETPARAM_PLACE_QUEUED    0x50564705ULL
#define NOUVEAU_GETPARAM_PREEMPTS_GROUPS 0x50564708ULL
#define NOUVEAU_GEM_PLACE_VERSION        3ULL
#define NOUVEAU_GEM_PLACE_MAX            32
#define DRM_NOUVEAU_GEM_PLACE            0x5f

struct drm_nouveau_gem_placement {
	__u32 handle;
	__u32 domain;
	__s32 result;
};

struct drm_nouveau_gem_place {
	__u32 count;
	__u32 flags;
	struct drm_nouveau_gem_placement entries[NOUVEAU_GEM_PLACE_MAX];
};

#define DRM_IOCTL_NOUVEAU_GEM_PLACE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_NOUVEAU_GEM_PLACE, \
		 struct drm_nouveau_gem_place)
#endif

struct nv_rs_nvk_gem {
	struct drm_gem_object base;
	struct nv_rs_nvk_dev *ndev;
	struct mutex move_lock;
	u32 domain;
	u32 tile_mode;
	u32 tile_flags;
	bool is_vram;
	bool imported;
	bool shared;
	struct nv_rs_modeset_vram_alloc vram;
	u64 bar1_phys;
	u64 bar1_cookie;
	bool bar1_mapped;
	struct page **pages;
	dma_addr_t *dma_addrs;
	u32 page_count;
	struct sg_table *import_sgt;
};

struct nv_rs_nvk_vma {
	struct list_head link;
	struct list_head shared_link; /* on fpriv->shared_vmas, or empty */
	struct rb_node rb;
	u64 subtree_last;
	u64 addr;
	u64 range;
	u64 bo_offset;
	struct drm_gem_object *obj;
	u32 pte_kind;
};

#define NVK_BRIDGE_NAME    "nvidia_rs_nvk"
#ifndef NVK_BRIDGE_BUILD
#define NVK_BRIDGE_BUILD   ""
#endif
#define NVK_BRIDGE_VERSION "0.5.1" NVK_BRIDGE_BUILD

#define NVK_VMA_START(vma) ((vma)->addr)
#define NVK_VMA_LAST(vma)  ((vma)->addr + (vma)->range - 1)
INTERVAL_TREE_DEFINE(struct nv_rs_nvk_vma, rb, u64, subtree_last,
		     NVK_VMA_START, NVK_VMA_LAST, static __maybe_unused,
		     nvk_vma_it)

/* A VA range created by MAP | SPARSE: unmapped pages inside it read as zero. */
struct nvk_sparse_region {
	struct rb_node rb;
	u64 subtree_last;
	u64 addr;
	u64 range;
};

INTERVAL_TREE_DEFINE(struct nvk_sparse_region, rb, u64, subtree_last,
		     NVK_VMA_START, NVK_VMA_LAST, static __maybe_unused,
		     nvk_sparse_it)

struct nv_rs_nvk_chan {
	int id;
	u32 hw_chan_id; /* 0 = lightweight probe channel (e.g. NVDEC) */
	u32 engine_mask;
	struct drm_sched_entity exec_entity;
	bool exec_entity_ready;
	struct dma_fence *last_fence;
};

struct nv_rs_nvk_file {
	struct nv_rs_nvk_dev *ndev;
	struct mutex lock;
	bool vm_init;
	u32 hw_vas_id;
	u64 kernel_managed_addr;
	u64 kernel_managed_size;
	struct list_head vmas;
	struct rb_root_cached vma_tree; /* the same VMAs by address */
	struct rb_root_cached sparse_regions;
	struct list_head shared_vmas;   /* those whose BO has a dma-buf */
	int shared_gen;                 /* ndev->shared_gen shared_vmas was built at */
	struct idr chans;
	struct drm_sched_entity bind_entity;
	bool bind_entity_ready;
	struct dma_fence *last_bind_fence;
	struct list_head pending_binds; /* nvk_pending_bind, submission order; under lock */
};

/* VA ranges of a queued async VM_BIND, kept until its finished fence signals. */
struct nvk_pending_bind {
	struct list_head link;
	struct dma_fence *finished;
	u32 count;
	struct {
		u64 addr;
		u64 range;
	} va[] __counted_by(count);
};

static DEFINE_MUTEX(nvk_dev_list_lock);
static LIST_HEAD(nvk_dev_list);

static inline struct nv_rs_nvk_gem *to_nvk_gem(struct drm_gem_object *obj)
{
	return container_of(obj, struct nv_rs_nvk_gem, base);
}

static void decode_chip_identity(u32 boot0, u16 *out_chipset, u8 *out_rev,
				 u8 *out_family, char out_name[16])
{
	u16 chipset = (u16)((boot0 >> 20) & 0x1ff);
	u8 rev = (u8)(boot0 & 0xff);
	u8 fam = 0x0d;

	*out_chipset = chipset;
	*out_rev = rev;

	if (chipset >= 0x1b0 && chipset <= 0x1bf) {
		fam = 0x10;
		snprintf(out_name, 16, "GB2%02x", chipset & 0x0f);
	} else if (chipset >= 0x190 && chipset <= 0x19f) {
		fam = 0x0e;
		snprintf(out_name, 16, "AD1%02x", chipset & 0x0f);
	} else if (chipset >= 0x170 && chipset <= 0x17f) {
		fam = 0x0d;
		snprintf(out_name, 16, "GA1%02x", chipset & 0x0f);
	} else if (chipset >= 0x160 && chipset <= 0x16f) {
		fam = 0x0c;
		snprintf(out_name, 16, "TU1%02x", chipset & 0x0f);
	} else {
		snprintf(out_name, 16, "NV%03X", chipset);
	}
	*out_family = fam;
}

/* =========================================================================
 * GEM object lifecycle, mmap, and PRIME dma-buf export/import
 * ========================================================================= */

static vm_fault_t nvk_gem_fault(struct vm_fault *vmf)
{
	struct vm_area_struct *vma = vmf->vma;
	struct drm_gem_object *obj = vma->vm_private_data;
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);
	unsigned long page_off;
	vm_fault_t ret;

	unsigned long base_pgoff = drm_vma_node_start(&obj->vma_node);
	unsigned long sub_pgoff = (vma->vm_pgoff >= base_pgoff) ?
				  (vma->vm_pgoff - base_pgoff) : 0;

	page_off = sub_pgoff + ((vmf->address - vma->vm_start) >> PAGE_SHIFT);
	if (page_off >= (obj->size >> PAGE_SHIFT))
		return VM_FAULT_SIGBUS;

	mutex_lock(&bo->move_lock);
	if (bo->is_vram) {
		unsigned long pfn;

		if (!bo->bar1_mapped) {
			ret = VM_FAULT_SIGBUS;
		} else {
			pfn = (bo->bar1_phys >> PAGE_SHIFT) + page_off;
			ret = vmf_insert_pfn_prot(
				vma, vmf->address, pfn,
				pgprot_writecombine(vma->vm_page_prot));
		}
	} else if (!bo->pages || page_off >= bo->page_count) {
		ret = VM_FAULT_SIGBUS;
	} else {
		ret = vmf_insert_pfn_prot(vma, vmf->address,
					  page_to_pfn(bo->pages[page_off]),
					  vma->vm_page_prot);
	}
	mutex_unlock(&bo->move_lock);
	return ret;
}

static const struct vm_operations_struct nvk_gem_vm_ops = {
	.fault = nvk_gem_fault,
	.open  = drm_gem_vm_open,
	.close = drm_gem_vm_close,
};

static int nvk_gem_mmap(struct drm_gem_object *obj, struct vm_area_struct *vma)
{
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);
	int ret = 0;

	mutex_lock(&bo->move_lock);
	if (bo->is_vram) {
		if (!bo->bar1_mapped)
			ret = -EACCES;
	} else {
		if (!bo->pages)
			ret = -EACCES;
	}
	mutex_unlock(&bo->move_lock);
	if (ret)
		return ret;

	vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
	vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
	vma->vm_ops = &nvk_gem_vm_ops;
	return 0;
}

static struct sg_table *
nvk_vram_dmabuf_map(struct dma_buf_attachment *attach,
		    enum dma_data_direction dir)
{
	struct drm_gem_object *obj = attach->dmabuf->priv;
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);
	struct sg_table *sgt;
	dma_addr_t dma;
	int ret;

	if (!bo->bar1_mapped)
		return ERR_PTR(-EOPNOTSUPP);

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	ret = sg_alloc_table(sgt, 1, GFP_KERNEL);
	if (ret) {
		kfree(sgt);
		return ERR_PTR(ret);
	}
	dma = dma_map_resource(attach->dev, bo->bar1_phys, obj->size, dir,
			       DMA_ATTR_SKIP_CPU_SYNC);
	if (dma_mapping_error(attach->dev, dma)) {
		sg_free_table(sgt);
		kfree(sgt);
		return ERR_PTR(-EIO);
	}
	sg_dma_address(sgt->sgl) = dma;
	sg_dma_len(sgt->sgl) = obj->size;
	sgt->nents = 1;
	return sgt;
}

static void nvk_vram_dmabuf_unmap(struct dma_buf_attachment *attach,
				  struct sg_table *sgt,
				  enum dma_data_direction dir)
{
	if (!sgt)
		return;
	dma_unmap_resource(attach->dev, sg_dma_address(sgt->sgl),
			   sg_dma_len(sgt->sgl), dir, DMA_ATTR_SKIP_CPU_SYNC);
	sg_free_table(sgt);
	kfree(sgt);
}

static int nvk_gem_vmap(struct drm_gem_object *obj, struct iosys_map *map)
{
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);

	if (bo->is_vram) {
		void __iomem *io;

		if (!bo->bar1_mapped || !bo->bar1_phys)
			return -EOPNOTSUPP;
		io = ioremap_wc(bo->bar1_phys, obj->size);
		if (!io)
			return -ENOMEM;
		iosys_map_set_vaddr_iomem(map, io);
		return 0;
	}
	if (bo->pages && bo->page_count) {
		void *va = vmap(bo->pages, bo->page_count, VM_MAP, PAGE_KERNEL);

		if (!va)
			return -ENOMEM;
		iosys_map_set_vaddr(map, va);
		return 0;
	}
	return -EOPNOTSUPP;
}

static void nvk_gem_vunmap(struct drm_gem_object *obj, struct iosys_map *map)
{
	if (iosys_map_is_null(map))
		return;
	if (map->is_iomem)
		iounmap(map->vaddr_iomem);
	else
		vunmap(map->vaddr);
	iosys_map_clear(map);
}

static int nvk_vram_dmabuf_vmap(struct dma_buf *dmabuf, struct iosys_map *map)
{
	return nvk_gem_vmap(dmabuf->priv, map);
}

static void nvk_vram_dmabuf_vunmap(struct dma_buf *dmabuf, struct iosys_map *map)
{
	nvk_gem_vunmap(dmabuf->priv, map);
}

static const struct dma_buf_ops nvk_vram_dmabuf_ops = {
	.map_dma_buf   = nvk_vram_dmabuf_map,
	.unmap_dma_buf = nvk_vram_dmabuf_unmap,
	.release       = drm_gem_dmabuf_release,
	.mmap          = drm_gem_dmabuf_mmap,
	.vmap          = nvk_vram_dmabuf_vmap,
	.vunmap        = nvk_vram_dmabuf_vunmap,
};

static struct dma_buf *nvk_gem_prime_export(struct drm_gem_object *obj,
					    int flags)
{
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);

	WRITE_ONCE(bo->shared, true);
	/* Full barrier: an EXEC that sees the new count also sees the flag. */
	atomic_inc_return(&bo->ndev->shared_gen);
	if (bo->is_vram) {
		DEFINE_DMA_BUF_EXPORT_INFO(exp_info);

		if (!bo->bar1_mapped)
			return ERR_PTR(-EOPNOTSUPP);
		exp_info.exp_name = KBUILD_MODNAME;
		exp_info.owner    = THIS_MODULE;
		exp_info.ops      = &nvk_vram_dmabuf_ops;
		exp_info.size     = obj->size;
		exp_info.flags    = flags;
		exp_info.resv     = obj->resv;
		exp_info.priv     = obj;
		return drm_gem_dmabuf_export(obj->dev, &exp_info);
	}
	return drm_gem_prime_export(obj, flags);
}

static struct sg_table *nvk_gem_get_sg_table(struct drm_gem_object *obj)
{
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);

	if (bo->is_vram || !bo->pages)
		return ERR_PTR(-EINVAL);
	return drm_prime_pages_to_sg(obj->dev, bo->pages, bo->page_count);
}

static void nvk_gem_free(struct drm_gem_object *obj)
{
	struct nv_rs_nvk_gem *bo = to_nvk_gem(obj);
	struct device *dma_dev = &bo->ndev->pdev->dev;
	u32 i;

	if (bo->imported) {
		if (bo->dma_addrs)
			kvfree(bo->dma_addrs);
		drm_prime_gem_destroy(obj, bo->import_sgt);
	} else if (bo->is_vram) {
		if (bo->bar1_mapped && bo->bar1_cookie) {
			nv_rs_modeset_bar1_unmap(bo->ndev->gpu_id, bo->bar1_cookie);
		}
		bo->bar1_mapped = false;
		bo->bar1_cookie = 0;
		if (bo->vram.token) {
			nv_rs_modeset_vram_free(bo->ndev->gpu_id, bo->vram.token);
			atomic64_sub(bo->vram.size, &bo->ndev->vram_used);
		}
	} else {
		if (bo->dma_addrs) {
			for (i = 0; i < bo->page_count; i++) {
				if (bo->dma_addrs[i] &&
				    !dma_mapping_error(dma_dev, bo->dma_addrs[i]))
					dma_unmap_page(dma_dev, bo->dma_addrs[i],
						       PAGE_SIZE, DMA_BIDIRECTIONAL);
			}
			kvfree(bo->dma_addrs);
		}
		if (bo->pages) {
			for (i = 0; i < bo->page_count; i++) {
				if (bo->pages[i])
					__free_page(bo->pages[i]);
			}
			kvfree(bo->pages);
		}
	}

	drm_gem_object_release(obj);
	mutex_destroy(&bo->move_lock);
	kfree(bo);
}

static const struct drm_gem_object_funcs nvk_gem_funcs = {
	.free         = nvk_gem_free,
	.mmap         = nvk_gem_mmap,
	.export       = nvk_gem_prime_export,
	.get_sg_table = nvk_gem_get_sg_table,
	.vmap         = nvk_gem_vmap,
	.vunmap       = nvk_gem_vunmap,
	.vm_ops       = &nvk_gem_vm_ops,
};

static struct drm_gem_object *
nvk_gem_prime_import_sg_table(struct drm_device *dev,
			      struct dma_buf_attachment *attach,
			      struct sg_table *sgt)
{
	struct nv_rs_nvk_dev *ndev = dev->dev_private;
	struct nv_rs_nvk_gem *bo;
	struct scatterlist *sg;
	u32 total_pages, idx = 0, i;
	int ret;

	total_pages = (u32)(PAGE_ALIGN(attach->dmabuf->size) >> PAGE_SHIFT);
	if (total_pages == 0)
		return ERR_PTR(-EINVAL);

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return ERR_PTR(-ENOMEM);

	bo->ndev = ndev;
	mutex_init(&bo->move_lock);
	bo->domain = NOUVEAU_GEM_DOMAIN_GART;
	bo->imported = true;
	bo->shared = true;
	bo->import_sgt = sgt;
	bo->page_count = total_pages;
	bo->base.funcs = &nvk_gem_funcs;

	bo->dma_addrs = kvcalloc(total_pages, sizeof(*bo->dma_addrs), GFP_KERNEL);
	if (!bo->dma_addrs) {
		kfree(bo);
		return ERR_PTR(-ENOMEM);
	}

	for_each_sgtable_dma_sg(sgt, sg, i) {
		dma_addr_t addr = sg_dma_address(sg);
		u32 len = sg_dma_len(sg);
		u32 off;

		for (off = 0; off < len && idx < total_pages; off += PAGE_SIZE)
			bo->dma_addrs[idx++] = addr + off;
	}
	if (idx != total_pages) {
		kvfree(bo->dma_addrs);
		kfree(bo);
		return ERR_PTR(-EINVAL);
	}

	drm_gem_private_object_init(dev, &bo->base, (size_t)total_pages << PAGE_SHIFT);
	ret = drm_gem_create_mmap_offset(&bo->base);
	if (ret) {
		kvfree(bo->dma_addrs);
		drm_gem_object_release(&bo->base);
		kfree(bo);
		return ERR_PTR(ret);
	}
	NVK_LOG("PRIME_IMPORT pages=%u first_dma=0x%llx\n",
		total_pages, (u64)bo->dma_addrs[0]);
	return &bo->base;
}

/* =========================================================================
 * DRM file open / close
 * ========================================================================= */

static int nvk_drm_open(struct drm_device *dev, struct drm_file *file)
{
	struct nv_rs_nvk_dev *ndev = dev->dev_private;
	struct drm_gpu_scheduler *sched = &ndev->bind_sched;
	struct nv_rs_nvk_file *fpriv;
	int ret;

	fpriv = kzalloc(sizeof(*fpriv), GFP_KERNEL);
	if (!fpriv)
		return -ENOMEM;

	fpriv->ndev = ndev;
	mutex_init(&fpriv->lock);
	INIT_LIST_HEAD(&fpriv->vmas);
	INIT_LIST_HEAD(&fpriv->shared_vmas);
	fpriv->vma_tree = RB_ROOT_CACHED;
	fpriv->sparse_regions = RB_ROOT_CACHED;
	fpriv->shared_gen = atomic_read(&ndev->shared_gen);
	INIT_LIST_HEAD(&fpriv->pending_binds);
	idr_init(&fpriv->chans);

	if (ndev->bind_sched_ready) {
		ret = drm_sched_entity_init(&fpriv->bind_entity,
					    DRM_SCHED_PRIORITY_NORMAL,
					    &sched, 1, NULL);
		if (ret) {
			idr_destroy(&fpriv->chans);
			mutex_destroy(&fpriv->lock);
			kfree(fpriv);
			return ret;
		}
		fpriv->bind_entity_ready = true;
	}

	file->driver_priv = fpriv;
	return 0;
}

static void nvk_cancel_chan_fences(struct nv_rs_nvk_dev *ndev, u32 hw_chan_id,
				   int err);
static void nvk_pending_binds_prune(struct nv_rs_nvk_file *fpriv, bool all);
static void nvk_sparse_regions_free(struct nv_rs_nvk_file *fpriv);

static inline bool nvk_chan_is_poisoned(struct nv_rs_nvk_dev *ndev,
					u32 hw_chan_id)
{
	return hw_chan_id > 0 && hw_chan_id <= NVK_MAX_HW_CHANS &&
	       test_bit(hw_chan_id - 1, ndev->poisoned_chans);
}

static inline void nvk_chan_mark_poisoned(struct nv_rs_nvk_dev *ndev,
					  u32 hw_chan_id)
{
	if (hw_chan_id > 0 && hw_chan_id <= NVK_MAX_HW_CHANS)
		set_bit(hw_chan_id - 1, ndev->poisoned_chans);
}

static inline void nvk_chan_clear_poisoned(struct nv_rs_nvk_dev *ndev,
					   u32 hw_chan_id)
{
	if (hw_chan_id > 0 && hw_chan_id <= NVK_MAX_HW_CHANS)
		clear_bit(hw_chan_id - 1, ndev->poisoned_chans);
}

static void nvk_drain_and_destroy_chan(struct nv_rs_nvk_dev *ndev,
				       struct nv_rs_nvk_chan *ch,
				       struct dma_fence *fence)
{
	unsigned long wait_jiffies = msecs_to_jiffies(min_t(u32, job_timeout_ms, 2000U));

	if (ch->exec_entity_ready) {
		drm_sched_entity_destroy(&ch->exec_entity);
		ch->exec_entity_ready = false;
	}
	if (fence) {
		if (fatal_signal_pending(current) ||
		    (ch->hw_chan_id && nvk_chan_is_poisoned(ndev, ch->hw_chan_id))) {
			if (ch->hw_chan_id) {
				nvk_chan_mark_poisoned(ndev, ch->hw_chan_id);
				nv_rs_nvk_chan_recover(ndev->gpu_id, ch->hw_chan_id);
				nvk_cancel_chan_fences(ndev, ch->hw_chan_id, -ECANCELED);
			}
		} else if (dma_fence_wait_timeout(fence, false, wait_jiffies) == 0) {
			pr_warn("nvidia_rs_nvk: teardown drain timeout hw_chan=%u; preempting\n",
				ch->hw_chan_id);
			if (ch->hw_chan_id) {
				nvk_chan_mark_poisoned(ndev, ch->hw_chan_id);
				nv_rs_nvk_chan_recover(ndev->gpu_id, ch->hw_chan_id);
				nvk_cancel_chan_fences(ndev, ch->hw_chan_id, -ECANCELED);
			}
		}
		dma_fence_put(fence);
	}
	if (ch->hw_chan_id) {
		nv_rs_nvk_chan_destroy(ndev->gpu_id, ch->hw_chan_id);
		nvk_chan_clear_poisoned(ndev, ch->hw_chan_id);
	}
}

static void nvk_drm_postclose(struct drm_device *dev, struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev;
	struct nv_rs_nvk_vma *vma, *tmp;
	struct nv_rs_nvk_chan *ch;
	struct dma_fence *fence;
	int id;

	if (!fpriv)
		return;

	ndev = fpriv->ndev;

	/* Drain or preempt all queued/in-flight channel jobs before tearing down HW channels. */
	for (;;) {
		mutex_lock(&fpriv->lock);
		ch = NULL;
		fence = NULL;
		idr_for_each_entry(&fpriv->chans, ch, id) {
			idr_remove(&fpriv->chans, id);
			fence = ch->last_fence;
			ch->last_fence = NULL;
			break;
		}
		mutex_unlock(&fpriv->lock);
		if (!ch)
			break;

		nvk_drain_and_destroy_chan(ndev, ch, fence);
		kfree(ch);
	}
	idr_destroy(&fpriv->chans);

	/* Drain all queued/in-flight async VM_BIND jobs before freeing VAS/VMAs. */
	if (fpriv->bind_entity_ready) {
		drm_sched_entity_destroy(&fpriv->bind_entity);
		fpriv->bind_entity_ready = false;
	}
	mutex_lock(&fpriv->lock);
	fence = fpriv->last_bind_fence;
	fpriv->last_bind_fence = NULL;
	mutex_unlock(&fpriv->lock);
	if (fence) {
		dma_fence_wait(fence, false);
		dma_fence_put(fence);
	}

	mutex_lock(&fpriv->lock);
	nvk_pending_binds_prune(fpriv, true);
	if (fpriv->hw_vas_id) {
		nv_rs_nvk_vas_destroy(ndev->gpu_id, fpriv->hw_vas_id);
		fpriv->hw_vas_id = 0;
	}

	list_for_each_entry_safe(vma, tmp, &fpriv->vmas, link) {
		list_del(&vma->link);
		if (vma->obj)
			drm_gem_object_put(vma->obj);
		kfree(vma);
	}
	nvk_sparse_regions_free(fpriv);

	mutex_unlock(&fpriv->lock);
	mutex_destroy(&fpriv->lock);
	kfree(fpriv);
	file->driver_priv = NULL;
}

/* =========================================================================
 * Nouveau 1.4.3 / NVK UAPI Ioctl Handlers
 * ========================================================================= */

static int nvk_ioctl_getparam(struct drm_device *dev, void *data,
			      struct drm_file *file)
{
	struct nv_rs_nvk_dev *ndev = dev->dev_private;
	struct drm_nouveau_getparam *gp = data;

	switch (gp->param) {
	case NOUVEAU_GETPARAM_PCI_VENDOR:
		gp->value = ndev->pdev ? ndev->pdev->vendor : 0x10de;
		break;
	case NOUVEAU_GETPARAM_PCI_DEVICE:
		gp->value = ndev->pdev ? ndev->pdev->device : 0;
		break;
	case NOUVEAU_GETPARAM_BUS_TYPE:
		gp->value = 2;
		break;
	case NOUVEAU_GETPARAM_CHIPSET_ID:
		gp->value = ndev->chipset;
		break;
	case NOUVEAU_GETPARAM_FB_SIZE:
		gp->value = ndev->vram_total;
		break;
	case NOUVEAU_GETPARAM_AGP_SIZE:
		gp->value = 0;
		break;
	case NOUVEAU_GETPARAM_VM_VRAM_BASE:
		gp->value = 0;
		break;
	case NOUVEAU_GETPARAM_GRAPH_UNITS:
		gp->value = (ndev->info_live && ndev->info.graph_units) ?
			    ndev->info.graph_units : 0x2306;
		break;
	case NOUVEAU_GETPARAM_PTIMER_TIME: {
		u64 hw_t = nv_rs_nvk_read_ptimer(ndev->gpu_id);

		gp->value = (hw_t != 0 && hw_t != U64_MAX) ?
			    hw_t : ktime_get_ns();
		break;
	}
	case NOUVEAU_GETPARAM_HAS_BO_USAGE:
		gp->value = 1;
		break;
	case NOUVEAU_GETPARAM_HAS_PAGEFLIP:
		gp->value = 0;
		break;
	case NOUVEAU_GETPARAM_EXEC_PUSH_MAX:
		gp->value = 510;
		break;
	case NOUVEAU_GETPARAM_VRAM_BAR_SIZE:
		gp->value = ndev->caps.bar1_size;
		break;
	case NOUVEAU_GETPARAM_VRAM_USED:
		/* Kernel/GSP-RM always occupies non-zero VRAM; Mesa debug builds assert used > 0. */
		gp->value = (u64)atomic64_read(&ndev->vram_used) + 0x10000ULL;
		break;
	case NOUVEAU_GETPARAM_HAS_VMA_TILEMODE:
		gp->value = 1;
		break;
	case NOUVEAU_GETPARAM_GEM_PLACE:
		gp->value = NOUVEAU_GEM_PLACE_VERSION;
		break;
	case NOUVEAU_GETPARAM_PLACE_QUEUED:
		gp->value = 0;
		break;
	case NOUVEAU_GETPARAM_PREEMPTS_GROUPS:
		gp->value = nv_rs_nvk_compute_preempts ?
			    nv_rs_nvk_compute_preempts(ndev->gpu_id) : 0;
		break;
	default:
		return -EINVAL;
	}
	NVK_LOG("GETPARAM param=%llu -> 0x%llx\n", gp->param, gp->value);
	return 0;
}

static int nvk_ioctl_vm_init(struct drm_device *dev, void *data,
			     struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct drm_nouveau_vm_init *req = data;
	u32 vas_id = 0;
	int ret;

	mutex_lock(&fpriv->lock);
	if (fpriv->vm_init) {
		mutex_unlock(&fpriv->lock);
		return -EEXIST;
	}
	ret = nv_rs_nvk_vas_create(ndev->gpu_id, &vas_id);
	if (ret) {
		mutex_unlock(&fpriv->lock);
		pr_err("nvidia_rs_nvk: nv_rs_nvk_vas_create failed: %d\n", ret);
		return ret;
	}
	fpriv->vm_init = true;
	fpriv->hw_vas_id = vas_id;
	fpriv->kernel_managed_addr = req->kernel_managed_addr;
	fpriv->kernel_managed_size = req->kernel_managed_size;
	mutex_unlock(&fpriv->lock);

	NVK_LOG("VM_INIT vas_id=%u kaddr=0x%llx ksize=0x%llx\n",
		vas_id, req->kernel_managed_addr, req->kernel_managed_size);
	return 0;
}

static int nvk_ioctl_gem_new(struct drm_device *dev, void *data,
			     struct drm_file *file)
{
	struct nv_rs_nvk_dev *ndev = dev->dev_private;
	struct device *dma_dev = &ndev->pdev->dev;
	struct drm_nouveau_gem_new *req = data;
	struct nv_rs_nvk_gem *bo;
	u64 size, align;
	int ret;

	if (req->info.size == 0)
		return -EINVAL;

	size = PAGE_ALIGN(req->info.size);
	align = req->align ? max_t(u64, req->align, PAGE_SIZE) : PAGE_SIZE;

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return -ENOMEM;

	bo->ndev = ndev;
	mutex_init(&bo->move_lock);
	bo->domain = req->info.domain;
	bo->tile_mode = req->info.tile_mode;
	bo->tile_flags = req->info.tile_flags;
	bo->base.funcs = &nvk_gem_funcs;

	ret = drm_gem_object_init(dev, &bo->base, size);
	if (ret) {
		kfree(bo);
		return ret;
	}

	/* Place VRAM-requested allocations in physical VRAM (with BAR1 ReBAR map);
	 * promote large BO alignment to 2 MiB / 64 KiB so Ga10xMem uses huge/big PTEs;
	 * fall back to DMA-mapped GART only if VRAM allocation fails and GART is allowed. */
	if (bo->domain & NOUVEAU_GEM_DOMAIN_VRAM) {
		u64 vram_align = align;

		if (size >= (2ULL << 20) && vram_align < (2ULL << 20))
			vram_align = 2ULL << 20;
		else if (size >= (64ULL << 10) && vram_align < (64ULL << 10))
			vram_align = 64ULL << 10;

		ret = nv_rs_modeset_vram_alloc(ndev->gpu_id, size, vram_align, 0,
					       &bo->vram);
		if (ret == 0) {
			bo->is_vram = true;
			atomic64_add(bo->vram.size, &ndev->vram_used);
			if (nv_rs_modeset_bar1_map(ndev->gpu_id,
						   bo->vram.vram_offset,
						   bo->vram.size,
						   &bo->bar1_phys,
						   &bo->bar1_cookie) == 0) {
				bo->bar1_mapped = true;
			} else if (ndev->pdev &&
				   pci_resource_start(ndev->pdev, 1) &&
				   bo->vram.vram_offset + bo->vram.size <=
				   pci_resource_len(ndev->pdev, 1)) {
				/* Full ReBAR1 1:1 VRAM aperture */
				bo->bar1_phys = pci_resource_start(ndev->pdev, 1) +
						bo->vram.vram_offset;
				bo->bar1_cookie = 0;
				bo->bar1_mapped = true;
			}
		} else if (!(bo->domain & NOUVEAU_GEM_DOMAIN_GART)) {
			drm_gem_object_put(&bo->base);
			return ret;
		}
	}
	if (!bo->is_vram) {
		u32 i;

		bo->is_vram = false;
		bo->page_count = (u32)(size >> PAGE_SHIFT);
		bo->pages = kvcalloc(bo->page_count, sizeof(*bo->pages),
				     GFP_KERNEL);
		bo->dma_addrs = kvcalloc(bo->page_count, sizeof(*bo->dma_addrs),
					 GFP_KERNEL);
		if (!bo->pages || !bo->dma_addrs) {
			drm_gem_object_put(&bo->base);
			return -ENOMEM;
		}
		for (i = 0; i < bo->page_count; i++) {
			dma_addr_t dma;

			bo->pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
			if (!bo->pages[i]) {
				drm_gem_object_put(&bo->base);
				return -ENOMEM;
			}
			dma = dma_map_page(dma_dev, bo->pages[i], 0, PAGE_SIZE,
					   DMA_BIDIRECTIONAL);
			if (dma_mapping_error(dma_dev, dma)) {
				drm_gem_object_put(&bo->base);
				return -EIO;
			}
			bo->dma_addrs[i] = dma;
		}
	}

	ret = drm_gem_create_mmap_offset(&bo->base);
	if (ret) {
		drm_gem_object_put(&bo->base);
		return ret;
	}

	ret = drm_gem_handle_create(file, &bo->base, &req->info.handle);
	req->info.size = size;
	req->info.offset = bo->is_vram ? bo->vram.vram_offset : 0;
	req->info.map_handle = drm_vma_node_offset_addr(&bo->base.vma_node);
	drm_gem_object_put(&bo->base);

	if (ret)
		return ret;

	NVK_LOG("GEM_NEW domain=0x%x size=0x%llx vram=%u -> handle=%u map=0x%llx\n",
		bo->domain, size, bo->is_vram, req->info.handle, req->info.map_handle);
	return 0;
}

static int nvk_ioctl_gem_info(struct drm_device *dev, void *data,
			      struct drm_file *file)
{
	struct drm_nouveau_gem_info *info = data;
	struct drm_gem_object *obj;
	struct nv_rs_nvk_gem *bo;

	obj = drm_gem_object_lookup(file, info->handle);
	if (!obj)
		return -ENOENT;

	bo = to_nvk_gem(obj);
	info->domain = bo->domain;
	info->size = obj->size;
	info->offset = bo->is_vram ? bo->vram.vram_offset : 0;
	info->map_handle = drm_vma_node_offset_addr(&obj->vma_node);
	info->tile_mode = bo->tile_mode;
	info->tile_flags = bo->tile_flags;
	drm_gem_object_put(obj);
	return 0;
}

static int nvk_ioctl_gem_cpu_prep(struct drm_device *dev, void *data,
				  struct drm_file *file)
{
	struct drm_nouveau_gem_cpu_prep *req = data;
	struct drm_gem_object *obj;
	bool write = !!(req->flags & NOUVEAU_GEM_CPU_PREP_WRITE);
	bool nowait = !!(req->flags & NOUVEAU_GEM_CPU_PREP_NOWAIT);
	unsigned long timeout = nowait ? 0 : msecs_to_jiffies(max_t(u32, job_timeout_ms, 100U));
	long lret;

	obj = drm_gem_object_lookup(file, req->handle);
	if (!obj)
		return -ENOENT;

	lret = dma_resv_wait_timeout(obj->resv,
				     dma_resv_usage_rw(write),
				     true, timeout);
	drm_gem_object_put(obj);

	if (lret == 0)
		return nowait ? -EBUSY : -ETIMEDOUT;
	if (lret < 0)
		return (int)lret;
	return 0;
}

static int nvk_ioctl_gem_cpu_fini(struct drm_device *dev, void *data,
				  struct drm_file *file)
{
	return 0;
}

static void nvk_free_gart_pages(struct device *dma_dev, struct page **pages,
				dma_addr_t *dma_addrs, u32 page_count)
{
	u32 i;

	if (dma_addrs) {
		for (i = 0; i < page_count; i++) {
			if (dma_addrs[i] &&
			    !dma_mapping_error(dma_dev, dma_addrs[i]))
				dma_unmap_page(dma_dev, dma_addrs[i],
					       PAGE_SIZE, DMA_BIDIRECTIONAL);
		}
		kvfree(dma_addrs);
	}
	if (pages) {
		for (i = 0; i < page_count; i++) {
			if (pages[i])
				__free_page(pages[i]);
		}
		kvfree(pages);
	}
}

static void nvk_wait_file_idle(struct nv_rs_nvk_file *fpriv)
{
	struct dma_fence *fences[64];
	u32 nf = 0, i;
	int id;
	struct nv_rs_nvk_chan *ch;

	mutex_lock(&fpriv->lock);
	if (fpriv->last_bind_fence && !dma_fence_is_signaled(fpriv->last_bind_fence))
		fences[nf++] = dma_fence_get(fpriv->last_bind_fence);
	idr_for_each_entry(&fpriv->chans, ch, id) {
		if (nf < ARRAY_SIZE(fences) && ch->last_fence &&
		    !dma_fence_is_signaled(ch->last_fence))
			fences[nf++] = dma_fence_get(ch->last_fence);
	}
	mutex_unlock(&fpriv->lock);

	for (i = 0; i < nf; i++) {
		dma_fence_wait_timeout(
			fences[i], false,
			msecs_to_jiffies(max_t(u32, job_timeout_ms, 100U)));
		dma_fence_put(fences[i]);
	}
}

static int nvk_place_one_bo(struct drm_device *dev, struct nv_rs_nvk_file *fpriv,
			    struct drm_file *file, u32 handle, u32 domain)
{
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct device *dma_dev = &ndev->pdev->dev;
	struct drm_gem_object *obj;
	struct nv_rs_nvk_gem *bo;
	bool want_vram = !!(domain & NOUVEAU_GEM_DOMAIN_VRAM);
	bool want_gart = !!(domain & NOUVEAU_GEM_DOMAIN_GART);
	u64 size;
	int ret = 0;

	if (want_vram == want_gart)
		return -EINVAL;

	obj = drm_gem_object_lookup(file, handle);
	if (!obj)
		return -ENOENT;
	bo = to_nvk_gem(obj);
	size = obj->size;

	if (bo->imported) {
		drm_gem_object_put(obj);
		return -EINVAL;
	}

	mutex_lock(&bo->move_lock);
	if ((want_vram && bo->is_vram) || (want_gart && !bo->is_vram)) {
		mutex_unlock(&bo->move_lock);
		drm_gem_object_put(obj);
		return 0;
	}
	mutex_unlock(&bo->move_lock);

	/* Ensure GPU is idle before relocating backing storage & updating GMMU PTEs. */
	nvk_wait_file_idle(fpriv);

	if (want_vram) {
		struct nv_rs_modeset_vram_alloc new_vram = { 0 };
		u64 new_bar1_phys = 0, new_bar1_cookie = 0;
		bool new_bar1_mapped = false;
		u64 vram_align = PAGE_SIZE;
		void __iomem *bar1_va;
		struct page **old_pages = NULL;
		dma_addr_t *old_dma = NULL;
		u32 old_page_count = 0, p;
		struct nv_rs_nvk_vma *vma;

		if (size >= (2ULL << 20))
			vram_align = 2ULL << 20;
		else if (size >= (64ULL << 10))
			vram_align = 64ULL << 10;

		ret = nv_rs_modeset_vram_alloc(ndev->gpu_id, size, vram_align, 0,
					       &new_vram);
		if (ret) {
			drm_gem_object_put(obj);
			return (ret == -ENOSPC || ret == -ENOMEM) ? ret : -ENOMEM;
		}
		if (nv_rs_modeset_bar1_map(ndev->gpu_id, new_vram.vram_offset,
					   new_vram.size, &new_bar1_phys,
					   &new_bar1_cookie) == 0) {
			new_bar1_mapped = true;
		} else if (ndev->pdev && pci_resource_start(ndev->pdev, 1) &&
			   new_vram.vram_offset + new_vram.size <=
			   pci_resource_len(ndev->pdev, 1)) {
			new_bar1_phys = pci_resource_start(ndev->pdev, 1) +
					new_vram.vram_offset;
			new_bar1_cookie = 0;
			new_bar1_mapped = true;
		}
		if (!new_bar1_mapped) {
			nv_rs_modeset_vram_free(ndev->gpu_id, new_vram.token);
			drm_gem_object_put(obj);
			return -ENOMEM;
		}
		bar1_va = ioremap_wc(new_bar1_phys, size);
		if (!bar1_va) {
			if (new_bar1_cookie)
				nv_rs_modeset_bar1_unmap(ndev->gpu_id, new_bar1_cookie);
			nv_rs_modeset_vram_free(ndev->gpu_id, new_vram.token);
			drm_gem_object_put(obj);
			return -ENOMEM;
		}

		mutex_lock(&fpriv->lock);
		mutex_lock(&bo->move_lock);
		if (bo->is_vram) {
			mutex_unlock(&bo->move_lock);
			mutex_unlock(&fpriv->lock);
			iounmap(bar1_va);
			if (new_bar1_cookie)
				nv_rs_modeset_bar1_unmap(ndev->gpu_id, new_bar1_cookie);
			nv_rs_modeset_vram_free(ndev->gpu_id, new_vram.token);
			drm_gem_object_put(obj);
			return 0;
		}

		unmap_mapping_range(dev->anon_inode->i_mapping,
				    drm_vma_node_offset_addr(&obj->vma_node),
				    size, 1);

		for (p = 0; p < bo->page_count; p++) {
			void *src = kmap_local_page(bo->pages[p]);
			memcpy_toio(bar1_va + ((u64)p << PAGE_SHIFT), src, PAGE_SIZE);
			kunmap_local(src);
		}
		iounmap(bar1_va);

		old_pages = bo->pages;
		old_dma = bo->dma_addrs;
		old_page_count = bo->page_count;

		bo->pages = NULL;
		bo->dma_addrs = NULL;
		bo->page_count = 0;
		bo->vram = new_vram;
		bo->bar1_phys = new_bar1_phys;
		bo->bar1_cookie = new_bar1_cookie;
		bo->bar1_mapped = true;
		bo->is_vram = true;
		bo->domain = (bo->domain & ~(NOUVEAU_GEM_DOMAIN_VRAM | NOUVEAU_GEM_DOMAIN_GART)) |
			     NOUVEAU_GEM_DOMAIN_VRAM;
		atomic64_add(new_vram.size, &ndev->vram_used);

		if (fpriv->vm_init && fpriv->hw_vas_id) {
			list_for_each_entry(vma, &fpriv->vmas, link) {
				if (vma->obj == obj) {
					int mrc = nv_rs_nvk_vas_map_vram(
						ndev->gpu_id, fpriv->hw_vas_id,
						vma->addr,
						bo->vram.vram_offset + vma->bo_offset,
						vma->range, (u8)vma->pte_kind);
					if (mrc && !ret)
						ret = mrc;
				}
			}
		}
		mutex_unlock(&bo->move_lock);
		mutex_unlock(&fpriv->lock);

		nvk_free_gart_pages(dma_dev, old_pages, old_dma, old_page_count);
		drm_gem_object_put(obj);
		return ret;
	}

	/* Migrate VRAM -> GART */
	{
		u32 new_page_count = (u32)(size >> PAGE_SHIFT), p;
		struct page **new_pages;
		dma_addr_t *new_dma;
		void __iomem *bar1_va = NULL;
		struct nv_rs_modeset_vram_alloc old_vram = { 0 };
		u64 old_bar1_cookie = 0;
		bool old_bar1_mapped = false;
		struct nv_rs_nvk_vma *vma;

		new_pages = kvcalloc(new_page_count, sizeof(*new_pages), GFP_KERNEL);
		new_dma = kvcalloc(new_page_count, sizeof(*new_dma), GFP_KERNEL);
		if (!new_pages || !new_dma) {
			kvfree(new_pages);
			kvfree(new_dma);
			drm_gem_object_put(obj);
			return -ENOMEM;
		}
		for (p = 0; p < new_page_count; p++) {
			dma_addr_t dma;

			new_pages[p] = alloc_page(GFP_KERNEL | __GFP_ZERO);
			if (!new_pages[p]) {
				nvk_free_gart_pages(dma_dev, new_pages, new_dma, new_page_count);
				drm_gem_object_put(obj);
				return -ENOMEM;
			}
			dma = dma_map_page(dma_dev, new_pages[p], 0, PAGE_SIZE,
					   DMA_BIDIRECTIONAL);
			if (dma_mapping_error(dma_dev, dma)) {
				nvk_free_gart_pages(dma_dev, new_pages, new_dma, new_page_count);
				drm_gem_object_put(obj);
				return -EIO;
			}
			new_dma[p] = dma;
		}

		mutex_lock(&fpriv->lock);
		mutex_lock(&bo->move_lock);
		if (!bo->is_vram) {
			mutex_unlock(&bo->move_lock);
			mutex_unlock(&fpriv->lock);
			nvk_free_gart_pages(dma_dev, new_pages, new_dma, new_page_count);
			drm_gem_object_put(obj);
			return 0;
		}
		if (!bo->bar1_mapped) {
			mutex_unlock(&bo->move_lock);
			mutex_unlock(&fpriv->lock);
			nvk_free_gart_pages(dma_dev, new_pages, new_dma, new_page_count);
			drm_gem_object_put(obj);
			return -EIO;
		}
		bar1_va = ioremap_wc(bo->bar1_phys, size);
		if (!bar1_va) {
			mutex_unlock(&bo->move_lock);
			mutex_unlock(&fpriv->lock);
			nvk_free_gart_pages(dma_dev, new_pages, new_dma, new_page_count);
			drm_gem_object_put(obj);
			return -ENOMEM;
		}

		unmap_mapping_range(dev->anon_inode->i_mapping,
				    drm_vma_node_offset_addr(&obj->vma_node),
				    size, 1);

		for (p = 0; p < new_page_count; p++) {
			void *dst = kmap_local_page(new_pages[p]);
			memcpy_fromio(dst, bar1_va + ((u64)p << PAGE_SHIFT), PAGE_SIZE);
			kunmap_local(dst);
		}
		iounmap(bar1_va);

		old_vram = bo->vram;
		old_bar1_cookie = bo->bar1_cookie;
		old_bar1_mapped = bo->bar1_mapped;

		memset(&bo->vram, 0, sizeof(bo->vram));
		bo->bar1_phys = 0;
		bo->bar1_cookie = 0;
		bo->bar1_mapped = false;
		bo->is_vram = false;
		bo->pages = new_pages;
		bo->dma_addrs = new_dma;
		bo->page_count = new_page_count;
		bo->domain = (bo->domain & ~(NOUVEAU_GEM_DOMAIN_VRAM | NOUVEAU_GEM_DOMAIN_GART)) |
			     NOUVEAU_GEM_DOMAIN_GART;

		if (fpriv->vm_init && fpriv->hw_vas_id) {
			list_for_each_entry(vma, &fpriv->vmas, link) {
				if (vma->obj == obj) {
					u64 start_pg = vma->bo_offset >> PAGE_SHIFT;
					u64 pg_cnt = vma->range >> PAGE_SHIFT;
					int mrc = nv_rs_nvk_vas_map_sys(
						ndev->gpu_id, fpriv->hw_vas_id,
						vma->addr,
						(const u64 *)&bo->dma_addrs[start_pg],
						pg_cnt, (u8)vma->pte_kind);
					if (mrc && !ret)
						ret = mrc;
				}
			}
		}
		mutex_unlock(&bo->move_lock);
		mutex_unlock(&fpriv->lock);

		if (old_bar1_mapped && old_bar1_cookie)
			nv_rs_modeset_bar1_unmap(ndev->gpu_id, old_bar1_cookie);
		if (old_vram.token) {
			nv_rs_modeset_vram_free(ndev->gpu_id, old_vram.token);
			atomic64_sub(old_vram.size, &ndev->vram_used);
		}
		drm_gem_object_put(obj);
		return ret;
	}
}

static int nvk_ioctl_gem_place(struct drm_device *dev, void *data,
			       struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct drm_nouveau_gem_place *req = data;
	u32 i;

	if (req->flags != 0 || req->count > NOUVEAU_GEM_PLACE_MAX)
		return -EINVAL;

	for (i = 0; i < req->count; i++) {
		req->entries[i].result = nvk_place_one_bo(
			dev, fpriv, file, req->entries[i].handle,
			req->entries[i].domain);
	}
	return 0;
}

/* =========================================================================
 * drm_sched backend, async hardware completion fences, and syncobj helpers
 * ========================================================================= */

static const char *nvk_hw_fence_driver_name(struct dma_fence *fence)
{
	return "nvidia_rs_nvk";
}

static const char *nvk_hw_fence_timeline_name(struct dma_fence *fence)
{
	return "gpfifo";
}

static const struct dma_fence_ops nvk_hw_fence_ops = {
	.get_driver_name   = nvk_hw_fence_driver_name,
	.get_timeline_name = nvk_hw_fence_timeline_name,
};

static inline bool nvk_seq_reached(u32 done, u32 target)
{
	return (s32)(done - target) >= 0;
}

static void nvk_drain_signaled_fences(struct nv_rs_nvk_dev *ndev,
				      atomic64_t *counter, bool rearm_watchdog)
{
	LIST_HEAD(signaled);
	struct nvk_hw_fence *hf, *tmp;
	unsigned long flags;
	bool still_pending;

	spin_lock_irqsave(&ndev->fence_lock, flags);
	list_for_each_entry_safe(hf, tmp, &ndev->pending_fences, pending_link) {
		u32 done = nv_rs_nvk_chan_seq_read(ndev->gpu_id, hf->hw_chan_id);

		if (atomic_read(&hf->cancelled)) {
			list_move_tail(&hf->pending_link, &signaled);
		} else if (done != 0 && nvk_seq_reached(done, hf->hw_seq)) {
			list_move_tail(&hf->pending_link, &signaled);
		}
	}
	still_pending = !list_empty(&ndev->pending_fences);
	spin_unlock_irqrestore(&ndev->fence_lock, flags);

	list_for_each_entry_safe(hf, tmp, &signaled, pending_link) {
		list_del_init(&hf->pending_link);
		if (atomic_read(&hf->cancelled)) {
			dma_fence_set_error(&hf->base, -ECANCELED);
		} else if (counter) {
			atomic64_inc(counter);
		}
		dma_fence_signal(&hf->base);
		dma_fence_put(&hf->base);
	}

	if (still_pending && rearm_watchdog && ndev->poll_wq)
		mod_delayed_work(ndev->poll_wq, &ndev->watchdog_work,
				 msecs_to_jiffies(20));
}

static void nvk_nonstall_irq_cb(void *ctx, u32 engine_slots)
{
	struct nv_rs_nvk_dev *ndev = ctx;

	if (!ndev || !engine_slots)
		return;
	atomic64_inc(&ndev->irq_events);
	nvk_drain_signaled_fences(ndev, &ndev->irq_signals, false);
}

static void nvk_watchdog_work_fn(struct work_struct *work)
{
	struct nv_rs_nvk_dev *ndev = container_of(to_delayed_work(work),
						  struct nv_rs_nvk_dev,
						  watchdog_work);

	nvk_drain_signaled_fences(ndev, &ndev->watchdog_signals, true);
}

static void nvk_hw_fence_wait_work(struct work_struct *work)
{
	struct nvk_hw_fence *hf = container_of(work, struct nvk_hw_fence,
					       wait_work);
	u32 spins = 0;
	int rc = 0;

	for (;;) {
		if (atomic_read(&hf->cancelled)) {
			dma_fence_set_error(&hf->base, -ECANCELED);
			dma_fence_signal(&hf->base);
			break;
		}
		rc = nv_rs_nvk_chan_poll(hf->ndev->gpu_id, hf->hw_chan_id,
					 hf->hw_seq);
		if (rc > 0) {
			atomic64_inc(&hf->ndev->poll_signals);
			dma_fence_signal(&hf->base);
			break;
		}
		if (rc < 0) {
			dma_fence_set_error(&hf->base, rc);
			dma_fence_signal(&hf->base);
			break;
		}
		if (spins < 64) {
			udelay(2);
			spins++;
		} else {
			usleep_range(50, 150);
		}
	}

	dma_fence_put(&hf->base);
}

/* Split, trim, or delete any existing VMA overlapping [addr, addr + range). */
static void nvk_vma_insert(struct nv_rs_nvk_file *fpriv,
			   struct nv_rs_nvk_vma *vma)
{
	list_add_tail(&vma->link, &fpriv->vmas);
	nvk_vma_it_insert(vma, &fpriv->vma_tree);
	INIT_LIST_HEAD(&vma->shared_link);
	if (vma->obj && READ_ONCE(to_nvk_gem(vma->obj)->shared))
		list_add_tail(&vma->shared_link, &fpriv->shared_vmas);
}

/* Changes the extent of a VMA that is in the tree, which is keyed by it. */
static void nvk_vma_resize(struct nv_rs_nvk_file *fpriv,
			   struct nv_rs_nvk_vma *vma, u64 addr, u64 range)
{
	nvk_vma_it_remove(vma, &fpriv->vma_tree);
	vma->addr = addr;
	vma->range = range;
	nvk_vma_it_insert(vma, &fpriv->vma_tree);
}

/* Picks up BOs exported since the list was built, after they were mapped. */
static void nvk_refresh_shared_vmas(struct nv_rs_nvk_file *fpriv)
{
	int gen = atomic_read_acquire(&fpriv->ndev->shared_gen);
	struct nv_rs_nvk_vma *vma;

	lockdep_assert_held(&fpriv->lock);
	if (gen == fpriv->shared_gen)
		return;
	list_for_each_entry(vma, &fpriv->vmas, link) {
		if (vma->obj && list_empty(&vma->shared_link) &&
		    READ_ONCE(to_nvk_gem(vma->obj)->shared))
			list_add_tail(&vma->shared_link, &fpriv->shared_vmas);
	}
	fpriv->shared_gen = gen;
}

static int nvk_vma_punch_hole(struct nv_rs_nvk_file *fpriv, u64 addr, u64 range)
{
	struct nv_rs_nvk_vma *vma;
	u64 end = addr + range;

	/* Each pass leaves the VMA it found outside [addr, end). */
	while ((vma = nvk_vma_it_iter_first(&fpriv->vma_tree, addr, end - 1))) {
		u64 v_start = vma->addr;
		u64 v_end = vma->addr + vma->range;

		if (addr <= v_start && end >= v_end) {
			/* Fully covered: drop VMA */
			nvk_vma_it_remove(vma, &fpriv->vma_tree);
			list_del(&vma->link);
			list_del(&vma->shared_link);
			if (vma->obj)
				drm_gem_object_put(vma->obj);
			kfree(vma);
		} else if (addr > v_start && end < v_end) {
			/* Punch middle hole: split into left + right VMAs */
			struct nv_rs_nvk_vma *right = kzalloc(sizeof(*right), GFP_KERNEL);

			if (!right)
				return -ENOMEM;
			right->addr = end;
			right->range = v_end - end;
			right->bo_offset = vma->obj ?
				(vma->bo_offset + (end - v_start)) : 0;
			right->obj = vma->obj;
			if (right->obj)
				drm_gem_object_get(right->obj);
			right->pte_kind = vma->pte_kind;
			nvk_vma_resize(fpriv, vma, v_start, addr - v_start);
			nvk_vma_insert(fpriv, right);
		} else if (addr <= v_start) {
			/* Trim left portion */
			if (vma->obj)
				vma->bo_offset += end - v_start;
			nvk_vma_resize(fpriv, vma, end, v_end - end);
		} else {
			/* Trim right portion */
			nvk_vma_resize(fpriv, vma, v_start, addr - v_start);
		}
	}
	return 0;
}

static struct nvk_pending_bind *
nvk_pending_bind_alloc(const struct drm_nouveau_vm_bind_op *ops, u32 count)
{
	struct nvk_pending_bind *pb;
	u32 i;

	pb = kvzalloc(struct_size(pb, va, count), GFP_KERNEL);
	if (!pb)
		return NULL;
	pb->count = count;
	for (i = 0; i < count; i++) {
		pb->va[i].addr = ops[i].addr;
		pb->va[i].range = ops[i].range;
	}
	return pb;
}

/* Caller holds fpriv->lock, or is the last user of fpriv. */
static void nvk_pending_binds_prune(struct nv_rs_nvk_file *fpriv, bool all)
{
	struct nvk_pending_bind *pb, *tmp;

	list_for_each_entry_safe(pb, tmp, &fpriv->pending_binds, link) {
		if (!all && !dma_fence_is_signaled(pb->finished))
			break; /* one FIFO entity: later binds finish later */
		list_del(&pb->link);
		dma_fence_put(pb->finished);
		kvfree(pb);
	}
}

static bool nvk_pending_bind_overlaps(const struct nvk_pending_bind *pb,
				      const struct drm_nouveau_vm_bind_op *ops,
				      u32 op_count)
{
	u32 i, j;

	for (i = 0; i < op_count; i++) {
		for (j = 0; j < pb->count; j++) {
			u64 a = ops[i].addr, b = pb->va[j].addr;

			/* Written as differences so a wrapping addr + range cannot hide overlap. */
			if (a >= b ? a - b < pb->va[j].range :
				     b - a < ops[i].range)
				return true;
		}
	}
	return false;
}

/*
 * Fence of the newest queued async bind that a synchronous bind must follow, or
 * NULL. Binds of disjoint ranges commute, so a bind of fresh VA need not wait
 * for a queued bind that is itself waiting on GPU work.
 */
static struct dma_fence *
nvk_pending_bind_conflict(struct nv_rs_nvk_file *fpriv,
			  const struct drm_nouveau_vm_bind_op *ops, u32 op_count)
{
	struct nvk_pending_bind *pb;

	lockdep_assert_held(&fpriv->lock);
	nvk_pending_binds_prune(fpriv, false);
	list_for_each_entry_reverse(pb, &fpriv->pending_binds, link) {
		if (nvk_pending_bind_overlaps(pb, ops, op_count))
			return dma_fence_get(pb->finished);
	}
	return NULL;
}

static void nvk_sparse_regions_free(struct nv_rs_nvk_file *fpriv)
{
	struct nvk_sparse_region *reg;

	while ((reg = nvk_sparse_it_iter_first(&fpriv->sparse_regions, 0, U64_MAX))) {
		nvk_sparse_it_remove(reg, &fpriv->sparse_regions);
		kfree(reg);
	}
}

static int nvk_sparse_region_create(struct nv_rs_nvk_file *fpriv, u64 addr,
				    u64 range)
{
	struct nvk_sparse_region *reg;
	int ret;

	if (nvk_sparse_it_iter_first(&fpriv->sparse_regions, addr, addr + range - 1) ||
	    nvk_vma_it_iter_first(&fpriv->vma_tree, addr, addr + range - 1))
		return -EEXIST;
	reg = kzalloc(sizeof(*reg), GFP_KERNEL);
	if (!reg)
		return -ENOMEM;
	ret = nv_rs_nvk_vas_map_sparse(fpriv->ndev->gpu_id, fpriv->hw_vas_id,
				       addr, range);
	if (ret) {
		kfree(reg);
		return ret;
	}
	reg->addr = addr;
	reg->range = range;
	nvk_sparse_it_insert(reg, &fpriv->sparse_regions);
	return 0;
}

static int nvk_sparse_region_destroy(struct nv_rs_nvk_file *fpriv, u64 addr,
				     u64 range)
{
	struct nvk_sparse_region *reg;
	int ret;

	reg = nvk_sparse_it_iter_first(&fpriv->sparse_regions, addr, addr + range - 1);
	if (!reg || reg->addr != addr || reg->range != range)
		return -ENOENT;
	ret = nv_rs_nvk_vas_unmap_sparse ?
		nv_rs_nvk_vas_unmap_sparse(fpriv->ndev->gpu_id,
					   fpriv->hw_vas_id, addr, range) :
		nv_rs_nvk_vas_unmap(fpriv->ndev->gpu_id, fpriv->hw_vas_id,
				    addr, range, 0);
	if (ret)
		return ret;
	nvk_sparse_it_remove(reg, &fpriv->sparse_regions);
	kfree(reg);
	return 0;
}

/* Clears PTEs, restoring sparse entries where the range lies in a sparse region. */
static int nvk_hw_unmap(struct nv_rs_nvk_file *fpriv, u64 addr, u64 range)
{
	u64 end = addr + range;

	while (addr < end) {
		struct nvk_sparse_region *reg =
			nvk_sparse_it_iter_first(&fpriv->sparse_regions, addr, end - 1);
		bool sparse = reg && reg->addr <= addr;
		u64 stop = end;
		int ret;

		if (reg)
			stop = min(end, sparse ? reg->addr + reg->range : reg->addr);
		ret = nv_rs_nvk_vas_unmap(fpriv->ndev->gpu_id, fpriv->hw_vas_id,
					  addr, stop - addr, sparse);
		if (ret)
			return ret;
		addr = stop;
	}
	return 0;
}

static int nvk_exec_vm_bind_ops(struct nv_rs_nvk_file *fpriv,
				const struct drm_nouveau_vm_bind_op *ops,
				struct drm_gem_object **objs, u32 op_count)
{
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	u32 i;
	int ret = 0;

	mutex_lock(&fpriv->lock);
	if (!fpriv->vm_init || !fpriv->hw_vas_id) {
		mutex_unlock(&fpriv->lock);
		return -EINVAL;
	}

	for (i = 0; i < op_count; i++) {
		const struct drm_nouveau_vm_bind_op *op = &ops[i];
		bool is_sparse = !!(op->flags & DRM_NOUVEAU_VM_BIND_SPARSE);
		u8 pte_kind = (u8)(op->flags & 0xff);

		if (!op->range || op->addr + op->range < op->addr) {
			ret = -EINVAL;
			break;
		}

		if (op->op == DRM_NOUVEAU_VM_BIND_OP_MAP) {
			struct nv_rs_nvk_vma *vma;
			struct drm_gem_object *obj = objs ? objs[i] : NULL;

			if (is_sparse && op->handle == 0) {
				ret = nvk_sparse_region_create(fpriv, op->addr,
							       op->range);
				if (ret)
					break;
				continue;
			} else {
				struct nv_rs_nvk_gem *bo;
				u64 start_pg, pg_cnt;

				if (!obj) {
					ret = -ENOENT;
					break;
				}
				bo = to_nvk_gem(obj);
				if (op->bo_offset + op->range > obj->size) {
					ret = -EINVAL;
					break;
				}
				if (bo->is_vram) {
					ret = nv_rs_nvk_vas_map_vram(
						ndev->gpu_id, fpriv->hw_vas_id,
						op->addr,
						bo->vram.vram_offset + op->bo_offset,
						op->range, pte_kind);
				} else {
					start_pg = op->bo_offset >> PAGE_SHIFT;
					pg_cnt = op->range >> PAGE_SHIFT;
					if (!bo->dma_addrs ||
					    start_pg + pg_cnt > bo->page_count) {
						ret = -EINVAL;
						break;
					}
					ret = nv_rs_nvk_vas_map_sys(
						ndev->gpu_id, fpriv->hw_vas_id,
						op->addr,
						(const u64 *)&bo->dma_addrs[start_pg],
						pg_cnt, pte_kind);
				}
				if (ret)
					break;
			}

			ret = nvk_vma_punch_hole(fpriv, op->addr, op->range);
			if (ret)
				break;
			vma = kzalloc(sizeof(*vma), GFP_KERNEL);
			if (!vma) {
				ret = -ENOMEM;
				break;
			}
			vma->addr = op->addr;
			vma->range = op->range;
			vma->bo_offset = op->bo_offset;
			vma->obj = obj; /* transfers ref from objs[i] */
			if (objs)
				objs[i] = NULL;
			vma->pte_kind = pte_kind;
			nvk_vma_insert(fpriv, vma);
		} else if (op->op == DRM_NOUVEAU_VM_BIND_OP_UNMAP) {
			ret = is_sparse ?
				nvk_sparse_region_destroy(fpriv, op->addr, op->range) :
				nvk_hw_unmap(fpriv, op->addr, op->range);
			if (ret)
				break;
			ret = nvk_vma_punch_hole(fpriv, op->addr, op->range);
			if (ret)
				break;
		} else {
			ret = -EINVAL;
			break;
		}
	}
	mutex_unlock(&fpriv->lock);
	return ret;
}

static struct dma_fence *nvk_sched_run_job(struct drm_sched_job *sjob)
{
	struct nvk_sched_job *job = container_of(sjob, struct nvk_sched_job,
						 base);
	struct nv_rs_nvk_dev *ndev = job->ndev;
	struct nvk_hw_fence *hf;
	u32 seq = 0;
	int ret;

	if (job->is_bind) {
		ret = nvk_exec_vm_bind_ops(job->fpriv, job->bind_ops,
					   job->bind_objs, job->bind_op_count);
		if (ret)
			return ERR_PTR(ret);
		return dma_fence_get_stub();
	}

	if (nvk_chan_is_poisoned(ndev, job->hw_chan_id))
		return ERR_PTR(-ECANCELED);

	hf = kzalloc(sizeof(*hf), GFP_KERNEL);
	if (!hf)
		return ERR_PTR(-ENOMEM);

	{
		u64 retry_deadline = ktime_get_ns() +
			(u64)max_t(u32, job_timeout_ms, 100U) * 1000000ULL;

		for (;;) {
			if (nvk_chan_is_poisoned(ndev, job->hw_chan_id)) {
				ret = -ECANCELED;
				break;
			}
			ret = nv_rs_nvk_chan_exec(ndev->gpu_id, job->hw_chan_id,
						  job->pushes, job->push_count, &seq);
			if (ret != -EAGAIN)
				break;
			if (ktime_get_ns() >= retry_deadline) {
				pr_err("nvidia_rs_nvk: async EXEC hw_chan=%u ring full for %ums\n",
				       job->hw_chan_id, job_timeout_ms);
				ret = -ETIMEDOUT;
				break;
			}
			usleep_range(50, 200);
		}
	}
	if (ret) {
		if (ret != -ECANCELED)
			pr_err("nvidia_rs_nvk: async EXEC hw_chan=%u pushes=%u failed: %d\n",
			       job->hw_chan_id, job->push_count, ret);
		kfree(hf);
		return ERR_PTR(ret);
	}

	spin_lock_init(&hf->lock);
	dma_fence_init(&hf->base, &nvk_hw_fence_ops, &hf->lock, ndev->fence_ctx,
		       atomic64_inc_return(&ndev->fence_seqno));
	INIT_WORK(&hf->wait_work, nvk_hw_fence_wait_work);
	INIT_LIST_HEAD(&hf->pending_link);
	hf->ndev = ndev;
	hf->hw_chan_id = job->hw_chan_id;
	hf->hw_seq = seq;
	hf->deadline_ns = ktime_get_ns() +
			  (u64)max_t(u32, job_timeout_ms, 100U) * 1000000ULL;
	atomic_set(&hf->cancelled, 0);

	/* 1 ref returned to drm_sched, 1 ref owned by job. */
	dma_fence_get(&hf->base);
	job->hw_fence = hf;

	if (irq_driven_fences && ndev->irq_registered) {
		unsigned long flags;
		u32 done;
		bool completed = false;

		spin_lock_irqsave(&ndev->fence_lock, flags);
		done = nv_rs_nvk_chan_seq_read(ndev->gpu_id, hf->hw_chan_id);
		if (done != 0 && nvk_seq_reached(done, hf->hw_seq)) {
			completed = true;
		} else {
			dma_fence_get(&hf->base); /* pending_fences ref */
			list_add_tail(&hf->pending_link, &ndev->pending_fences);
		}
		spin_unlock_irqrestore(&ndev->fence_lock, flags);

		if (completed) {
			atomic64_inc(&ndev->fast_signals);
			dma_fence_signal(&hf->base);
		} else if (ndev->poll_wq) {
			mod_delayed_work(ndev->poll_wq, &ndev->watchdog_work,
					 msecs_to_jiffies(20));
		}
	} else {
		dma_fence_get(&hf->base); /* poll worker ref */
		queue_work(ndev->poll_wq, &hf->wait_work);
	}

	NVK_LOG("SCHED_RUN hw_chan=%u pushes=%u seq=%u irq=%d\n",
		job->hw_chan_id, job->push_count, seq,
		(int)(irq_driven_fences && ndev->irq_registered));
	return &hf->base;
}

static void nvk_detach_and_signal_fence(struct nvk_hw_fence *hf, int err)
{
	struct nv_rs_nvk_dev *ndev = hf->ndev;
	unsigned long flags;
	bool had_pending = false;

	atomic_set(&hf->cancelled, 1);
	spin_lock_irqsave(&ndev->fence_lock, flags);
	if (!list_empty(&hf->pending_link)) {
		list_del_init(&hf->pending_link);
		had_pending = true;
	}
	spin_unlock_irqrestore(&ndev->fence_lock, flags);

	dma_fence_set_error(&hf->base, err);
	dma_fence_signal(&hf->base);
	if (had_pending)
		dma_fence_put(&hf->base);
}

static void nvk_cancel_chan_fences(struct nv_rs_nvk_dev *ndev, u32 hw_chan_id,
				   int err)
{
	LIST_HEAD(killed);
	struct nvk_hw_fence *hf, *tmp;
	unsigned long flags;

	spin_lock_irqsave(&ndev->fence_lock, flags);
	list_for_each_entry_safe(hf, tmp, &ndev->pending_fences, pending_link) {
		if (hf->hw_chan_id == hw_chan_id) {
			atomic_set(&hf->cancelled, 1);
			list_move_tail(&hf->pending_link, &killed);
		}
	}
	spin_unlock_irqrestore(&ndev->fence_lock, flags);

	list_for_each_entry_safe(hf, tmp, &killed, pending_link) {
		list_del_init(&hf->pending_link);
		dma_fence_set_error(&hf->base, err);
		dma_fence_signal(&hf->base);
		dma_fence_put(&hf->base);
	}
}

static enum drm_gpu_sched_stat nvk_sched_timedout_job(struct drm_sched_job *sjob)
{
	struct nvk_sched_job *job = container_of(sjob, struct nvk_sched_job,
						 base);
	struct nv_rs_nvk_dev *ndev = job->ndev;

	if (job->is_bind) {
		pr_err("nvidia_rs_nvk: drm_sched VM_BIND timeout\n");
		return DRM_GPU_SCHED_STAT_NO_HANG;
	}

	pr_err("nvidia_rs_nvk: GPU hang detected hw_chan=%u seq=%u done=%u gp_get=%u — preempting & banning channel\n",
	       job->hw_chan_id,
	       job->hw_fence ? job->hw_fence->hw_seq : 0,
	       nv_rs_nvk_chan_seq_read(ndev->gpu_id, job->hw_chan_id),
	       nv_rs_nvk_chan_gp_get(ndev->gpu_id, job->hw_chan_id));

	drm_sched_stop(&ndev->exec_sched, NULL);

	nvk_chan_mark_poisoned(ndev, job->hw_chan_id);
	nv_rs_nvk_chan_recover(ndev->gpu_id, job->hw_chan_id);
	atomic64_inc(&ndev->hang_recoveries);

	if (job->hw_fence)
		nvk_detach_and_signal_fence(job->hw_fence, -ETIMEDOUT);
	nvk_cancel_chan_fences(ndev, job->hw_chan_id, -ECANCELED);

	drm_sched_start(&ndev->exec_sched, 0);
	return DRM_GPU_SCHED_STAT_RESET;
}

static void nvk_sched_cancel_job(struct drm_sched_job *sjob)
{
	struct nvk_sched_job *job = container_of(sjob, struct nvk_sched_job,
						 base);

	if (job->hw_fence)
		nvk_detach_and_signal_fence(job->hw_fence, -ECANCELED);
}

static void nvk_sched_free_job(struct drm_sched_job *sjob)
{
	struct nvk_sched_job *job = container_of(sjob, struct nvk_sched_job,
						 base);
	u32 i;

	drm_sched_job_cleanup(&job->base);
	if (job->hw_fence)
		dma_fence_put(&job->hw_fence->base);
	kvfree(job->pushes);
	if (job->bind_objs) {
		for (i = 0; i < job->bind_op_count; i++) {
			if (job->bind_objs[i])
				drm_gem_object_put(job->bind_objs[i]);
		}
		kvfree(job->bind_objs);
	}
	kvfree(job->bind_ops);
	kfree(job);
}

static const struct drm_sched_backend_ops nvk_sched_ops = {
	.run_job      = nvk_sched_run_job,
	.timedout_job = nvk_sched_timedout_job,
	.free_job     = nvk_sched_free_job,
	.cancel_job   = nvk_sched_cancel_job,
};

struct nvk_sig_prep {
	u32 count;
	struct drm_nouveau_sync *raw;
	struct drm_syncobj **syncobjs;
	struct dma_fence_chain **chains;
};

static void nvk_sig_prep_fini(struct nvk_sig_prep *sp)
{
	u32 i;

	if (sp->syncobjs) {
		for (i = 0; i < sp->count; i++) {
			if (sp->syncobjs[i])
				drm_syncobj_put(sp->syncobjs[i]);
		}
		kvfree(sp->syncobjs);
	}
	if (sp->chains) {
		for (i = 0; i < sp->count; i++) {
			if (sp->chains[i])
				dma_fence_chain_free(sp->chains[i]);
		}
		kvfree(sp->chains);
	}
	kvfree(sp->raw);
	memset(sp, 0, sizeof(*sp));
}

static int nvk_sig_prep_init(struct nvk_sig_prep *sp, struct drm_file *file,
			     u64 sig_ptr, u32 sig_count)
{
	u32 i;

	memset(sp, 0, sizeof(*sp));
	if (sig_count == 0)
		return 0;
	if (sig_count > NVK_MAX_SYNCOBJS)
		return -EINVAL;

	sp->count = sig_count;
	sp->raw = kvcalloc(sig_count, sizeof(*sp->raw), GFP_KERNEL);
	sp->syncobjs = kvcalloc(sig_count, sizeof(*sp->syncobjs), GFP_KERNEL);
	sp->chains = kvcalloc(sig_count, sizeof(*sp->chains), GFP_KERNEL);
	if (!sp->raw || !sp->syncobjs || !sp->chains) {
		nvk_sig_prep_fini(sp);
		return -ENOMEM;
	}
	if (copy_from_user(sp->raw, u64_to_user_ptr(sig_ptr),
			   sig_count * sizeof(*sp->raw))) {
		nvk_sig_prep_fini(sp);
		return -EFAULT;
	}

	for (i = 0; i < sig_count; i++) {
		u32 type = sp->raw[i].flags & DRM_NOUVEAU_SYNC_TYPE_MASK;

		sp->syncobjs[i] = drm_syncobj_find(file, sp->raw[i].handle);
		if (!sp->syncobjs[i]) {
			nvk_sig_prep_fini(sp);
			return -ENOENT;
		}
		if (type == DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ &&
		    sp->raw[i].timeline_value != 0) {
			sp->chains[i] = dma_fence_chain_alloc();
			if (!sp->chains[i]) {
				nvk_sig_prep_fini(sp);
				return -ENOMEM;
			}
		}
	}
	return 0;
}

static void nvk_sig_prep_attach(struct nvk_sig_prep *sp,
				struct dma_fence *fence)
{
	u32 i;

	for (i = 0; i < sp->count; i++) {
		if (sp->chains[i]) {
			drm_syncobj_add_point(sp->syncobjs[i], sp->chains[i],
					      fence,
					      sp->raw[i].timeline_value);
			sp->chains[i] = NULL; /* ownership transferred */
		} else {
			drm_syncobj_replace_fence(sp->syncobjs[i], fence);
		}
	}
}

static int nvk_job_add_waits(struct drm_sched_job *sjob, struct drm_file *file,
			     u64 wait_ptr, u32 wait_count)
{
	struct drm_nouveau_sync *waits;
	u32 i;
	int ret = 0;

	if (wait_count == 0)
		return 0;
	if (wait_count > NVK_MAX_SYNCOBJS)
		return -EINVAL;

	waits = kvcalloc(wait_count, sizeof(*waits), GFP_KERNEL);
	if (!waits)
		return -ENOMEM;

	if (copy_from_user(waits, u64_to_user_ptr(wait_ptr),
			   wait_count * sizeof(*waits))) {
		kvfree(waits);
		return -EFAULT;
	}

	for (i = 0; i < wait_count; i++) {
		struct dma_fence *fence = NULL;
		u32 type = waits[i].flags & DRM_NOUVEAU_SYNC_TYPE_MASK;
		u64 point = (type == DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ) ?
			    waits[i].timeline_value : 0;

		ret = drm_syncobj_find_fence(file, waits[i].handle, point, 0,
					     &fence);
		if (ret == -ENOENT) {
			ret = 0;
			continue;
		}
		if (ret)
			break;
		if (fence) {
			ret = drm_sched_job_add_dependency(sjob, fence);
			if (ret) {
				dma_fence_put(fence);
				break;
			}
		}
	}

	kvfree(waits);
	return ret;
}

static int nvk_wait_syncobjs(struct drm_file *file, u64 wait_ptr, u32 wait_count)
{
	struct drm_nouveau_sync *waits;
	u32 i;
	int ret = 0;

	if (wait_count == 0)
		return 0;
	if (wait_count > NVK_MAX_SYNCOBJS)
		return -EINVAL;

	waits = kvcalloc(wait_count, sizeof(*waits), GFP_KERNEL);
	if (!waits)
		return -ENOMEM;

	if (copy_from_user(waits, u64_to_user_ptr(wait_ptr),
			   wait_count * sizeof(*waits))) {
		kvfree(waits);
		return -EFAULT;
	}

	for (i = 0; i < wait_count; i++) {
		struct dma_fence *fence = NULL;
		u32 type = waits[i].flags & DRM_NOUVEAU_SYNC_TYPE_MASK;
		u64 point = (type == DRM_NOUVEAU_SYNC_TIMELINE_SYNCOBJ) ?
			    waits[i].timeline_value : 0;

		ret = drm_syncobj_find_fence(file, waits[i].handle, point,
					     0, &fence);
		if (ret == 0 && fence) {
			long wrc = dma_fence_wait_timeout(
				fence, true,
				msecs_to_jiffies(max_t(u32, job_timeout_ms, 100U)));
			dma_fence_put(fence);
			if (wrc <= 0) {
				ret = (wrc == 0) ? -ETIMEDOUT : (int)wrc;
				break;
			}
		} else if (ret == -ENOENT) {
			ret = 0;
		} else if (ret) {
			break;
		}
	}

	kvfree(waits);
	return ret;
}

static int nvk_ioctl_vm_bind(struct drm_device *dev, void *data,
			     struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct drm_nouveau_vm_bind *req = data;
	struct drm_nouveau_vm_bind_op *ops = NULL;
	struct drm_gem_object **objs = NULL;
	bool run_async = !!(req->flags & DRM_NOUVEAU_VM_BIND_RUN_ASYNC);
	u32 i;
	int ret = 0;

	if (!fpriv->vm_init || !fpriv->hw_vas_id)
		return -EINVAL;
	if (req->op_count > NVK_MAX_VM_BIND_OPS)
		return -EINVAL;

	if (req->op_count > 0) {
		ops = kvcalloc(req->op_count, sizeof(*ops), GFP_KERNEL);
		objs = kvcalloc(req->op_count, sizeof(*objs), GFP_KERNEL);
		if (!ops || !objs) {
			kvfree(ops);
			kvfree(objs);
			return -ENOMEM;
		}
		if (copy_from_user(ops, u64_to_user_ptr(req->op_ptr),
				   req->op_count * sizeof(*ops))) {
			kvfree(ops);
			kvfree(objs);
			return -EFAULT;
		}
		/* Pre-resolve GEM handles during ioctl so async jobs cannot race GEM_CLOSE. */
		for (i = 0; i < req->op_count; i++) {
			bool is_sparse = !!(ops[i].flags & DRM_NOUVEAU_VM_BIND_SPARSE);

			if (ops[i].op == DRM_NOUVEAU_VM_BIND_OP_MAP &&
			    !(is_sparse && ops[i].handle == 0)) {
				objs[i] = drm_gem_object_lookup(file, ops[i].handle);
				if (!objs[i]) {
					ret = -ENOENT;
					goto err_put_objs;
				}
			}
		}
	}

	if (run_async && fpriv->bind_entity_ready) {
		struct nvk_sched_job *job;
		struct nvk_pending_bind *pb;
		struct nvk_sig_prep sigs;
		struct dma_fence *finished;

		pb = nvk_pending_bind_alloc(ops, req->op_count);
		if (!pb) {
			ret = -ENOMEM;
			goto err_put_objs;
		}
		job = kzalloc(sizeof(*job), GFP_KERNEL);
		if (!job) {
			kvfree(pb);
			ret = -ENOMEM;
			goto err_put_objs;
		}
		job->is_bind = true;
		job->ndev = ndev;
		job->fpriv = fpriv;
		job->bind_ops = ops;
		job->bind_objs = objs;
		job->bind_op_count = req->op_count;

		ret = nvk_sig_prep_init(&sigs, file, req->sig_ptr, req->sig_count);
		if (ret) {
			kfree(job);
			kvfree(pb);
			goto err_put_objs;
		}

		ret = drm_sched_job_init(&job->base, &fpriv->bind_entity, 1,
					 fpriv, file->client_id);
		if (ret) {
			nvk_sig_prep_fini(&sigs);
			kfree(job);
			kvfree(pb);
			goto err_put_objs;
		}

		ret = nvk_job_add_waits(&job->base, file, req->wait_ptr,
					req->wait_count);
		if (ret) {
			drm_sched_job_cleanup(&job->base);
			nvk_sig_prep_fini(&sigs);
			kfree(job);
			kvfree(pb);
			goto err_put_objs;
		}

		/* Ownership of ops/objs transfers to job once armed & pushed. */
		ops = NULL;
		objs = NULL;

		drm_sched_job_arm(&job->base);
		finished = dma_fence_get(&job->base.s_fence->finished);
		nvk_sig_prep_attach(&sigs, finished);
		nvk_sig_prep_fini(&sigs);

		mutex_lock(&fpriv->lock);
		dma_fence_put(fpriv->last_bind_fence);
		fpriv->last_bind_fence = finished; /* transfers ref */
		nvk_pending_binds_prune(fpriv, false);
		pb->finished = dma_fence_get(finished);
		list_add_tail(&pb->link, &fpriv->pending_binds);
		drm_sched_entity_push_job(&job->base);
		mutex_unlock(&fpriv->lock);

		NVK_LOG("VM_BIND_ASYNC ops=%u waits=%u sigs=%u\n",
			req->op_count, req->wait_count, req->sig_count);
		return 0;
	}

	/* Synchronous VM_BIND: follow prior async binds of the same VA to preserve VM order. */
	{
		struct dma_fence *prev = NULL;
		struct nvk_sig_prep sigs;

		mutex_lock(&fpriv->lock);
		prev = nvk_pending_bind_conflict(fpriv, ops, req->op_count);
		mutex_unlock(&fpriv->lock);
		if (prev) {
			dma_fence_wait(prev, false);
			dma_fence_put(prev);
		}

		ret = nvk_wait_syncobjs(file, req->wait_ptr, req->wait_count);
		if (ret)
			goto err_put_objs;

		ret = nvk_sig_prep_init(&sigs, file, req->sig_ptr, req->sig_count);
		if (ret)
			goto err_put_objs;

		ret = nvk_exec_vm_bind_ops(fpriv, ops, objs, req->op_count);
		if (ret == 0)
			nvk_sig_prep_attach(&sigs, dma_fence_get_stub());
		nvk_sig_prep_fini(&sigs);
	}

	NVK_LOG("VM_BIND_SYNC ops=%u flags=0x%x rc=%d\n",
		req->op_count, req->flags, ret);

err_put_objs:
	if (objs) {
		for (i = 0; i < req->op_count; i++) {
			if (objs[i])
				drm_gem_object_put(objs[i]);
		}
		kvfree(objs);
	}
	kvfree(ops);
	return ret;
}

static int nvk_ioctl_channel_alloc(struct drm_device *dev, void *data,
				   struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct drm_gpu_scheduler *sched = &ndev->exec_sched;
	struct drm_nouveau_channel_alloc *req = data;
	struct nv_rs_nvk_chan *ch;
	int id, ret;

	ch = kzalloc(sizeof(*ch), GFP_KERNEL);
	if (!ch)
		return -ENOMEM;

	ch->engine_mask = req->tt_ctxdma_handle;
	if (ndev->exec_sched_ready) {
		ret = drm_sched_entity_init(&ch->exec_entity,
					    DRM_SCHED_PRIORITY_NORMAL,
					    &sched, 1, NULL);
		if (ret) {
			kfree(ch);
			return ret;
		}
		ch->exec_entity_ready = true;
	}

	mutex_lock(&fpriv->lock);
	id = idr_alloc(&fpriv->chans, ch, 1, 256, GFP_KERNEL);
	mutex_unlock(&fpriv->lock);
	if (id < 0) {
		if (ch->exec_entity_ready)
			drm_sched_entity_destroy(&ch->exec_entity);
		kfree(ch);
		return id;
	}

	ch->id = id;
	req->channel = id;
	req->fb_ctxdma_handle = 0;
	req->tt_ctxdma_handle = 0;
	req->pushbuf_domains = NOUVEAU_GEM_DOMAIN_VRAM | NOUVEAU_GEM_DOMAIN_GART;
	req->notifier_handle = 0;
	req->nr_subchan = 0;

	NVK_LOG("CHANNEL_ALLOC engine_mask=0x%x -> chan=%d (drm_sched entity)\n",
		ch->engine_mask, id);
	return 0;
}

static int nvk_ioctl_channel_free(struct drm_device *dev, void *data,
				  struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct drm_nouveau_channel_free *req = data;
	struct nv_rs_nvk_chan *ch;
	struct dma_fence *fence = NULL;

	mutex_lock(&fpriv->lock);
	ch = idr_remove(&fpriv->chans, req->channel);
	if (ch) {
		fence = ch->last_fence;
		ch->last_fence = NULL;
	}
	mutex_unlock(&fpriv->lock);
	if (!ch)
		return -ENOENT;

	NVK_LOG("CHANNEL_FREE chan=%d hw_chan=%u\n", req->channel, ch->hw_chan_id);
	nvk_drain_and_destroy_chan(ndev, ch, fence);
	kfree(ch);
	return 0;
}

static void nvk_init_zcull_info(struct nv_rs_nvk_dev *ndev)
{
	u32 raw[12];
	int ret;

	memset(raw, 0, sizeof(raw));
	ret = nv_rs_nvk_get_zcull_info(ndev->gpu_id, raw);
	if (ret == 0 && raw[0] != 0 && raw[3] != 0) {
		ndev->zcull.width_align_pixels = raw[0];
		ndev->zcull.height_align_pixels = raw[1];
		ndev->zcull.pixel_squares_by_aliquots = raw[2];
		ndev->zcull.aliquot_total = raw[3];
		ndev->zcull.zcull_region_byte_multiplier = raw[4];
		ndev->zcull.zcull_region_header_size = raw[5];
		ndev->zcull.zcull_subregion_header_size = raw[6];
		ndev->zcull.subregion_count = raw[7];
		ndev->zcull.subregion_width_align_pixels = raw[8];
		ndev->zcull.subregion_height_align_pixels = raw[9];
		ndev->zcull.ctxsw_size = raw[10];
		ndev->zcull.ctxsw_align = raw[11] ? raw[11] : 4096;
		ndev->zcull_live = true;
		return;
	}
	/* Fallback for GPUs without 0x2080_1206 support */
	memset(&ndev->zcull, 0, sizeof(ndev->zcull));
	ndev->zcull.width_align_pixels = 560;
	ndev->zcull.height_align_pixels = 32;
	ndev->zcull.pixel_squares_by_aliquots = 256;
	ndev->zcull.aliquot_total = 5120;
	ndev->zcull.zcull_region_byte_multiplier = 256;
	ndev->zcull.zcull_region_header_size = 32;
	ndev->zcull.zcull_subregion_header_size = 32;
	ndev->zcull.subregion_count = 16;
	ndev->zcull.subregion_width_align_pixels = 32;
	ndev->zcull.subregion_height_align_pixels = 64;
	ndev->zcull.ctxsw_size = 986112;
	ndev->zcull.ctxsw_align = 4096;
	ndev->zcull_live = false;
}

static int nvk_ioctl_get_zcull_info(struct drm_device *dev, void *data,
				    struct drm_file *file)
{
	struct nv_rs_nvk_dev *ndev = dev->dev_private;
	struct drm_nouveau_get_zcull_info *zc = data;

	*zc = ndev->zcull;
	return 0;
}

static int nvk_ensure_hw_chan(struct nv_rs_nvk_file *fpriv,
			      struct nv_rs_nvk_chan *ch)
{
	int ret;

	if (ch->hw_chan_id)
		return 0;
	if (!fpriv->hw_vas_id)
		return -EINVAL;
	ret = nv_rs_nvk_chan_create(fpriv->ndev->gpu_id, fpriv->hw_vas_id,
				    ch->engine_mask, &ch->hw_chan_id);
	if (ret) {
		pr_err("nvidia_rs_nvk: hw_chan_create(chan=%d mask=0x%x) failed: %d\n",
		       ch->id, ch->engine_mask, ret);
		return ret;
	}
	nvk_chan_clear_poisoned(fpriv->ndev, ch->hw_chan_id);
	NVK_LOG("HW_CHAN_CREATED chan=%d -> hw_chan=%u mask=0x%x\n",
		ch->id, ch->hw_chan_id, ch->engine_mask);
	return 0;
}

static int nvk_ioctl_exec(struct drm_device *dev, void *data,
			  struct drm_file *file)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	struct drm_nouveau_exec *req = data;
	struct drm_nouveau_exec_push *user_pushes = NULL;
	struct nv_rs_nvk_push *kpushes = NULL;
	struct nvk_sched_job *job = NULL;
	struct nvk_sig_prep sigs;
	struct nv_rs_nvk_chan *ch;
	struct nv_rs_nvk_vma *vma;
	struct dma_fence *finished;
	u32 hw_chan_id = 0, credits, i;
	int ret;

	memset(&sigs, 0, sizeof(sigs));
	if (req->push_count > 510)
		return -EINVAL;

	if (req->push_count > 0) {
		user_pushes = kvcalloc(req->push_count, sizeof(*user_pushes),
				       GFP_KERNEL);
		kpushes = kvcalloc(req->push_count, sizeof(*kpushes),
				   GFP_KERNEL);
		if (!user_pushes || !kpushes) {
			ret = -ENOMEM;
			goto out_free;
		}
		if (copy_from_user(user_pushes, u64_to_user_ptr(req->push_ptr),
				   req->push_count * sizeof(*user_pushes))) {
			ret = -EFAULT;
			goto out_free;
		}
		for (i = 0; i < req->push_count; i++) {
			kpushes[i].va = user_pushes[i].va;
			kpushes[i].va_len = user_pushes[i].va_len;
			kpushes[i].flags = user_pushes[i].flags;
		}
		kvfree(user_pushes);
		user_pushes = NULL;
	}

	ret = nvk_sig_prep_init(&sigs, file, req->sig_ptr, req->sig_count);
	if (ret)
		goto out_free;

	job = kzalloc(sizeof(*job), GFP_KERNEL);
	if (!job) {
		ret = -ENOMEM;
		goto out_free;
	}

	mutex_lock(&fpriv->lock);
	ch = idr_find(&fpriv->chans, req->channel);
	if (!ch || !ch->exec_entity_ready) {
		mutex_unlock(&fpriv->lock);
		ret = -ENOENT;
		goto out_free;
	}
	ret = nvk_ensure_hw_chan(fpriv, ch);
	if (ret) {
		mutex_unlock(&fpriv->lock);
		goto out_free;
	}
	hw_chan_id = ch->hw_chan_id;
	if (nvk_chan_is_poisoned(ndev, hw_chan_id)) {
		mutex_unlock(&fpriv->lock);
		ret = -ECANCELED;
		goto out_free;
	}

	job->is_bind = false;
	job->ndev = ndev;
	job->fpriv = fpriv;
	job->hw_chan_id = hw_chan_id;
	job->pushes = kpushes;
	job->push_count = req->push_count;

	/* Charge at least 4 credits per job against NVK_EXEC_CREDIT_LIMIT (2048):
	 *   - max concurrent jobs <= 512 < PB_SLOTS (736)
	 *   - max concurrent GPFIFO entries <= 2048 < GPFIFO_ENTRIES (4096) */
	credits = max_t(u32, req->push_count + 1, 4U);
	ret = drm_sched_job_init(&job->base, &ch->exec_entity, credits, fpriv,
				 file->client_id);
	if (ret) {
		mutex_unlock(&fpriv->lock);
		goto out_free;
	}

	ret = nvk_job_add_waits(&job->base, file, req->wait_ptr, req->wait_count);
	if (ret) {
		drm_sched_job_cleanup(&job->base);
		mutex_unlock(&fpriv->lock);
		goto out_free;
	}

	/* Honor implicit dma_resv producer fences on imported PRIME buffers. */
	nvk_refresh_shared_vmas(fpriv);
	list_for_each_entry(vma, &fpriv->shared_vmas, shared_link) {
		if (to_nvk_gem(vma->obj)->imported) {
			ret = drm_sched_job_add_implicit_dependencies(
				&job->base, vma->obj, false);
			if (ret) {
				drm_sched_job_cleanup(&job->base);
				mutex_unlock(&fpriv->lock);
				goto out_free;
			}
		}
	}

	/* Also depend on any pending async VM_BINDs on this file's VM. */
	if (fpriv->last_bind_fence && !dma_fence_is_signaled(fpriv->last_bind_fence)) {
		struct dma_fence *bf = dma_fence_get(fpriv->last_bind_fence);

		ret = drm_sched_job_add_dependency(&job->base, bf);
		if (ret) {
			dma_fence_put(bf);
			drm_sched_job_cleanup(&job->base);
			mutex_unlock(&fpriv->lock);
			goto out_free;
		}
	}

	/* Ownership of kpushes + job transfers to drm_sched once armed & pushed. */
	kpushes = NULL;
	drm_sched_job_arm(&job->base);
	finished = dma_fence_get(&job->base.s_fence->finished);
	nvk_sig_prep_attach(&sigs, finished);
	nvk_sig_prep_fini(&sigs);

	/* Attach completion fence to mapped shared/exported dma-bufs for implicit sync
	 * (Xwayland, Gamescope, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, GEM_CPU_PREP). */
	list_for_each_entry(vma, &fpriv->shared_vmas, shared_link) {
		struct dma_resv *resv = vma->obj->resv;

		dma_resv_lock(resv, NULL);
		if (dma_resv_reserve_fences(resv, 1) == 0)
			dma_resv_add_fence(resv, finished, DMA_RESV_USAGE_WRITE);
		dma_resv_unlock(resv);
	}

	dma_fence_put(ch->last_fence);
	ch->last_fence = finished; /* transfers ref */
	drm_sched_entity_push_job(&job->base);
	mutex_unlock(&fpriv->lock);

	NVK_LOG("EXEC_ASYNC chan=%u hw=%u pushes=%u waits=%u sigs=%u\n",
		req->channel, hw_chan_id, req->push_count, req->wait_count,
		req->sig_count);
	return 0;

out_free:
	nvk_sig_prep_fini(&sigs);
	kfree(job);
	kvfree(user_pushes);
	kvfree(kpushes);
	return ret;
}

/* =========================================================================
 * Variable-sized DRM_NOUVEAU_NVIF (0x07) handler
 * ========================================================================= */

static int nvk_handle_nvif(struct drm_file *file, unsigned int cmd,
			   unsigned long arg)
{
	struct nv_rs_nvk_file *fpriv = file->driver_priv;
	struct nv_rs_nvk_dev *ndev = fpriv->ndev;
	unsigned int size = _IOC_SIZE(cmd);
	u8 *buf;
	struct nvif_ioctl_v0_hdr *hdr;
	int ret = 0;

	if (size < sizeof(*hdr) || size > 4096)
		return -EINVAL;

	buf = kzalloc(size, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;

	if (copy_from_user(buf, (void __user *)arg, size)) {
		kfree(buf);
		return -EFAULT;
	}

	hdr = (struct nvif_ioctl_v0_hdr *)buf;
	if (hdr->version != 0) {
		kfree(buf);
		return -EINVAL;
	}

	switch (hdr->type) {
	case NVIF_IOCTL_V0_NEW: {
		if (size >= sizeof(*hdr) + sizeof(struct nvif_ioctl_new_v0_hdr)) {
			struct nvif_ioctl_new_v0_hdr *nw =
				(struct nvif_ioctl_new_v0_hdr *)(buf + sizeof(*hdr));
			u32 oclass = (u32)nw->oclass;

			if (hdr->route == 0xff && hdr->token != 0 &&
			    oclass != NVIF_CLASS_NV_DEVICE &&
			    (oclass & 0xff) != 0xb0) {
				struct nv_rs_nvk_chan *ch;

				mutex_lock(&fpriv->lock);
				ch = idr_find(&fpriv->chans, (int)hdr->token);
				if (ch) {
					ret = nvk_ensure_hw_chan(fpriv, ch);
					if (ret == 0)
						ret = nv_rs_nvk_chan_alloc_obj(
							ndev->gpu_id,
							ch->hw_chan_id, oclass);
				}
				mutex_unlock(&fpriv->lock);
				NVK_LOG("NVIF NEW chan=%llu oclass=0x%x -> rc=%d\n",
					hdr->token, oclass, ret);
			} else {
				NVK_LOG("NVIF NEW sz=%u tok=0x%llx oclass=0x%x\n",
					size, hdr->token, oclass);
			}
		}
		break;
	}

	case NVIF_IOCTL_V0_DEL:
		NVK_LOG("NVIF DEL obj=0x%llx\n", hdr->object);
		break;

	case NVIF_IOCTL_V0_MTHD: {
		struct nvif_ioctl_mthd_v0_hdr *m;
		struct nv_device_info_v0_reply *info;

		if (size < sizeof(*hdr) + sizeof(*m)) {
			ret = -EINVAL;
			break;
		}
		m = (struct nvif_ioctl_mthd_v0_hdr *)(buf + sizeof(*hdr));
		if (m->method == NV_DEVICE_V0_INFO &&
		    size >= sizeof(*hdr) + sizeof(*m) + sizeof(*info)) {
			info = (struct nv_device_info_v0_reply *)
			       (buf + sizeof(*hdr) + sizeof(*m));
			info->version = 0;
			info->platform = NV_DEVICE_INFO_V0_PCIE;
			info->chipset = ndev->chipset;
			info->revision = ndev->revision;
			info->family = ndev->nvif_family;
			info->ram_size = ndev->vram_total;
			info->ram_user = ndev->vram_total;
			strscpy(info->chip, ndev->chip_name, sizeof(info->chip));
			snprintf(info->name, sizeof(info->name),
				 "NVIDIA %s (nvidia_rs_nvk)", ndev->chip_name);
		}
		break;
	}

	case NVIF_IOCTL_V0_SCLASS: {
		struct nvif_ioctl_sclass_v0_hdr *sc;
		struct nvif_ioctl_sclass_oclass_v0 *ent;
		s32 gr_classes[6];
		s32 ce_classes[2];
		const s32 *list;
		u32 list_n;
		u32 cap, n, i;

		if (ndev->info_live && ndev->info.class_3d) {
			gr_classes[0] = (s32)0x8000000e;
			gr_classes[1] = (s32)ndev->info.class_i2m;
			gr_classes[2] = (s32)ndev->info.class_2d;
			gr_classes[3] = (s32)ndev->info.class_3d;
			gr_classes[4] = (s32)ndev->info.class_compute;
			gr_classes[5] = (s32)ndev->info.class_copy;
			ce_classes[0] = (s32)0x8000000e;
			ce_classes[1] = (s32)ndev->info.class_copy;
		} else {
			gr_classes[0] = (s32)0x8000000e;
			gr_classes[1] = 0xcd40;
			gr_classes[2] = 0x902d;
			gr_classes[3] = 0xce97;
			gr_classes[4] = 0xcec0;
			gr_classes[5] = 0xcab5;
			ce_classes[0] = (s32)0x8000000e;
			ce_classes[1] = 0xcab5;
		}
		list = gr_classes;
		list_n = ARRAY_SIZE(gr_classes);

		if (hdr->route == 0xff && hdr->token != 0) {
			struct nv_rs_nvk_chan *ch;

			mutex_lock(&fpriv->lock);
			ch = idr_find(&fpriv->chans, (int)hdr->token);
			if (ch && ch->engine_mask != 0 && !(ch->engine_mask & 0x1)) {
				list = ce_classes;
				list_n = ARRAY_SIZE(ce_classes);
			}
			mutex_unlock(&fpriv->lock);
		}

		if (size < sizeof(*hdr) + sizeof(*sc)) {
			ret = -EINVAL;
			break;
		}
		sc = (struct nvif_ioctl_sclass_v0_hdr *)(buf + sizeof(*hdr));
		cap = (size - sizeof(*hdr) - sizeof(*sc)) / sizeof(*ent);
		n = min_t(u32, cap, list_n);
		sc->count = (u8)list_n;
		ent = (struct nvif_ioctl_sclass_oclass_v0 *)
		      (buf + sizeof(*hdr) + sizeof(*sc));
		for (i = 0; i < n; i++) {
			ent[i].oclass = list[i];
			ent[i].minver = (i == 0) ? 0 : -1;
			ent[i].maxver = 0;
		}
		break;
	}

	default:
		ret = -EINVAL;
		break;
	}

	if (ret == 0 && copy_to_user((void __user *)arg, buf, size))
		ret = -EFAULT;

	kfree(buf);
	return ret;
}

static long nvk_drm_ioctl(struct file *filp, unsigned int cmd,
			  unsigned long arg)
{
	struct drm_file *file = filp->private_data;

	if (_IOC_TYPE(cmd) == DRM_IOCTL_BASE &&
	    _IOC_NR(cmd) == DRM_COMMAND_BASE + DRM_NOUVEAU_NVIF)
		return nvk_handle_nvif(file, cmd, arg);

	return drm_ioctl(filp, cmd, arg);
}

static int nvk_drm_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct drm_file *priv = filp->private_data;
	struct drm_device *dev = priv->minor->dev;
	struct drm_vma_offset_node *node;
	struct drm_gem_object *obj = NULL;
	int ret;

	if (drm_dev_is_unplugged(dev))
		return -ENODEV;

	drm_vma_offset_lock_lookup(dev->vma_offset_manager);
	node = drm_vma_offset_lookup_locked(dev->vma_offset_manager,
					    vma->vm_pgoff, vma_pages(vma));
	if (likely(node)) {
		obj = container_of(node, struct drm_gem_object, vma_node);
		if (!kref_get_unless_zero(&obj->refcount))
			obj = NULL;
	}
	drm_vma_offset_unlock_lookup(dev->vma_offset_manager);

	if (!obj)
		return -EINVAL;

	if (!drm_vma_node_is_allowed(node, priv)) {
		drm_gem_object_put(obj);
		return -EACCES;
	}

	ret = drm_gem_mmap_obj(obj, obj->size, vma);
	drm_gem_object_put(obj);
	return ret;
}

static const struct file_operations nvk_drm_fops = {
	.owner          = THIS_MODULE,
	.open           = drm_open,
	.release        = drm_release,
	.unlocked_ioctl = nvk_drm_ioctl,
	.compat_ioctl   = drm_compat_ioctl,
	.mmap           = nvk_drm_mmap,
	.poll           = drm_poll,
	.read           = drm_read,
	.llseek         = noop_llseek,
	.fop_flags      = FOP_UNSIGNED_OFFSET,
};

static const struct drm_ioctl_desc nvk_drm_ioctls[] = {
	DRM_IOCTL_DEF_DRV(NOUVEAU_GETPARAM,       nvk_ioctl_getparam,       DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_CHANNEL_ALLOC,  nvk_ioctl_channel_alloc,  DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_CHANNEL_FREE,   nvk_ioctl_channel_free,   DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_VM_INIT,        nvk_ioctl_vm_init,        DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_VM_BIND,        nvk_ioctl_vm_bind,        DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_EXEC,           nvk_ioctl_exec,           DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GET_ZCULL_INFO, nvk_ioctl_get_zcull_info, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GEM_NEW,        nvk_ioctl_gem_new,        DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GEM_CPU_PREP,   nvk_ioctl_gem_cpu_prep,   DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GEM_CPU_FINI,   nvk_ioctl_gem_cpu_fini,   DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GEM_INFO,       nvk_ioctl_gem_info,       DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(NOUVEAU_GEM_PLACE,      nvk_ioctl_gem_place,      DRM_RENDER_ALLOW),
};

/* NVK opens only a "nouveau" 1.4 driver; desc identifies this bridge and build. */
static struct drm_driver nvk_drm_driver = {
	.driver_features           = DRIVER_GEM | DRIVER_RENDER |
				     DRIVER_SYNCOBJ | DRIVER_SYNCOBJ_TIMELINE,
	.open                      = nvk_drm_open,
	.postclose                 = nvk_drm_postclose,
	.gem_prime_import_sg_table = nvk_gem_prime_import_sg_table,
	.fops                      = &nvk_drm_fops,
	.ioctls                    = nvk_drm_ioctls,
	.num_ioctls                = ARRAY_SIZE(nvk_drm_ioctls),
	.name                      = "nouveau",
	.desc                      = NVK_BRIDGE_NAME " " NVK_BRIDGE_VERSION,
	.major                     = 1,
	.minor                     = 4,
	.patchlevel                = 3,
};

/* =========================================================================
 * Module init / exit: attach to live GPUs exported by nvidia_rs.ko
 * ========================================================================= */

static void nvk_destroy_device(struct nv_rs_nvk_dev *ndev)
{
	void *sp = NULL;

	if (ndev->drm)
		drm_dev_unregister(ndev->drm);
	if (ndev->irq_registered) {
		nv_rs_nvk_irq_register(ndev->gpu_id, NULL, NULL);
		ndev->irq_registered = false;
	}
	if (ndev->exec_sched_ready) {
		drm_sched_fini(&ndev->exec_sched);
		ndev->exec_sched_ready = false;
	}
	if (ndev->bind_sched_ready) {
		drm_sched_fini(&ndev->bind_sched);
		ndev->bind_sched_ready = false;
	}
	if (ndev->poll_wq) {
		cancel_delayed_work_sync(&ndev->watchdog_work);
		flush_workqueue(ndev->poll_wq);
		destroy_workqueue(ndev->poll_wq);
		ndev->poll_wq = NULL;
	}
	pr_info("nvidia_rs_nvk: gpu_id=0x%x fence_stats irq_events=%lld irq_signals=%lld fast_signals=%lld watchdog_signals=%lld poll_signals=%lld hang_recoveries=%lld\n",
		ndev->gpu_id,
		(long long)atomic64_read(&ndev->irq_events),
		(long long)atomic64_read(&ndev->irq_signals),
		(long long)atomic64_read(&ndev->fast_signals),
		(long long)atomic64_read(&ndev->watchdog_signals),
		(long long)atomic64_read(&ndev->poll_signals),
		(long long)atomic64_read(&ndev->hang_recoveries));
	if (ndev->drm) {
		drm_dev_put(ndev->drm);
		ndev->drm = NULL;
	}
	if (ndev->gpu_opened) {
		nv_rs_nvk_vas_destroy(ndev->gpu_id, 0);
		if (nv_rs_modeset_alloc_stack(&sp) == 0) {
			nv_rs_modeset_close_gpu(ndev->gpu_id, sp);
			nv_rs_modeset_free_stack(sp);
		}
		ndev->gpu_opened = false;
	}
	if (ndev->pdev) {
		pci_dev_put(ndev->pdev);
		ndev->pdev = NULL;
	}
	kfree(ndev);
}

static bool nvk_bdf_allowed(u32 domain, u8 bus, u8 slot, u8 function)
{
	char full[24], short_bdf[16];
	const char *p = only_bdf;

	if (!p || !*p)
		return true;

	snprintf(full, sizeof(full), "%04x:%02x:%02x.%u",
		 domain, bus, slot, function);
	snprintf(short_bdf, sizeof(short_bdf), "%02x:%02x.%u",
		 bus, slot, function);

	while (*p) {
		const char *tok, *end;
		size_t len;

		while (*p == ' ' || *p == '\t' || *p == ',')
			p++;
		if (!*p)
			break;
		tok = p;
		while (*p && *p != ',')
			p++;
		end = p;
		while (end > tok && (end[-1] == ' ' || end[-1] == '\t'))
			end--;
		len = (size_t)(end - tok);
		if ((len == strlen(full) && strncasecmp(tok, full, len) == 0) ||
		    (len == strlen(short_bdf) &&
		     strncasecmp(tok, short_bdf, len) == 0))
			return true;
	}
	return false;
}

static int __init nvk_bridge_init(void)
{
	struct nv_rs_modeset_gpu_info *infos;
	u32 count, i, registered = 0;

	if (!compat_nouveau_name)
		nvk_drm_driver.name = "nvidia-rs-nvk";

	infos = kcalloc(NV_RS_KMS_MAX_GPUS, sizeof(*infos), GFP_KERNEL);
	if (!infos)
		return -ENOMEM;

	count = nv_rs_modeset_enumerate_gpus(infos);
	if (count > NV_RS_KMS_MAX_GPUS)
		count = NV_RS_KMS_MAX_GPUS;

	for (i = 0; i < count; i++) {
		struct nv_rs_nvk_dev *ndev;
		void *sp = NULL;
		int ret;

		if (!nvk_bdf_allowed(infos[i].pci_info.domain,
				     infos[i].pci_info.bus,
				     infos[i].pci_info.slot,
				     infos[i].pci_info.function)) {
			pr_info("nvidia_rs_nvk: skipping pci=%04x:%02x:%02x.%u (filtered by only_bdf=\"%s\")\n",
				infos[i].pci_info.domain,
				infos[i].pci_info.bus,
				infos[i].pci_info.slot,
				infos[i].pci_info.function, only_bdf);
			continue;
		}

		ndev = kzalloc(sizeof(*ndev), GFP_KERNEL);
		if (!ndev)
			continue;

		ndev->gpu_id = infos[i].gpu_id;
		ndev->pdev = pci_get_domain_bus_and_slot(
			infos[i].pci_info.domain,
			infos[i].pci_info.bus,
			PCI_DEVFN(infos[i].pci_info.slot,
				  infos[i].pci_info.function));
		if (!ndev->pdev) {
			kfree(ndev);
			continue;
		}

		ret = nv_rs_modeset_alloc_stack(&sp);
		if (ret == 0) {
			ret = nv_rs_modeset_open_gpu(ndev->gpu_id, sp);
			nv_rs_modeset_free_stack(sp);
		}
		if (ret) {
			nvk_destroy_device(ndev);
			continue;
		}
		ndev->gpu_opened = true;

		ret = nv_rs_modeset_query_gpu_caps(ndev->gpu_id, &ndev->caps);
		if (ret) {
			nvk_destroy_device(ndev);
			continue;
		}

		decode_chip_identity(ndev->caps.boot0, &ndev->chipset,
				     &ndev->revision, &ndev->nvif_family,
				     ndev->chip_name);
		if (nv_rs_nvk_get_gpu_info(ndev->gpu_id, &ndev->info) == 0) {
			ndev->info_live = true;
		}
		if (ndev->info_live && ndev->info.vram_usable) {
			ndev->vram_total = ndev->info.vram_usable;
		} else if (ndev->info_live && ndev->info.vram_total) {
			ndev->vram_total = ndev->info.vram_total;
		} else {
			ndev->vram_total = ndev->caps.bar1_size ?
					   ndev->caps.bar1_size : (16ULL << 30);
		}
		atomic64_set(&ndev->vram_used, 0);
		bitmap_zero(ndev->poisoned_chans, NVK_MAX_HW_CHANS);
		ndev->fence_ctx = dma_fence_context_alloc(1);
		atomic64_set(&ndev->fence_seqno, 0);
		spin_lock_init(&ndev->fence_lock);
		INIT_LIST_HEAD(&ndev->pending_fences);
		INIT_DELAYED_WORK(&ndev->watchdog_work, nvk_watchdog_work_fn);
		atomic64_set(&ndev->irq_events, 0);
		atomic64_set(&ndev->irq_signals, 0);
		atomic64_set(&ndev->fast_signals, 0);
		atomic64_set(&ndev->watchdog_signals, 0);
		atomic64_set(&ndev->poll_signals, 0);
		atomic64_set(&ndev->hang_recoveries, 0);

		nvk_init_zcull_info(ndev);

		ndev->poll_wq = alloc_workqueue("nvk_poll",
						WQ_UNBOUND | WQ_HIGHPRI, 0);
		if (!ndev->poll_wq) {
			nvk_destroy_device(ndev);
			continue;
		}
		if (nv_rs_nvk_irq_register(ndev->gpu_id, nvk_nonstall_irq_cb, ndev) == 0) {
			ndev->irq_registered = true;
		} else {
			pr_warn("nvidia_rs_nvk: gpu_id=0x%x non-stall IRQ register failed, falling back to poll_wq\n",
				ndev->gpu_id);
		}
		{
			unsigned long sched_to =
				msecs_to_jiffies(max_t(u32, job_timeout_ms, 100U));
			struct drm_sched_init_args exec_args = {
				.ops          = &nvk_sched_ops,
				.num_rqs      = DRM_SCHED_PRIORITY_COUNT,
				.credit_limit = NVK_EXEC_CREDIT_LIMIT,
				.timeout      = sched_to,
				.name         = "nvidia_rs_nvk_exec",
				.dev          = &ndev->pdev->dev,
			};
			struct drm_sched_init_args bind_args = {
				.ops          = &nvk_sched_ops,
				.num_rqs      = DRM_SCHED_PRIORITY_COUNT,
				.credit_limit = 64,
				.timeout      = sched_to,
				.name         = "nvidia_rs_nvk_bind",
				.dev          = &ndev->pdev->dev,
			};

			ret = drm_sched_init(&ndev->exec_sched, &exec_args);
			if (ret) {
				nvk_destroy_device(ndev);
				continue;
			}
			ndev->exec_sched_ready = true;

			ret = drm_sched_init(&ndev->bind_sched, &bind_args);
			if (ret) {
				nvk_destroy_device(ndev);
				continue;
			}
			ndev->bind_sched_ready = true;
		}

		ndev->drm = drm_dev_alloc(&nvk_drm_driver, &ndev->pdev->dev);
		if (IS_ERR(ndev->drm)) {
			ndev->drm = NULL;
			nvk_destroy_device(ndev);
			continue;
		}
		ndev->drm->dev_private = ndev;

		ret = drm_dev_register(ndev->drm, 0);
		if (ret) {
			drm_dev_put(ndev->drm);
			ndev->drm = NULL;
			nvk_destroy_device(ndev);
			continue;
		}

		mutex_lock(&nvk_dev_list_lock);
		list_add_tail(&ndev->link, &nvk_dev_list);
		mutex_unlock(&nvk_dev_list_lock);
		registered++;

		pr_info("nvidia_rs_nvk: registered DRM \"%s\" %d.%d.%d for gpu_id=0x%x chip=%s (0x%x rev 0x%02x) pci=%04x:%02x:%02x.%u vram=%llu/%llu MiB bar1=%llu MiB gu=0x%x cls=%x/%x/%x/%x irq=%d zcull=%s(%ux%u aliquots=%u ctxsw=%u)\n",
			nvk_drm_driver.name, nvk_drm_driver.major,
			nvk_drm_driver.minor, nvk_drm_driver.patchlevel,
			ndev->gpu_id, ndev->chip_name, ndev->chipset,
			ndev->revision, infos[i].pci_info.domain,
			infos[i].pci_info.bus, infos[i].pci_info.slot,
			infos[i].pci_info.function,
			ndev->vram_total >> 20,
			ndev->info_live ? (ndev->info.vram_total >> 20) : (ndev->vram_total >> 20),
			ndev->caps.bar1_size >> 20,
			ndev->info_live ? ndev->info.graph_units : 0,
			ndev->info_live ? ndev->info.class_3d : 0,
			ndev->info_live ? ndev->info.class_compute : 0,
			ndev->info_live ? ndev->info.class_copy : 0,
			ndev->info_live ? ndev->info.class_i2m : 0,
			(int)ndev->irq_registered,
			ndev->zcull_live ? "live" : "fallback",
			ndev->zcull.width_align_pixels,
			ndev->zcull.height_align_pixels,
			ndev->zcull.aliquot_total,
			ndev->zcull.ctxsw_size);
	}

	kfree(infos);
	if (registered == 0)
		return -ENODEV;
	return 0;
}

static void __exit nvk_bridge_exit(void)
{
	struct nv_rs_nvk_dev *ndev, *tmp;

	mutex_lock(&nvk_dev_list_lock);
	list_for_each_entry_safe(ndev, tmp, &nvk_dev_list, link) {
		list_del(&ndev->link);
		nvk_destroy_device(ndev);
	}
	mutex_unlock(&nvk_dev_list_lock);
	pr_info("nvidia_rs_nvk: unloaded\n");
}

module_init(nvk_bridge_init);
module_exit(nvk_bridge_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("arete / nvdriver lab");
MODULE_DESCRIPTION("Decoupled NVK (Nouveau 1.4.3 VM_BIND/EXEC/PRIME) companion DRM bridge for nvidia_rs");
MODULE_VERSION(NVK_BRIDGE_VERSION);
