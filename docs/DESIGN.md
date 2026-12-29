# Decoupled NVK (`VM_BIND` / `EXEC`) Companion Bridge Design for `nvdriver` (`v0.5.0+`)

**Date:** 2026-12-29
**Baseline `nvdriver`:** `v0.5.0` (`be3dcf1c6bfbb255380645ac77970b9ecee02262`)
**Target Silicon:** NVIDIA GeForce RTX 5070 Ti (`GB203`, `sm_120`, PCI `10de:2c05`, `chipset=0x1b3`)
**Live Reference Capture:** Linux `7.3.8-1-cachyos` `nouveau 1.4.3` (GSP `570.144`) + Mesa `26.3.2-3` `libvulkan_nouveau.so` (`VK_API_VERSION 1.4.363`) on `0000:0d:00.0` (VFIO run `a88521c2`).

---

## 1. Architectural Boundary & Upstream Posture

Upstream `nvdriver` closed issue `#2380` (Mesa/NVK support) as out of scope for `nvidia_rs.ko` core: `nvidia_rs.ko` targets full RM/UVM parity and clean-room `nvidia_rs_modeset.ko` / `nvidia_rs_drm.ko` for the NVIDIA userspace stack.

However, `nvidia_rs.ko` (`v0.5.0`) **already exports** a clean, stable in-kernel C-ABI boundary (`EXPORT_SYMBOL`s verified in `kernel-open/Module.symvers`):
- **GPU discovery & capabilities:** `nv_rs_modeset_enumerate_gpus`, `nv_rs_modeset_open_gpu`, `nv_rs_modeset_close_gpu`, `nv_rs_modeset_query_gpu_caps` (`boot0`, `arch_family`, `bar0/bar1` phys & size, `generic_page_kind`, `os_device_ptr`).
- **Physical VRAM & BAR1:** `nv_rs_modeset_vram_alloc`, `nv_rs_modeset_vram_free`, `nv_rs_modeset_bar1_map`, `nv_rs_modeset_bar1_unmap`, `nv_rs_modeset_dma_alloc`, `nv_rs_modeset_dma_free`.
- **UVM VA Space, Memory, Channels, TSGs, P2P:** `nv_rs_uvm_iface_session_create/destroy`, `device_create/destroy`, `get_gpu_info`, `get_fb_info`, `address_space_create/destroy`, `set_page_directory/unset_page_directory`, `memory_alloc_fb/sys/free/cpu_map`, `tsg_allocate/destroy`, `channel_allocate/destroy/stop/release`, `p2p_object_create/destroy`.
- **In-kernel RM escape dispatcher:** `nv_rs_modeset_op` (`ALLOC`, `FREE`, `CONTROL`, `MAP_MEMORY`, `MAP_MEMORY_DMA` over `NVOS*` opcodes).
- **Cross-GPU / Cross-Vendor DMA-BUF:** `nv_rs_dmabuf_ext_*` (`#1210` vidmem BAR1 export with revocation hooks).

**Design Decision — Companion Kernel Module (`nvidia_rs_nvk.ko`) vs. Mesa Userspace Winsys:**

| Dimension | Option A: Out-of-Tree Companion Module (`nvidia_rs_nvk.ko`) | Option B: New Mesa NVK Winsys (`nvk_nvrs_ws`) |
|---|---|---|
| Mesa changes required | **Zero** — stock distro `libvulkan_nouveau.so` works unmodified | Requires maintaining an out-of-tree Mesa fork |
| `nvidia_rs.ko` changes required | **Minimal / Zero** (consumes existing `nv_rs_*` exports + optional thin GPFIFO/VA export) | Requires exposing raw RM/UVM or new `/dev/nvidia*` ioctls to userspace |
| `drm_syncobj` + `dma-buf` interop | **Native** — Linux DRM core provides `DRIVER_SYNCOBJ \| DRIVER_SYNCOBJ_TIMELINE` & PRIME directly | Must bridge `/dev/nvidia*` semsurf to DRM syncobj manually |
| Kernel security boundary | Clean — GPU VA page tables (`FERMI_VASPACE_A`) stay kernel-managed | Harder to isolate arbitrary userspace VA/GPFIFO writes |
| Coexistence with `nvidia_rs_drm` | Load either `nvidia_rs_drm.ko` (NVIDIA Vulkan/GL) or `nvidia_rs_nvk.ko` (Mesa NVK) on top of `nvidia_rs.ko` | Simultaneous, but doubles userspace maintenance |

**Conclusion:** Option A (`nvidia_rs_nvk.ko`, decoupled out-of-tree companion module) is the highest-leverage path: zero upstream `nvdriver` bloat, zero Mesa fork, native Linux `drm_syncobj` / `drm_gpuvm` / `dma-buf` semantics, and direct A/B differential testing against stock `nouveau.ko` and proprietary `620.85.02` Vulkan in the same VFIO harness.

---

## 2. Empirical `GB203` Mesa `26.3.2` NVK Wire Protocol (Live Capture)

Running our zero-header `nvk_vulkan_smoke` (Vulkan 1.4 Transfer `vkCmdFillBuffer` + `vkCmdCopyBuffer` + SPIR-V Compute `data[i]*3+7` + 64×64 optimal-tiled `R8G8B8A8_UNORM` + `D24_UNORM_S8_UINT` 3D depth-tested draw) under `LD_PRELOAD=nvk_ioctl_trace.so` on `0000:0d:00.0` (`nouveau 1.4.3`, GSP `570.144`, Mesa `26.3.2` NVK):

- **Differential Checksum Parity:**
  - `VK_TRANSFER_OK dwords=256 pattern=0xdeadbeef`
  - `VK_COMPUTE_OK dwords=256 sample0=307 sample255=1072`
  - `VK_GRAPHICS_OK extent=64x64 depth_fmt=129 bg=2304 green=1024 red=768 fnv1a=0x49850bc5` — **bit-identical** to proprietary NVIDIA `620.85.02` on `nvidia_rs` Stage 2 (`fnv1a=0x49850bc5`)!
- **Total ioctl traffic:** `271` logged lines across **only 9 DRM ioctl families**:

| Ioctl | Count | Live Observed Parameters on `GB203` (`10de:2c05`) |
|---|---|---|
| `DRM_IOCTL_VERSION` | 4 | `name="nouveau"`, `1.4.3` |
| `DRM_IOCTL_GET_CAP` | 2 | `DRM_CAP_SYNCOBJ_TIMELINE (20) -> 1` |
| `DRM_NOUVEAU_VM_INIT` (`0x10`) | 2 | `kernel_managed_addr=0x8000000000`, `kernel_managed_size=0x8000000000` (512 GiB kernel range at 512 GiB) |
| `DRM_NOUVEAU_GETPARAM` (`0x00`) | 10 | `PCI_DEVICE(4)=0x2c05`, `GRAPH_UNITS(13)=0x2306`, `EXEC_PUSH_MAX(17)=510`, `VRAM_BAR_SIZE(18)=0x400000000`, `VRAM_USED(19)=0x9000`, `HAS_VMA_TILEMODE(20)=1` |
| `DRM_NOUVEAU_NVIF` (`0x07`) | 42 | **Critical finding:** NVK still uses 4 `NVIF` sub-ops: `NEW(2)` `oclass=0x0080` (`NV_DEVICE`), `MTHD(4)` `NV_DEVICE_V0_INFO` (`chipset=0x1b3`, `ram_size=0x3faf00000`, `name="GB203"`), `SCLASS(1)` channel class list (`0xcd40`, `0x902d`, `0xce97`, `0xcec0`, `0xcab5`; video `0xcfb0`), and `NEW(2)`/`DEL(3)` of those subchannel objects |
| `DRM_NOUVEAU_GET_ZCULL_INFO` (`0x13`) | 2 | `w=560, h=32, aliquots=5120, ctxsw=986112` |
| `DRM_NOUVEAU_CHANNEL_ALLOC` / `FREE` (`0x02`/`0x03`) | 6 / 6 | `fb_ctxdma=0, tt_ctxdma=0`, returns `channel=3/4`, `nr_subchan=0` (modern VM_BIND channel mode) |
| `DRM_NOUVEAU_GEM_NEW` / `GEM_CLOSE` (`0x40`/`0x09`) | 20 / 20 | `domain=0x2` (VRAM) and `domain=0x4` (GART), `align=0x1000`, `tile_mode=0`, `tile_flags=0` |
| `DRM_NOUVEAU_VM_BIND` (`0x11`) | 51 | `OP_MAP(0)` / `OP_UNMAP(1)`, `flags=0x0` (linear) and **`flags=0x6`** (Blackwell generic BlockLinear PTE kind `0x06` for optimal-tiled 3D images!) |
| `DRM_NOUVEAU_EXEC` (`0x12`) | 8 | `chan=4`, `pushes=1` (`va`, `va_len=0x84..0x4050`, `flags=0`) or `pushes=0` (fence-only sync), `sigs=1` (binary `flags=0x0` or timeline `flags=0x1`) |
| `DRM_IOCTL_SYNCOBJ_*` (`0xbf..0xc4`) | 25 | `CREATE(0xbf)`, `DESTROY(0xc0)`, `WAIT(0xc3)`, `RESET(0xc4)` — handled 100% by Linux DRM core |

> **Key Surprise from Live Capture:** Public summaries often reduce NVK's UAPI to `{VM_INIT, VM_BIND, EXEC}`. In reality, Mesa `26.3.2` NVK **requires `DRM_NOUVEAU_NVIF` (`0x07`)** during `vkEnumeratePhysicalDevices` and `vkCreateDevice` for `NV_DEVICE_V0_INFO` (chipset, VRAM size, `"GB203"` name) and channel subchannel `SCLASS`/`NEW`/`DEL` (`0xce97` 3D, `0xcec0` Compute, `0xcab5` Copy, `0x902d` 2D, `0xcd40` I2M, `0xcfb0` NVDEC), plus `GET_ZCULL_INFO` (`0x13`). Capturing this live prevented building an unusable stub.

---

## 3. 1-to-1 Mapping onto `nvidia_rs.ko` (`v0.5.0`) Primitives

| NVK UAPI Surface | `nvidia_rs.ko` Backing Primitive | Status / Gap |
|---|---|---|
| DRM device registration (`"nouveau"` `1.4.3`, `DRIVER_GEM \| DRIVER_RENDER \| DRIVER_SYNCOBJ \| DRIVER_SYNCOBJ_TIMELINE`) | `nv_rs_modeset_enumerate_gpus()` + `open_gpu()` + `query_gpu_caps()` + `drm_dev_alloc/register` | **Ready today** (implemented in `nvidia_rs_nvk.ko` Phase 1 skeleton) |
| `GETPARAM` (`PCI_DEVICE`, `VRAM_BAR_SIZE`, `VRAM_USED`, `EXEC_PUSH_MAX`, `HAS_VMA_TILEMODE`, `GRAPH_UNITS`) | `caps.bar1_size`, `pdev->device`, `nv_rs_uvm_iface_get_fb_info()`, `NV2080_CTRL_CMD_GR_GET_TPC_MASK` via `nv_rs_modeset_op` | **Ready today** (`GRAPH_UNITS` & exact `FB_SIZE` can query GSP-RM or `uvm_iface_get_fb_info`) |
| `NVIF` (`NV_DEVICE` `0x0080`, `NV_DEVICE_V0_INFO`) | `caps.boot0` -> `chipset = (boot0 >> 20) & 0x1ff` (`0x1b3`), chip name string `"GB203"`, `ram_size` from `get_fb_info` | **Ready today** (Phase 1) |
| `GET_ZCULL_INFO` (`0x13`) | `NV2080_CTRL_CMD_GR_GET_ZCULL_INFO` (`0x20801204`) via `nv_rs_modeset_op` (fallback: observed `GB203` table `560x32 / 5120 / 986112`) | **Small gap:** wire RM control `0x20801204` through `nv_rs_modeset_op` |
| `VM_INIT` (`0x10`) | `nv_rs_uvm_iface_session_create()` + `device_create()` + `address_space_create()` (`FERMI_VASPACE_A` `0x90f1`) + Linux `drm_gpuvm` | **Medium gap:** connect `drm_gpuvm` ranges to `nvidia_rs` UVM VA space |
| `GEM_NEW` (`0x40`) + `mmap` + `GEM_CLOSE` | VRAM: `nv_rs_modeset_vram_alloc()` + `bar1_map()` (or `nv_rs_uvm_iface_memory_alloc_fb()`); GART: `alloc_pages` + DMA map (or `memory_alloc_sys()`) | **Ready today** for linear VRAM + sysmem; BAR1 mmap uses `vmf_insert_pfn` (as in `nvidia_rs_drm.c`) |
| `VM_BIND` (`0x11`) — `MAP`/`UNMAP`/`SPARSE` + PTE kind (`flags=0x0` linear, `flags=0x6` BlockLinear) | `NVOS46` (`MAP_MEMORY_DMA`) / UVM GMMU page-table writer (`nv_rs_uvm_iface_set_page_directory` or kernel VA mapper with `pte_kind = op.flags & 0xff`) + `drm_gpuvm` + `drm_sched` async bind queue | **Primary Phase 2 work:** expose a 3-function kernel VA-map/unmap/sparse helper from `nvidia_rs` (accepting `va`, `phys/sgt`, `size`, `pte_kind`, `sparse_bit`) so GMMU PTEs get `kind=0x06` for BlockLinear surfaces and sparse zero-reads |
| `CHANNEL_ALLOC` (`0x02`) + `NVIF` engine `SCLASS`/`NEW`/`DEL` (`0xce97`, `0xcec0`, `0xcab5`, `0x902d`, `0xcd40`, `0xcfb0`) | `nv_rs_uvm_iface_tsg_allocate()` + `channel_allocate()` (`BLACKWELL_CHANNEL_GPFIFO_A` `0xca6f`) + `nv_rs_modeset_op` `NVOS21` (`ALLOC`) for `0xce97`/`0xcec0`/`0xcab5`/`0x902d`/`0xcd40` — **all 5 classes are ALREADY whitelisted in `src/nvidia/kernel/gsp_route.rs:896-927`!** | **Primary Phase 2/3 work:** allocate TSG + `0xca6f` GPFIFO + GR/CE subchannel objects bound to the client's `FERMI_VASPACE_A` |
| `EXEC` (`0x12`) — pushbuffer submission + `drm_syncobj` waits/signals | Write GPFIFO entries (`va`, `va_len`, `NO_PREFETCH` bit) into the channel's GP ring, append a hardware `NON_STALL_INTERRUPT` + 64-bit GPU semaphore release (`SEMAPHORE_D` release to a kernel-owned sysmem page), ring the `USERMODE` (`0xc961`) doorbell (`NV_USERMODE_NOTIFY_CHANNEL_PENDING`), and signal the `dma_fence` / `drm_syncobj` chain from `nvidia_rs`'s GR0/non-stall interrupt callback (with a `drm_sched` timeout watchdog) | **Primary Phase 3 work:** bridge `EXEC` -> `0xca6f` GPFIFO ring + doorbell + non-stall IRQ -> `dma_fence_signal()` |
| Cross-GPU / Cross-Vendor `PRIME` (`dma-buf`) | `nv_rs_dmabuf_ext_*` (vidmem BAR1 export from `#1210`) + `drm_gem_prime_import/export` | **Ready to wire:** bypasses NVIDIA's closed UVM peer-mapping gates, allowing direct BAR1 P2P or cross-vendor import |

---

## 4. Phased Implementation Plan

1. **Phase 1 — Companion Module Skeleton & Live NVK Enumeration (Completed & Live-Verified in `wt-nvk-proto`, branch `exp/nvidia-rs-nvk-skeleton`, commit `f7282ccf`):**
   - Out-of-tree `kernel-open/nvk_bridge/nvidia_rs_nvk.ko` (`LLVM=1`, 0 warnings, BTF generated, `depends: nvidia_rs`).
   - Binds to `nvidia_rs.ko` exports (`nv_rs_modeset_enumerate_gpus`, `open_gpu`, `query_gpu_caps`, `vram_alloc/free`, `bar1_map/unmap`), registers DRM `"nouveau"` `1.4.3` with `DRIVER_GEM | DRIVER_RENDER | DRIVER_SYNCOBJ | DRIVER_SYNCOBJ_TIMELINE`.
   - Implements `GETPARAM`, `NVIF` (`NV_DEVICE`, `NV_DEVICE_V0_INFO`, `SCLASS`, `NEW`, `DEL`), `GET_ZCULL_INFO`, `VM_INIT`, `GEM_NEW`/`GEM_INFO`/`mmap`, `VM_BIND` VA-map bookkeeping, `CHANNEL_ALLOC`/`FREE`, and `EXEC` validation stub (`-EOPNOTSUPP`).
   - **Live VFIO Proof (`0000:0d:00.0`, run `c87bbac1`):** Loaded on top of `nvidia_rs.ko` (`ga10x_gsp_rm=620.85.02`, zero `nouveau.ko` / zero stock modules). Stock Mesa `26.3.2` `libvulkan_nouveau.so` enumerated `"NVIDIA GeForce RTX 5070 Ti (NVK GB203)"` (`api=1.4.363`, `graphics=1`), passed `VM_INIT`, `GETPARAM`, `NVIF`, `GET_ZCULL_INFO`, `CHANNEL_ALLOC`, 6× `GEM_NEW` + `mmap`, and 10× `VM_BIND`, reaching `EXEC chan=2 pushes=1 -> -EOPNOTSUPP` cleanly, followed by clean `rmmod nvidia_rs_nvk` and `rmmod nvidia_rs`.
2. **Phase 2 — Real GMMU `VM_BIND` + `0xca6f` Channel & Engine Objects:**
   - Add a minimal, non-invasive 3-symbol export to `nvidia_rs.ko` (or reuse `nv_rs_uvm_iface_*` + `nv_rs_modeset_op`) to map/unmap GEM physical pages into a per-DRM-file `FERMI_VASPACE_A` with arbitrary `pte_kind` (`0x00` linear, `0x06` BlockLinear) and sparse bit (`NV_MMU_PTE_VALID=0`, `SPARSE=1`).
   - Wire `CHANNEL_ALLOC` to `0xca6f` GPFIFO + `NVIF NEW` to `0xce97`/`0xcec0`/`0xcab5`/`0x902d`/`0xcd40` via `nv_rs_modeset_op`.
3. **Phase 3 — Live `EXEC` Pushbuffer Submission & `drm_syncobj` Completion:**
   - Program GPFIFO ring + trailing semaphore release + `NON_STALL_INTERRUPT` + `0xc961` doorbell, wrapped in `drm_sched` so `wait_syncobj` dependencies block submission until signaled and hardware completion signals `sig_syncobj` timelines.
   - **Acceptance Gate:** `nvk_vulkan_smoke` passes Transfer + Compute + 3D Depth Draw (`fnv1a=0x49850bc5`) on `nvidia_rs.ko` + `nvidia_rs_nvk.ko` with zero `nouveau.ko` loaded!
4. **Phase 4 — Cross-GPU `dma-buf` P2P & Differential `dEQP-VK`:**
   - Wire `PRIME` export/import onto `nv_rs_dmabuf_ext_*` across both RTX 5070 Tis (`0c:00.0` ↔ `0d:00.0`) and run differential Vulkan frame-hash suites (NVK-on-`nvidia_rs` vs. NVK-on-`nouveau` vs. proprietary `620.85.02`-on-`nvidia_rs`).

---

## 5. Live Execution Proof — Phases 2–4 Completed (`15c7bf27`, 2026-12-29)

Implemented in worktree `workspace/wt-nvk-proto` (branch `exp/nvidia-rs-nvk-skeleton`, commit `15c7bf27`) with **zero `nouveau.ko`** and **zero proprietary Vulkan userspace**:

- **11-function kernel FFI (`src/nvidia/kernel/nvk_ffi.rs`):** `nv_rs_nvk_vas_{create,destroy,map_vram,map_sys,map_sparse,unmap}` (5-level Blackwell MMU v3 page tables with exact `pte_kind=0x00`/`0x06`, sparse PTEs, FB flush + TLB invalidation) and `nv_rs_nvk_chan_{create,destroy,alloc_obj,exec,wait}` (TSG `0xa06c` (`32B` GMCAPI layout) + TSG-parented `0xca6f` GPFIFO channel inheriting `hVASpace`/`engineType` + `objs::gr_object_alloc` golden ctx promotion for `0xce97`/`0xcec0`/`0x902d`/`0xcd40` + `0xcab5` Copy Engine + trailing host `WFI` + `SYS_MEMBAR` + `SEM_EXECUTE` release + `VF_DOORBELL`). Passed `tools/check_kernel_module.py` 100% (`largest_stack=1024`, zero `memcpy`/`memset`/`memmove`).
- **Companion DRM module (`kernel-open/nvk_bridge/nvidia_rs_nvk.c`):** Places `NOUVEAU_GEM_DOMAIN_VRAM` allocations directly in physical GDDR7 VRAM via `nv_rs_modeset_vram_alloc()` with 16 GiB ReBAR1 1:1 aperture mapping (`pci_resource_start(pdev, 1) + vram_offset`, falling back to dynamic BAR1 when active), wires `VM_BIND` + `EXEC` + binary/timeline `drm_syncobj` signaling, and implements bidirectional `PRIME` `dma-buf` export/import using `dma_map_resource()` for BAR1 VRAM P2P and `drm_prime_pages_to_sg()` for GART.
- **Single-GPU Live Run (`0000:0d:00.0`, run `2eda9a6c`):** Unmodified Mesa `26.3.2` NVK + NAK (`VK_API_VERSION 1.4.363`) passed `vulkaninfo --summary`, `VK_TRANSFER_OK (0xdeadbeef)`, `VK_COMPUTE_OK (sample0=307, sample255=1072)`, `VK_GRAPHICS_OK (64x64, depth_fmt=129, bg=2304, green=1024, red=768, fnv1a=0x49850bc5)`, `VK_SMOKE_PASS`, and clean `rmmod nvidia_rs_nvk` + `rmmod nvidia_rs`.
- **Dual-GPU GDDR7 VRAM + Cross-GPU `PRIME` Live Run (`0000:0c:00.0` + `0000:0d:00.0`, run `2403fd70`):**
  - `renderD128` (`0c:00.0`): `VK_TRANSFER_OK`, `VK_COMPUTE_OK`, `VK_GRAPHICS_OK fnv1a=0x49850bc5`, `VK_SMOKE_PASS`.
  - `renderD129` (`0d:00.0`): `VK_TRANSFER_OK`, `VK_COMPUTE_OK`, `VK_GRAPHICS_OK fnv1a=0x49850bc5`, `VK_SMOKE_PASS`.
  - `nvk_prime_probe` (`0↔1` cross-GPU `PRIME` export + import + `VM_BIND`): **4/4 PASS** (`GART_0_to_1`, `GART_1_to_0`, `VRAM_BAR1_0_to_1`, `VRAM_BAR1_1_to_0`).
  - Clean `rmmod nvidia_rs_nvk` + clean `rmmod nvidia_rs` (`GSP-RM stopped cleanly`) on both cards.

---

## 6. `v0.4.0` Stabilized Seam & Full-Stack Hardware Proof (`2bd602cd`, 2026-12-29)

Committed on `exp/nvidia-rs-nvk-skeleton` (`2bd602cd`), stabilizing the standalone companion-repo boundary to **38 lines across 4 upstream files** + `src/nvidia/kernel/nvk_ffi.rs` (`1,335` lines, 15 `EXPORT_SYMBOL`s, `check_kernel_module.py` 19/19 PASS) + `kernel-open/nvk_bridge/nvidia_rs_nvk.c` (`2,486` lines, 0 warnings):

- **Hardirq Non-Stall Fence Signaling:** `nv_rs_nvk_irq_register` arms MSI/MSI-X via `ga10x_events::arm(g)` and hooks `EventsTopBus::fast_post_nonstall`; `nv_rs_nvk_chan_exec` emits `NVC56F_NON_STALL_INTERRUPT` (`0x20`) after `SEM_EXECUTE_OPERATION_RELEASE`; `nv_rs_nvk_chan_seq_read` reads the coherent DMA semaphore lock-free in hardirq to call `dma_fence_signal()` directly. Verified on `0000:0d:00.0`: `3,630/3,631` hardirq fences, `p50=25.43 µs` (`35.4k–38.9k submits/s`), `smollm2-135m` `15,840.70 t/s` `pp512` / `518.11 t/s` `tg128`.
- **Live `ZCULL` (`0x2080_1206`), Sparse `VM_BIND` Splitting & `dma-buf` `.vmap`/`.vunmap`:** Live GSP-RM `ZCULL` (`560x32 aliquots=5120 mult=192 hdr=384/2304 ctxsw=987136/4096`), interval-splitting `nvk_vma_punch_hole()` for sparse/partial-unmap/remap, and BAR1/GART `.vmap`/`.vunmap`.
- **Zero-Proprietary Wayland/OpenGL 4.6 Desktop (`0000:0c:00.0`):** `Hyprland` (`wayland-1`, `vkms` `Virtual-1`) + `Xwayland :99` `glxinfo` **OpenGL 4.6 Core/Compat** (`zink Vulkan 1.4(NVK GB203)`, `16384 MB`) + `vkcube` + `mpv` Vulkan & GL-over-Zink (`RC=0`, `843` IRQ + `1` fast, `0` watchdog).
- **Dual-`GB203` (`0c+0d`) `13.22 GB/s` P2P Shaders & `llama.cpp` Vulkan A/B:** `13.213 / 13.218 GB/s` (`64 MiB` bidirectional peer GDDR7 reads, `0` mismatches) where Stock `620.85.02` fails `__nv_drm_gem_nvkms_prime_dup`; bit-exact dual-GPU `-sm layer` SHA-256 on `qwen2.5-7b` & `smollm2-135m`; `5/5` concurrent multi-client endurance cycles (`925/925` `100%` IRQ/fast, `0` watchdog, `teardown=0x24000`, `clean_unload: true`). Full results in [`BENCHMARKS_GB203_v0.4.0.md`](BENCHMARKS_GB203_v0.4.0.md).
