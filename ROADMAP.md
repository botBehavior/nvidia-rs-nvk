# `nvidia-rs-nvk` Roadmap — Zero-Proprietary Daily-Driver Display, High-End Gaming & `rust-gpu` Stack

**North Star:** Zero proprietary userspace (`libcuda`, `libnvidia-glcore`, proprietary Vulkan) and zero proprietary kernel space—driving daily multi-monitor high-Hz displays, AAA Proton/DXVK/VKD3D-Proton gaming, video/desktop workloads, and multi-GPU `rust-gpu` SPIR-V inference on top of clean-room Rust [`nvdriver`](https://github.com/nvdriver/nvdriver) + unmodified Mesa (`NVK` + `NAK` + `Zink`).

## Architecture Principles

1. **Decoupled companion repo, upstream-first shared fixes:** Keep `nvidia-rs-nvk` out-of-tree with a tiny auditable FFI seam (~45 lines patched in `nvdriver` + `nvk_ffi.rs`) tracked against `nvdriver/master`. Hardware/display/RM fixes that benefit all `nvdriver` users (DP 1.4a DSC, PCIe hardware atomics, `CA7D` hardware cursor, VRR/HDR in `nvidia_rs_modeset`, RC recovery) go upstream to `nvdriver`.
2. **Unified Atomic KMS + NVK DRM device:** Consume `nv_rs_kms_get_ops` from `nvidia_rs_modeset.ko` directly inside `nvidia_rs_nvk.ko` (`DRIVER_MODESET | DRIVER_ATOMIC | DRIVER_RENDER`) so Wayland compositors (`Hyprland`, `gamescope`) get a single native DRM device with zero-copy BlockLinear fullscreen scanout.
3. **Every milestone ships with physical-silicon proof:** Verified continuously on `z17` (`GA104` RTX 3070 Ti Laptop) and `ascesis` (`GB206` RTX 5060 Ti + `2× GB203` RTX 5070 Ti), with differential `dEQP-VK` and real game frame-time A/B logs.

---

## Milestones

### `v0.5.0` — Crash-Proof Core, Multi-Gen Bring-Up & Real Hang Recovery *(Active)*
- Rebase seam from `nvdriver v0.5.0` onto rolling `nvdriver/master` (`5a4be19d`, 19 `EXPORT_SYMBOL`s).
- Dynamic/large pools (`128` VAS, `256` channels, `65536` `VM_BIND` ops, `1024` syncobjs).
- Provably overflow-free GPFIFO credit accounting (`credits = max(push_count + 1, 4)` vs `credit_limit = 2048` + hardware `USERD.GP_GET` backpressure + 128 KiB ring / 736 PB slots).
- Real GPU hang recovery (`STOP_CHANNEL` + `FIFO_DISABLE_CHANNELS` preempt/rewind + per-channel poisoning → `-ECANCELED` / `VK_ERROR_DEVICE_LOST` + healthy sibling-channel isolation + clean `SIGKILL` teardown).
- Full `dma_resv` implicit sync (`DMA_BUF_IOCTL_EXPORT_SYNC_FILE`, imported buffer implicit waits, `NOUVEAU_GEM_CPU_PREP`).
- Real hardware `PTIMER` (`0x9410`/`0x9400`), live `GRAPH_UNITS` (`0x2080_1228`), real usable VRAM reporting, 2 MiB / 64 KiB VRAM alignment (activating `Ga10xMem` huge/big PTEs), and multi-gen `SCLASS` (`TU1xx`/`GA10x`/`AD10x`/`Hopper`/`GB20x`).
- **Gate:** Live `GA104` (`z17`) + `GB203` (`ascesis`) pass `nvk_vulkan_smoke` (`0x49850bc5`), `nvk_v050_torture` (scale, GPFIFO burst, `dma_resv`, live hang recovery, `SIGKILL` teardown), and clean `rmmod`.

### `v0.6.0` — Zero-Stutter AAA Frame-Pacing & Memory Architecture
- Per-channel lock-free `EXEC` submission (off global `RmapiNodeLockGuard`, eliminating `VM_BIND`-blocks-`EXEC` spikes).
- Migrate VMA interval tracking from linked list to Linux maple-tree `drm_gpuvm` (`O(log N)`).
- Batched `VM_BIND` (1 `fb_flush()` + 1 `tlb_invalidate()` per ioctl instead of per op).
- Separate `drm_gpu_scheduler` instances per engine class (GR / Async CE / Compute) + compositor `DRM_SCHED_PRIORITY_HIGH` + tunable compute TDR timeout (for long-running `rust-gpu` kernels).
- True VRAM budget + VRAM ↔ GART eviction/migration under memory pressure.
- Blackwell Page-Level Compression (PLC) PTE kind & `NOUVEAU_GEM_DOMAIN_COHERENT` / WC GART caching audit.

### `v0.7.0` — Unified Native Atomic KMS & Bare-Metal Daily-Driver Cutover
- Wire `nv_rs_kms_get_ops` (`nvidia_rs_modeset.ko`) into `nvidia_rs_nvk.ko` (`DRIVER_MODESET | DRIVER_ATOMIC`), zero-copy BlockLinear `nv_rs_nvk_gem` scanout (`DRM_FORMAT_MOD_NVIDIA_BLOCK_LINEAR_2D`), and `fbdev` boot console handoff.
- High-Hz gaming display stack: `3440×1440@240Hz` DP 1.4a DSC, VRR / Adaptive Sync, `DRM_MODE_PAGE_FLIP_ASYNC` tearing, HDR10 metadata, native hardware cursor (`CA7D` `0x43` fixed upstream).
- Full desktop lifecycle: S3/s2idle suspend/resume, VT switching, monitor hotplug/DPMS, and dedicated bare-metal Limine boot stanza (`//nvdriver-nvk-only`).

### `v0.8.0` → `v1.0` — Real AAA Gaming Soak, Media (`NVDEC`), & `rust-gpu` Inference
- Unstub `NVDEC` (`0xc7b0`/`0xc9b0`/`0xcfb0`) for Mesa Vulkan Video decode (browsers, `mpv`, Proton cutscenes).
- Differential Vulkan CTS (`dEQP-VK`) gate vs. `nouveau` on `GA104` and `GB203`.
- Bare-metal AAA gaming soak & `1%`/`0.1%` frame-time A/B ladder: native Vulkan/Zink → DXVK (DX11) → VKD3D-Proton (DX12), isolating and upstreaming any Blackwell/Ampere `NAK`/`NVK` findings directly to Mesa.
- Multi-GPU `rust-gpu` SPIR-V inference over direct `VRAM_BAR1` P2P + PCIe hardware atomics (zero CUDA, zero proprietary userspace).
