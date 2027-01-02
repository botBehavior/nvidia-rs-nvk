# `nvidia-rs-nvk` Roadmap — Zero-Proprietary Daily-Driver Display, High-End Gaming & `rust-gpu` Stack

**North Star:** Zero proprietary userspace (`libcuda`, `libnvidia-glcore`, proprietary Vulkan) and zero proprietary kernel space—driving daily multi-monitor high-Hz displays, AAA Proton/DXVK/VKD3D-Proton gaming, video/desktop workloads, and multi-GPU `rust-gpu` SPIR-V inference on top of clean-room Rust [`nvdriver`](https://github.com/nvdriver/nvdriver) + unmodified Mesa (`NVK` + `NAK` + `Zink`).

## Architecture Principles

1. **Decoupled companion repo, upstream-first shared fixes:** Keep `nvidia-rs-nvk` out-of-tree with a tiny auditable FFI seam (~45 lines patched in `nvdriver` + `nvk_ffi.rs`) tracked against `nvdriver/master`. Hardware/display/RM fixes that benefit all `nvdriver` users (DP 1.4a DSC, PCIe hardware atomics, `CA7D` hardware cursor, VRR/HDR in `nvidia_rs_modeset`, RC recovery) go upstream to `nvdriver`.
2. **Unified Atomic KMS + NVK DRM device:** Consume `nv_rs_kms_get_ops` from `nvidia_rs_modeset.ko` directly inside `nvidia_rs_nvk.ko` (`DRIVER_MODESET | DRIVER_ATOMIC | DRIVER_RENDER`) so Wayland compositors (`Hyprland`, `gamescope`) get a single native DRM device with zero-copy BlockLinear fullscreen scanout.
3. **Every milestone ships with physical-silicon proof:** Verified continuously on `z17` (`GA104` RTX 3070 Ti Laptop) and `ascesis` (`GB206` RTX 5060 Ti + `2× GB203` RTX 5070 Ti), with differential `dEQP-VK` and real game frame-time A/B logs.

---

## Milestones

### `v0.5.0` / `v0.5.1` — Crash-Proof Core, Multi-Gen Bring-Up, Hang Recovery & `O(log N)` `VM_BIND` *(Complete)*
- Rebased seam onto rolling `nvdriver/master` (`14b63215`, 21 `EXPORT_SYMBOL`s), including Blackwell coherent-semaphore GPFIFO headroom tracking, `nv_rs_nvk_vas_unmap_sparse`, and CTA compute preemption (`nv_rs_nvk_compute_preempts`).
- Dynamic/large pools (`128` VAS, `256` channels, `65536` `VM_BIND` ops, `1024` syncobjs), `only_bdf` multi-GPU filter, `GEM_PLACE` (`0x5f`), and sub-BO mmap offsets.
- Overlap-only sync `VM_BIND` drain, `O(log N)` VMA interval tree + `shared_vmas` list, and sparse VA region interval tree (fixing `Xid 31 FAULT_PTE` after `vkQueueBindSparse` unbinds + full sparse PDE teardown).
- Real GPU hang recovery (`STOP_CHANNEL` + `FIFO_DISABLE_CHANNELS` preempt/rewind + per-channel poisoning → `-ECANCELED` + sibling-channel isolation + clean `SIGKILL` teardown).
- Full `dma_resv` implicit sync, real `PTIMER`, live `GRAPH_UNITS`, 2 MiB / 64 KiB alignment, and multi-gen `SCLASS` (`TU1xx`/`GA10x`/`AD10x`/`Hopper`/`GB20x`).
- **Gate:** Verified on physical `GA104`, `GB206`, and `GB203` (`9/9` suite PASS, `nvk_v050_torture` `6/6` PASS, `0` Xids, clean `rmmod`).

### `v0.6.0` — Zero-Stutter AAA Frame-Pacing & Memory Architecture *(Active)*
- Per-channel lock-free `EXEC` submission (off global `RmapiNodeLockGuard`, eliminating `VM_BIND`-blocks-`EXEC` spikes).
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
