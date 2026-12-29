# `nvidia_rs_nvk` `v0.4.0` Live `GB203` VFIO Sprint Report (2026-12-29)

**Commit:** `2bd602cd` (branch `exp/nvidia-rs-nvk-skeleton`, based on `nvdriver` `v0.5.0` `be3dcf1c`)  
**Stack:** `nvidia_rs.ko` (`ga10x_gsp_rm=620.85.02`, `check_kernel_module.py` 19/19 PASS, `largest_stack=1024`, zero `memcpy`/`memset`) + `nvidia_rs_nvk.ko` (`0.4.0`, 0 warnings) + Linux `gpu-sched.ko` + Mesa `26.3.2` `NVK`/`NAK` + `Zink`. Zero `nouveau.ko`, zero proprietary NVIDIA userspace.  
**Hardware:** Dual RTX 5070 Ti (`GB203`, `SM120`, `10de:2c05`) — `0000:0c:00.0` (ASUS, Group 30) & `0000:0d:00.0` (MSI, Group 31) in rootless VFIO (`7.3.8-1-cachyos`, `--rombar-off`).

---

## 1. What `v0.4.0` Stabilized in the Companion Seam (`38` Upstream Lines + `nvk_ffi.rs`)

- **True Hardirq Non-Stall Fence Signaling:** Emits `NVC56F_NON_STALL_INTERRUPT` (`0x20`) right after `SEM_EXECUTE_OPERATION_RELEASE` in `nv_rs_nvk_chan_exec`, arms MSI/MSI-X via `ga10x_events::arm(g)` on `nv_rs_nvk_irq_register`, reads each channel's coherent DMA semaphore lock-free via `nv_rs_nvk_chan_seq_read`, and calls `dma_fence_signal()` directly from hardirq (`nvk_nonstall_irq_cb`, with a 20 ms `delayed_work` safety watchdog).
- **Live GSP-RM `ZCULL` Query (`0x2080_1206`):** Replaces hardcoded `GB203` constants with live `NV2080_CTRL_CMD_GR_GET_ZCULL_INFO` (`w=560 h=32 pix_per_aliq=5973 aliquots=5120 mult=192 hdr=384/2304 subr=16 ctxsw=987136/4096`).
- **Sparse & Partial-Unmap `VM_BIND` Interval Splitting:** `nvk_vma_punch_hole()` splits/trims/drops overlapping VMAs cleanly across sparse overlays, partial unmaps, and overlapping remaps with exact `drm_gem_object` refcounting.
- **CPU/KMS `dma-buf` `.vmap`/`.vunmap`:** Supports both BAR1 VRAM (`ioremap_wc`) and GART (`vmap`) for scanout consumers like `vkms`.

---

## 2. Live `GB203` Silicon Results

### A. Hardirq Fences vs `poll_wq` A/B (`0000:0d:00.0`, `s1-irq-ab-0d-{serial.log,report.json}`)
- **Result:** `passed: true`, `guest_run_rc: 0`, `clean_unload: true`, `teardown=0x24000`.
- **Hardirq signaling proof:** `irq_events=3214`, `irq_signals=3630`, `fast_signals=0`, `watchdog_signals=1`, `poll_signals=0` (`99.97%` signaled directly from GPU MSI/MSI-X hardirq).

| Metric (`0000:0d:00.0`) | `v0.4.0` Hardirq (`irq_driven_fences=1`) | `poll_wq` Control (`irq_driven_fences=0`) | Earlier `v0.3.0` (`eababb13`) |
|---|---|---|---|
| Micro-dispatch round-trip (`500` iters) `p50` | **`25.43 µs`** (`35,443/s`) | `26.92 µs` (`36,698/s`) | — |
| `llama-bench` `smollm2-135m` `pp512` | **`15,840.70 ± 41.12 t/s`** (+38.5% vs Stock `620.85.02`) | `15,919.09 ± 30.99 t/s` | `14,134.03 t/s` |
| `llama-bench` `smollm2-135m` `tg128` | **`518.11 ± 25.38 t/s`** (+5.3% vs `poll_wq`, +26.8% vs `v0.3.0`) | `492.10 ± 7.76 t/s` | `408.52 t/s` |

### B. Zero-Proprietary Desktop: `Hyprland` + `Zink` OpenGL 4.6 + `NVK` Vulkan 1.4 (`0000:0c:00.0`, `s2-zink-hyprland-0c-{serial.log,report.json}`)
- **Result:** `passed: true`, `guest_run_rc: 0`, `clean_unload: true`, `17.36 s`, `teardown=0x24000`.
- **Loaded modules:** `nvidia_rs`, `gpu_sched`, `nvidia_rs_nvk`, `vkms` (zero `nouveau.ko`, zero proprietary NVIDIA kernel/userspace libs).
- **Verified stack:**
  - `EGL 1.5` (`Mesa Project`) + `GLES 3.2` FBOs (`XRGB8888`/`ARGB8888` `0x8cd5 COMPLETE`) + `eglDupNativeFenceFDANDROID`
  - `Hyprland` (`WAYLAND_DISPLAY=wayland-1`, rendering on `/dev/dri/renderD128` via `Zink`/`NVK`, `vkms` `Virtual-1` scanout)
  - `Xwayland :99` `glxinfo -B`: **`OpenGL 4.6 (Core & Compat) Mesa 26.3.2`**, `zink Vulkan 1.4(NVIDIA GeForce RTX 5070 Ti (NVK GB203) (MESA_NVK))`, `direct rendering: Yes`, `16384 MB`
  - `vkcube --wsi wayland --present_mode 0 --c 30`: **`VKCUBE_RC=0`**
  - `mpv` Wayland Vulkan (`waylandvk`) & OpenGL over Zink (`wayland`): **`MPV_VK_RC=0`**, **`MPV_GL_RC=0`**
  - **Fence stats:** `irq_events=788`, `irq_signals=843`, `fast_signals=1`, **`watchdog_signals=0`**, `poll_signals=0` (`100.0%` IRQ/fast).

### C. Dual-`GB203` (`0000:0c:00.0` + `0000:0d:00.0`) Cross-GPU `VRAM_BAR1` P2P Shader BW & `llama.cpp` Vulkan A/B
- **Open NVK `0.4.0` Log:** `s3-dual-nvk-0c0d-{serial.log,report.json}` (`passed: true`, `guest_run_rc: 0`, `clean_unload: true`, `125.8 s`, `teardown=0x24000` on both GPUs; `gpu0: irq_signals=12367 fast=2 watchdog=0`, `gpu1: irq_signals=22397 fast=5 watchdog=8`, `poll=0`).
- **Stock `620.85.02` Log:** `s3-dual-stock-0c0d-{serial.log,report.json}` (`clean_unload: true`, `158.3 s`; rejected cross-GPU VRAM `dma-buf` P2P AND segfaulted inside `libnvidia-glvkspirv.so.620.85.02` during `qwen2.5-7b` `llama-bench` teardown).

| Dual-`GB203` Metric | 100% Open (`nvidia_rs` + `nvidia_rs_nvk 0.4.0` + Mesa `26.3.2` NVK) | Proprietary NVIDIA `620.85.02` Vulkan |
|---|---|---|
| Cross-GPU `VRAM_BAR1` P2P Shader (`64 KiB`) | `0.704 GB/s` (`0c→0d`) / `0.669 GB/s` (`0d→0c`), `0` mismatches | **FAIL** (`__nv_drm_gem_nvkms_prime_dup` error) |
| Cross-GPU `VRAM_BAR1` P2P Shader (`1 MiB`) | `1.553 GB/s` (`0c→0d`) / `1.561 GB/s` (`0d→0c`), `0` mismatches | **FAIL** |
| Cross-GPU `VRAM_BAR1` P2P Shader (`16 MiB`) | `1.652 GB/s` (`0c→0d`) / `2.002 GB/s` (`0d→0c`), `0` mismatches | **FAIL** |
| Cross-GPU `VRAM_BAR1` P2P Shader (`64 MiB`) | **`13.213 GB/s` (`0c→0d`) / `13.218 GB/s` (`0d→0c`)**, `0` mismatches | **FAIL** |
| Dual `qwen2.5-7b` (`-sm layer`) greedy SHA-256 | `b0f6c680f22020cb...0ae854fc5afa8e` (**BIT-EXACT**) | `b0f6c680f22020cb...0ae854fc5afa8e` |
| Dual `smollm2-135m` (`-sm layer`) greedy SHA-256 | `71919c36a455ac61...0e487c27d0c9` (**BIT-EXACT**) | `71919c36a455ac61...0e487c27d0c9` |
| Dual `qwen2.5-7b` (`-sm layer`) `pp512` / `tg128` | `1,881.76 ± 0.85` / `88.50 ± 0.17 t/s` (`KHR_coopmat`, clean exit) | `5,422.19 ± 3342.36` / `146.50 ± 0.33 t/s` *(segfaulted on teardown)* |
| Dual `smollm2-135m` (`-sm layer`) `pp512` / `tg128` | `6,063.09 ± 3611.22` / `449.80 ± 4.41 t/s` | `10,781.21 ± 225.55` / `511.24 ± 153.27 t/s` |
| Sparse `VM_BIND` + Live `ZCULL` (`renderD128` & `129`) | **PASS** both GPUs (`ctxsw=987136/4096`) | n/a |

### D. 5-Cycle Concurrent Multi-Client Endurance (`0000:0d:00.0`, `s4-endurance-0d-{serial.log,report.json}`)
- **Result:** `5/5 PASS` in `7.99 s`, `clean_unload: true`, `teardown=0x24000`.
- Every cycle ran `insmod` → `nvk_sparse_vmbind_test` → `nvk_async_sched_test` → **2× concurrent `nvk_vulkan_smoke` (`fnv1a=0x49850bc5` on all 10 runs)** → `nvk_irq_lat_bench 100` (`p50=24.76–25.77 µs`, up to `38,938 submits/s`) → `rmmod`.
- **Total fences across all 5 cycles:** **`924` hardirq + `1` fast = `925/925` (`100.00%`), `0` watchdog, `0` poll**.
