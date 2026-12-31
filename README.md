# `nvidia-rs-nvk` (`v0.5.0`)

Decoupled out-of-tree Linux DRM companion module (`nvidia_rs_nvk.ko`) that exposes the Nouveau `1.4.3` (`VM_BIND` / `EXEC` / `NVIF` / `PRIME`) UAPI on top of [`nvdriver`](https://github.com/nvdriver/nvdriver) (`nvidia_rs.ko`), letting **unmodified distro Mesa NVK + NAK + Zink** run on NVIDIA Turing / Ampere (`GA104`) / Ada / Blackwell (`GB203`) silicon with **zero `nouveau.ko` and zero proprietary NVIDIA userspace libraries**.

See [`ROADMAP.md`](ROADMAP.md) for the path to a unified zero-proprietary Atomic KMS + high-end gaming + `rust-gpu` inference stack.

## Architecture

Upstream `nvdriver` keeps `nvidia_rs.ko` focused on clean-room Rust RM/UVM/modeset parity for the NVIDIA userspace stack (closing `#2380` as out of scope). `nvidia-rs-nvk` respects that boundary by living as a standalone companion repository with a minimal, auditable seam:

```text
Unmodified Mesa 26.3.2 (NVK Vulkan 1.4 + NAK + Zink OpenGL 4.6)
                          │  DRM "nouveau" 1.4.3 UAPI
                          ▼
        kmod/nvidia_rs_nvk.ko (2,486 LOC, out-of-tree C)
          • Linux drm_gpu_scheduler (exec_sched + bind_sched)
          • Hardirq dma_fence signaling + binary/timeline drm_syncobj
          • Sparse / partial-unmap VM_BIND interval splitting
          • Physical GDDR7 VRAM (16 GiB ReBAR1 1:1) + GART sysmem
          • Bidirectional PRIME dma-buf (BAR1 P2P + .vmap/.vunmap)
                          │  15 EXPORT_SYMBOLs (38 upstream lines + nvk_ffi.rs)
                          ▼
        nvdriver / nvidia_rs.ko (clean-room #![no_std] Rust)
          • Blackwell MMU v3 (5-level PTEs, BlockLinear kind 0x06, sparse)
          • 0xa06c TSG + 0xca6f GPFIFO + 0xce97/0xcec0/0xcab5/0x902d/0xcd40
          • Host WFI + SYS_MEMBAR + SEM_EXECUTE + NON_STALL_INTERRUPT (0x20)
          • ga10x_events MSI/MSI-X hardirq dispatch + live 0x2080_1206 ZCULL
```

## Verified Physical-Silicon Results (`2× RTX 5070 Ti` / `GB203` / `SM120`)

All runs executed on physical `GB203` (`10de:2c05`, Linux `7.3.8-1-cachyos`, `LLVM=1`, IBT enforced, `ga10x_gsp_rm=620.85.02`, Mesa `26.3.2` `libvulkan_nouveau.so` + `zink_dri.so`, zero `nouveau.ko`, zero proprietary NVIDIA userspace):

| Workload (`GB203`) | `nvidia_rs` + `nvidia_rs_nvk 0.4.0` + Mesa `NVK`/`Zink` | Stock NVIDIA `620.85.02` Vulkan |
|---|---|---|
| Vulkan 1.4 Transfer + Compute + 3D Depth (`nvk_vulkan_smoke`) | **PASS** (`fnv1a=0x49850bc5`, 4-way bit-identical) | **PASS** (`fnv1a=0x49850bc5`) |
| Hardirq fence round-trip (`500` iters, `0d:00.0`) | **`p50 = 25.43 µs`** (`35.4k–38.9k submits/s`, `3,630/3,631` MSI/MSI-X hardirq) | — |
| `vkpeak` `fp16-matrix` / `int8-matrix` / `fp16-vec4` | **`200.7 TFLOPS` (`98.9%`) / `392.0 TOPS` (`96.6%`) / `47.8 TFLOPS` (`138.3%`)** | `202.9 TFLOPS` / `405.7 TOPS` / `34.5 TFLOPS` |
| Single-GPU `llama-bench` `smollm2-135m` (`pp512` / `tg128`) | **`15,840.70 t/s` (`+38.5%`) / `518.11 t/s`** (bit-exact SHA-256) | `11,435.86 t/s` / `604.40 t/s` |
| Dual-GPU `VRAM_BAR1` P2P Compute Shader (`64 MiB`, `0c↔0d`) | **`13.213 / 13.218 GB/s`**, `0` mismatches (~85% PCIe 4.0 x8 wire rate) | **FAIL** (`__nv_drm_gem_nvkms_prime_dup` error) |
| Dual-GPU `llama.cpp` Vulkan `-sm layer` (`qwen2.5-7b` & `smollm2-135m`) | **Bit-exact SHA-256**, `34,764` hardirq fences, clean unload | Bit-exact SHA-256 *(segfaulted in `libnvidia-glvkspirv.so.620.85.02` on teardown)* |
| Zero-proprietary Wayland + OpenGL 4.6 desktop (`0c:00.0`) | **PASS** — `Hyprland` (`vkms`), `Xwayland` `glxinfo` **OpenGL 4.6 Core/Compat** (`Zink` on `NVK`, `16384 MB`), `vkcube`, `mpv` Vulkan & GL (`843` IRQ + `1` fast, `0` watchdog) | — |
| 5-cycle concurrent multi-client endurance (`0d:00.0`) | **5/5 PASS** (`7.99 s`, `10/10` concurrent `0x49850bc5`, `925/925` IRQ/fast, `0` leaks, `clean_unload: true`) | — |

Full per-run logs and tables: [`docs/VERIFICATION_GA104_v0.5.0.md`](docs/VERIFICATION_GA104_v0.5.0.md), [`docs/BENCHMARKS_GB203_v0.4.0.md`](docs/BENCHMARKS_GB203_v0.4.0.md), [`docs/BENCHMARKS_GB203_v0.3.0.md`](docs/BENCHMARKS_GB203_v0.3.0.md), and [`docs/DESIGN.md`](docs/DESIGN.md).

## Repository Layout

- [`kmod/`](kmod/) — Standalone out-of-tree `nvidia_rs_nvk.ko` (`nvidia_rs_nvk.c`, `Kbuild`, `Makefile`).
- [`seam/nvdriver-master/`](seam/nvdriver-master/) — `v0.5.0` 19-symbol `nvk_ffi.rs` + minimal upstream patch (`0001-nvk-ffi-seam.patch`) + `apply.sh` verified against `nvdriver` `master` (`5a4be19d`).
- [`seam/nvdriver-v0.5.0/`](seam/nvdriver-v0.5.0/) — Archived `v0.4.0` 15-symbol seam for `nvdriver` `v0.5.0` (`be3dcf1c`).
- [`tests/`](tests/) — Hardware validation, hang-recovery torture & benchmark probes (`nvk_vulkan_smoke`, `nvk_v050_torture`, `nvk_async_sched_test`, `nvk_sparse_vmbind_test`, `nvk_irq_lat_bench`, `nvk_prime_probe`, `nvk_p2p_shader_test`, `nvk_p2p_bw_bench`, and GLSL compute shaders).
- [`docs/`](docs/) — Wire protocol design notes and `GA104` / `GB203` hardware verification reports.
- [`ROADMAP.md`](ROADMAP.md) — Milestone plan toward unified Atomic KMS, AAA gaming stability, and `rust-gpu` inference.

## Build & Load Quickstart

> **Safety note:** Always validate experimental kernel modules inside a disposable VFIO VM before touching bare-metal hosts.

### 1. Apply the 15-symbol seam to `nvdriver` `v0.5.0` (`be3dcf1c`) and build `nvidia_rs.ko`

```bash
./seam/nvdriver-v0.5.0/apply.sh --check /path/to/nvdriver
./seam/nvdriver-v0.5.0/apply.sh /path/to/nvdriver

make -C /path/to/nvdriver/src/nvidia LLVM=1 -j$(nproc)
make -C /lib/modules/$(uname -r)/build M=/path/to/nvdriver/kernel-open LLVM=1 NV_KERNEL_MODULES="nvidia" -j$(nproc)
python3 /path/to/nvdriver/tools/check_kernel_module.py \
    /path/to/nvdriver/kernel-open/nvidia/nv-rust.o_binary \
    /path/to/nvdriver/kernel-open/nvidia_rs.ko
```

### 2. Build `nvidia_rs_nvk.ko` out-of-tree

```bash
make -C kmod NV_RS_SRC=/path/to/nvdriver LLVM=1 -j$(nproc)
```

### 3. Build the test suite

```bash
make -C tests -j$(nproc)
# If vulkan/vulkan.h lives in a custom SDK path:
# make -C tests VK_CFLAGS="-I/path/to/vk-sdk/include" -j$(nproc)
```

### 4. Load inside your VFIO guest & point Mesa NVK / Zink at it

```bash
insmod /path/to/nvdriver/kernel-open/nvidia_rs.ko ga10x_gsp_rm=620.85.02 force_p2p=0x11 dyn_bar1_p2p=1
modprobe gpu-sched
insmod kmod/nvidia_rs_nvk.ko irq_driven_fences=1

export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nouveau_icd.json
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nouveau_icd.json
export NVK_I_WANT_A_BROKEN_VULKAN_DRIVER=1

# Optional: run OpenGL 4.6 / GLES 3.2 via Mesa Zink on top of NVK
export MESA_LOADER_DRIVER_OVERRIDE=zink
export GALLIUM_DRIVER=zink
export __GLX_VENDOR_LIBRARY_NAME=mesa
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json

./tests/nvk_vulkan_smoke /dev/dri/renderD128
```

## Module Parameters (`nvidia_rs_nvk.ko`)

| Parameter | Default | Description |
|---|---|---|
| `compat_nouveau_name` | `1` | Report DRM driver name `"nouveau"` `1.4.3` for unmodified Mesa NVK discovery (`0` reports `"nvidia-rs-nvk"`). |
| `irq_driven_fences` | `1` | Signal async `drm_sched` fences directly from GPU non-stall MSI/MSI-X hardirqs (`0` forces `poll_wq` A/B mode). |
| `job_timeout_ms` | `5000` | GPU hang-recovery (`drm_sched` TDR) timeout in milliseconds. |
| `trace_ioctls` | `0` | Log NVK bridge ioctl traffic to `dmesg`. |

## License

Dual-licensed under **MIT** or **GPL-2.0-only** (see [`LICENSE`](LICENSE)).
