# `nvidia_rs` + `nvidia_rs_nvk` (`drm_sched`) + Mesa `26.3.2` NVK Field Report on `GB203` (2026-12-29)

**Stack Under Test:** `nvidia_rs.ko` (`ga10x_gsp_rm=620.85.02`) + `nvidia_rs_nvk.ko` (`0.3.0`, branch `exp/nvidia-rs-nvk-skeleton`, commit `eababb13`) + Linux `gpu-sched.ko` + Mesa `26.3.2` NVK (`libvulkan_nouveau.so`). Zero `nvidia.ko`, zero `nouveau.ko`, zero proprietary Vulkan/CUDA userspace.  
**Hardware:** Dual RTX 5070 Ti (`GB203`, `SM120`, `10de:2c05`) — `0000:0c:00.0` (ASUS) & `0000:0d:00.0` (MSI) in rootless VFIO (`7.3.8-1-cachyos`, `--rombar-off`).

## 1. Linux `drm_sched` Async `EXEC` + Async `VM_BIND` + Cross-GPU `VRAM_BAR1` P2P Shaders (`0000:0c:00.0` + `0000:0d:00.0`)
- **Log:** `dual-0c-0d-drmsched-p2p-shader-{serial.log,report.json}` (`passed: true`, `clean_unload: true`, `52.7 s`, kernel VRAM teardown `0x24000` on both GPUs).
- **Async `drm_sched` + `DRM_NOUVEAU_VM_BIND_RUN_ASYNC` + Timeline `drm_syncobj` (`nvk_async_sched_test`):**
  - `renderD128` (`0c:00.0`): **PASS** (`16` pipelined cross-channel async `EXEC`s, `submit_us=9638`, `total_us=13667`, `tl_bind=2`, `tl_exec=16`).
  - `renderD129` (`0d:00.0`): **PASS** (`16` pipelined cross-channel async `EXEC`s, `submit_us=4924`, `total_us=14791`, `tl_bind=2`, `tl_exec=16`).
- **Mesa `26.3.2` NVK Vulkan 1.4 Transfer + Compute + 3D Depth Draw (`nvk_vulkan_smoke` over `drm_sched`):**
  - Both `renderD128` and `renderD129`: **PASS** (`extent=64x64 depth_fmt=129 bg=2304 green=1024 red=768 fnv1a=0x49850bc5`).
- **Bidirectional Cross-GPU `VRAM_BAR1` P2P Vulkan Compute Shaders (`nvk_p2p_shader_test`):**
  - Producer GPU writes `16,384` `uint32`s (`64 KiB`) into `DEVICE_LOCAL` (`prod_mt=0`, `flags=0x1`) GDDR7 VRAM via SPIR-V compute shader -> exports `VRAM_BAR1` `dma-buf` (`vkGetMemoryFdKHR`) -> Consumer GPU imports via `VK_EXT_external_memory_dma_buf` into Blackwell MMU PTEs -> Consumer SM compute shader reads peer GDDR7 directly over PCIe BAR1 (`x3130` switch) and transforms `src[i]*3 + 0x1337`:
  - **`GPU0 -> GPU1` (`0c -> 0d`):** **PASS** (`16384/16384` bit-exact, `mismatches=0`, `fnv1a=0x8ade1dc5`, `45.4 ms`).
  - **`GPU1 -> GPU0` (`0d -> 0c`):** **PASS** (`16384/16384` bit-exact, `mismatches=0`, `fnv1a=0xd1959dc5`, `37.0 ms`).

## 2. `vkpeak` + `llama.cpp` Vulkan (`ggml-vulkan`): 100% Open NVK vs Proprietary NVIDIA `620.85.02` (`0000:0d:00.0`)
- **Open NVK Log:** `open-nvk-vkpeak-llama-0d-{serial.log,report.json}` (`passed: true`, `clean_unload: true`, `228.9 s`, `teardown=0x24000`).
- **Stock `620.85.02` Log:** `stock-620-vkpeak-llama-0d-{serial.log,report.json}` (`clean_unload: true`; `vkpeak` hit the 120s timeout after `bf16-matrix`, all `llama.cpp` tests exited `0`).

| Metric (`0000:0d:00.0` `GB203`) | 100% Open (`nvidia_rs` + `nvidia_rs_nvk` + Mesa `26.3.2` NVK) | Proprietary NVIDIA `620.85.02` Vulkan | Open / Stock |
|---|---|---|---|
| `vkpeak` `fp32-scalar` | `24,727.98 GFLOPS` | `33,924.87 GFLOPS` | `72.9%` |
| `vkpeak` `fp32-vec4` | `30,650.74 GFLOPS` | `36,694.54 GFLOPS` | `83.5%` |
| `vkpeak` `fp16-scalar` | `24,243.16 GFLOPS` | `50,750.71 GFLOPS` | `47.8%` |
| `vkpeak` `fp16-vec4` | **`47,776.20 GFLOPS`** | `34,534.51 GFLOPS` | **`138.3%`** |
| `vkpeak` **`fp16-matrix`** (Tensor Cores) | **`200,725.50 GFLOPS`** | `202,870.52 GFLOPS` | **`98.9%`** |
| `vkpeak` `fp64-scalar` / `fp64-vec4` | `802.47 / 797.02 GFLOPS` | `802.69 / 798.50 GFLOPS` | **`99.97% / 99.8%`** |
| `vkpeak` `int32-vec4` / `int16-vec4` | `24,805.51 / 23,814.74 GIOPS` | `24,984.27 / 25,046.61 GIOPS` | **`99.3% / 95.1%`** |
| `vkpeak` **`int8-matrix`** (Tensor Cores) | **`392,000.30 GIOPS`** | `405,657.18 GIOPS` | **`96.6%`** |
| `vkpeak` `copy-h2d` / `copy-d2h` / `copy-d2d` | `14.88 / 15.51 / 383.09 GB/s` | *(timed out before copy)* | PCIe 4.0 x8 + GDDR7 |
| `ggml_vulkan` capabilities | `rebar=1 fp16=1 int_dot=1 KHR_coopmat` | `rebar=1 fp16=1 bf16=1 fp4=1 NV_coopmat2v` | — |
| `smollm2-135m` greedy SHA-256 | `71919c36a455ac61...0e487c27d0c9` | `71919c36a455ac61...0e487c27d0c9` | **BIT-EXACT** |
| `smollm2-135m` `pp512` | **`14,134.03 ± 158.38 t/s`** | `11,435.86 ± 477.68 t/s` | **`123.6%`** |
| `smollm2-135m` `tg128` | `408.52 ± 43.30 t/s` | `604.40 ± 15.22 t/s` | `67.6%` |
| `qwen2.5-7b` greedy SHA-256 | `b0f6c680f22020cb...0ae854fc5afa8e` | `b0f6c680f22020cb...0ae854fc5afa8e` | **BIT-EXACT** |
| `qwen2.5-7b` `pp512` | `1,908.02 ± 6.87 t/s` | `7,000.72 ± 276.16 t/s` | `27.3%` (`KHR_coopmat` vs `NV_coopmat2v`) |
| `qwen2.5-7b` `tg128` | **`90.70 ± 0.04 t/s`** | `153.72 ± 3.81 t/s` | `59.0%` |
