# `nvidia-rs-nvk` `v0.5.1` Physical-Silicon Verification (`GB206` & `GB203`)

Verified on **2027-01-01** in disposable KVM/VFIO guests on Linux `7.3.8-1-cachyos` (`LLVM=1`, IBT enforced), against rolling `nvdriver/nvdriver` `master` (`14b63215`) + the 21-symbol `seam/nvdriver-master/` patch (`ga10x_gsp_rm=620.85.02`, `check_kernel_module.py` 19/19 PASS, `largest_stack=1016`, `ibt_gate_enforced=true`, 0 `memcpy`/`memset`).

## Summary Matrix

| Test / Probe | RTX 5060 Ti (`GB206`, `10de:2d04`) | RTX 5070 Ti (`GB203`, `10de:2c05`) |
|---|---|---|
| Registration | `GB206 (0x1b6)`, `gu=0x1203`, `vram=15725/16311 MiB`, `zcull=live(288x32)` | `GB203 (0x1b3)`, `gu=0x2306`, `vram=15717/16303 MiB`, `zcull=live(560x32)` |
| `nvk_compute_preempt_test` | **6/6 PASS** (`PREEMPTS_GROUPS=1` on active GR TSGs) | **6/6 PASS** (`PREEMPTS_GROUPS=1` on active GR TSGs) |
| `nvk_async_sched_test` | **PASS** (`16` pipelined execs, `tl_bind=2`, `tl_exec=16`) | **PASS** (`16` pipelined execs, `tl_bind=2`, `tl_exec=16`) |
| `nvk_sparse_vmbind_test` | **PASS** (live ZCULL, partial `-ENOENT`, `nv_rs_nvk_vas_unmap_sparse` + re-create) | **PASS** (live ZCULL, partial `-ENOENT`, `nv_rs_nvk_vas_unmap_sparse` + re-create) |
| `nvk_bind_overlap_test` | **PASS** (`disjoint=0.060 ms`, `overlap=600.752 ms`) | **PASS** (`disjoint=0.033 ms`, `overlap=600.836 ms`) |
| `nvk_bind_cost_bench` (`0 → 16,000` live VMAs) | Flat `O(log N)`: `map 46.3→46.4 µs`, `unmap 46.3→46.4 µs`, `exec 1.6→1.9 µs` | Flat `O(log N)`: `map 27.8→27.7 µs`, `unmap 27.7→27.6 µs`, `exec 1.7→1.6 µs` |
| `nvk_vulkan_smoke` (NVK Vulkan 1.4) | **PASS** (`VK_TRANSFER_OK`, `VK_COMPUTE_OK`, `fnv1a=0x49850bc5`) | **PASS** (`VK_TRANSFER_OK`, `VK_COMPUTE_OK`, `fnv1a=0x49850bc5`) |
| `nvk_sparse_unbind_test` (`vkQueueBindSparse`) | **PASS** (5/5 bind/fill/unbind/rebind zero-readback checks) | **PASS** (5/5 bind/fill/unbind/rebind zero-readback checks) |
| `nvk_irq_lat_bench` (500 iters) | `p50=42.98 µs` (`22,614 submits/s`) | `p50=30.86 µs` (`31,514 submits/s`) |
| `nvk_v050_torture` (6/6 subtests) | **PASS** (48 live chans, 6,400-push burst, `dma_resv`, TDR `5508 ms` `-125`, `SIGKILL` `2025 ms`) | **PASS** (48 live chans, 6,400-push burst, `dma_resv`, TDR `5198 ms` `-125`, `SIGKILL` `2021 ms`) |
| Fence stats (`irq` / `fast` / `watchdog` / `poll`) | `1,457 / 2 / 0 / 0` (`hang_recoveries=1`) | `1,455 / 4 / 0 / 0` (`hang_recoveries=1`) |
| `NVRM: Xid` & clean `rmmod` | **`0` Xids**, `NVK_BRIDGE_RMMOD_OK` + `NV_RS_VFIO_RMMOD_OK` | **`0` Xids**, `NVK_BRIDGE_RMMOD_OK` + `NV_RS_VFIO_RMMOD_OK` |
