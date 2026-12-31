# `nvidia-rs-nvk` `v0.5.0` Physical-Silicon Verification (`GA104` / `z17`)

**Date:** 2026-12-31  
**`nvdriver` baseline:** `5a4be19d` + `seam/nvdriver-master/` (`9f7b7fcb`, 19 `EXPORT_SYMBOL`s, `check_kernel_module.py` 19/19 PASS, `largest_stack=1016`, zero `memcpy`/`memset`/`memmove`)  
**Hardware:** MSI RTX 3070 Ti Laptop GPU (`GA104`, `10de:24a0`, `rev a1`, 8 GiB ReBAR1, `0000:01:00.0` + `.1`) in rootless VFIO on `z17` (`7.2.15+kali-amd64`, GCC 16, GSP `580.178.04`, unmodified Mesa `26.1.6` `libvulkan_nouveau.so`). Zero `nouveau.ko`, zero proprietary Vulkan userspace.

## Live `GA104` Results (`nvk-v050-ga104-r3`, `7.47 s` end-to-end, `state: passed`)

- **Multi-Gen Auto-Discovery (`dmesg`):**
  `nvidia_rs_nvk: registered DRM "nouveau" 1.4.3 for gpu_id=0x100 chip=GA104 (0x174 rev 0xa1) pci=0000:01:00.0 vram=7705/8192 MiB bar1=8192 MiB gu=0x1706 cls=c797/c7c0/c7b5/a140 irq=1 zcull=live(368x32 aliquots=5120 ctxsw=987136)`
- **Mesa `26.1.6` NVK Vulkan 1.4 Smoke (Pre-Torture & Post-Recovery):**
  - `VK_DEVICE name="NVIDIA GeForce RTX 3070 Ti Laptop GPU (NVK GA104)" vendor=0x10de device=0x24a0 api=1.4.354 match=drm`
  - Pre-torture: `VK_TRANSFER_OK`, `VK_COMPUTE_OK`, `VK_GRAPHICS_OK extent=64x64 depth_fmt=129 bg=2304 green=1024 red=768 fnv1a=0x49850bc5` (**bit-identical to `GB203` & Stock**)
  - Post-recovery (immediately after live GPU hang + `SIGKILL` torture): **bit-identical `fnv1a=0x49850bc5` PASS**
- **`nvk_async_sched_test`:** `PASS` (`pipelined_execs=16`, `tl_bind=2`, `tl_exec=16`)
- **`nvk_sparse_vmbind_test`:** `PASS` (`ZCULL_LIVE w=368 h=32 pix_per_aliq=5888 aliquots=5120 ctxsw=987136/4096`)
- **`nvk_v050_torture` (`6/6 PASS`):**
  1. `T1_PTIMER_IDENTITY_PASS` — `chip=0x174`, `gu=0x1706` (`23 TPC / 6 GPC`), `fb=7705MiB`, hardware `PTIMER` delta `20202 µs` across `usleep(20000)`.
  2. `T2_SCALE_PASS` — `24` concurrent DRM fds × `2` channels = `48` live hardware channels simultaneously (breaking old `16` VAS / `32` channel static caps).
  3. `T3_GPFIFO_BURST_PASS` — `bo2m_off=0x2200000` (`2M=1`), `bo64k_off=0x2040000` (`64K=1`), `16 × 400 = 6,400` pipelined GPFIFO pushes in flight (>4,096 ring size) paced cleanly with zero overflow.
  4. `T4_DMA_RESV_SYNC_PASS` — `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` signaled cleanly + `NOUVEAU_GEM_CPU_PREP` returned `0`.
  5. `T5_HANG_RECOVERY_PASS` — injected infinite `SEM_ACQ_CIRC_GEQ` hang on Channel A, ran healthy Channel B concurrently during hang, TDR preempted & banned Channel A at `1567 ms` (`STOP_CHANNEL` + `FIFO_DISABLE_CHANNELS` `bRewindGpPut=1`), subsequent `EXEC` on Channel A returned `-ECANCELED (-125)`, Channel B continued cleanly.
  6. `T6_SIGKILL_TEARDOWN_PASS` — `SIGKILL` mid-hang reaped in `1381 ms`, fresh client ran cleanly right after, `0` Xid 31 fault storms.
- **Fence & Unload Telemetry:**
  - `irq_events=85`, `irq_signals=88`, `fast_signals=10`, **`watchdog_signals=0`, `poll_signals=0`** (`100.0%` hardirq/fast), `hang_recoveries=2`.
  - Clean `rmmod nvidia_rs_nvk` + clean `rmmod nvidia_rs` (`in use at teardown = 0x12000` baseline, `booter-unload: result 0`).
