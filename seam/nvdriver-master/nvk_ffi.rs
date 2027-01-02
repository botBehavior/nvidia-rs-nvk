//! Kernel C-ABI FFI helpers for the decoupled `nvidia_rs_nvk.ko` companion module (`v0.5.1`).
//!
//! Exposes a minimal 21-function surface backed directly by `nvidia_rs.ko`'s
//! live Turing/Ampere/Ada/Hopper/Blackwell MMU (`Ga10xMem`), GSP-RM object
//! manager (`ga10x_objects`), `ga10x_events` hardirq dispatch, hardware PTIMER,
//! and `VF_DOORBELL` submission path:
//!   - `nv_rs_nvk_vas_create` / `nv_rs_nvk_vas_destroy`
//!   - `nv_rs_nvk_vas_map_vram` / `nv_rs_nvk_vas_map_sys` / `nv_rs_nvk_vas_map_sparse` / `nv_rs_nvk_vas_unmap_sparse` / `nv_rs_nvk_vas_unmap`
//!   - `nv_rs_nvk_chan_create` / `nv_rs_nvk_chan_destroy` / `nv_rs_nvk_chan_alloc_obj`
//!   - `nv_rs_nvk_chan_exec` / `nv_rs_nvk_chan_wait` / `nv_rs_nvk_chan_poll`
//!   - `nv_rs_nvk_chan_seq_read` / `nv_rs_nvk_chan_gp_get` / `nv_rs_nvk_chan_recover`
//!   - `nv_rs_nvk_compute_preempts`
//!   - `nv_rs_nvk_irq_register` / `nv_rs_nvk_get_zcull_info` / `nv_rs_nvk_get_gpu_info` / `nv_rs_nvk_read_ptimer`

use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp::{self, DmaBuf};
use crate::ga10x_objects as objs;
use crate::ga10x_scrub::VF_DOORBELL;
use crate::rmapi_node::RmapiNodeLockGuard;
use core::ffi::c_void;
use core::slice;
use core::sync::atomic::{fence, AtomicU32, AtomicUsize, Ordering};
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::ga10x_gsp as fw;
use nv_rs_core::gpu::gv100_ce_scrub as ce;
use nv_rs_core::gpu::kchan;
use nv_rs_core::gpu::uvm_push::host;
use nv_rs_core::gpu_nice::{ComputePreemptMode, CMD_GR_SET_CTXSW_PREEMPTION_MODE};

const EINVAL: i32 = 22;
const ENODEV: i32 = 19;
const ENOENT: i32 = 2;
const ENOMEM: i32 = 12;
const ENOSPC: i32 = 28;
const EAGAIN: i32 = 11;
const EIO: i32 = 5;
const ETIMEDOUT: i32 = 110;
const ECANCELED: i32 = 125;

const MAX_NVK_VAS: usize = 128;
const MAX_NVK_CHANS: usize = 256;
const MAX_OBJ_PER_CHAN: usize = 12;

/// Ring layout inside each channel's 128 KiB coherent DMA buffer (mapped at
/// `RING_VA_BASE + slot * RING_VA_STRIDE`, inside NVK's `0x80_0000_0000`
/// kernel-managed range and well below `KERNEL_CTX_VA_START = 0xf0_0000_0000`):
///   `[0x00000..0x08000)`: 4096 × 8-byte GPFIFO entries
///   `[0x08000..0x1F000)`: 736 × 128-byte trailing host-semaphore push slots
///   `[0x1F000..0x20000)`: 4 KiB semaphore page (`u32` sequence at offset 0)
const RING_VA_BASE: u64 = 0x0000_0080_0000_0000;
const RING_VA_STRIDE: u64 = 0x0010_0000;
const RING_BYTES: u64 = 0x2_0000;
const GPFIFO_ENTRIES: u32 = 4096;
const GPFIFO_OFF: u64 = 0x0000;
const PB_OFF: u64 = 0x8000;
const PB_SLOTS: u32 = 736;
const PB_SLOT_BYTES: u64 = 128;
const SEM_OFF: u64 = 0x1_F000;
const USERD_GPGET_OFF: u64 = 0x88;
const USERD_GPPUT_OFF: u64 = 0x8c;

const NVK_DEVICE_HANDLE: u32 = 0x7e00_0080;
const NVK_SUBDEV_HANDLE: u32 = 0x7e00_2080;
const MAX_NVK_GPUS: usize = 8;

/// Multi-gen GPU identity, real VRAM capacity, live TPC/GPC topology, and
/// primary engine classes exposed to `nvidia_rs_nvk.ko`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NvRsNvkGpuInfo {
    pub vram_total: u64,
    pub vram_usable: u64,
    pub graph_units: u32,
    pub class_gpfifo: u32,
    pub class_3d: u32,
    pub class_compute: u32,
    pub class_copy: u32,
    pub class_i2m: u32,
    pub class_2d: u32,
    pub generic_page_kind: u8,
    pub mmu_v3: u8,
    pub is_gsp_rm: u8,
    pub reserved: u8,
}

#[derive(Clone, Copy)]
struct NvkGpuClient {
    in_use: bool,
    gpu_id: u32,
    client: u32,
}

impl NvkGpuClient {
    const fn empty() -> Self {
        Self {
            in_use: false,
            gpu_id: 0,
            client: 0,
        }
    }
}

static mut NVK_GPU_CLIENTS: [NvkGpuClient; MAX_NVK_GPUS] = [NvkGpuClient::empty(); MAX_NVK_GPUS];

/// Lock-free hardirq callback slot per GPU for `nvidia_rs_nvk.ko`.
struct NvkIrqSlot {
    gpu_id: AtomicU32,
    cb: AtomicUsize,
    ctx: AtomicUsize,
    in_flight: AtomicU32,
}

impl NvkIrqSlot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(u32::MAX),
            cb: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            in_flight: AtomicU32::new(0),
        }
    }
}

static NVK_IRQ_SLOTS: [NvkIrqSlot; MAX_NVK_GPUS] = [const { NvkIrqSlot::empty() }; MAX_NVK_GPUS];

/// Direct kernel VA of each channel's coherent 32-bit completion semaphore word
/// (`ring_cpu + SEM_OFF`). Written on channel creation and cleared to `0` before
/// freeing the DMA ring, allowing hardirq handlers to read completion sequences
/// without touching `RmapiNodeLockGuard`.
static NVK_CHAN_SEM_PTRS: [AtomicUsize; MAX_NVK_CHANS] = [const { AtomicUsize::new(0) }; MAX_NVK_CHANS];

/// Hardirq-safe non-stall notification hook called from `ga10x_events`.
#[inline]
pub(crate) fn dispatch_nonstall_irq(gpu_id: u32, engine_slots: u32) {
    if engine_slots == 0 {
        return;
    }
    let mut i = 0;
    while i < MAX_NVK_GPUS {
        let slot = &NVK_IRQ_SLOTS[i];
        if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            slot.in_flight.fetch_add(1, Ordering::AcqRel);
            let cb_addr = slot.cb.load(Ordering::Acquire);
            if cb_addr != 0 {
                let ctx = slot.ctx.load(Ordering::Acquire) as *mut c_void;
                let cb: unsafe extern "C" fn(*mut c_void, u32) =
                    unsafe { core::mem::transmute(cb_addr) };
                unsafe { cb(ctx, engine_slots) };
            }
            slot.in_flight.fetch_sub(1, Ordering::Release);
            return;
        }
        i += 1;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NvRsNvkPush {
    pub va: u64,
    pub va_len: u32,
    pub flags: u32,
}

#[derive(Clone, Copy)]
struct NvkVasSlot {
    in_use: bool,
    gpu_id: u32,
    client: u32,
    vas_handle: u32,
    root: u64,
}

impl NvkVasSlot {
    const fn empty() -> Self {
        Self {
            in_use: false,
            gpu_id: 0,
            client: 0,
            vas_handle: 0,
            root: 0,
        }
    }
}

struct NvkChanSlot {
    in_use: bool,
    poisoned: bool,
    gpu_id: u32,
    vas_id: u32,
    client: u32,
    root: u64,
    tsg_handle: u32,
    chan_handle: u32,
    engine: u32,
    work_token: u32,
    userd_pa: u64,
    ring_va: u64,
    ring: DmaBuf,
    gp_put: u32,
    gp_tail: u32,
    mark_seq: u32,
    mark_gp_put: u32,
    pb_slot: u32,
    seq: u32,
    scheduled: bool,
    /// GSP-RM accepted compute preemption between thread groups (CTA) for this TSG.
    preempts: bool,
    objs: [(u32, u32); MAX_OBJ_PER_CHAN], // (oclass, handle)
}

impl NvkChanSlot {
    const fn empty() -> Self {
        Self {
            in_use: false,
            poisoned: false,
            gpu_id: 0,
            vas_id: 0,
            client: 0,
            root: 0,
            tsg_handle: 0,
            chan_handle: 0,
            engine: 0,
            work_token: 0,
            userd_pa: 0,
            ring_va: 0,
            ring: unsafe { core::mem::MaybeUninit::zeroed().assume_init() },
            gp_put: 0,
            gp_tail: 0,
            mark_seq: 0,
            mark_gp_put: 0,
            pb_slot: 0,
            seq: 0,
            scheduled: false,
            preempts: false,
            objs: [(0, 0); MAX_OBJ_PER_CHAN],
        }
    }
}

static mut NVK_VAS: [NvkVasSlot; MAX_NVK_VAS] = [NvkVasSlot::empty(); MAX_NVK_VAS];
static mut NVK_CHANS: [NvkChanSlot; MAX_NVK_CHANS] = [const { NvkChanSlot::empty() }; MAX_NVK_CHANS];
static mut NVK_NEXT_SEQ: u32 = 1;

fn next_seq() -> u32 {
    unsafe {
        let s = NVK_NEXT_SEQ;
        NVK_NEXT_SEQ = NVK_NEXT_SEQ.wrapping_add(1).max(1);
        s
    }
}

fn find_vas(gpu_id: u32, vas_id: u32) -> Option<usize> {
    if vas_id == 0 || (vas_id as usize) > MAX_NVK_VAS {
        return None;
    }
    let idx = (vas_id - 1) as usize;
    unsafe {
        let s = &NVK_VAS[idx];
        if s.in_use && s.gpu_id == gpu_id {
            Some(idx)
        } else {
            None
        }
    }
}

fn find_chan(gpu_id: u32, chan_id: u32) -> Option<usize> {
    if chan_id == 0 || (chan_id as usize) > MAX_NVK_CHANS {
        return None;
    }
    let idx = (chan_id - 1) as usize;
    unsafe {
        let c = &NVK_CHANS[idx];
        if c.in_use && c.gpu_id == gpu_id {
            Some(idx)
        } else {
            None
        }
    }
}

fn pick_grce_engine(g: &mut Ga10xGpu) -> Option<u32> {
    let _ = g.ensure_device_info();
    let gr_rl = if g.runlist_valid[1] { g.runlist[1] } else { 0 };
    let engines = &g.engines[..g.num_engines];
    for e in engines {
        if kchan::is_copy_engine(e.rm_engine_type) && e.runlist == u32::from(gr_rl) {
            return Some(e.rm_engine_type);
        }
    }
    for e in 9u32..0x20 {
        if g.runlist_valid[e as usize] && g.runlist[e as usize] == gr_rl {
            return Some(e);
        }
    }
    None
}

fn pick_async_ce_engine(g: &mut Ga10xGpu) -> Option<(u32, u8)> {
    let _ = g.ensure_device_info();
    let exposed = g.mem.exposed_engines();
    ce::select_async_ce_engine(&g.runlist, &g.runlist_valid, |e| exposed.contains(e))
}

fn publish_userd_gp_put(g: &mut Ga10xGpu, userd_pa: u64, put: u32) -> Result<(), i32> {
    let at = userd_pa + USERD_GPPUT_OFF;
    if g.mem.flush_mode == fw::SysmembarFlush::LegacyUflush && g.mem.wc_wr32(at, put) {
        return Ok(());
    }
    g.mem.try_wr32(at, put)?;
    let _ = g.mem.try_rd32(at)?;
    g.fb_flush()
}

fn reset_chan_fields(c: &mut NvkChanSlot) {
    c.in_use = false;
    c.poisoned = false;
    c.gpu_id = 0;
    c.vas_id = 0;
    c.client = 0;
    c.root = 0;
    c.tsg_handle = 0;
    c.chan_handle = 0;
    c.engine = 0;
    c.work_token = 0;
    c.userd_pa = 0;
    c.ring_va = 0;
    c.ring.live = false;
    c.gp_put = 0;
    c.gp_tail = 0;
    c.mark_seq = 0;
    c.mark_gp_put = 0;
    c.pb_slot = 0;
    c.seq = 0;
    c.scheduled = false;
    c.preempts = false;
    let mut i = 0;
    while i < MAX_OBJ_PER_CHAN {
        unsafe { core::ptr::write_volatile(&mut c.objs[i], (0, 0)) };
        i += 1;
    }
}

/// Preempts and disables a hardware channel via GSP-RM (`NVA06F_CTRL_CMD_STOP_CHANNEL`
/// + `NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS` with `bRewindGpPut=1`) so it is guaranteed
/// off the GPU before recovery completes or page tables are torn down.
#[inline(never)]
fn stop_and_preempt_chan_locked(g: &mut Ga10xGpu, gpu_id: u32, client: u32, chan_handle: u32) {
    if chan_handle == 0 {
        return;
    }
    let mut stop_p = [1u8]; // NVA06F_CTRL_CMD_STOP_CHANNEL (bImmediate=1)
    let _ = g.rm_control(client, chan_handle, 0xa06f_0112, &mut stop_p);

    if let Ok(mut pb) = crate::ga10x_mem::params(536) {
        let p = &mut pb.get()[..536];
        fw::zero(p);
        p[0] = 1; // bDisable = NV_TRUE
        let _ = fw::wr32(p, 4, 1); // numChannels = 1
        p[8] = 0; // bOnlyDisableScheduling = NV_FALSE (preempt off HW)
        p[9] = 1; // bRewindGpPut = NV_TRUE
        let _ = fw::wr32(p, 24, client); // hClientList[0]
        let _ = fw::wr32(p, 24 + 4 * 64, chan_handle); // hChannelList[0]
        let (kc, ks) = (g.mem.info.client, g.mem.info.subdevice);
        let _ = g.rm_control(kc, ks, objs::FIFO_DISABLE_CHANNELS, p);
    }
    let _ = g.drain_gsp_msgq();
    g.log_gsp_xids(gpu_id);
}

fn destroy_chan_locked(g: &mut Ga10xGpu, idx: usize) {
    unsafe {
        let c = &mut (*core::ptr::addr_of_mut!(NVK_CHANS))[idx];
        if !c.in_use {
            return;
        }
        let gpu_id = c.gpu_id;
        let client = c.client;
        let root = c.root;
        let tsg_handle = c.tsg_handle;
        let chan_handle = c.chan_handle;
        let ring_va = c.ring_va;
        let userd_pa = c.userd_pa;
        let was_poisoned = c.poisoned;

        if chan_handle != 0 {
            if !was_poisoned {
                stop_and_preempt_chan_locked(g, gpu_id, client, chan_handle);
            }
            let _ = g.rm_free(client, tsg_handle, chan_handle);
            objs::obj_free(g, client, chan_handle);
        }
        if tsg_handle != 0 {
            let _ = g.rm_free(client, NVK_DEVICE_HANDLE, tsg_handle);
            objs::obj_free(g, client, tsg_handle);
        }
        if ring_va != 0 && root != 0 {
            let _ = g.mem.unmap4k_range(root, ring_va, RING_BYTES >> 12);
            let _ = g.fb_flush();
            let _ = g.mem.tlb_invalidate(root);
        }
        if userd_pa != 0 {
            g.mem.free(userd_pa, 0x1000);
        }
        NVK_CHAN_SEM_PTRS[idx].store(0, Ordering::Release);
        if c.ring.live {
            g.sys.free_dma_buf(&mut c.ring);
        }
        reset_chan_fields(c);
    }
}

fn ensure_gpu_client(g: &mut Ga10xGpu, gpu_id: u32) -> Result<u32, i32> {
    unsafe {
        for c in (*core::ptr::addr_of!(NVK_GPU_CLIENTS)).iter() {
            if c.in_use && c.gpu_id == gpu_id {
                return Ok(c.client);
            }
        }
    }
    let gslot = unsafe {
        (*core::ptr::addr_of!(NVK_GPU_CLIENTS))
            .iter()
            .position(|c| !c.in_use)
    };
    let Some(gslot) = gslot else {
        return Err(ENOSPC);
    };

    let client = 0x7e00_0000u32 | (next_seq() & 0x000f_ffff);
    let mut pb = crate::ga10x_mem::params(0x80)?;

    // 1. Allocate shared per-GPU GSP-RM root client (exact 120-byte kernel client layout)
    {
        let p = &mut pb.get()[..120];
        fw::zero(p);
        let _ = fw::wr32(p, 0, client);
        let _ = fw::wr32(p, 4, u32::MAX);
        fw::copy(&mut p[8..17], b"nvidia_rs");
        match g.rm_alloc(client, 0, client, 0, p) {
            Ok(0) => {}
            Ok(st) => {
                ga10x_gsp::error(g.pci, b"nvk: client alloc failed (status)\0", u64::from(st), 0, 0, 0);
                return Err(EIO);
            }
            Err(e) => return Err(e),
        }
    }

    // 2. Allocate Device (0x80) and Subdevice (0x2080) once per GPU
    for (parent, obj, class, len) in [
        (client, NVK_DEVICE_HANDLE, 0x80u32, 0x38usize),
        (NVK_DEVICE_HANDLE, NVK_SUBDEV_HANDLE, 0x2080, 4),
    ] {
        let p = &mut pb.get()[..len];
        fw::zero(p);
        match g.rm_alloc(client, parent, obj, class, p) {
            Ok(0) => {}
            Ok(st) => {
                let _ = g.rm_free(client, 0, client);
                ga10x_gsp::error(
                    g.pci,
                    b"nvk: gpu client object alloc failed (class, status)\0",
                    u64::from(class),
                    u64::from(st),
                    0,
                    0,
                );
                return Err(EIO);
            }
            Err(e) => {
                let _ = g.rm_free(client, 0, client);
                return Err(e);
            }
        }
    }

    unsafe {
        (*core::ptr::addr_of_mut!(NVK_GPU_CLIENTS))[gslot] = NvkGpuClient {
            in_use: true,
            gpu_id,
            client,
        };
    }
    Ok(client)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_create(gpu_id: u32, out_vas_id: *mut u32) -> i32 {
    if out_vas_id.is_null() {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };

    let slot = unsafe { (*core::ptr::addr_of!(NVK_VAS)).iter().position(|s| !s.in_use) };
    let Some(slot) = slot else {
        return -ENOSPC;
    };

    let client = match ensure_gpu_client(g, gpu_id) {
        Ok(c) => c,
        Err(e) => return -e,
    };

    let vas_handle = 0x7e40_0000u32 | (next_seq() & 0x000f_ffff);
    let mut pb = match crate::ga10x_mem::params(0x40) {
        Ok(b) => b,
        Err(e) => return -e,
    };

    // Allocate per-file FERMI_VASPACE_A (0x90f1) under the shared per-GPU device
    {
        let p = &mut pb.get()[..0x38];
        fw::zero(p);
        match g.rm_alloc(client, NVK_DEVICE_HANDLE, vas_handle, 0x90f1, p) {
            Ok(0) => {}
            Ok(st) => {
                ga10x_gsp::error(
                    g.pci,
                    b"nvk: vas alloc failed (handle, status)\0",
                    u64::from(vas_handle),
                    u64::from(st),
                    0,
                    0,
                );
                return -EIO;
            }
            Err(e) => return -e,
        }
    }

    // Create kernel-side MMU page directories & copy GSP-RM reserved PDEs
    let root = match objs::vas_kernel_side(g, client, NVK_DEVICE_HANDLE, vas_handle, 0) {
        Ok((0, root)) => root,
        Ok((st, _)) => {
            let _ = g.rm_free(client, NVK_DEVICE_HANDLE, vas_handle);
            ga10x_gsp::error(g.pci, b"nvk: vas_kernel_side failed (status)\0", u64::from(st), 0, 0, 0);
            return -EIO;
        }
        Err(e) => {
            let _ = g.rm_free(client, NVK_DEVICE_HANDLE, vas_handle);
            return -e;
        }
    };

    unsafe {
        NVK_VAS[slot] = NvkVasSlot {
            in_use: true,
            gpu_id,
            client,
            vas_handle,
            root,
        };
        *out_vas_id = (slot + 1) as u32;
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_destroy(gpu_id: u32, vas_id: u32) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };

    // vas_id == 0: module-unload hook to tear down the shared per-GPU NVK client cleanly.
    if vas_id == 0 {
        for ci in 0..MAX_NVK_CHANS {
            if unsafe { NVK_CHANS[ci].in_use && NVK_CHANS[ci].gpu_id == gpu_id } {
                destroy_chan_locked(g, ci);
            }
        }
        for vi in 0..MAX_NVK_VAS {
            let (in_use, vgpu, vclient, vhandle) = unsafe {
                let v = &NVK_VAS[vi];
                (v.in_use, v.gpu_id, v.client, v.vas_handle)
            };
            if in_use && vgpu == gpu_id {
                let _ = g.rm_free(vclient, NVK_DEVICE_HANDLE, vhandle);
                objs::obj_free(g, vclient, vhandle);
                unsafe { NVK_VAS[vi] = NvkVasSlot::empty() };
            }
        }
        for gi in 0..MAX_NVK_GPUS {
            let (in_use, ggpu, gclient) = unsafe {
                let c = &NVK_GPU_CLIENTS[gi];
                (c.in_use, c.gpu_id, c.client)
            };
            if in_use && ggpu == gpu_id {
                let _ = g.rm_free(gclient, NVK_DEVICE_HANDLE, NVK_SUBDEV_HANDLE);
                let _ = g.rm_free(gclient, gclient, NVK_DEVICE_HANDLE);
                let _ = g.rm_free(gclient, 0, gclient);
                objs::client_free(g, gclient);
                unsafe { (*core::ptr::addr_of_mut!(NVK_GPU_CLIENTS))[gi] = NvkGpuClient::empty() };
            }
        }
        return 0;
    }

    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };

    // Destroy any channels still attached to this VAS first.
    for ci in 0..MAX_NVK_CHANS {
        let matches = unsafe { NVK_CHANS[ci].in_use && NVK_CHANS[ci].vas_id == vas_id && NVK_CHANS[ci].gpu_id == gpu_id };
        if matches {
            destroy_chan_locked(g, ci);
        }
    }

    let (client, vas_handle) = unsafe { (NVK_VAS[idx].client, NVK_VAS[idx].vas_handle) };
    let _ = g.rm_free(client, NVK_DEVICE_HANDLE, vas_handle);
    objs::obj_free(g, client, vas_handle);
    unsafe {
        NVK_VAS[idx] = NvkVasSlot::empty();
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_map_vram(
    gpu_id: u32,
    vas_id: u32,
    va: u64,
    vram_phys: u64,
    size: u64,
    pte_kind: u8,
) -> i32 {
    if size == 0 || (va & 0xfff) != 0 || (vram_phys & 0xfff) != 0 || (size & 0xfff) != 0 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let root = unsafe { NVK_VAS[idx].root };
    let pages = size >> 12;
    if let Err(e) = g.mem.map4k_range_vram(root, va, vram_phys, pages, pte_kind) {
        return -e;
    }
    if let Err(e) = g.fb_flush() {
        return -e;
    }
    if let Err(e) = g.mem.tlb_invalidate(root) {
        return -e;
    }
    g.settle_unmaps(root, true);
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_map_sys(
    gpu_id: u32,
    vas_id: u32,
    va: u64,
    dma_addrs: *const u64,
    page_count: u64,
    pte_kind: u8,
) -> i32 {
    if dma_addrs.is_null() || page_count == 0 || (va & 0xfff) != 0 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let root = unsafe { NVK_VAS[idx].root };
    let dmas = unsafe { slice::from_raw_parts(dma_addrs, page_count as usize) };
    if let Err(e) = g.mem.map4k_range_sysmem(root, va, dmas, pte_kind) {
        return -e;
    }
    if let Err(e) = g.fb_flush() {
        return -e;
    }
    if let Err(e) = g.mem.tlb_invalidate(root) {
        return -e;
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_map_sparse(
    gpu_id: u32,
    vas_id: u32,
    va: u64,
    size: u64,
) -> i32 {
    if size == 0 || (va & 0xfff) != 0 || (size & 0xfff) != 0 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let root = unsafe { NVK_VAS[idx].root };
    if let Err(e) = g.mem.sparsify_range(root, va, size) {
        return -e;
    }
    if let Err(e) = g.fb_flush() {
        return -e;
    }
    if let Err(e) = g.mem.tlb_invalidate(root) {
        return -e;
    }
    g.settle_unmaps(root, true);
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_unmap_sparse(
    gpu_id: u32,
    vas_id: u32,
    va: u64,
    size: u64,
) -> i32 {
    if size == 0 || (va & 0xfff) != 0 || (size & 0xfff) != 0 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let root = unsafe { NVK_VAS[idx].root };
    if let Err(e) = g.mem.unsparsify_range(root, va, size) {
        return -e;
    }
    if let Err(e) = g.fb_flush() {
        return -e;
    }
    if let Err(e) = g.mem.tlb_invalidate(root) {
        return -e;
    }
    g.settle_unmaps(root, true);
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_vas_unmap(
    gpu_id: u32,
    vas_id: u32,
    va: u64,
    size: u64,
    restore_sparse: u8,
) -> i32 {
    if size == 0 || (va & 0xfff) != 0 || (size & 0xfff) != 0 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let root = unsafe { NVK_VAS[idx].root };
    if let Err(e) = g.mem.unmap4k_range_opt(root, va, size >> 12, restore_sparse != 0) {
        return -e;
    }
    if let Err(e) = g.fb_flush() {
        return -e;
    }
    if let Err(e) = g.mem.tlb_invalidate(root) {
        return -e;
    }
    g.settle_unmaps(root, true);
    0
}

/// Enable CTA-level compute preemption on a graphics/compute TSG so long
/// compute dispatches do not serialize subsequent dispatches until idle.
fn preempt_compute(g: &mut Ga10xGpu, client: u32, tsg_handle: u32) -> bool {
    let mut p = [0u8; 32];
    let _ = fw::wr32(&mut p, 0, 1); // flags: CILP_SET
    let _ = fw::wr32(&mut p, 4, tsg_handle);
    let _ = fw::wr32(&mut p, 12, ComputePreemptMode::Cta as u32);
    let st = match g.rm_control(
        client,
        NVK_SUBDEV_HANDLE,
        CMD_GR_SET_CTXSW_PREEMPTION_MODE,
        &mut p,
    ) {
        Ok(0) => return true,
        Ok(st) => u64::from(st),
        Err(e) => u64::from(e.unsigned_abs()),
    };
    ga10x_gsp::note(
        g.pci,
        b"nvk: compute is only switched out once idle (status)\0",
        st,
        0,
        0,
        0,
    );
    false
}

/// Returns 1 when every live graphics/compute TSG NVK owns on `gpu_id` has CTA
/// compute preemption enabled, or 0 if none exist or any failed to enable it.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_compute_preempts(gpu_id: u32) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let mut found = 0;
    // SAFETY: RmapiNodeLockGuard serialises all accesses to NVK_CHANS.
    for c in unsafe { (*core::ptr::addr_of!(NVK_CHANS)).iter() } {
        if c.in_use && c.gpu_id == gpu_id && c.engine == 1 {
            if !c.preempts {
                return 0;
            }
            found = 1;
        }
    }
    found
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_create(
    gpu_id: u32,
    vas_id: u32,
    engine_mask: u32,
    out_chan_id: *mut u32,
) -> i32 {
    if out_chan_id.is_null() {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(vidx) = find_vas(gpu_id, vas_id) else {
        return -ENOENT;
    };
    let (client, vas_handle, root) = unsafe {
        (NVK_VAS[vidx].client, NVK_VAS[vidx].vas_handle, NVK_VAS[vidx].root)
    };

    let slot = unsafe { (*core::ptr::addr_of!(NVK_CHANS)).iter().position(|c| !c.in_use) };
    let Some(slot) = slot else {
        return -ENOSPC;
    };

    let Some((chan_class, _)) = g.scrub_ce_classes() else {
        return -EINVAL;
    };

    // Nouveau engine mask: bit 0 (0x1) = GR, bits 4..5 (0x30) = async CE.
    let (engine, runlist) = if (engine_mask & 0x1) != 0 || engine_mask == 0 {
        let rl = if g.runlist_valid[1] { g.runlist[1] } else { 0 };
        (1u32, rl)
    } else if let Some((ce_eng, ce_rl)) = pick_async_ce_engine(g) {
        (ce_eng, ce_rl)
    } else {
        let rl = if g.runlist_valid[1] { g.runlist[1] } else { 0 };
        (1u32, rl)
    };

    let seq = next_seq();
    let tsg_handle = 0x7e10_0000u32 | (seq & 0x000f_ffff);
    let chan_handle = 0x7e20_0000u32 | (seq & 0x000f_ffff);
    let ring_va = RING_VA_BASE + (slot as u64) * RING_VA_STRIDE;

    // 1. Allocate coherent 128 KiB DMA ring buffer directly in-place on slot
    let c = unsafe { &mut (*core::ptr::addr_of_mut!(NVK_CHANS))[slot] };
    reset_chan_fields(c);
    if let Err(e) = g.sys.alloc_dma_buf(&mut c.ring, RING_BYTES) {
        return -e;
    }
    let ring_dma = c.ring.addr();
    let pages = RING_BYTES >> 12;
    for pg in 0..pages {
        if let Err(e) = g.mem.map4k(root, ring_va + (pg << 12), ring_dma + (pg << 12), true) {
            let _ = g.mem.unmap4k_range(root, ring_va, pg);
            g.sys.free_dma_buf(&mut c.ring);
            return -e;
        }
    }
    if let Err(e) = g.fb_flush().and_then(|_| g.mem.tlb_invalidate(root)) {
        let _ = g.mem.unmap4k_range(root, ring_va, pages);
        g.sys.free_dma_buf(&mut c.ring);
        return -e;
    }

    // 2. Allocate USERD page in VRAM
    let Some(userd_pa) = g.mem.alloc(0x1000, 0x1000) else {
        let _ = g.mem.unmap4k_range(root, ring_va, pages);
        let _ = g.mem.tlb_invalidate(root);
        g.sys.free_dma_buf(&mut c.ring);
        return -ENOMEM;
    };
    let _ = g.mem.fill(userd_pa, 0, 0x1000);

    // 3. Allocate TSG (0xa06c) with hVASpace = vas_handle and engineType = engine
    let mut pb = match crate::ga10x_mem::params(0x100) {
        Ok(b) => b,
        Err(e) => {
            g.mem.free(userd_pa, 0x1000);
            let _ = g.mem.unmap4k_range(root, ring_va, pages);
            let _ = g.mem.tlb_invalidate(root);
            g.sys.free_dma_buf(&mut c.ring);
            return -e;
        }
    };
    {
        let tsg_len = if g.gmc() { 32usize } else { 20usize };
        let p = &mut pb.get()[..tsg_len];
        fw::zero(p);
        let _ = fw::wr32(p, 8, vas_handle);
        let _ = fw::wr32(p, 12, engine);
        match objs::tsg_alloc(g, client, NVK_DEVICE_HANDLE, tsg_handle, p) {
            Ok(0) => {}
            Ok(st) => {
                ga10x_gsp::error(g.pci, b"nvk: tsg_alloc failed (engine, status)\0", u64::from(engine), u64::from(st), 0, 0);
                g.mem.free(userd_pa, 0x1000);
                let _ = g.mem.unmap4k_range(root, ring_va, pages);
                let _ = g.mem.tlb_invalidate(root);
                g.sys.free_dma_buf(&mut c.ring);
                return -EIO;
            }
            Err(e) => {
                g.mem.free(userd_pa, 0x1000);
                let _ = g.mem.unmap4k_range(root, ring_va, pages);
                let _ = g.mem.tlb_invalidate(root);
                g.sys.free_dma_buf(&mut c.ring);
                return -e;
            }
        }
    }

    // 4. Allocate GPFIFO channel (0xc46f..0xca6f) parented to TSG
    {
        let l = objs::channel_layout(g);
        let p = &mut pb.get()[..l.user_end.min(0x100)];
        fw::zero(p);
        let _ = fw::wr64(p, 0x08, ring_va);
        let _ = fw::wr32(p, 0x10, GPFIFO_ENTRIES);
        match objs::channel_alloc(
            g,
            client,
            tsg_handle,
            chan_handle,
            chan_class,
            p,
            userd_pa,
            true,
            0,
            0,
            0,
            0,
            false,
            0,
            0,
            0,
            0,
        ) {
            Ok(0) => {}
            Ok(st) => {
                ga10x_gsp::error(g.pci, b"nvk: channel_alloc failed (engine, status)\0", u64::from(engine), u64::from(st), 0, 0);
                let _ = g.rm_free(client, NVK_DEVICE_HANDLE, tsg_handle);
                objs::retire_channels_host(g, client, Some(tsg_handle));
                g.mem.free(userd_pa, 0x1000);
                let _ = g.mem.unmap4k_range(root, ring_va, pages);
                let _ = g.mem.tlb_invalidate(root);
                g.sys.free_dma_buf(&mut c.ring);
                return -EIO;
            }
            Err(e) => {
                let _ = g.rm_free(client, NVK_DEVICE_HANDLE, tsg_handle);
                objs::retire_channels_host(g, client, Some(tsg_handle));
                g.mem.free(userd_pa, 0x1000);
                let _ = g.mem.unmap4k_range(root, ring_va, pages);
                let _ = g.mem.tlb_invalidate(root);
                g.sys.free_dma_buf(&mut c.ring);
                return -e;
            }
        }
    }

    let chid = objs::channel_chid(g, client, chan_handle).unwrap_or(0);
    let work_token = objs::work_submit_token_for(g, runlist, chid);

    c.preempts = engine == 1 && preempt_compute(g, client, tsg_handle);
    c.in_use = true;
    c.poisoned = false;
    c.gpu_id = gpu_id;
    c.vas_id = vas_id;
    c.client = client;
    c.root = root;
    c.tsg_handle = tsg_handle;
    c.chan_handle = chan_handle;
    c.engine = engine;
    c.work_token = work_token;
    c.userd_pa = userd_pa;
    c.ring_va = ring_va;
    if let Ok((cpu, bytes)) = unsafe { g.sys.dma().shared_cpu_ptr(&c.ring.backing, &c.ring.mapping) } {
        if (bytes as u64) >= SEM_OFF + 4 {
            let sem_ptr = (cpu as usize) + (SEM_OFF as usize);
            NVK_CHAN_SEM_PTRS[slot].store(sem_ptr, Ordering::Release);
        }
    }
    unsafe {
        *out_chan_id = (slot + 1) as u32;
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_destroy(gpu_id: u32, chan_id: u32) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return -ENOENT;
    };
    destroy_chan_locked(g, idx);
    0
}

/// Preempts and stops a wedged channel via GSP-RM, rewinds GP_PUT=GP_GET, marks
/// the channel poisoned so further `EXEC` calls immediately fail with `-ECANCELED`,
/// and drains/logs any GSP Xid fault events so healthy channels continue running.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_recover(gpu_id: u32, chan_id: u32) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return -ENOENT;
    };
    let (client, chan_handle) = unsafe {
        let c = &mut NVK_CHANS[idx];
        c.poisoned = true;
        (c.client, c.chan_handle)
    };
    stop_and_preempt_chan_locked(g, gpu_id, client, chan_handle);
    0
}

/// Returns current hardware `USERD.GP_GET` for `chan_id` (or `u32::MAX` if invalid).
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_gp_get(gpu_id: u32, chan_id: u32) -> u32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return u32::MAX;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return u32::MAX;
    };
    let userd_pa = unsafe { NVK_CHANS[idx].userd_pa };
    g.mem.try_rd32(userd_pa + USERD_GPGET_OFF).unwrap_or(u32::MAX)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_alloc_obj(
    gpu_id: u32,
    chan_id: u32,
    oclass: u32,
) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return -ENOENT;
    };

    let (client, chan_handle, engine, obj_slot) = unsafe {
        let c = &NVK_CHANS[idx];
        if c.poisoned {
            return -ECANCELED;
        }
        for &(existing, _) in &c.objs {
            if existing == oclass {
                return 0;
            }
        }
        let Some(os) = c.objs.iter().position(|&(cl, _)| cl == 0) else {
            return -ENOSPC;
        };
        (c.client, c.chan_handle, c.engine, os)
    };

    let obj_handle = 0x7e30_0000u32 | (next_seq() & 0x000f_ffff);
    let is_gr = matches!(
        oclass,
        0xc597 | 0xc5c0
            | 0xc697 | 0xc6c0
            | 0xc797 | 0xc7c0
            | 0xc997 | 0xc9c0
            | 0xcb97 | 0xcbc0
            | 0xcd97 | 0xcdc0
            | 0xce97 | 0xcec0
            | 0x902d | 0xa140 | 0xcd40
    );
    let is_ce = matches!(oclass, 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5);

    let st = if is_gr {
        match objs::gr_object_alloc(g, client, NVK_SUBDEV_HANDLE, chan_handle, obj_handle, oclass, &mut []) {
            Ok(st) => st,
            Err(e) => return -e,
        }
    } else if is_ce {
        let ce_eng = if engine == 1 {
            pick_grce_engine(g).unwrap_or(9)
        } else {
            engine
        };
        let mut ce_p = [0u8; 8];
        let _ = fw::wr32(&mut ce_p, 0, 1);
        let _ = fw::wr32(&mut ce_p, 4, ce_eng);
        match g.rm_alloc(client, chan_handle, obj_handle, oclass, &mut ce_p) {
            Ok(st) => st,
            Err(e) => return -e,
        }
    } else {
        // Non-compute/GR probe class (e.g. NVDEC 0xc7b0/0xc9b0/0xcfb0) — no-op in v0.5.0.
        return 0;
    };

    if st != 0 {
        ga10x_gsp::error(
            g.pci,
            b"nvk: chan_alloc_obj failed (oclass, engine, status)\0",
            u64::from(oclass),
            u64::from(engine),
            u64::from(st),
            0,
        );
        return -EIO;
    }

    unsafe {
        NVK_CHANS[idx].objs[obj_slot] = (oclass, obj_handle);
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_exec(
    gpu_id: u32,
    chan_id: u32,
    pushes: *const NvRsNvkPush,
    push_count: u32,
    out_seq: *mut u32,
) -> i32 {
    if out_seq.is_null() || (push_count > 0 && pushes.is_null()) || push_count > 512 {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return -ENOENT;
    };

    let poisoned = unsafe { NVK_CHANS[idx].poisoned };
    if poisoned {
        return -ECANCELED;
    }

    let _ = g.drain_gsp_msgq();

    // Lazy-schedule TSG + channel once all NVIF engine objects are allocated.
    let need_sched = unsafe { !NVK_CHANS[idx].scheduled };
    if need_sched {
        let (client, tsg_handle, chan_handle) = unsafe {
            let c = &NVK_CHANS[idx];
            (c.client, c.tsg_handle, c.chan_handle)
        };
        let mut tsg_p = [1u8, 0, 0];
        let _ = g.rm_control(client, tsg_handle, 0xa06c_0101, &mut tsg_p);
        let mut ch_p = [1u8, 0, 0];
        match g.rm_control(client, chan_handle, 0xa06f_0103, &mut ch_p) {
            Ok(0) => {}
            Ok(st) => {
                ga10x_gsp::error(g.pci, b"nvk: channel schedule failed (status)\0", u64::from(st), 0, 0, 0);
                return -EIO;
            }
            Err(e) => return -e,
        }
        unsafe {
            NVK_CHANS[idx].scheduled = true;
        }
    }

    let push_slice = if push_count > 0 {
        unsafe { slice::from_raw_parts(pushes, push_count as usize) }
    } else {
        &[]
    };

    // Track GPFIFO and trailing push-slot headroom from the channel's coherent
    // sysmem completion semaphore rather than VRAM USERD.GP_GET (hardware does
    // not write back USERD+0x88 on Blackwell GB20x, which otherwise stalls
    // permanently after 4095 GPFIFO entries).
    let needed_entries = push_slice.iter().filter(|p| p.va_len != 0).count() as u32 + 1;
    unsafe {
        let c = &mut NVK_CHANS[idx];
        let _ = g
            .sys
            .dma()
            .sync_cpu_shared(&c.ring.backing, &c.ring.mapping, SEM_OFF, 4);
        let done_seq = c.ring.try_rd32(g.sys.dma(), SEM_OFF).unwrap_or(0);
        if c.seq == 0 || ce::scrub_seq_reached(done_seq, c.seq) {
            c.gp_tail = c.gp_put;
            c.mark_seq = 0;
        } else if c.mark_seq != 0 && ce::scrub_seq_reached(done_seq, c.mark_seq) {
            c.gp_tail = c.mark_gp_put;
            c.mark_seq = 0;
        }
        let in_flight_gp = c.gp_put.wrapping_sub(c.gp_tail) & (GPFIFO_ENTRIES - 1);
        let in_flight_pb = c.seq.wrapping_sub(done_seq);
        if in_flight_gp + needed_entries >= GPFIFO_ENTRIES || in_flight_pb >= PB_SLOTS - 1 {
            return -EAGAIN;
        }
    }

    unsafe {
        let c = &mut NVK_CHANS[idx];
        let mut gp_put = c.gp_put;

        // 1. Write user GPFIFO entries
        for p in push_slice {
            if p.va_len == 0 {
                continue;
            }
            let dwords = p.va_len >> 2;
            let mut gp = ce::encode_gpfifo_entry_user(p.va, dwords);
            if (p.flags & 1) != 0 {
                gp[1] |= host::GP_ENTRY1_SYNC_WAIT; // DRM_NOUVEAU_EXEC_PUSH_NO_PREFETCH
            }
            let mut gp_bytes = [0u8; 8];
            let _ = fw::wr32(&mut gp_bytes, 0, gp[0]);
            let _ = fw::wr32(&mut gp_bytes, 4, gp[1]);
            let slot_off = GPFIFO_OFF + u64::from(gp_put & (GPFIFO_ENTRIES - 1)) * 8;
            if let Err(e) = c.ring.write(g.sys.dma_mut(), slot_off, &gp_bytes) {
                return -e;
            }
            gp_put = (gp_put + 1) & (GPFIFO_ENTRIES - 1);
        }

        // 2. Append trailing host WFI + SYS_MEMBAR + 32-bit semaphore release +
        //    host NON_STALL_INTERRUPT (0x20) so hardirq wakes waiting drm_sched fences.
        let next_s = c.seq.wrapping_add(1).max(1);
        let sem_va = c.ring_va + SEM_OFF;
        let pb_off = PB_OFF + u64::from(c.pb_slot) * PB_SLOT_BYTES;
        let pb_va = c.ring_va + pb_off;

        let words: [u32; 15] = [
            ce::method_inc(0, host::WFI, 1),
            0,
            ce::method_inc(0, host::MEM_OP_A, 4),
            0,
            0,
            0, // SYS_MEMBAR
            host::MEM_OP_D_OPERATION_MEMBAR,
            ce::method_inc(0, host::SEM_ADDR_LO, 5),
            sem_va as u32,
            (sem_va >> 32) as u32,
            next_s,
            0,
            host::SEM_EXECUTE_OPERATION_RELEASE,
            ce::method_inc(0, 0x20, 1), // NVC56F_NON_STALL_INTERRUPT
            0,
        ];
        let mut pb_buf = match crate::ga10x_mem::params(64) {
            Ok(b) => b,
            Err(e) => return -e,
        };
        let pb_bytes = &mut pb_buf.get()[..60];
        for (i, &w) in words.iter().enumerate() {
            let _ = fw::wr32(pb_bytes, i * 4, w);
        }
        if let Err(e) = c.ring.write(g.sys.dma_mut(), pb_off, pb_bytes) {
            return -e;
        }
        let sem_gp = ce::encode_gpfifo_entry_user(pb_va, words.len() as u32);
        let mut sem_gp_bytes = [0u8; 8];
        let _ = fw::wr32(&mut sem_gp_bytes, 0, sem_gp[0]);
        let _ = fw::wr32(&mut sem_gp_bytes, 4, sem_gp[1]);
        let slot_off = GPFIFO_OFF + u64::from(gp_put & (GPFIFO_ENTRIES - 1)) * 8;
        if let Err(e) = c.ring.write(g.sys.dma_mut(), slot_off, &sem_gp_bytes) {
            return -e;
        }
        gp_put = (gp_put + 1) & (GPFIFO_ENTRIES - 1);
        fence(Ordering::SeqCst);

        // 3. Publish USERD GP_PUT and ring BAR0 VF_DOORBELL
        let userd_pa = c.userd_pa;
        let work_token = c.work_token;
        if let Err(e) = publish_userd_gp_put(g, userd_pa, gp_put) {
            return -e;
        }
        fence(Ordering::SeqCst);
        if let Err(e) = g.mem.regs.try_wr(VF_DOORBELL, work_token) {
            return -e;
        }

        c.gp_put = gp_put;
        c.pb_slot = (c.pb_slot + 1) % PB_SLOTS;
        c.seq = next_s;
        if c.mark_seq == 0 {
            let in_flight_after = c.gp_put.wrapping_sub(c.gp_tail) & (GPFIFO_ENTRIES - 1);
            if in_flight_after >= (GPFIFO_ENTRIES / 4) {
                c.mark_seq = next_s;
                c.mark_gp_put = gp_put;
            }
        }
        *out_seq = next_s;
    }
    0
}

#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_wait(
    gpu_id: u32,
    chan_id: u32,
    seq: u32,
    timeout_ms: u32,
) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return -ENOENT;
    };
    let timeout_us = u64::from(timeout_ms.max(1)) * 1000;

    let ok = ga10x_gsp::poll_sleep(timeout_us, || {
        if g.has_pending_gsp_msgq() {
            let _ = g.drain_gsp_msgq();
        }
        unsafe {
            let c = &NVK_CHANS[idx];
            if !c.in_use || !c.ring.live || c.poisoned {
                return true;
            }
            let Ok(done) = c.ring.try_rd32(g.sys.dma(), SEM_OFF) else {
                return false;
            };
            let _ = g
                .sys
                .dma()
                .sync_cpu_shared(&c.ring.backing, &c.ring.mapping, SEM_OFF, 4);
            ce::scrub_seq_reached(done, seq)
        }
    });

    if ok {
        let poisoned = unsafe { NVK_CHANS[idx].poisoned };
        if poisoned { -ECANCELED } else { 0 }
    } else {
        let done = unsafe {
            let c = &NVK_CHANS[idx];
            c.ring.try_rd32(g.sys.dma(), SEM_OFF).unwrap_or(0)
        };
        let gp_get = unsafe {
            let c = &NVK_CHANS[idx];
            g.mem.try_rd32(c.userd_pa + USERD_GPGET_OFF).unwrap_or(0xffff_ffff)
        };
        let gp_put = unsafe {
            let c = &NVK_CHANS[idx];
            g.mem.try_rd32(c.userd_pa + USERD_GPPUT_OFF).unwrap_or(0xffff_ffff)
        };
        ga10x_gsp::error(
            g.pci,
            b"nvk: chan_wait timeout (want_seq, done_seq, gp_get, gp_put)\0",
            u64::from(seq),
            u64::from(done),
            u64::from(gp_get),
            u64::from(gp_put),
        );
        -ETIMEDOUT
    }
}

/// Non-blocking completion check for async `drm_sched` fences.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_poll(gpu_id: u32, chan_id: u32, seq: u32) -> i32 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(idx) = find_chan(gpu_id, chan_id) else {
        return 1;
    };
    if g.has_pending_gsp_msgq() {
        let _ = g.drain_gsp_msgq();
    }
    unsafe {
        let c = &NVK_CHANS[idx];
        if !c.in_use || !c.ring.live {
            return 1;
        }
        if c.poisoned {
            return -ECANCELED;
        }
        let _ = g
            .sys
            .dma()
            .sync_cpu_shared(&c.ring.backing, &c.ring.mapping, SEM_OFF, 4);
        let Ok(done) = c.ring.try_rd32(g.sys.dma(), SEM_OFF) else {
            return -EIO;
        };
        if ce::scrub_seq_reached(done, seq) {
            1
        } else {
            0
        }
    }
}

/// Lock-free hardirq-safe read of the channel's coherent 32-bit completion
/// semaphore sequence word. Returns `0` if the channel is invalid or torn down.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_chan_seq_read(_gpu_id: u32, chan_id: u32) -> u32 {
    if chan_id == 0 || (chan_id as usize) > MAX_NVK_CHANS {
        return 0;
    }
    let ptr = NVK_CHAN_SEM_PTRS[(chan_id - 1) as usize].load(Ordering::Acquire);
    if ptr == 0 {
        return 0;
    }
    unsafe { core::ptr::read_volatile(ptr as *const u32) }
}

/// Registers (when `cb != None`) or unregisters (when `cb == None`) a hardirq-safe
/// non-stall interrupt callback for `gpu_id`, arming the GPU's MSI/MSI-X vectors
/// on registration and draining any in-flight hardirq reader on unregistration.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_irq_register(
    gpu_id: u32,
    cb: Option<unsafe extern "C" fn(*mut c_void, u32)>,
    ctx: *mut c_void,
) -> i32 {
    if let Some(func) = cb {
        let _guard = unsafe { RmapiNodeLockGuard::acquire() };
        let Some(g) = crate::ga10x::get(gpu_id) else {
            return -ENODEV;
        };
        let mut target = None;
        for (i, slot) in NVK_IRQ_SLOTS.iter().enumerate() {
            let cur = slot.gpu_id.load(Ordering::Acquire);
            if cur == gpu_id {
                target = Some(i);
                break;
            }
            if cur == u32::MAX && target.is_none() {
                target = Some(i);
            }
        }
        let Some(idx) = target else {
            return -ENOSPC;
        };
        let slot = &NVK_IRQ_SLOTS[idx];
        slot.ctx.store(ctx as usize, Ordering::Release);
        slot.cb.store(func as usize, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Release);
        if !crate::ga10x_events::arm(g) {
            slot.cb.store(0, Ordering::Release);
            slot.gpu_id.store(u32::MAX, Ordering::Release);
            return -EIO;
        }
        0
    } else {
        for slot in NVK_IRQ_SLOTS.iter() {
            if slot.gpu_id.load(Ordering::Acquire) == gpu_id {
                slot.cb.store(0, Ordering::SeqCst);
                while slot.in_flight.load(Ordering::Acquire) != 0 {
                    core::hint::spin_loop();
                }
                slot.ctx.store(0, Ordering::Release);
                slot.gpu_id.store(u32::MAX, Ordering::Release);
                break;
            }
        }
        0
    }
}

/// Queries live `NV2080_CTRL_CMD_GR_GET_ZCULL_INFO` (`0x2080_1206`, 10×u32) from
/// GSP-RM plus `GR_CTX_BUFFER_ZCULL` (`gr_size[1]` / `gr_align[1]`) into 12 `u32`s
/// matching `struct drm_nouveau_get_zcull_info`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_get_zcull_info(
    gpu_id: u32,
    out_u32x12: *mut u32,
) -> i32 {
    if out_u32x12.is_null() {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let mut pb = match crate::ga10x_mem::params(40) {
        Ok(b) => b,
        Err(e) => return -e,
    };
    let buf = &mut pb.get()[..40];
    fw::zero(buf);
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    match g.rm_control_with_copyback(c, s, 0x2080_1206, buf) {
        Ok((0, true)) => {
            let out = unsafe { slice::from_raw_parts_mut(out_u32x12, 12) };
            for i in 0..10 {
                out[i] = fw::rd32(buf, i * 4).unwrap_or(0);
            }
            let raw_sz = g.gr_size[1];
            let raw_align = g.gr_align[1];
            let align = if raw_align != 0 && raw_align != u32::MAX && raw_align.is_power_of_two() {
                raw_align
            } else {
                4096
            };
            let calc_bytes = u64::from(out[3])
                .saturating_mul(u64::from(out[4]))
                .saturating_add(u64::from(out[5]))
                .saturating_add(u64::from(out[6]));
            let calc_aligned = fw::align_up(calc_bytes, u64::from(align)) as u32;
            out[10] = if raw_sz != 0 && raw_sz != u32::MAX { raw_sz } else { calc_aligned };
            out[11] = align;
            0
        }
        Ok((st, _)) => {
            ga10x_gsp::note(
                g.pci,
                b"nvk: GR_GET_ZCULL_INFO failed (status)\0",
                u64::from(st),
                0,
                0,
                0,
            );
            -EIO
        }
        Err(e) => -e,
    }
}

/// Queries live `(tpc_count << 8) | gpc_count` from GSP-RM via
/// `NV2080_CTRL_CMD_GR_GET_INFO_V2` (`0x2080_1228`, indices `0x07` GPC and `0x09` TPC),
/// falling back to `GR_GET_GPC_MASK` (`0x2080_122a`) + `GR_GET_TPC_MASK` (`0x2080_122b`).
#[inline(never)]
fn query_graph_units(g: &mut Ga10xGpu) -> u32 {
    let (c, s) = (g.mem.info.client, g.mem.info.subdevice);
    let v2_len = if g.gmc() { 524usize } else { 488usize };
    if let Ok(mut pb) = crate::ga10x_mem::params(v2_len) {
        let buf = &mut pb.get()[..v2_len];
        fw::zero(buf);
        let _ = fw::wr32(buf, 0, 2); // grInfoListSize = 2
        let _ = fw::wr32(buf, 4, 0x07); // NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_COUNT (GPCs)
        let _ = fw::wr32(buf, 12, 0x09); // NV2080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT (TPCs)
        if let Ok((0, true)) = g.rm_control_with_copyback(c, s, 0x2080_1228, buf) {
            let gpcs = fw::rd32(buf, 8).unwrap_or(0);
            let tpcs = fw::rd32(buf, 16).unwrap_or(0);
            if gpcs > 0 && tpcs > 0 {
                return ((tpcs & 0xff) << 8) | (gpcs & 0xff);
            }
        }
    }
    // Fallback: GR_GET_GPC_MASK (0x2080_122a) + GR_GET_TPC_MASK (0x2080_122b)
    if let Ok(mut pb) = crate::ga10x_mem::params(32) {
        let buf = &mut pb.get()[..24];
        fw::zero(buf);
        if let Ok((0, true)) = g.rm_control_with_copyback(c, s, 0x2080_122a, buf) {
            let gpc_mask = fw::rd32(buf, 16).unwrap_or(0);
            let gpcs = gpc_mask.count_ones();
            let mut tpcs = 0u32;
            let mut gpc_id = 0u32;
            while gpc_id < 32 {
                if (gpc_mask & (1u32 << gpc_id)) != 0 {
                    fw::zero(buf);
                    let _ = fw::wr32(buf, 16, gpc_id);
                    if let Ok((0, true)) = g.rm_control_with_copyback(c, s, 0x2080_122b, buf) {
                        tpcs += fw::rd32(buf, 20).unwrap_or(0).count_ones();
                    }
                }
                gpc_id += 1;
            }
            if gpcs > 0 && tpcs > 0 {
                return ((tpcs & 0xff) << 8) | (gpcs & 0xff);
            }
        }
    }
    0
}

/// Queries live multi-gen GPU identity, real usable VRAM, live GPC/TPC topology,
/// and primary engine classes for `nvidia_rs_nvk.ko`.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_get_gpu_info(
    gpu_id: u32,
    out: *mut NvRsNvkGpuInfo,
) -> i32 {
    if out.is_null() {
        return -EINVAL;
    }
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return -ENODEV;
    };
    let Some(profile) = g.boot_id().profile() else {
        return -EINVAL;
    };

    let vram_total = g.mem.info.fb_length;
    let client_span = if g.mem.client_last >= g.mem.client_base && g.mem.client_last != 0 {
        (g.mem.client_last - g.mem.client_base).saturating_add(1) & !0xfffu64
    } else {
        vram_total
    };
    let vram_usable = if client_span != 0 { client_span } else { vram_total };
    let graph_units = query_graph_units(g);
    let class_i2m = if matches!(
        profile.family,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    ) {
        0xcd40
    } else {
        0xa140
    };

    unsafe {
        (*out).vram_total = vram_total;
        (*out).vram_usable = vram_usable;
        (*out).graph_units = graph_units;
        (*out).class_gpfifo = u32::from(profile.channel_class);
        (*out).class_3d = u32::from(profile.three_d_class);
        (*out).class_compute = u32::from(profile.compute_class);
        (*out).class_copy = u32::from(profile.copy_engine_class);
        (*out).class_i2m = class_i2m;
        (*out).class_2d = 0x902d;
        (*out).generic_page_kind = 0x06;
        (*out).mmu_v3 = u8::from(g.mem.v3);
        (*out).is_gsp_rm = 1;
        (*out).reserved = 0;
    }
    0
}

/// Race-free 64-bit hardware `NV_PTIMER` (`0x9410`/`0x9400`) read in nanoseconds.
/// Returns `u64::MAX` if the GPU is absent or off-bus.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_nvk_read_ptimer(gpu_id: u32) -> u64 {
    let _guard = unsafe { RmapiNodeLockGuard::acquire() };
    let Some(g) = crate::ga10x::get(gpu_id) else {
        return u64::MAX;
    };
    if g.mem.hw_gone() {
        return u64::MAX;
    }
    let r = g.mem.regs;
    let mut tries = 0u32;
    while tries < 16 {
        let hi = r.rd(0x9410);
        let lo = r.rd(0x9400);
        if r.rd(0x9410) == hi {
            return (u64::from(hi) << 32) | u64::from(lo);
        }
        tries += 1;
    }
    u64::MAX
}
