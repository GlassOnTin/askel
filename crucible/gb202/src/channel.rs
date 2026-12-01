//! User-mode `BLACKWELL_CHANNEL_GPFIFO_B` (`0xCA6F`) hot-path submission ring,
//! `BLACKWELL_DMA_COPY_B` (`0xCAB5`) DMA helpers, and `BLACKWELL_COMPUTE_B` (`0xCEC0`)
//! `QMDV05_00` launch helpers (`595.99.02`).
//!
//! Zero GSP RPCs occur anywhere in this module: all submissions go strictly
//! through the mapped `GPFIFO` ring -> `USERD.GPPut` -> `BAR0 + 0x30090`
//! (`NV_VIRTUAL_FUNCTION_DOORBELL`).

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::*;
use crate::limb::{LimbError, MmioBus};

/// Standard subchannel bindings (matching NVIDIA RM / open-gpu-doc).
pub const SUBCH_COMPUTE: u32 = 1;
pub const SUBCH_COPY: u32 = 4;

/// Encode a Fermi..Blackwell `INCR` pushbuffer method header (type = 1).
#[inline]
pub const fn method_incr(subch: u32, method_byte_off: u32, count: u32) -> u32 {
    (1u32 << 29) | ((count & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((method_byte_off >> 2) & 0xFFF)
}

/// Encode a Fermi..Blackwell `NON_INCR` pushbuffer method header (type = 3).
#[inline]
pub const fn method_non_incr(subch: u32, method_byte_off: u32, count: u32) -> u32 {
    (3u32 << 29) | ((count & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((method_byte_off >> 2) & 0xFFF)
}

/// Encode a Fermi..Blackwell `IMMD` pushbuffer method header (type = 4).
#[inline]
pub const fn method_immd(subch: u32, method_byte_off: u32, imm13: u32) -> u32 {
    (4u32 << 29) | ((imm13 & 0x1FFF) << 16) | ((subch & 0x7) << 13) | ((method_byte_off >> 2) & 0xFFF)
}

/// Read the 64-bit hardware `NV_PTIMER` nanosecond counter (`TIME_1` / `TIME_0`).
/// Safe to read after FSP boot completion (`NV_THERM_I2CS_SCRATCH == 0xFF`).
#[inline]
pub fn read_ptimer_ns<M: MmioBus>(bus: &M) -> u64 {
    loop {
        let hi1 = bus.read32(NV_PTIMER_TIME_1);
        let lo = bus.read32(NV_PTIMER_TIME_0);
        let hi2 = bus.read32(NV_PTIMER_TIME_1);
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

/// Active user-mode GPFIFO channel backed by identity-mapped DMA memory.
pub struct GpfifoChannel {
    pub chid: u32,
    pub work_submit_token: u32,
    gpfifo_ptr: *mut u32,
    gpfifo_entries: u32,
    gp_put: u32,
    userd_ptr: *mut Nvca6fControl,
    pb_ptr: *mut u32,
    pb_va: u64,
    pb_cap_dwords: usize,
    pb_cursor: usize,
    sem_ptr: *mut u32,
    sem_va: u64,
    sem_seq: u32,
}

impl GpfifoChannel {
    /// # Safety
    /// All pointers must refer to valid, GPU-mapped DMA buffers matching `pb_va` / `sem_va`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        chid: u32,
        work_submit_token: u32,
        gpfifo_ptr: *mut u32,
        gpfifo_entries: u32,
        userd_ptr: *mut Nvca6fControl,
        pb_ptr: *mut u32,
        pb_va: u64,
        pb_cap_dwords: usize,
        sem_ptr: *mut u32,
        sem_va: u64,
    ) -> Self {
        unsafe {
            write_volatile(sem_ptr, 0);
        }
        Self {
            chid,
            work_submit_token,
            gpfifo_ptr,
            gpfifo_entries,
            gp_put: 0,
            userd_ptr,
            pb_ptr,
            pb_va,
            pb_cap_dwords,
            pb_cursor: 0,
            sem_ptr,
            sem_va,
            sem_seq: 0,
        }
    }

    pub const fn sem_va(&self) -> u64 {
        self.sem_va
    }

    pub fn next_sem_value(&mut self) -> u32 {
        self.sem_seq = self.sem_seq.wrapping_add(1);
        self.sem_seq
    }

    pub fn read_sem(&self) -> u32 {
        fence(Ordering::Acquire);
        unsafe { read_volatile(self.sem_ptr) }
    }

    /// Reserve a contiguous pushbuffer slice of `dwords.len()` words, write them,
    /// and return `(pb_gpu_va, len_dwords)`. Wraps cleanly to the start of the
    /// pushbuffer arena when needed.
    pub fn stage_pushbuf(&mut self, dwords: &[u32]) -> (u64, u32) {
        let len = dwords.len();
        if self.pb_cursor + len > self.pb_cap_dwords {
            self.pb_cursor = 0;
        }
        let start = self.pb_cursor;
        unsafe {
            let dst = self.pb_ptr.add(start);
            for (i, &w) in dwords.iter().enumerate() {
                write_volatile(dst.add(i), w);
            }
        }
        self.pb_cursor = start + len;
        let va = self.pb_va + (start as u64) * 4;
        (va, len as u32)
    }

    /// Pure user-mode hot-path doorbell kick: writes 8-byte `GP_ENTRY`, updates
    /// `USERD.GPPut`, and writes `work_submit_token` to `BAR0 + NV_VIRTUAL_FUNCTION_DOORBELL`.
    /// Zero GSP RPCs!
    #[inline]
    pub fn kick_gpfifo<M: MmioBus>(&mut self, bus: &M, pb_va: u64, len_dwords: u32) {
        let entry0 = (pb_va as u32) & 0xFFFF_FFFC;
        let entry1 = (((pb_va >> 32) as u32) & 0xFF) | ((len_dwords & 0x1F_FFFF) << 10);
        let slot = (self.gp_put as usize) * 2;
        unsafe {
            write_volatile(self.gpfifo_ptr.add(slot), entry0);
            write_volatile(self.gpfifo_ptr.add(slot + 1), entry1);
        }
        self.gp_put = (self.gp_put + 1) % self.gpfifo_entries;
        fence(Ordering::Release);
        unsafe {
            write_volatile(core::ptr::addr_of_mut!((*self.userd_ptr).GPPut), self.gp_put);
        }
        fence(Ordering::SeqCst);
        bus.write32(NV_PF_USERMODE_DOORBELL, self.work_submit_token);
    }

    /// Stage `dwords` into the pushbuffer and immediately ring the user-mode doorbell.
    pub fn submit<M: MmioBus>(&mut self, bus: &M, dwords: &[u32]) {
        let (va, len) = self.stage_pushbuf(dwords);
        self.kick_gpfifo(bus, va, len);
    }

    /// Poll the completion semaphore in coherent sysmem until `*sem_ptr == expected`.
    pub fn wait_sem<M: MmioBus>(
        &self,
        bus: &M,
        stage: &'static str,
        expected: u32,
        timeout_us: u64,
    ) -> Result<u64, LimbError> {
        let start = bus.now_us();
        loop {
            let cur = self.read_sem();
            if cur == expected {
                return Ok(bus.now_us().saturating_sub(start));
            }
            if bus.now_us().saturating_sub(start) >= timeout_us {
                return Err(LimbError::ChannelTimeout {
                    stage,
                    expected,
                    observed: cur,
                });
            }
            bus.spin_hint();
        }
    }

    /// Bind `BLACKWELL_DMA_COPY_B` (`0xCAB5`) on `SUBCH_COPY` (4) and release a
    /// channel semaphore to prove the user-mode GPFIFO + doorbell path is live.
    pub fn bind_copy_engine<M: MmioBus>(&mut self, bus: &M) -> Result<(), LimbError> {
        let seq = self.next_sem_value();
        let mut pb = [0u32; 16];
        let mut n = 0;
        // SET_OBJECT on SUBCH_COPY = BLACKWELL_DMA_COPY_B (0xCAB5)
        pb[n] = method_incr(SUBCH_COPY, NVCA6F_SET_OBJECT, 1);
        pb[n + 1] = BLACKWELL_DMA_COPY_B;
        n += 2;
        // Release 32-bit GPFIFO semaphore on subch 0 (host channel) with WFI
        pb[n] = method_incr(0, NVCA6F_SEM_ADDR_LO, 5);
        pb[n + 1] = self.sem_va as u32;
        pb[n + 2] = (self.sem_va >> 32) as u32;
        pb[n + 3] = seq;
        pb[n + 4] = 0;
        // OPERATION_RELEASE (1) | RELEASE_WFI_EN (1 << 20)
        pb[n + 5] = NVCA6F_SEM_EXECUTE_OPERATION_RELEASE | (1u32 << 20);
        n += 6;
        self.submit(bus, &pb[..n]);
        self.wait_sem(bus, "bind_copy_engine", seq, 2_000_000)?;
        Ok(())
    }

    /// Submit a linear 1D virtual-to-virtual DMA copy via `BLACKWELL_DMA_COPY_B` (`0xCAB5`)
    /// with GPU-side `SYS` flush + 1-word semaphore release, and wait for completion.
    pub fn copy_dma_1d<M: MmioBus>(
        &mut self,
        bus: &M,
        src_va: u64,
        dst_va: u64,
        len_bytes: u32,
        stage: &'static str,
    ) -> Result<u64, LimbError> {
        let seq = self.next_sem_value();
        let mut pb = [0u32; 24];
        let mut n = 0;

        // OFFSET_IN_UPPER/LOWER, OFFSET_OUT_UPPER/LOWER, PITCH_IN, PITCH_OUT, LINE_LENGTH_IN, LINE_COUNT
        pb[n] = method_incr(SUBCH_COPY, NVCAB5_OFFSET_IN_UPPER, 8);
        pb[n + 1] = (src_va >> 32) as u32;
        pb[n + 2] = src_va as u32;
        pb[n + 3] = (dst_va >> 32) as u32;
        pb[n + 4] = dst_va as u32;
        pb[n + 5] = len_bytes;
        pb[n + 6] = len_bytes;
        pb[n + 7] = len_bytes;
        pb[n + 8] = 1;
        n += 9;

        // SET_SEMAPHORE_A (hi), SET_SEMAPHORE_B (lo), SET_SEMAPHORE_PAYLOAD (seq)
        pb[n] = method_incr(SUBCH_COPY, NVCAB5_SET_SEMAPHORE_A, 3);
        pb[n + 1] = (self.sem_va >> 32) as u32;
        pb[n + 2] = self.sem_va as u32;
        pb[n + 3] = seq;
        n += 4;

        // LAUNCH_DMA: NON_PIPELINED (2) | FLUSH_ENABLE (1<<2) | RELEASE_ONE_WORD (1<<3)
        //             | SRC_PITCH (1<<7) | DST_PITCH (1<<8) | SRC_VIRTUAL (0<<12) | DST_VIRTUAL (0<<13)
        let launch_flags = NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED
            | (NVCAB5_LAUNCH_DMA_FLUSH_ENABLE_TRUE << 2)
            | (NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE << 3)
            | (NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH << 7)
            | (NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH << 8);
        pb[n] = method_incr(SUBCH_COPY, NVCAB5_LAUNCH_DMA, 1);
        pb[n + 1] = launch_flags;
        n += 2;

        self.submit(bus, &pb[..n]);
        self.wait_sem(bus, stage, seq, 2_000_000)
    }

    /// Submit a single bulk 2D-pitched DMA transfer (`len_bytes` multiple of `64 KiB`, e.g. `>= 16 MiB`)
    /// in one uninterrupted `LAUNCH_DMA` via `BLACKWELL_DMA_COPY_B` (`0xCAB5`), returning hardware
    /// `NV_PTIMER` elapsed nanoseconds.
    pub fn copy_dma_bulk_ns<M: MmioBus>(
        &mut self,
        bus: &M,
        src_va: u64,
        dst_va: u64,
        len_bytes: u32,
        stage: &'static str,
    ) -> Result<u64, LimbError> {
        let (pitch, lines) = if len_bytes >= 65536 && (len_bytes % 65536) == 0 {
            (65536u32, len_bytes / 65536)
        } else {
            (len_bytes, 1u32)
        };
        let seq = self.next_sem_value();
        let mut pb = [0u32; 24];
        let mut n = 0;

        pb[n] = method_incr(SUBCH_COPY, NVCAB5_OFFSET_IN_UPPER, 8);
        pb[n + 1] = (src_va >> 32) as u32;
        pb[n + 2] = src_va as u32;
        pb[n + 3] = (dst_va >> 32) as u32;
        pb[n + 4] = dst_va as u32;
        pb[n + 5] = pitch;
        pb[n + 6] = pitch;
        pb[n + 7] = pitch;
        pb[n + 8] = lines;
        n += 9;

        pb[n] = method_incr(SUBCH_COPY, NVCAB5_SET_SEMAPHORE_A, 3);
        pb[n + 1] = (self.sem_va >> 32) as u32;
        pb[n + 2] = self.sem_va as u32;
        pb[n + 3] = seq;
        n += 4;

        let multi_line = if lines > 1 { 1u32 << 9 } else { 0u32 };
        let launch_flags = NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED
            | (NVCAB5_LAUNCH_DMA_FLUSH_ENABLE_TRUE << 2)
            | (NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE << 3)
            | (NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH << 7)
            | (NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH << 8)
            | multi_line;
        pb[n] = method_incr(SUBCH_COPY, NVCAB5_LAUNCH_DMA, 1);
        pb[n + 1] = launch_flags;
        n += 2;

        let t0 = read_ptimer_ns(bus);
        self.submit(bus, &pb[..n]);
        self.wait_sem(bus, stage, seq, 5_000_000)?;
        let t1 = read_ptimer_ns(bus);
        Ok(t1.saturating_sub(t0))
    }

    /// Initialize `BLACKWELL_COMPUTE_B` (`0xCEC0`) on `SUBCH_COMPUTE` (1):
    /// `SET_OBJECT`, `SET_SPA_VERSION (12.0)`, shared/local memory windows,
    /// valid span overflow area, and `SET_CWD_SLOT_COUNT`.
    pub fn init_compute_engine<M: MmioBus>(
        &mut self,
        bus: &M,
        compute_class_engine_id: u32,
        shared_win_va: u64,
        local_win_va: u64,
        local_mem_va: u64,
        span_va: u64,
        span_size: u32,
    ) -> Result<(), LimbError> {
        // Step 0: Pure host-channel semaphore release (no engine methods) to verify PBDMA fetch
        let seq_host = self.next_sem_value();
        let host_pb = [
            method_incr(0, NVCA6F_SEM_ADDR_LO, 5),
            self.sem_va as u32,
            (self.sem_va >> 32) as u32,
            seq_host,
            0,
            NVCA6F_SEM_EXECUTE_OPERATION_RELEASE,
        ];
        self.submit(bus, &host_pb);
        self.wait_sem(bus, "gr_host_sem", seq_host, 2_000_000)?;

        // Step 1: Bind BLACKWELL_COMPUTE_B (0xCEC0) on SUBCH_COMPUTE (without WFI first)
        let seq0 = self.next_sem_value();
        let bind_pb = [
            method_incr(SUBCH_COMPUTE, NVCEC0_SET_OBJECT, 1),
            compute_class_engine_id,
            method_incr(0, NVCA6F_SEM_ADDR_LO, 5),
            self.sem_va as u32,
            (self.sem_va >> 32) as u32,
            seq0,
            0,
            NVCA6F_SEM_EXECUTE_OPERATION_RELEASE,
        ];
        self.submit(bus, &bind_pb);
        self.wait_sem(bus, "bind_compute_engine", seq0, 2_000_000)?;

        // Step 1b: Host WFI semaphore release
        let seq_wfi = self.next_sem_value();
        let wfi_pb = [
            method_incr(0, NVCA6F_SEM_ADDR_LO, 5),
            self.sem_va as u32,
            (self.sem_va >> 32) as u32,
            seq_wfi,
            0,
            NVCA6F_SEM_EXECUTE_OPERATION_RELEASE | (1u32 << 20),
        ];
        self.submit(bus, &wfi_pb);
        self.wait_sem(bus, "gr_wfi_sem", seq_wfi, 2_000_000)?;

        // Step 2: Configure Blackwell compute engine state
        let seq = self.next_sem_value();
        let mut pb = [0u32; 48];
        let mut n = 0;

        // SPA version 12.0 (Blackwell sm_120: major=12 in 15:8, minor=0 in 7:0)
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_SPA_VERSION, 1);
        pb[n + 1] = (12u32 << 8) | 0u32;
        n += 2;

        // Shared memory aperture window (40-bit+ base VA)
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2);
        pb[n + 1] = (shared_win_va >> 32) as u32;
        pb[n + 2] = shared_win_va as u32;
        n += 3;

        // Local memory aperture window
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2);
        pb[n + 1] = (local_win_va >> 32) as u32;
        pb[n + 2] = local_win_va as u32;
        n += 3;

        // Shader local memory backing VA + non-throttled size = 0 (our kernels have 0 B stack/spill)
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_SHADER_LOCAL_MEMORY_A, 2);
        pb[n + 1] = (local_mem_va >> 32) as u32;
        pb[n + 2] = local_mem_va as u32;
        n += 3;

        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3);
        pb[n + 1] = 0;
        pb[n + 2] = 0;
        pb[n + 3] = 0x100; // max SM count
        n += 4;

        // Valid span overflow area
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_A, 3);
        pb[n + 1] = (span_va >> 32) as u32;
        pb[n + 2] = span_va as u32;
        pb[n + 3] = span_size;
        n += 4;

        // CWD slot count (1..255)
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_CWD_SLOT_COUNT, 1);
        pb[n + 1] = 1;
        n += 2;

        // Invalidate shader I$/D$/C$
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI, 1);
        pb[n + 1] = (1u32 << 0) | (1u32 << 4) | (1u32 << 12);
        n += 2;

        // Compute engine semaphore release (1 word, flush enabled)
        pb[n] = method_incr(SUBCH_COMPUTE, NVCEC0_SET_REPORT_SEMAPHORE_A, 4);
        pb[n + 1] = (self.sem_va >> 32) as u32;
        pb[n + 2] = self.sem_va as u32;
        pb[n + 3] = seq;
        // OPERATION_RELEASE (0) | FLUSH_DISABLE_FALSE (0<<2) | STRUCTURE_SIZE_ONE_WORD (1<<28)
        pb[n + 4] = 1u32 << 28;
        n += 5;

        self.submit(bus, &pb[..n]);
        self.wait_sem(bus, "init_compute_engine", seq, 2_000_000)?;
        Ok(())
    }

    /// Enqueue a `QMDV05_00` dispatch (`SEND_PCAS_A` + `SEND_SIGNALING_PCAS2_B`)
    /// into the pushbuffer and ring the user-mode doorbell. Does NOT wait for
    /// completion so callers can either poll `wait_sem` or measure pure
    /// host-to-doorbell dispatch latency.
    pub fn dispatch_qmd_async<M: MmioBus>(&mut self, bus: &M, qmd_gpu_va: u64) {
        debug_assert!(qmd_gpu_va & 0xFF == 0, "QMDV05_00 VA must be 256-byte aligned");
        let pb = [
            method_incr(SUBCH_COMPUTE, NVCEC0_SEND_PCAS_A, 1),
            (qmd_gpu_va >> 8) as u32,
            method_incr(SUBCH_COMPUTE, NVCEC0_SEND_SIGNALING_PCAS2_B, 1),
            NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
        ];
        self.submit(bus, &pb);
    }

    /// Stage a pre-built `QMDV05_00` dispatch pushbuffer once so repeated
    /// back-to-back doorbell latency measurements only execute `kick_gpfifo`.
    pub fn stage_qmd_dispatch_pb(&mut self, qmd_gpu_va: u64) -> (u64, u32) {
        debug_assert!(qmd_gpu_va & 0xFF == 0, "QMDV05_00 VA must be 256-byte aligned");
        let pb = [
            method_incr(SUBCH_COMPUTE, NVCEC0_SEND_PCAS_A, 1),
            (qmd_gpu_va >> 8) as u32,
            method_incr(SUBCH_COMPUTE, NVCEC0_SEND_SIGNALING_PCAS2_B, 1),
            NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE,
        ];
        self.stage_pushbuf(&pb)
    }
}
