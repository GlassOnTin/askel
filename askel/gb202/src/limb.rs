//! Vendor-neutral `ComputeLimb` abstraction (VISION.md §5 & §6).
//!
//! Higher Crucible layers interact with hardware compute limbs through this
//! trait rather than coupling directly to NVIDIA Blackwell register maps or
//! GSP-RM wire formats. `Gb202Limb` is the first concrete implementation.

/// Low-level MMIO register transport implemented by the bare-metal kernel
/// (direct volatile reads/writes to mapped BAR0/BAR1 virtual addresses) or by
/// unit-test mocks.
pub trait MmioBus {
    /// Read a 32-bit little-endian register from `bar0_base + offset`.
    fn read32(&self, offset: u32) -> u32;

    /// Write a 32-bit little-endian register at `bar0_base + offset`.
    fn write32(&self, offset: u32, val: u32);

    /// Read a 64-bit little-endian word from the BAR1 aperture at `offset`.
    /// Returns `None` if BAR1 is not mapped or `offset` is outside the mapped window.
    fn bar1_read64(&self, offset: u64) -> Option<u64>;

    /// Write a 64-bit little-endian word to the BAR1 aperture at `offset`.
    /// Returns `false` if BAR1 is not mapped or `offset` is outside the mapped window.
    fn bar1_write64(&self, offset: u64, val: u64) -> bool;

    /// Monotonic microsecond timestamp (e.g. from calibrated TSC / PTIMER).
    fn now_us(&self) -> u64;

    /// Raw CPU timestamp counter for sub-microsecond latency measurement
    /// (calibrated empirically against GPU `NV_PTIMER`).
    fn rdtsc(&self) -> u64 {
        self.now_us().saturating_mul(1000)
    }

    /// Short spin-wait hint for polling loops.
    fn spin_hint(&self) {
        core::hint::spin_loop();
    }
}

/// Hardware identity reported by a probed compute limb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareIdentity {
    pub vendor_id: u16,
    pub device_id: u16,
    pub subsystem_vendor_id: u16,
    pub subsystem_device_id: u16,
    pub revision_id: u8,
    pub pci_bus: u8,
    pub pci_dev: u8,
    pub pci_func: u8,
    pub boot_id_0: u32,
    pub boot_id_42: u32,
    pub arch_code: u16,
    pub impl_code: u8,
    pub rev_major: u8,
    pub rev_minor: u8,
    pub bar0_phys: u64,
    pub bar1_phys: u64,
    pub bar1_size_bytes: u64,
    pub vram_bytes: u64,
}

/// High-level lifecycle milestone reached during limb firmware cold-boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LimbBootStage {
    Unprobed = 0,
    BarMapped = 1,
    FspBootComplete = 2,
    Wpr2VerifiedDown = 3,
    CotPayloadSent = 4,
    FspAckReceived = 5,
    GspTargetMaskReleased = 6,
    InitRpcsQueued = 7,
    GspLockdownReleased = 8,
    GspRiscvActive = 9,
    GspInitDone = 10,
    StaticInfoReceived = 11,
}

impl LimbBootStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unprobed => "unprobed",
            Self::BarMapped => "bar_mapped",
            Self::FspBootComplete => "fsp_boot_complete",
            Self::Wpr2VerifiedDown => "wpr2_verified_down",
            Self::CotPayloadSent => "cot_payload_sent",
            Self::FspAckReceived => "fsp_ack_received",
            Self::GspTargetMaskReleased => "gsp_target_mask_released",
            Self::InitRpcsQueued => "init_rpcs_queued",
            Self::GspLockdownReleased => "gsp_lockdown_released",
            Self::GspRiscvActive => "gsp_riscv_active",
            Self::GspInitDone => "gsp_init_done",
            Self::StaticInfoReceived => "static_info_received",
        }
    }
}

/// Vendor-neutral error surfaced by a compute limb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimbError {
    InvalidHardwareId { got: u32 },
    InvalidFirmwareBundle(&'static str),
    InsufficientDmaMemory { needed: usize, available: usize },
    FspNotReady { scratch: u32 },
    Wpr2AlreadyUp { lo: u64, hi: u64 },
    FspEmemTimeout,
    FspEmemOffsetMismatch { expected: u32, actual: u32 },
    FspResponseTimeout,
    FspError { fsp_status: u32 },
    GspTargetMaskTimeout { last_hwcfg2: u32, fmc_err: u32 },
    GspLockdownTimeout { last_hwcfg2: u32, mailbox0: u32, fmc_err: u32 },
    GspFmcError { mailbox0: u32, fmc_err: u32 },
    GspRiscvNotActive { cpuctl: u32 },
    MsgqSendFailed(&'static str),
    GspInitDoneTimeout { last_event: u32, rx_count: u32 },
    GspInitDoneFailed { rpc_result: u32 },
    GspNotBooted,
    RmRpcTimeout { function: u32 },
    RmRpcFailed { function: u32, status: u32 },
    RmAllocFailed { hclass: u32, status: u32 },
    RmControlFailed { cmd: u32, status: u32 },
    ChannelTimeout { stage: &'static str, expected: u32, observed: u32 },
    VerificationMismatch { stage: &'static str, expected: u64, observed: u64 },
    GmmuFaultNotObserved,
}

impl LimbError {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::InvalidHardwareId { .. } => "invalid_hardware_id",
            Self::InvalidFirmwareBundle(_) => "invalid_firmware_bundle",
            Self::InsufficientDmaMemory { .. } => "insufficient_dma_memory",
            Self::FspNotReady { .. } => "fsp_not_ready",
            Self::Wpr2AlreadyUp { .. } => "wpr2_already_up",
            Self::FspEmemTimeout => "fsp_emem_timeout",
            Self::FspEmemOffsetMismatch { .. } => "fsp_emem_offset_mismatch",
            Self::FspResponseTimeout => "fsp_response_timeout",
            Self::FspError { .. } => "fsp_error",
            Self::GspTargetMaskTimeout { .. } => "gsp_target_mask_timeout",
            Self::GspLockdownTimeout { .. } => "gsp_lockdown_timeout",
            Self::GspFmcError { .. } => "gsp_fmc_error",
            Self::GspRiscvNotActive { .. } => "gsp_riscv_not_active",
            Self::MsgqSendFailed(_) => "msgq_send_failed",
            Self::GspInitDoneTimeout { .. } => "gsp_init_done_timeout",
            Self::GspInitDoneFailed { .. } => "gsp_init_done_failed",
            Self::GspNotBooted => "gsp_not_booted",
            Self::RmRpcTimeout { .. } => "rm_rpc_timeout",
            Self::RmRpcFailed { .. } => "rm_rpc_failed",
            Self::RmAllocFailed { .. } => "rm_alloc_failed",
            Self::RmControlFailed { .. } => "rm_control_failed",
            Self::ChannelTimeout { .. } => "channel_timeout",
            Self::VerificationMismatch { .. } => "verification_mismatch",
            Self::GmmuFaultNotObserved => "gmmu_fault_not_observed",
        }
    }
}

/// Snapshot of limb health and control-processor status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimbHealth {
    pub fsp_boot_scratch: u32,
    pub fsp_boot_complete: bool,
    pub wpr2_lo_bytes: u64,
    pub wpr2_hi_bytes: u64,
    pub wpr2_up: bool,
    pub gsp_hwcfg2: u32,
    pub gsp_mailbox0: u32,
    pub gsp_mailbox1: u32,
    pub gsp_riscv_cpuctl: u32,
    pub gsp_riscv_active: bool,
    pub sec2_hwcfg2: u32,
    pub sec2_riscv_cpuctl: u32,
    pub fmc_scratch_err: u32,
}

/// Persistent VRAM KV-cache page handle exposed by `ComputeLimb` for Horizon 3
/// Copy-on-Write Hybrid State Tree snapshotting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageHandle {
    pub page_index: u32,
    pub gpu_va: u64,
    pub vram_phys: u64,
    pub bytes: u32,
    pub fnv1a64: u64,
}

impl KvPageHandle {
    pub const fn empty() -> Self {
        Self {
            page_index: 0,
            gpu_va: 0,
            vram_phys: 0,
            bytes: 0,
            fnv1a64: 0,
        }
    }
}

/// Explicit paged KV-cache table handle over VRAM KV blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageTableHandle {
    pub page_table_va: u64,
    pub page_tokens: u32,
    pub num_pages: u32,
    pub pages: [KvPageHandle; 4],
}

impl KvPageTableHandle {
    pub const fn empty() -> Self {
        Self {
            page_table_va: 0,
            page_tokens: 0,
            num_pages: 0,
            pages: [KvPageHandle::empty(); 4],
        }
    }
}

/// Persistent VRAM recurrent SSM state tensor handle exposed by `ComputeLimb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmStateHandle {
    pub gpu_va: u64,
    pub vram_phys: u64,
    pub bytes: u32,
    pub n_heads: u32,
    pub state_dim: u32,
    pub head_dim: u32,
    pub fnv1a64: u64,
}

impl SsmStateHandle {
    pub const fn empty() -> Self {
        Self {
            gpu_va: 0,
            vram_phys: 0,
            bytes: 0,
            n_heads: 0,
            state_dim: 0,
            head_dim: 0,
            fnv1a64: 0,
        }
    }
}

/// Combined persistent hybrid state descriptor (KV pages + SSM recurrent state)
/// cleanly separated from transient scratch activations for Horizon 3 CoW trees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridStateSnapshot {
    pub kv_pages: KvPageTableHandle,
    pub ssm_state: SsmStateHandle,
    pub tokens_committed: u32,
}

impl HybridStateSnapshot {
    pub const fn empty() -> Self {
        Self {
            kv_pages: KvPageTableHandle::empty(),
            ssm_state: SsmStateHandle::empty(),
            tokens_committed: 0,
        }
    }
}

/// Vendor-neutral compute limb contract.
pub trait ComputeLimb {
    /// Human-readable backend kind (e.g., `"nvidia-gb202"`).
    fn backend_kind(&self) -> &'static str;

    /// Probe silicon identity and local memory capacity.
    fn probe(&mut self) -> Result<HardwareIdentity, LimbError>;

    /// Snapshot control-processor and memory-protection state.
    fn health_snapshot(&self) -> LimbHealth;

    /// Reported local device memory capacity in bytes.
    fn vram_bytes(&self) -> u64;
}
