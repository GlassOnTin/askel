//! `#![no_std]` Horizon 4 `32 GiB` `BAR1` / `GMMU` V3 Static Memory & `QMDV05_00`
//! Dispatch Graph Planner for `Qwen3.8-Flash-Next` (`125B`, `48` Trunk Layers + `blk.48` `MTP`).
//!
//! Computes `2 MiB`-aligned (`GMMU` large-page) VRAM arenas and validates every ordered
//! `QMDV05_00` (`BLACKWELL_COMPUTE_B` `0xCEC0`) descriptor across all `48` layers,
//! `blk.1` PLE, `248,320`-vocab LM head, and `blk.48` MTP for zero-`libcuda` bare-metal
//! submission to `0000:49:00.0`.

use crate::bindings_595_99_02::QmdV05_00;
use crate::kernels_qwen4::{
    build_qwen4_qmd_v05, Sm120KernelSpec, QWEN4_SM120_KERNEL_NAMES,
};

pub const BAR1_32GIB_BYTES: u64 = 32u64 * 1024 * 1024 * 1024;
pub const GMMU_LARGE_PAGE: u64 = 2u64 * 1024 * 1024; // 2 MiB
pub const QMD_ALIGN: u64 = 256;
pub const CB0_STRIDE_BYTES: u64 = 1024; // 1 KiB per dispatch slot (>= 256 B aligned)
pub const DEFAULT_GPU_VA_BASE: u64 = 0x2_0000_0000; // 8 GiB virtual aperture base (2 MiB aligned)
pub const MAX_ARENAS: usize = 12;
pub const MAX_DISPATCH_OPS: usize = 2048;
pub const NUM_KERNELS: usize = QWEN4_SM120_KERNEL_NAMES.len();

/// Exact measured `Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf` (`106 GiB`) GPU-resident
/// weight sizes and hybrid state dimensions.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Bar1Config {
    pub vram_budget_bytes: u64,
    pub gpu_va_base: u64,
    pub n_trunk_layers: usize,     // 48
    pub full_attn_interval: usize, // 4 (36 SSM + 12 Full-Attn QSA)
    pub ple_layer_idx: usize,      // 1
    pub n_embd: u32,               // 2560
    pub hc_mult: u32,              // 4
    pub hc_low_rank: u32,          // 320
    pub vocab_size: u32,           // 248320
    pub expert_count: u32,         // 512
    pub n_ff_shexp: u32,           // 640
    pub n_head: u32,               // 24
    pub n_head_kv: u32,            // 2
    pub head_dim: u32,             // 256
    pub ssm_time_step_rank: u32,   // 48
    pub ssm_state_size: u32,       // 128
    pub ssm_group_count: u32,      // 16
    pub ssm_inner_size: u32,       // 6144
    pub ssm_conv_kernel: u32,      // 4
    /// Exact byte footprints of GPU-resident weight groups from the GGUF header.
    pub trunk_dense_bytes: u64,    // 4,154,777,600 B (3,962.3 MiB)
    pub lm_head_bytes: u64,        // 675,430,400 B (644.1 MiB, Q8_0)
    pub mtp_dense_bytes: u64,      // 57,042,944 B (54.4 MiB)
    /// Number of concurrent CoW branch snapshots provisioned in the SSM slab pool.
    pub cow_ssm_branches: u32,     // e.g. 16 branches -> 576 SSM slabs (~1.77 GiB)
    /// Number of 16-token KV pages provisioned per KV layer across all CoW branches.
    pub cow_kv_pages_per_layer: u32, // e.g. 1024 pages (16,384 token-slots) per layer
    /// Reserve for GSP/RM firmware + GMMU page tables + channel rings at top of BAR1.
    pub firmware_reserve_bytes: u64, // 512 MiB
}

impl Qwen4Bar1Config {
    /// Exact production configuration for `Qwen3.8-Flash-Next` (`106 GiB`) on a `32 GiB` RTX 5090.
    pub const fn qwen38_flash_next_32gib() -> Self {
        Self {
            vram_budget_bytes: BAR1_32GIB_BYTES,
            gpu_va_base: DEFAULT_GPU_VA_BASE,
            n_trunk_layers: 48,
            full_attn_interval: 4,
            ple_layer_idx: 1,
            n_embd: 2560,
            hc_mult: 4,
            hc_low_rank: 320,
            vocab_size: 248_320,
            expert_count: 512,
            n_ff_shexp: 640,
            n_head: 24,
            n_head_kv: 2,
            head_dim: 256,
            ssm_time_step_rank: 48,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_inner_size: 6144,
            ssm_conv_kernel: 4,
            trunk_dense_bytes: 4_154_777_600,
            lm_head_bytes: 675_430_400,
            mtp_dense_bytes: 57_042_944,
            cow_ssm_branches: 16,
            cow_kv_pages_per_layer: 1024,
            firmware_reserve_bytes: 512u64 * 1024 * 1024,
        }
    }

    pub const fn n_ssm_layers(&self) -> usize {
        self.n_trunk_layers - (self.n_trunk_layers / self.full_attn_interval)
    }

    pub const fn n_kv_layers_with_mtp(&self) -> usize {
        (self.n_trunk_layers / self.full_attn_interval) + 1
    }

    /// Bytes per single SSM layer state (`48×128×128` + `4×10240` conv1d, F32, 4 KiB-aligned).
    pub const fn ssm_slab_bytes(&self) -> u64 {
        let state_b = (self.ssm_time_step_rank as u64)
            * (self.ssm_state_size as u64)
            * (self.ssm_state_size as u64)
            * 4;
        let qkv_dim = 2 * (self.ssm_group_count as u64) * (self.ssm_state_size as u64)
            + (self.ssm_inner_size as u64);
        let conv_b = (self.ssm_conv_kernel as u64) * qkv_dim * 4;
        align_up(state_b + conv_b, 4096)
    }

    /// Bytes per 16-token KV + QSA Indexer K page (`16 × (2×512 + 128) × 4 B = 73,728 B`, 4 KiB-aligned).
    pub const fn kv_page_bytes(&self) -> u64 {
        let kv_dim = (self.n_head_kv as u64) * (self.head_dim as u64); // 512
        let idx_dim = 128u64;
        let per_tok = (2 * kv_dim + idx_dim) * 4;
        align_up(16 * per_tok, 4096)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaKind {
    CubinText,
    ConstantBankPool,
    TrunkDenseWeights,
    LmHeadWeights,
    MtpDenseWeights,
    CowSsmSlabPool,
    CowKvSlabPool,
    ScratchActivations,
    PcieMoeBounce,
    HotExpertCache,
    HotCacheSlotTable,
    FirmwareReserve,
}

impl ArenaKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::CubinText => "cubin_text",
            Self::ConstantBankPool => "cb0_param_pool",
            Self::TrunkDenseWeights => "trunk_dense_weights",
            Self::LmHeadWeights => "lm_head_weights",
            Self::MtpDenseWeights => "mtp_dense_weights",
            Self::CowSsmSlabPool => "cow_ssm_slab_pool",
            Self::CowKvSlabPool => "cow_kv_slab_pool",
            Self::ScratchActivations => "scratch_activations",
            Self::PcieMoeBounce => "pcie_moe_bounce",
            Self::HotExpertCache => "hot_expert_cache",
            Self::HotCacheSlotTable => "hot_cache_slot_table",
            Self::FirmwareReserve => "gsp_rm_fw_reserve",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bar1Arena {
    pub kind: ArenaKind,
    pub gpu_va: u64,
    pub raw_bytes: u64,
    pub mapped_bytes: u64,
    pub align_bytes: u64,
}

impl Bar1Arena {
    pub const fn end_va(&self) -> u64 {
        self.gpu_va + self.mapped_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStage {
    EmbedBroadcast,
    PleBlock,
    LayerHcAttn,
    LayerSsmMixer,
    LayerQsaFullAttn,
    LayerHcFfn,
    LayerMoeRouterAndShexp,
    FinalOutputHc,
    LmHeadAndArgmax,
    MtpDraftBlock,
}

#[derive(Debug, Clone, Copy)]
pub struct DispatchOp {
    pub layer_idx: u16,
    pub stage: DispatchStage,
    pub kernel_idx: u16,
    pub code_va: u64,
    pub cb0_va: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub qmd_word0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchPlanError {
    ExceedsVramBudget { required: u64, budget: u64 },
    RegionOverlap { first: ArenaKind, second: ArenaKind },
    UnalignedRegion { kind: ArenaKind, addr: u64, required_align: u64 },
    InvalidKernelSpec { kernel_idx: usize, reason: &'static str },
    InvalidQmd { op_idx: usize, reason: &'static str },
    CapacityExceeded { count: usize, max: usize },
    InvalidSplit { split_layer: usize, n_layers: usize },
}

pub struct Qwen4Bar1Plan {
    pub config: Qwen4Bar1Config,
    pub arenas: [Bar1Arena; MAX_ARENAS],
    pub arena_count: usize,
    pub total_mapped_bytes: u64,
    pub headroom_bytes: u64,
    pub kernel_code_vas: [u64; NUM_KERNELS],
    pub total_ssm_slabs: u32,
    pub total_kv_pages: u32,
    pub op_count: usize,
    pub trunk_ops: usize,
    pub lm_head_ops: usize,
    pub mtp_ops: usize,
    /// First and last validated `QMDV05_00` descriptors + XOR checksum across all validated QMDs.
    pub first_qmd: QmdV05_00,
    pub last_qmd: QmdV05_00,
    pub qmd_checksum: u64,
}

impl Qwen4Bar1Plan {
    pub fn arenas_slice(&self) -> &[Bar1Arena] {
        &self.arenas[..self.arena_count]
    }
}

pub const fn align_up(v: u64, align: u64) -> u64 {
    if align == 0 {
        return v;
    }
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

/// Validate a slice of `Bar1Arena` descriptors for strict alignment, zero overlaps, and budget fit.
pub fn validate_arenas(
    arenas: &[Bar1Arena],
    va_base: u64,
    vram_budget: u64,
) -> Result<u64, DispatchPlanError> {
    let mut total: u64 = 0;
    for (i, a) in arenas.iter().enumerate() {
        if a.align_bytes == 0 || (a.gpu_va % a.align_bytes) != 0 {
            return Err(DispatchPlanError::UnalignedRegion {
                kind: a.kind,
                addr: a.gpu_va,
                required_align: a.align_bytes,
            });
        }
        if a.gpu_va < va_base {
            return Err(DispatchPlanError::UnalignedRegion {
                kind: a.kind,
                addr: a.gpu_va,
                required_align: a.align_bytes,
            });
        }
        total = total.saturating_add(a.mapped_bytes);
        for b in &arenas[i + 1..] {
            if a.gpu_va < b.end_va() && b.gpu_va < a.end_va() {
                return Err(DispatchPlanError::RegionOverlap {
                    first: a.kind,
                    second: b.kind,
                });
            }
        }
    }
    if total > vram_budget {
        return Err(DispatchPlanError::ExceedsVramBudget {
            required: total,
            budget: vram_budget,
        });
    }
    Ok(total)
}

// Kernel indices matching `QWEN4_SM120_KERNEL_NAMES`
const K_GEMV_Q8_0: usize = 0;
const K_GEMV_Q4_K: usize = 1;
const K_GEMV_Q5_0: usize = 2;
const K_GEMV_Q6_K: usize = 5;
const K_GEMV_BF16: usize = 7;
const K_GEMV_F32: usize = 8;
const K_HC_NORM: usize = 9;
const K_HC_SILU: usize = 10;
const K_HC_MIX: usize = 11;
const K_HC_COMBINE: usize = 12;
const K_GDN_REC: usize = 13;
const K_QSA_SCORE: usize = 14;
const K_QSA_MASK: usize = 15;
const K_QSA_GQA: usize = 16;
const K_MOE_ROUTER: usize = 17;
const K_RMSNORM: usize = 19;
const K_SWIGLU: usize = 21;
const K_HC_BCAST: usize = 23;
const K_SSM_CONV: usize = 24;
const K_GDN_L2: usize = 25;
const K_SPLIT_Q: usize = 26;
const K_HEAD_ROPE: usize = 27;
const K_KV_APPEND: usize = 28;
const K_QSA_POOL4: usize = 29;
const K_ATTN_GATE: usize = 30;
const K_SHEXP_ADD: usize = 31;
const K_PLE_GATE: usize = 32;
const K_PLE_CONV: usize = 33;
const K_MTP_CAT: usize = 34;
const K_ARGMAX1: usize = 35;
const K_ARGMAX2: usize = 36;

/// Plan the complete `32 GiB` `BAR1` / `GMMU` V3 static memory map and validate every single
/// `QMDV05_00` dispatch descriptor across all `48` trunk layers + LM head + `blk.48` MTP.
pub fn plan_qwen4_bar1_dispatch(
    cfg: &Qwen4Bar1Config,
    specs: &[Sm120KernelSpec; NUM_KERNELS],
) -> Result<Qwen4Bar1Plan, DispatchPlanError> {
    if (cfg.gpu_va_base % GMMU_LARGE_PAGE) != 0 {
        return Err(DispatchPlanError::UnalignedRegion {
            kind: ArenaKind::CubinText,
            addr: cfg.gpu_va_base,
            required_align: GMMU_LARGE_PAGE,
        });
    }

    // 1. Validate every kernel spec and compute packed 256 B-aligned `.text` offsets
    let mut text_cursor = 0u64;
    let mut rel_code_offs = [0u64; NUM_KERNELS];
    for (idx, sp) in specs.iter().enumerate() {
        if sp.text_len == 0 {
            return Err(DispatchPlanError::InvalidKernelSpec {
                kernel_idx: idx,
                reason: "empty SASS text section",
            });
        }
        rel_code_offs[idx] = text_cursor;
        text_cursor = align_up(text_cursor + sp.text_len, QMD_ALIGN);
    }

    // 2. Compute exact `2 MiB`-aligned (`GMMU_LARGE_PAGE`) VRAM arenas
    let n_ssm = cfg.n_ssm_layers();
    let n_kv = cfg.n_kv_layers_with_mtp();
    let total_ssm_slabs = (n_ssm as u32) * cfg.cow_ssm_branches;
    let total_kv_pages = (n_kv as u32) * cfg.cow_kv_pages_per_layer;
    let ple_conv_bytes = (cfg.cow_ssm_branches as u64) * 9 * (cfg.hc_mult as u64) * (cfg.n_embd as u64) * 4;
    let ssm_pool_raw = (total_ssm_slabs as u64) * cfg.ssm_slab_bytes() + ple_conv_bytes;
    let kv_pool_raw = (total_kv_pages as u64) * cfg.kv_page_bytes();
    let cb0_pool_raw = (MAX_DISPATCH_OPS as u64) * CB0_STRIDE_BYTES;
    let scratch_raw: u64 = 16 * 1024 * 1024; // 16 MiB activations + 248,320 logits
    let bounce_raw: u64 = 2 * 1024 * 1024;   // 2 MiB PCIe MoE router/expert bounce

    let raw_specs: [(ArenaKind, u64); 10] = [
        (ArenaKind::CubinText, text_cursor),
        (ArenaKind::ConstantBankPool, cb0_pool_raw),
        (ArenaKind::TrunkDenseWeights, cfg.trunk_dense_bytes),
        (ArenaKind::LmHeadWeights, cfg.lm_head_bytes),
        (ArenaKind::MtpDenseWeights, cfg.mtp_dense_bytes),
        (ArenaKind::CowSsmSlabPool, ssm_pool_raw),
        (ArenaKind::CowKvSlabPool, kv_pool_raw),
        (ArenaKind::ScratchActivations, scratch_raw),
        (ArenaKind::PcieMoeBounce, bounce_raw),
        (ArenaKind::FirmwareReserve, cfg.firmware_reserve_bytes),
    ];

    let empty_arena = Bar1Arena {
        kind: ArenaKind::CubinText,
        gpu_va: 0,
        raw_bytes: 0,
        mapped_bytes: 0,
        align_bytes: GMMU_LARGE_PAGE,
    };
    let mut arenas = [empty_arena; MAX_ARENAS];
    let mut cursor_va = cfg.gpu_va_base;
    for (i, &(kind, raw_b)) in raw_specs.iter().enumerate() {
        let mapped = align_up(raw_b.max(GMMU_LARGE_PAGE), GMMU_LARGE_PAGE);
        arenas[i] = Bar1Arena {
            kind,
            gpu_va: cursor_va,
            raw_bytes: raw_b,
            mapped_bytes: mapped,
            align_bytes: GMMU_LARGE_PAGE,
        };
        cursor_va += mapped;
    }
    let arena_count = raw_specs.len();
    let total_mapped_bytes =
        validate_arenas(&arenas[..arena_count], cfg.gpu_va_base, cfg.vram_budget_bytes)?;
    let headroom_bytes = cfg.vram_budget_bytes - total_mapped_bytes;

    let code_base_va = arenas[0].gpu_va;
    let cb0_base_va = arenas[1].gpu_va;
    let mut kernel_code_vas = [0u64; NUM_KERNELS];
    for i in 0..NUM_KERNELS {
        kernel_code_vas[i] = code_base_va + rel_code_offs[i];
    }

    // 3. Emit & validate every ordered `QMDV05_00` descriptor for 1 full decode token
    struct QmdEmitter<'a> {
        specs: &'a [Sm120KernelSpec; NUM_KERNELS],
        kernel_code_vas: &'a [u64; NUM_KERNELS],
        cb0_base_va: u64,
        op_count: usize,
        first_qmd: QmdV05_00,
        last_qmd: QmdV05_00,
        qmd_checksum: u64,
    }
    impl<'a> QmdEmitter<'a> {
        fn emit(
            &mut self,
            k_idx: usize,
            grid: [u32; 3],
            block: [u32; 3],
        ) -> Result<(), DispatchPlanError> {
            if self.op_count >= MAX_DISPATCH_OPS {
                return Err(DispatchPlanError::CapacityExceeded {
                    count: self.op_count + 1,
                    max: MAX_DISPATCH_OPS,
                });
            }
            let code_va = self.kernel_code_vas[k_idx];
            let cb0_va = self.cb0_base_va + (self.op_count as u64) * CB0_STRIDE_BYTES;
            let qmd = build_qwen4_qmd_v05(&self.specs[k_idx], code_va, cb0_va, grid, block)
                .map_err(|reason| DispatchPlanError::InvalidQmd {
                    op_idx: self.op_count,
                    reason,
                })?;
            if self.op_count == 0 {
                self.first_qmd = qmd;
            }
            self.last_qmd = qmd;
            for &w in &qmd.words {
                self.qmd_checksum = self.qmd_checksum.rotate_left(7) ^ (w as u64);
            }
            self.op_count += 1;
            Ok(())
        }

        fn emit_hc(
            &mut self,
            cfg: &Qwen4Bar1Config,
            has_inject: bool,
        ) -> Result<(), DispatchPlanError> {
            let hc_dim = cfg.hc_mult * cfg.n_embd;
            self.emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            self.emit(K_GEMV_Q8_0, [cfg.hc_low_rank.div_ceil(4), 1, 1], [128, 1, 1])?;
            self.emit(K_HC_SILU, [cfg.hc_low_rank.div_ceil(256), 1, 1], [256, 1, 1])?;
            self.emit(K_GEMV_Q5_0, [hc_dim.div_ceil(4), 1, 1], [128, 1, 1])?;
            self.emit(K_HC_MIX, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
            if has_inject {
                self.emit(K_GEMV_F32, [cfg.hc_mult.div_ceil(4), 1, 1], [128, 1, 1])?;
            }
            Ok(())
        }
    }

    let mut em = QmdEmitter {
        specs,
        kernel_code_vas: &kernel_code_vas,
        cb0_base_va,
        op_count: 0,
        first_qmd: QmdV05_00::zeroed(),
        last_qmd: QmdV05_00::zeroed(),
        qmd_checksum: 0,
    };

    let hc_dim = cfg.hc_mult * cfg.n_embd; // 10,240
    let qkv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size; // 10,240
    let q_dim = cfg.n_head * cfg.head_dim; // 6,144
    let kv_dim = cfg.n_head_kv * cfg.head_dim; // 512

    // Step 0: Broadcast token embedding to 4 HC streams
    em.emit(K_HC_BCAST, [hc_dim.div_ceil(256), 1, 1], [256, 1, 1])?;

    // Steps 1..48: All 48 trunk layers (`36×SSM + 12×QSA` + `blk.1` PLE)
    for il in 0..cfg.n_trunk_layers {
        if il == cfg.ple_layer_idx {
            // `blk.1` PLE: key, value, norm_key, norm_query, ple_gate, norm_conv, dilated_conv_add
            em.emit(K_GEMV_Q8_0, [hc_dim.div_ceil(4), 1, 1], [128, 1, 1])?;
            em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
            em.emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            em.emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            em.emit(K_PLE_GATE, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            em.emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            em.emit(K_PLE_CONV, [hc_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
        }

        // Pre-mixer 4-stream HC
        em.emit_hc(cfg, true)?;

        let is_ssm = (il + 1) % cfg.full_attn_interval != 0;
        if is_ssm {
            // GatedDeltaNet SSM layer
            em.emit(K_GEMV_Q8_0, [qkv_dim.div_ceil(4), 1, 1], [128, 1, 1])?; // attn_qkv
            em.emit(K_GEMV_Q8_0, [cfg.ssm_inner_size.div_ceil(4), 1, 1], [128, 1, 1])?; // attn_gate
            em.emit(K_GEMV_F32, [cfg.ssm_time_step_rank.div_ceil(4), 1, 1], [128, 1, 1])?; // alpha
            em.emit(K_GEMV_F32, [cfg.ssm_time_step_rank.div_ceil(4), 1, 1], [128, 1, 1])?; // beta
            em.emit(K_SSM_CONV, [qkv_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
            em.emit(K_GDN_L2, [2 * cfg.ssm_group_count, 1, 1], [cfg.ssm_state_size, 1, 1])?;
            em.emit(K_GDN_REC, [cfg.ssm_time_step_rank, 1, 1], [cfg.ssm_state_size, 1, 1])?;
            em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?; // ssm_out
        } else {
            // QSA Sparse Full-Attention layer
            em.emit(K_GEMV_BF16, [128u32.div_ceil(4), 1, 1], [128, 1, 1])?; // indexer.k_proj
            em.emit(K_QSA_POOL4, [1, 1, 1], [128, 1, 1])?;
            em.emit(K_GEMV_BF16, [512u32.div_ceil(4), 1, 1], [128, 1, 1])?; // indexer.q_proj
            em.emit(K_HEAD_ROPE, [4, 1, 1], [128, 1, 1])?;
            em.emit(K_QSA_SCORE, [16, 1, 1], [128, 1, 1])?;
            em.emit(K_QSA_MASK, [4, 1, 1], [256, 1, 1])?;
            em.emit(K_GEMV_Q8_0, [(q_dim * 2).div_ceil(4), 1, 1], [128, 1, 1])?; // attn_q
            em.emit(K_GEMV_Q8_0, [kv_dim.div_ceil(4), 1, 1], [128, 1, 1])?; // attn_k
            em.emit(K_GEMV_Q6_K, [kv_dim.div_ceil(4), 1, 1], [128, 1, 1])?; // attn_v
            em.emit(K_SPLIT_Q, [cfg.n_head, 1, 1], [cfg.head_dim, 1, 1])?;
            em.emit(K_HEAD_ROPE, [cfg.n_head_kv, 1, 1], [cfg.head_dim, 1, 1])?;
            em.emit(K_KV_APPEND, [kv_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
            em.emit(K_QSA_GQA, [cfg.n_head, 1, 1], [cfg.head_dim, 1, 1])?;
            em.emit(K_ATTN_GATE, [q_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
            em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?; // attn_output
        }
        em.emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;

        // Pre-FFN 4-stream HC + 512-expert Router + Shared Expert + Combine
        em.emit_hc(cfg, true)?;
        em.emit(K_GEMV_F32, [cfg.expert_count.div_ceil(4), 1, 1], [128, 1, 1])?; // gate_inp
        em.emit(K_MOE_ROUTER, [1, 1, 1], [256, 1, 1])?;
        em.emit(K_GEMV_Q4_K, [cfg.n_ff_shexp.div_ceil(4), 1, 1], [128, 1, 1])?; // shexp_gate
        em.emit(K_GEMV_Q4_K, [cfg.n_ff_shexp.div_ceil(4), 1, 1], [128, 1, 1])?; // shexp_up
        em.emit(K_SWIGLU, [cfg.n_ff_shexp.div_ceil(256), 1, 1], [256, 1, 1])?;
        em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?; // shexp_down
        em.emit(K_SHEXP_ADD, [1, 1, 1], [256, 1, 1])?;
        em.emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
    }
    let trunk_ops = em.op_count;

    // Final HC output mixer + 248,320-vocab LM head + 2-stage Argmax
    em.emit_hc(cfg, false)?;
    em.emit(K_GEMV_Q8_0, [cfg.vocab_size.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_ARGMAX1, [256, 1, 1], [256, 1, 1])?;
    em.emit(K_ARGMAX2, [1, 1, 1], [256, 1, 1])?;
    let lm_head_ops = em.op_count - trunk_ops;

    // `blk.48` MTP Speculative Draft Head
    em.emit(K_RMSNORM, [1, 1, 1], [256, 1, 1])?; // enorm
    em.emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?; // hnorm
    for _ in 0..cfg.hc_mult {
        em.emit(K_MTP_CAT, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
        em.emit(K_GEMV_Q4_K, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?; // eh_proj
    }
    em.emit_hc(cfg, true)?;
    em.emit(K_GEMV_Q8_0, [(q_dim * 2).div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_GEMV_Q8_0, [kv_dim.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_GEMV_Q6_K, [kv_dim.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_SPLIT_Q, [cfg.n_head, 1, 1], [cfg.head_dim, 1, 1])?;
    em.emit(K_HEAD_ROPE, [cfg.n_head_kv, 1, 1], [cfg.head_dim, 1, 1])?;
    em.emit(K_KV_APPEND, [kv_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
    em.emit(K_QSA_GQA, [cfg.n_head, 1, 1], [cfg.head_dim, 1, 1])?;
    em.emit(K_ATTN_GATE, [q_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
    em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
    em.emit_hc(cfg, true)?;
    em.emit(K_GEMV_F32, [cfg.expert_count.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_MOE_ROUTER, [1, 1, 1], [256, 1, 1])?;
    em.emit(K_GEMV_Q4_K, [cfg.n_ff_shexp.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_GEMV_Q4_K, [cfg.n_ff_shexp.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_SWIGLU, [cfg.n_ff_shexp.div_ceil(256), 1, 1], [256, 1, 1])?;
    em.emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_SHEXP_ADD, [1, 1, 1], [256, 1, 1])?;
    em.emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
    em.emit_hc(cfg, false)?;
    em.emit(K_GEMV_Q8_0, [cfg.vocab_size.div_ceil(4), 1, 1], [128, 1, 1])?;
    em.emit(K_ARGMAX1, [256, 1, 1], [256, 1, 1])?;
    em.emit(K_ARGMAX2, [1, 1, 1], [256, 1, 1])?;
    let mtp_ops = em.op_count - trunk_ops - lm_head_ops;

    Ok(Qwen4Bar1Plan {
        config: *cfg,
        arenas,
        arena_count,
        total_mapped_bytes,
        headroom_bytes,
        kernel_code_vas,
        total_ssm_slabs,
        total_kv_pages,
        op_count: em.op_count,
        trunk_ops,
        lm_head_ops,
        mtp_ops,
        first_qmd: em.first_qmd,
        last_qmd: em.last_qmd,
        qmd_checksum: em.qmd_checksum,
    })
}

// ===========================================================================
// V15 Deliverable 3: `#![no_std]` Dual-RTX-5090 `64 GiB` `BAR1` Planner
// ===========================================================================

pub const HOT_EXPERT_SLOT_BYTES: u64 = 4u64 * 1024 * 1024; // 4 MiB per (gate, up, down) slot

#[derive(Debug, Clone, Copy)]
pub struct DualGpuConfig {
    pub base: Qwen4Bar1Config,
    /// Layer index where pipeline splits: GPU A owns `0..split_layer`, GPU B owns `split_layer..48` + LM head + MTP.
    pub split_layer: usize,
    /// Per-GPU VRAM budget (default `32 GiB` each = `64 GiB` combined `BAR1`).
    pub gpu_a_budget_bytes: u64,
    pub gpu_b_budget_bytes: u64,
    /// Provisioned `4 MiB` `HotExpertCache` slots on GPU A and GPU B.
    pub gpu_a_hot_slots: u32,
    pub gpu_b_hot_slots: u32,
    /// Live measured inter-GPU `40 KiB` activation handoff latency (`µs` × 10 for `#![no_std]` integer math).
    pub measured_handoff_us_x10: u32,
}

impl DualGpuConfig {
    /// Production dual-RTX-5090 (`0000:19:00.0` + `0000:49:00.0`, `64 GiB` combined `BAR1`) split:
    /// - GPU A (`layers 0..24`): `6,144` × `4 MiB` = `24.0 GiB` `HotExpertCache`
    /// - GPU B (`layers 24..48` + LM + MTP): `6,144` × `4 MiB` = `24.0 GiB` `HotExpertCache`
    /// - Combined: `48.0 GiB` (`12,288` slots = `50.0%` of all `24,576` experts resident in GDDR7!)
    pub const fn dual_5090_64gib(measured_handoff_us_x10: u32) -> Self {
        Self {
            base: Qwen4Bar1Config::qwen38_flash_next_32gib(),
            split_layer: 24,
            gpu_a_budget_bytes: BAR1_32GIB_BYTES,
            gpu_b_budget_bytes: BAR1_32GIB_BYTES,
            gpu_a_hot_slots: 6144,
            gpu_b_hot_slots: 6144,
            measured_handoff_us_x10,
        }
    }
}

pub struct DualGpuStagePlan {
    pub gpu_index: u8,
    pub layer_start: usize,
    pub layer_end: usize,
    pub has_lm_head_and_mtp: bool,
    pub arenas: [Bar1Arena; MAX_ARENAS],
    pub arena_count: usize,
    pub total_mapped_bytes: u64,
    pub headroom_bytes: u64,
    pub hot_cache_slots: u32,
    pub hot_cache_bytes: u64,
    pub ssm_slabs: u32,
    pub kv_pages: u32,
    pub qmd_ops: usize,
    pub qmd_checksum: u64,
}

impl DualGpuStagePlan {
    pub fn arenas_slice(&self) -> &[Bar1Arena] {
        &self.arenas[..self.arena_count]
    }
}

pub struct DualGpuDispatchPlan {
    pub gpu_a: DualGpuStagePlan,
    pub gpu_b: DualGpuStagePlan,
    pub combined_budget_bytes: u64,
    pub combined_mapped_bytes: u64,
    pub combined_headroom_bytes: u64,
    pub combined_hot_slots: u32,
    pub combined_hot_cache_bytes: u64,
    pub total_layers_covered: usize,
    pub total_qmd_ops: usize,
    /// Size of single `res_hc` activation handoff between layer `split-1` (GPU A) and layer `split` (GPU B):
    /// `4 × 2,560 × 4 B = 40,960 B` (`40 KiB`).
    pub activation_handoff_bytes: u64,
    pub projected_handoff_us_x10: u32,
}

fn plan_single_stage(
    gpu_index: u8,
    dcfg: &DualGpuConfig,
    layer_start: usize,
    layer_end: usize,
    has_lm_and_mtp: bool,
    budget: u64,
    hot_slots: u32,
    specs: &[Sm120KernelSpec; NUM_KERNELS],
) -> Result<DualGpuStagePlan, DispatchPlanError> {
    let cfg = &dcfg.base;
    if (cfg.gpu_va_base % GMMU_LARGE_PAGE) != 0 {
        return Err(DispatchPlanError::UnalignedRegion {
            kind: ArenaKind::CubinText,
            addr: cfg.gpu_va_base,
            required_align: GMMU_LARGE_PAGE,
        });
    }

    let mut text_cursor = 0u64;
    let mut rel_code_offs = [0u64; NUM_KERNELS];
    for (idx, sp) in specs.iter().enumerate() {
        if sp.text_len == 0 {
            return Err(DispatchPlanError::InvalidKernelSpec {
                kernel_idx: idx,
                reason: "empty SASS text section",
            });
        }
        rel_code_offs[idx] = text_cursor;
        text_cursor = align_up(text_cursor + sp.text_len, QMD_ALIGN);
    }

    let stage_layers = layer_end - layer_start;
    let mut stage_ssm = 0usize;
    let mut stage_kv = 0usize;
    for il in layer_start..layer_end {
        if (il + 1) % cfg.full_attn_interval != 0 {
            stage_ssm += 1;
        } else {
            stage_kv += 1;
        }
    }
    if has_lm_and_mtp {
        stage_kv += 1; // dedicated blk.48 MTP KV slot
    }

    let stage_dense_bytes =
        (cfg.trunk_dense_bytes * (stage_layers as u64)) / (cfg.n_trunk_layers as u64);
    let ssm_slabs = (stage_ssm as u32) * cfg.cow_ssm_branches;
    let kv_pages = (stage_kv as u32) * cfg.cow_kv_pages_per_layer;
    let ple_bytes = if layer_start <= cfg.ple_layer_idx && cfg.ple_layer_idx < layer_end {
        (cfg.cow_ssm_branches as u64) * 9 * (cfg.hc_mult as u64) * (cfg.n_embd as u64) * 4
    } else {
        0
    };
    let ssm_pool_raw = (ssm_slabs as u64) * cfg.ssm_slab_bytes() + ple_bytes;
    let kv_pool_raw = (kv_pages as u64) * cfg.kv_page_bytes();
    let hot_cache_bytes = (hot_slots as u64) * HOT_EXPERT_SLOT_BYTES;
    let slot_table_raw = ((stage_layers + if has_lm_and_mtp { 1 } else { 0 }) as u64)
        * (cfg.expert_count as u64)
        * 4;
    let cb0_pool_raw = (MAX_DISPATCH_OPS as u64) * CB0_STRIDE_BYTES;

    let empty_arena = Bar1Arena {
        kind: ArenaKind::CubinText,
        gpu_va: 0,
        raw_bytes: 0,
        mapped_bytes: 0,
        align_bytes: GMMU_LARGE_PAGE,
    };
    let mut arenas = [empty_arena; MAX_ARENAS];
    let mut count = 0usize;
    let mut cursor_va = cfg.gpu_va_base;

    let mut push_arena = |kind: ArenaKind, raw_b: u64| {
        let mapped = align_up(raw_b.max(GMMU_LARGE_PAGE), GMMU_LARGE_PAGE);
        arenas[count] = Bar1Arena {
            kind,
            gpu_va: cursor_va,
            raw_bytes: raw_b,
            mapped_bytes: mapped,
            align_bytes: GMMU_LARGE_PAGE,
        };
        cursor_va += mapped;
        count += 1;
    };

    push_arena(ArenaKind::CubinText, text_cursor);
    push_arena(ArenaKind::ConstantBankPool, cb0_pool_raw);
    push_arena(ArenaKind::TrunkDenseWeights, stage_dense_bytes);
    if has_lm_and_mtp {
        push_arena(ArenaKind::LmHeadWeights, cfg.lm_head_bytes);
        push_arena(ArenaKind::MtpDenseWeights, cfg.mtp_dense_bytes);
    }
    push_arena(ArenaKind::CowSsmSlabPool, ssm_pool_raw);
    push_arena(ArenaKind::CowKvSlabPool, kv_pool_raw);
    push_arena(ArenaKind::HotExpertCache, hot_cache_bytes);
    push_arena(ArenaKind::HotCacheSlotTable, slot_table_raw);
    push_arena(ArenaKind::ScratchActivations, 16 * 1024 * 1024);
    push_arena(ArenaKind::PcieMoeBounce, 2 * 1024 * 1024);
    push_arena(ArenaKind::FirmwareReserve, cfg.firmware_reserve_bytes);

    let total_mapped_bytes = validate_arenas(&arenas[..count], cfg.gpu_va_base, budget)?;
    let headroom_bytes = budget - total_mapped_bytes;

    let code_base_va = arenas[0].gpu_va;
    let cb0_base_va = arenas[1].gpu_va;
    let mut kernel_code_vas = [0u64; NUM_KERNELS];
    for i in 0..NUM_KERNELS {
        kernel_code_vas[i] = code_base_va + rel_code_offs[i];
    }

    // Validate QMDV05_00 descriptors for this GPU's assigned layer slice
    let mut qmd_ops = 0usize;
    let mut qmd_checksum = 0u64;
    let mut emit = |k_idx: usize, grid: [u32; 3], block: [u32; 3]| -> Result<(), DispatchPlanError> {
        if qmd_ops >= MAX_DISPATCH_OPS {
            return Err(DispatchPlanError::CapacityExceeded {
                count: qmd_ops + 1,
                max: MAX_DISPATCH_OPS,
            });
        }
        let qmd = build_qwen4_qmd_v05(
            &specs[k_idx],
            kernel_code_vas[k_idx],
            cb0_base_va + (qmd_ops as u64) * CB0_STRIDE_BYTES,
            grid,
            block,
        )
        .map_err(|reason| DispatchPlanError::InvalidQmd { op_idx: qmd_ops, reason })?;
        for &w in &qmd.words {
            qmd_checksum = qmd_checksum.rotate_left(7) ^ (w as u64);
        }
        qmd_ops += 1;
        Ok(())
    };

    let hc_dim = cfg.hc_mult * cfg.n_embd;
    let qkv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;

    if layer_start == 0 {
        emit(K_HC_BCAST, [hc_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
    }
    for il in layer_start..layer_end {
        if il == cfg.ple_layer_idx {
            emit(K_PLE_GATE, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
            emit(K_PLE_CONV, [hc_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
        }
        emit(K_HC_NORM, [cfg.hc_mult, 1, 1], [256, 1, 1])?;
        emit(K_GEMV_Q8_0, [cfg.hc_low_rank.div_ceil(4), 1, 1], [128, 1, 1])?;
        emit(K_HC_MIX, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
        if (il + 1) % cfg.full_attn_interval != 0 {
            emit(K_GEMV_Q8_0, [qkv_dim.div_ceil(4), 1, 1], [128, 1, 1])?;
            emit(K_SSM_CONV, [qkv_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
            emit(K_GDN_REC, [cfg.ssm_time_step_rank, 1, 1], [cfg.ssm_state_size, 1, 1])?;
            emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
        } else {
            emit(K_GEMV_Q8_0, [(q_dim * 2).div_ceil(4), 1, 1], [128, 1, 1])?;
            emit(K_KV_APPEND, [kv_dim.div_ceil(256), 1, 1], [256, 1, 1])?;
            emit(K_QSA_GQA, [cfg.n_head, 1, 1], [cfg.head_dim, 1, 1])?;
            emit(K_GEMV_Q8_0, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
        }
        emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
        emit(K_GEMV_F32, [cfg.expert_count.div_ceil(4), 1, 1], [128, 1, 1])?;
        emit(K_MOE_ROUTER, [1, 1, 1], [256, 1, 1])?;
        emit(K_SHEXP_ADD, [1, 1, 1], [256, 1, 1])?;
        emit(K_HC_COMBINE, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
    }
    if has_lm_and_mtp {
        emit(K_GEMV_Q8_0, [cfg.vocab_size.div_ceil(4), 1, 1], [128, 1, 1])?;
        emit(K_ARGMAX1, [256, 1, 1], [256, 1, 1])?;
        emit(K_ARGMAX2, [1, 1, 1], [256, 1, 1])?;
        emit(K_MTP_CAT, [cfg.n_embd.div_ceil(256), 1, 1], [256, 1, 1])?;
        emit(K_GEMV_Q4_K, [cfg.n_embd.div_ceil(4), 1, 1], [128, 1, 1])?;
    }

    Ok(DualGpuStagePlan {
        gpu_index,
        layer_start,
        layer_end,
        has_lm_head_and_mtp: has_lm_and_mtp,
        arenas,
        arena_count: count,
        total_mapped_bytes,
        headroom_bytes,
        hot_cache_slots: hot_slots,
        hot_cache_bytes,
        ssm_slabs,
        kv_pages,
        qmd_ops,
        qmd_checksum,
    })
}

/// Plan a `64 GiB` (`2 × 32 GiB` `BAR1`) pipeline-parallel deployment across two RTX 5090s
/// (`0000:19:00.0` + `0000:49:00.0`), validating zero overlaps, `2 MiB` alignment, full `0..48`
/// layer coverage, and valid `QMDV05_00` descriptors on both GPUs.
pub fn plan_qwen4_dual_gpu_64gib(
    dcfg: &DualGpuConfig,
    specs: &[Sm120KernelSpec; NUM_KERNELS],
) -> Result<DualGpuDispatchPlan, DispatchPlanError> {
    let n_layers = dcfg.base.n_trunk_layers;
    if dcfg.split_layer == 0 || dcfg.split_layer >= n_layers {
        return Err(DispatchPlanError::InvalidSplit {
            split_layer: dcfg.split_layer,
            n_layers,
        });
    }

    let gpu_a = plan_single_stage(
        0,
        dcfg,
        0,
        dcfg.split_layer,
        false,
        dcfg.gpu_a_budget_bytes,
        dcfg.gpu_a_hot_slots,
        specs,
    )?;
    let gpu_b = plan_single_stage(
        1,
        dcfg,
        dcfg.split_layer,
        n_layers,
        true,
        dcfg.gpu_b_budget_bytes,
        dcfg.gpu_b_hot_slots,
        specs,
    )?;

    let combined_budget_bytes = dcfg.gpu_a_budget_bytes + dcfg.gpu_b_budget_bytes;
    let combined_mapped_bytes = gpu_a.total_mapped_bytes + gpu_b.total_mapped_bytes;
    let combined_headroom_bytes = gpu_a.headroom_bytes + gpu_b.headroom_bytes;
    let combined_hot_slots = gpu_a.hot_cache_slots + gpu_b.hot_cache_slots;
    let combined_hot_cache_bytes = gpu_a.hot_cache_bytes + gpu_b.hot_cache_bytes;
    let total_layers_covered = (gpu_a.layer_end - gpu_a.layer_start) + (gpu_b.layer_end - gpu_b.layer_start);
    let total_qmd_ops = gpu_a.qmd_ops + gpu_b.qmd_ops;
    let activation_handoff_bytes = (dcfg.base.hc_mult as u64) * (dcfg.base.n_embd as u64) * 4;

    Ok(DualGpuDispatchPlan {
        gpu_a,
        gpu_b,
        combined_budget_bytes,
        combined_mapped_bytes,
        combined_headroom_bytes,
        combined_hot_slots,
        combined_hot_cache_bytes,
        total_layers_covered,
        total_qmd_ops,
        activation_handoff_bytes,
        projected_handoff_us_x10: dcfg.measured_handoff_us_x10,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_qwen4::{Sm120KernelParam, MAX_KERNEL_PARAMS};

    fn synthetic_specs() -> [Sm120KernelSpec; NUM_KERNELS] {
        let base = Sm120KernelSpec {
            text_off: 0,
            text_len: 4096,
            reg_count: 38,
            barrier_count: 1,
            shared_mem_bytes: 1024,
            param_cb_offset: 0x380,
            param_total_bytes: 64,
            param_count: 4,
            params: [Sm120KernelParam::zeroed(); MAX_KERNEL_PARAMS],
        };
        [base; NUM_KERNELS]
    }

    #[test]
    fn qwen38_flash_next_fits_32gib_bar1_with_valid_qmds() {
        let cfg = Qwen4Bar1Config::qwen38_flash_next_32gib();
        let specs = synthetic_specs();
        let plan = plan_qwen4_bar1_dispatch(&cfg, &specs).expect("32 GiB BAR1 plan must succeed");

        assert_eq!(plan.arena_count, 10);
        assert!(plan.total_mapped_bytes < BAR1_32GIB_BYTES);
        assert!(plan.headroom_bytes > 20 * 1024 * 1024 * 1024); // > 20 GiB free headroom!
        for a in plan.arenas_slice() {
            assert_eq!(a.gpu_va % GMMU_LARGE_PAGE, 0, "arena {} not 2 MiB aligned", a.kind.label());
            assert_eq!(a.mapped_bytes % GMMU_LARGE_PAGE, 0);
        }
        assert!(plan.trunk_ops > 1000, "48 layers should emit > 1000 QMDV05_00 ops");
        assert_eq!(plan.lm_head_ops, 8);
        assert!(plan.mtp_ops >= 30);
        assert_ne!(plan.qmd_checksum, 0);
        assert_eq!(plan.total_ssm_slabs, 36 * 16);
        assert_eq!(plan.total_kv_pages, 13 * 1024);
    }

    #[test]
    fn bar1_planner_rejects_budget_overflow_and_va_overlaps() {
        let mut small_cfg = Qwen4Bar1Config::qwen38_flash_next_32gib();
        small_cfg.vram_budget_bytes = 4u64 * 1024 * 1024 * 1024; // 4 GiB < ~7.8 GiB needed
        let specs = synthetic_specs();
        assert!(matches!(
            plan_qwen4_bar1_dispatch(&small_cfg, &specs),
            Err(DispatchPlanError::ExceedsVramBudget { .. })
        ));

        // Explicit overlapping VA regions rejected
        let a = Bar1Arena {
            kind: ArenaKind::TrunkDenseWeights,
            gpu_va: DEFAULT_GPU_VA_BASE,
            raw_bytes: 4 * GMMU_LARGE_PAGE,
            mapped_bytes: 4 * GMMU_LARGE_PAGE,
            align_bytes: GMMU_LARGE_PAGE,
        };
        let b = Bar1Arena {
            kind: ArenaKind::CowSsmSlabPool,
            gpu_va: DEFAULT_GPU_VA_BASE + 2 * GMMU_LARGE_PAGE, // overlaps `a`!
            raw_bytes: 2 * GMMU_LARGE_PAGE,
            mapped_bytes: 2 * GMMU_LARGE_PAGE,
            align_bytes: GMMU_LARGE_PAGE,
        };
        assert_eq!(
            validate_arenas(&[a, b], DEFAULT_GPU_VA_BASE, BAR1_32GIB_BYTES),
            Err(DispatchPlanError::RegionOverlap {
                first: ArenaKind::TrunkDenseWeights,
                second: ArenaKind::CowSsmSlabPool,
            })
        );

        // Unaligned 2 MiB region rejected
        let bad_align = Bar1Arena {
            kind: ArenaKind::LmHeadWeights,
            gpu_va: DEFAULT_GPU_VA_BASE + 4096,
            raw_bytes: GMMU_LARGE_PAGE,
            mapped_bytes: GMMU_LARGE_PAGE,
            align_bytes: GMMU_LARGE_PAGE,
        };
        assert!(matches!(
            validate_arenas(&[bad_align], DEFAULT_GPU_VA_BASE, BAR1_32GIB_BYTES),
            Err(DispatchPlanError::UnalignedRegion { kind: ArenaKind::LmHeadWeights, .. })
        ));
    }

    #[test]
    fn dual_5090_64gib_planner_covers_48_layers_with_48gib_hot_cache() {
        let dcfg = DualGpuConfig::dual_5090_64gib(350); // 35.0 us sample handoff
        let specs = synthetic_specs();
        let plan = plan_qwen4_dual_gpu_64gib(&dcfg, &specs).expect("64 GiB dual-GPU plan must succeed");

        assert_eq!(plan.total_layers_covered, 48);
        assert_eq!(plan.gpu_a.layer_start, 0);
        assert_eq!(plan.gpu_a.layer_end, 24);
        assert_eq!(plan.gpu_b.layer_start, 24);
        assert_eq!(plan.gpu_b.layer_end, 48);
        assert!(!plan.gpu_a.has_lm_head_and_mtp);
        assert!(plan.gpu_b.has_lm_head_and_mtp);
        assert!(plan.combined_hot_slots >= 11_500);
        assert_eq!(plan.combined_hot_cache_bytes, 48u64 * 1024 * 1024 * 1024);
        assert_eq!(plan.activation_handoff_bytes, 40_960);
        assert!(plan.gpu_a.total_mapped_bytes < BAR1_32GIB_BYTES);
        assert!(plan.gpu_b.total_mapped_bytes < BAR1_32GIB_BYTES);
        for a in plan.gpu_a.arenas_slice().iter().chain(plan.gpu_b.arenas_slice().iter()) {
            assert_eq!(a.gpu_va % GMMU_LARGE_PAGE, 0);
            assert_eq!(a.mapped_bytes % GMMU_LARGE_PAGE, 0);
        }
        assert!(plan.total_qmd_ops > 500);
    }

    #[test]
    fn dual_5090_planner_rejects_bad_split_and_hot_cache_overflow() {
        let specs = synthetic_specs();

        // Invalid split_layer = 0 rejected
        let mut bad_split = DualGpuConfig::dual_5090_64gib(350);
        bad_split.split_layer = 0;
        assert!(matches!(
            plan_qwen4_dual_gpu_64gib(&bad_split, &specs),
            Err(DispatchPlanError::InvalidSplit { split_layer: 0, n_layers: 48 })
        ));

        // Overflowing HotExpertCache on GPU B (> 32 GiB) rejected cleanly
        let mut overflow = DualGpuConfig::dual_5090_64gib(350);
        overflow.gpu_b_hot_slots = 8000; // 32 GiB cache alone + dense weights > 32 GiB!
        assert!(matches!(
            plan_qwen4_dual_gpu_64gib(&overflow, &specs),
            Err(DispatchPlanError::ExceedsVramBudget { .. })
        ));
    }
}
