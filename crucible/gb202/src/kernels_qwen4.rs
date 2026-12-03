//! Blackwell `sm_120` (`BLACKWELL_COMPUTE_B` `0xCEC0`, `QMDV05_00`) Quantized GEMV &
//! `qwen4exp` Operator Kernel Metadata + `#![no_std]` CUBIN ELF Parser.
//!
//! Parses real `sm_120` `.cubin` ELF images produced by `nvcc -arch=sm_120 -cubin`
//! (`crucible/gb202/kernels/qwen4_sm120.cu`), extracting `.text.<name>` SASS byte ranges,
//! `.nv.shared.<name>` static shared memory, `EIATTR_REGCOUNT`, `EIATTR_PARAM_CBANK`,
//! and every `EIATTR_KPARAM_INFO` constant-bank parameter descriptor without `std` or `libcuda`.

use crate::bindings_595_99_02::QmdV05_00;
use crate::bundle::SassKernelDesc;
use crate::stage_b::build_qmd_v05;

pub const MAX_KERNEL_PARAMS: usize = 16;

/// All 8 GGML weight formats required by `Qwen2.5` and `Qwen3.8-Flash-Next` (`qwen4exp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sm120QuantFormat {
    Q8_0,
    Q4K,
    Q5_0,
    Q5_1,
    Q5K,
    Q6K,
    Iq4Nl,
    Bf16,
}

impl Sm120QuantFormat {
    pub const ALL: [Sm120QuantFormat; 8] = [
        Self::Q8_0,
        Self::Q4K,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q5K,
        Self::Q6K,
        Self::Iq4Nl,
        Self::Bf16,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq4Nl => "IQ4_NL",
            Self::Bf16 => "BF16",
        }
    }

    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Q8_0 => "gemv_q8_0_sm120",
            Self::Q4K => "gemv_q4_k_sm120",
            Self::Q5_0 => "gemv_q5_0_sm120",
            Self::Q5_1 => "gemv_q5_1_sm120",
            Self::Q5K => "gemv_q5_k_sm120",
            Self::Q6K => "gemv_q6_k_sm120",
            Self::Iq4Nl => "gemv_iq4_nl_sm120",
            Self::Bf16 => "gemv_bf16_sm120",
        }
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q5_0 | Self::Q5_1 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
            Self::Bf16 => 1,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Nl => 18,
            Self::Bf16 => 2,
        }
    }

    /// Validate GEMV matrix dimensions `(n_rows, n_cols)` and return exact total weight bytes.
    pub fn validate_dims(self, n_rows: usize, n_cols: usize) -> Result<usize, &'static str> {
        if n_rows == 0 || n_cols == 0 {
            return Err("GEMV dimensions must be non-zero");
        }
        let be = self.block_elems();
        if n_cols % be != 0 {
            return Err("n_cols is not a multiple of quant block_elems");
        }
        let row_bytes = (n_cols / be)
            .checked_mul(self.block_bytes())
            .ok_or("row_bytes overflow")?;
        n_rows.checked_mul(row_bytes).ok_or("matrix bytes overflow")
    }
}

/// Complete list of `sm_120` entry functions compiled from `crucible/gb202/kernels/qwen4_sm120.cu`.
pub const QWEN4_SM120_KERNEL_NAMES: [&str; 37] = [
    "gemv_q8_0_sm120",
    "gemv_q4_k_sm120",
    "gemv_q5_0_sm120",
    "gemv_q5_1_sm120",
    "gemv_q5_k_sm120",
    "gemv_q6_k_sm120",
    "gemv_iq4_nl_sm120",
    "gemv_bf16_sm120",
    "gemv_f32_sm120",
    "hc_4stream_norm_sm120",
    "hc_4stream_silu_scale_sm120",
    "hc_4stream_mix_sm120",
    "hc_4stream_combine_sm120",
    "gdn_recurrence_sm120",
    "qsa_score_blocks_sm120",
    "qsa_build_eviction_mask_sm120",
    "qsa_sparse_gqa_sm120",
    "moe_router_top10_sm120",
    "vec_axpy_sm120",
    "rmsnorm_sm120",
    "rope_neox_and_kv_append_sm120",
    "swiglu_mul_sm120",
    "vec_add_sm120",
    "hc_broadcast_embd_sm120",
    "ssm_conv1d_silu_sm120",
    "gdn_l2norm_qk_sm120",
    "qwen4_split_q_gate_norm_rope_sm120",
    "head_rmsnorm_partial_rope_sm120",
    "kv_append_sm120",
    "qsa_pool4_norm_rope_sm120",
    "attn_sigmoid_gate_sm120",
    "shexp_sigmoid_add_sm120",
    "ple_gate_sm120",
    "ple_dilated_conv_add_sm120",
    "mtp_concat_eh_sm120",
    "argmax_f32_stage1_sm120",
    "argmax_f32_stage2_sm120",
];

/// V14 batched `K=2` quantized GEMV & fused hot-expert MoE merge kernels (`sm_120`).
pub const QWEN4_V14_K2_KERNEL_NAMES: [&str; 9] = [
    "gemv2_q8_0_sm120",
    "gemv2_q4_k_sm120",
    "gemv2_q5_0_sm120",
    "gemv2_q5_1_sm120",
    "gemv2_q5_k_sm120",
    "gemv2_q6_k_sm120",
    "gemv2_bf16_sm120",
    "gemv2_f32_sm120",
    "moe_merge_shexp_sm120",
];

/// V15 GPU-resident indirect cached-MoE & pure-SASS Rank-16 `LoRA` DPO kernels (`sm_120`).
pub const QWEN4_V15_KERNEL_NAMES: [&str; 17] = [
    "moe_lookup_slots_sm120",
    "moe_indirect_gate_up_swiglu_q4_k_sm120",
    "moe_indirect_gate_up_swiglu_q5_k_sm120",
    "moe_indirect_down_reduce_q5_1_sm120",
    "moe_indirect_down_reduce_q8_0_sm120",
    "lora_fwd_a_sm120",
    "lora_fwd_b_add_sm120",
    "softmax_logprob_stats_sm120",
    "softmax_dpo_grad_sm120",
    "gemv_q8_0_t_sm120",
    "rmsnorm_bwd_sm120",
    "swiglu_bwd_sm120",
    "lora_bwd_b_sm120",
    "lora_bwd_dmid_sm120",
    "lora_bwd_a_sm120",
    "lora_bwd_dx_add_sm120",
    "adamw_step_sm120",
];

/// V16 zero-sync atomic miss-counter lookup & exact multi-layer causal GQA/RoPE backward kernels (`sm_120`).
pub const QWEN4_V16_KERNEL_NAMES: [&str; 3] = [
    "moe_lookup_slots_accum_sm120",
    "gqa_bwd_sm120",
    "rope_neox_bwd_sm120",
];

/// V17 static `cuGraphExec` indirect/dynamic kernels & `125B` `blk.47` + `output_hc` backward kernels (`sm_120`).
pub const QWEN4_V17_KERNEL_NAMES: [&str; 14] = [
    "ple_dilated_conv_add_ind_sm120",
    "ssm_conv1d_silu_ind_sm120",
    "gdn_recurrence_ind_sm120",
    "qwen4_split_q_gate_norm_rope_dyn_sm120",
    "head_rmsnorm_partial_rope_dyn_sm120",
    "qsa_pool4_norm_rope_ind_sm120",
    "kv_append_ind_sm120",
    "qsa_sparse_gqa_ind_sm120",
    "copy_slab_ind_sm120",
    "hc_4stream_mix_bwd_sm120",
    "hc_4stream_silu_scale_bwd_sm120",
    "hc_4stream_combine_bwd_sm120",
    "shexp_scale_bwd_sm120",
    "gemv_f32_t_add_sm120",
];

/// V21 batched prompt-chunk GEMM, batched HC/MoE, and lazy paged FP16 KV + live QSA Top-2048 kernels (`sm_120`).
pub const QWEN4_V21_KERNEL_NAMES: [&str; 28] = [
    "gemm_batch_q8_0_sm120",
    "gemm_batch_q4_k_sm120",
    "gemm_batch_q5_0_sm120",
    "gemm_batch_q5_1_sm120",
    "gemm_batch_q5_k_sm120",
    "gemm_batch_q6_k_sm120",
    "gemm_batch_bf16_sm120",
    "gemm_batch_f32_sm120",
    "hc_broadcast_embd_batch_sm120",
    "hc_4stream_norm_batch_sm120",
    "hc_4stream_silu_scale_batch_sm120",
    "hc_4stream_mix_batch_sm120",
    "hc_4stream_combine_batch_sm120",
    "swiglu_mul_batch_sm120",
    "moe_router_top10_batch_sm120",
    "moe_lookup_slots_batch_sm120",
    "moe_indirect_gate_up_swiglu_batch_q4_k_sm120",
    "moe_indirect_gate_up_swiglu_batch_q5_k_sm120",
    "moe_indirect_down_reduce_batch_q5_1_sm120",
    "moe_indirect_down_reduce_batch_q8_0_sm120",
    "moe_merge_shexp_batch_sm120",
    "kv_append_paged_f16_sm120",
    "kv_append_paged_f16_ind_sm120",
    "qsa_pool4_paged_f16_sm120",
    "qsa_pool4_paged_f16_ind_sm120",
    "qsa_score_blocks_paged_f16_sm120",
    "qsa_sparse_gqa_paged_f16_sm120",
    "qsa_sparse_gqa_paged_f16_ind_sm120",
];

/// V22 batched register-resident SSM + batched paged FP16 FullAttn/QSA prefill kernels (`sm_120`).
pub const QWEN4_V22_KERNEL_NAMES: [&str; 8] = [
    "ssm_conv1d_silu_batch_sm120",
    "gdn_recurrence_batch_sm120",
    "qwen4_split_q_gate_norm_rope_batch_sm120",
    "head_rmsnorm_partial_rope_batch_sm120",
    "kv_append_paged_f16_batch_sm120",
    "qsa_pool4_paged_f16_batch_sm120",
    "qsa_score_blocks_paged_f16_batch_sm120",
    "qsa_sparse_gqa_paged_f16_batch_sm120",
];

/// Constant-bank parameter slot decoded from `EIATTR_KPARAM_INFO`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sm120KernelParam {
    pub ordinal: u16,
    /// Byte offset relative to `param_cb_offset` (e.g. `0x380` on Blackwell `sm_120`).
    pub offset: u16,
    pub size: u16,
}

impl Sm120KernelParam {
    pub const fn zeroed() -> Self {
        Self {
            ordinal: 0,
            offset: 0,
            size: 0,
        }
    }
}

/// Complete bare-metal `sm_120` kernel descriptor extracted directly from a `.cubin` ELF.
#[derive(Debug, Clone, Copy)]
pub struct Sm120KernelSpec {
    pub text_off: u64,
    pub text_len: u64,
    pub reg_count: u32,
    pub barrier_count: u32,
    pub shared_mem_bytes: u32,
    pub param_cb_offset: u32,
    pub param_total_bytes: u32,
    pub param_count: usize,
    pub params: [Sm120KernelParam; MAX_KERNEL_PARAMS],
}

impl Sm120KernelSpec {
    pub const fn to_sass_desc(&self) -> SassKernelDesc {
        SassKernelDesc {
            code_off: self.text_off,
            code_len: self.text_len,
            reg_count: self.reg_count,
            barrier_count: self.barrier_count,
            shared_mem_bytes: self.shared_mem_bytes,
            param_cb_offset: self.param_cb_offset,
        }
    }
}

// ===========================================================================
// Pure `#![no_std]` 64-Bit CUBIN ELF + `.nv.info` Parser
// ===========================================================================

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const EIFMT_NVAL: u8 = 0x01;
const EIFMT_BVAL: u8 = 0x02;
const EIFMT_HVAL: u8 = 0x03;
const EIFMT_SVAL: u8 = 0x04;

const EIATTR_PARAM_CBANK: u8 = 0x0A;
const EIATTR_KPARAM_INFO: u8 = 0x17;
const EIATTR_CBANK_PARAM_SIZE: u8 = 0x19;
const EIATTR_REGCOUNT: u8 = 0x2F;
const EIATTR_NUM_BARRIERS: u8 = 0x4C;

#[inline]
fn rd_u16(b: &[u8], off: usize) -> Result<u16, &'static str> {
    let sl = b.get(off..off + 2).ok_or("ELF read u16 out of bounds")?;
    Ok(u16::from_le_bytes([sl[0], sl[1]]))
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> Result<u32, &'static str> {
    let sl = b.get(off..off + 4).ok_or("ELF read u32 out of bounds")?;
    Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> Result<u64, &'static str> {
    let sl = b.get(off..off + 8).ok_or("ELF read u64 out of bounds")?;
    Ok(u64::from_le_bytes([
        sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7],
    ]))
}

#[derive(Clone, Copy)]
struct Elf64Shdr {
    sh_name: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_info: u32,
}

fn read_shdr(cubin: &[u8], shoff: usize, shentsz: usize, idx: usize) -> Result<Elf64Shdr, &'static str> {
    let base = shoff
        .checked_add(idx.checked_mul(shentsz).ok_or("shdr index overflow")?)
        .ok_or("shdr offset overflow")?;
    if base + 64 > cubin.len() {
        return Err("ELF section header out of bounds");
    }
    Ok(Elf64Shdr {
        sh_name: rd_u32(cubin, base)?,
        sh_flags: rd_u64(cubin, base + 8)?,
        sh_offset: rd_u64(cubin, base + 24)?,
        sh_size: rd_u64(cubin, base + 32)?,
        sh_info: rd_u32(cubin, base + 44)?,
    })
}

fn sec_name<'a>(cubin: &'a [u8], strtab: &Elf64Shdr, name_off: u32) -> Result<&'a [u8], &'static str> {
    let start = (strtab.sh_offset as usize)
        .checked_add(name_off as usize)
        .ok_or("shstrtab offset overflow")?;
    let end_limit = (strtab.sh_offset as usize)
        .checked_add(strtab.sh_size as usize)
        .ok_or("shstrtab end overflow")?
        .min(cubin.len());
    if start >= end_limit {
        return Err("section name offset outside shstrtab");
    }
    let slice = &cubin[start..end_limit];
    let nul = slice
        .iter()
        .position(|&c| c == 0)
        .ok_or("unterminated section name")?;
    Ok(&slice[..nul])
}

fn matches_prefixed(name: &[u8], prefix: &[u8], suffix: &[u8]) -> bool {
    name.len() == prefix.len() + suffix.len()
        && &name[..prefix.len()] == prefix
        && &name[prefix.len()..] == suffix
}

/// Parse a `sm_120` CUBIN ELF binary and extract the exact SASS text range, register/barrier/smem
/// counts, constant-bank parameter base (`0x380` on Blackwell), and `EIATTR_KPARAM_INFO` parameter
/// table for `kernel_name`.
pub fn parse_cubin_kernel_spec(
    cubin: &[u8],
    kernel_name: &str,
) -> Result<Sm120KernelSpec, &'static str> {
    if cubin.len() < 64 || cubin[0..4] != ELF_MAGIC || cubin[4] != 2 {
        return Err("not a valid 64-bit CUBIN ELF");
    }
    let shoff = rd_u64(cubin, 40)? as usize;
    let shentsz = rd_u16(cubin, 58)? as usize;
    let shnum = rd_u16(cubin, 60)? as usize;
    let shstrndx = rd_u16(cubin, 62)? as usize;
    if shentsz < 64 || shstrndx >= shnum {
        return Err("malformed ELF section header table");
    }

    let strtab = read_shdr(cubin, shoff, shentsz, shstrndx)?;
    let kbytes = kernel_name.as_bytes();

    let mut text_hdr: Option<Elf64Shdr> = None;
    let mut smem_hdr: Option<Elf64Shdr> = None;
    let mut global_nvinfo: Option<Elf64Shdr> = None;
    let mut fn_nvinfo: Option<Elf64Shdr> = None;

    for i in 0..shnum {
        let hdr = read_shdr(cubin, shoff, shentsz, i)?;
        let name = sec_name(cubin, &strtab, hdr.sh_name)?;
        if matches_prefixed(name, b".text.", kbytes) {
            text_hdr = Some(hdr);
        } else if matches_prefixed(name, b".nv.shared.", kbytes) {
            smem_hdr = Some(hdr);
        } else if name == b".nv.info" {
            global_nvinfo = Some(hdr);
        } else if matches_prefixed(name, b".nv.info.", kbytes) {
            fn_nvinfo = Some(hdr);
        }
    }

    let text = text_hdr.ok_or("kernel .text.<name> section not found in CUBIN")?;
    let text_end = text
        .sh_offset
        .checked_add(text.sh_size)
        .ok_or(".text section overflow")?;
    if (text_end as usize) > cubin.len() || text.sh_size == 0 {
        return Err("kernel .text section empty or out of bounds");
    }

    let sym_idx = text.sh_info & 0x00FF_FFFF;
    let mut reg_count = text.sh_info >> 24;
    let mut barrier_count = ((text.sh_flags >> 20) & 0x1F) as u32;
    let shared_mem_bytes = smem_hdr.map(|h| h.sh_size as u32).unwrap_or(0);

    // Parse global `.nv.info` for `EIATTR_REGCOUNT` matching `sym_idx` (CUDA 12/13 sm_120 puts
    // register counts in `.nv.info` rather than `sh_info >> 24`).
    if let Some(gi) = global_nvinfo {
        let start = gi.sh_offset as usize;
        let end = start.saturating_add(gi.sh_size as usize).min(cubin.len());
        let mut cur = start;
        while cur + 4 <= end {
            let fmt = cubin[cur];
            let attr = cubin[cur + 1];
            match fmt {
                EIFMT_NVAL | EIFMT_BVAL | EIFMT_HVAL => {
                    cur += 4;
                }
                EIFMT_SVAL => {
                    let sz = rd_u16(cubin, cur + 2)? as usize;
                    let pay = cur + 4;
                    if pay + sz > end {
                        break;
                    }
                    if attr == EIATTR_REGCOUNT && sz >= 8 {
                        let s_id = rd_u32(cubin, pay)?;
                        let rc = rd_u32(cubin, pay + 4)?;
                        if s_id == sym_idx {
                            reg_count = rc;
                        }
                    }
                    cur = pay + sz;
                }
                _ => break,
            }
        }
    }

    // Parse `.nv.info.<name>` for `EIATTR_PARAM_CBANK`, `EIATTR_CBANK_PARAM_SIZE`, and `EIATTR_KPARAM_INFO`
    let mut param_cb_offset: u32 = 0x380; // Blackwell sm_120 default
    let mut param_total_bytes: u32 = 0;
    let mut params = [Sm120KernelParam::zeroed(); MAX_KERNEL_PARAMS];
    let mut param_count = 0usize;

    if let Some(fi) = fn_nvinfo {
        let start = fi.sh_offset as usize;
        let end = start.saturating_add(fi.sh_size as usize).min(cubin.len());
        let mut cur = start;
        while cur + 4 <= end {
            let fmt = cubin[cur];
            let attr = cubin[cur + 1];
            match fmt {
                EIFMT_NVAL => {
                    cur += 4;
                }
                EIFMT_BVAL => {
                    if attr == EIATTR_NUM_BARRIERS {
                        barrier_count = cubin[cur + 2] as u32;
                    }
                    cur += 4;
                }
                EIFMT_HVAL => {
                    let hval = rd_u16(cubin, cur + 2)? as u32;
                    if attr == EIATTR_CBANK_PARAM_SIZE {
                        param_total_bytes = hval;
                    }
                    cur += 4;
                }
                EIFMT_SVAL => {
                    let sz = rd_u16(cubin, cur + 2)? as usize;
                    let pay = cur + 4;
                    if pay + sz > end {
                        break;
                    }
                    if attr == EIATTR_PARAM_CBANK && sz >= 8 {
                        let off_and_sz = rd_u32(cubin, pay + 4)?;
                        param_cb_offset = off_and_sz & 0xFFFF;
                        let cb_sz = (off_and_sz >> 16) & 0xFFFF;
                        if cb_sz > 0 {
                            param_total_bytes = cb_sz;
                        }
                    } else if attr == EIATTR_KPARAM_INFO && sz >= 12 {
                        let ordinal = rd_u16(cubin, pay + 4)?;
                        let offset = rd_u16(cubin, pay + 6)?;
                        let flags = rd_u32(cubin, pay + 8)?;
                        let psize = ((flags >> 18) & 0x3FFF) as u16;
                        if param_count < MAX_KERNEL_PARAMS {
                            params[param_count] = Sm120KernelParam {
                                ordinal,
                                offset,
                                size: psize,
                            };
                            param_count += 1;
                        }
                    }
                    cur = pay + sz;
                }
                _ => break,
            }
        }
    }

    // Insertion sort parameters by ascending `ordinal` (`0, 1, 2, ...`)
    for i in 1..param_count {
        let key = params[i];
        let mut j = i;
        while j > 0 && params[j - 1].ordinal > key.ordinal {
            params[j] = params[j - 1];
            j -= 1;
        }
        params[j] = key;
    }

    Ok(Sm120KernelSpec {
        text_off: text.sh_offset,
        text_len: text.sh_size,
        reg_count,
        barrier_count,
        shared_mem_bytes,
        param_cb_offset,
        param_total_bytes,
        param_count,
        params,
    })
}

/// Build and validate a bare-metal `QMDV05_00` (`BLACKWELL_COMPUTE_B` `0xCEC0`) descriptor
/// ready for Horizon 4 GPFIFO submission on `0000:49:00.0`.
pub fn build_qwen4_qmd_v05(
    spec: &Sm120KernelSpec,
    code_va: u64,
    cb0_va: u64,
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<QmdV05_00, &'static str> {
    if spec.text_len == 0 {
        return Err("invalid kernel spec: empty SASS text");
    }
    if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
        return Err("invalid QMD grid dimension (must be >= 1)");
    }
    if block[0] == 0 || block[1] == 0 || block[2] == 0 {
        return Err("invalid QMD block dimension (must be >= 1)");
    }
    let cta_threads = (block[0] as u64)
        .saturating_mul(block[1] as u64)
        .saturating_mul(block[2] as u64);
    if cta_threads > 1024 {
        return Err("invalid QMD block size: exceeds 1024 threads per CTA");
    }
    if (code_va & 0xFF) != 0 {
        return Err("code_va must be 256-byte aligned for Blackwell QMDV05_00");
    }
    if (cb0_va & 0xFF) != 0 {
        return Err("cb0_va must be 256-byte aligned for Blackwell QMDV05_00");
    }
    let reg_count = spec.reg_count.max(16);
    let desc = SassKernelDesc {
        code_off: spec.text_off as u64,
        code_len: spec.text_len as u64,
        reg_count,
        barrier_count: spec.barrier_count,
        shared_mem_bytes: spec.shared_mem_bytes,
        param_cb_offset: spec.param_cb_offset,
    };
    let cb0_size = ((spec.param_cb_offset + spec.param_total_bytes + 255) & !255).max(1024);
    Ok(build_qmd_v05(
        code_va,
        &desc,
        (grid[0], grid[1], grid[2]),
        (block[0], block[1], block[2]),
        cb0_va,
        cb0_size,
        None,
        0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_format_dim_validation_rejects_bad_multiples() {
        assert_eq!(Sm120QuantFormat::Q8_0.validate_dims(64, 256), Ok(64 * 8 * 34));
        assert_eq!(Sm120QuantFormat::Q4K.validate_dims(640, 2560), Ok(640 * 10 * 144));
        assert_eq!(Sm120QuantFormat::Q5_1.validate_dims(2560, 640), Ok(2560 * 20 * 24));
        assert_eq!(Sm120QuantFormat::Q6K.validate_dims(512, 2560), Ok(512 * 10 * 210));
        assert_eq!(Sm120QuantFormat::Iq4Nl.validate_dims(16, 160), Ok(16 * 5 * 18));
        assert_eq!(Sm120QuantFormat::Bf16.validate_dims(512, 2560), Ok(512 * 2560 * 2));

        // Negative tests: non-multiple n_cols or zero dims
        assert!(Sm120QuantFormat::Q4K.validate_dims(64, 128).is_err());
        assert!(Sm120QuantFormat::Q8_0.validate_dims(64, 30).is_err());
        assert!(Sm120QuantFormat::Q5_1.validate_dims(0, 640).is_err());
        assert!(Sm120QuantFormat::Bf16.validate_dims(64, 0).is_err());
    }

    #[test]
    fn qmd_v05_builder_enforces_alignment_and_cta_bounds() {
        let spec = Sm120KernelSpec {
            text_off: 0x1000,
            text_len: 0x1080,
            reg_count: 39,
            barrier_count: 0,
            shared_mem_bytes: 0,
            param_cb_offset: 0x380,
            param_total_bytes: 0x28,
            param_count: 6,
            params: [Sm120KernelParam::zeroed(); MAX_KERNEL_PARAMS],
        };
        assert!(build_qwen4_qmd_v05(&spec, 0x2_1000_0000, 0x2_1101_0000, [160, 1, 1], [128, 1, 1]).is_ok());

        // Negative tests
        assert!(build_qwen4_qmd_v05(&spec, 0x2_1000_0000, 0x2_1101_0000, [0, 1, 1], [128, 1, 1]).is_err());
        assert!(build_qwen4_qmd_v05(&spec, 0x2_1000_0000, 0x2_1101_0000, [1, 1, 1], [2048, 1, 1]).is_err());
        assert!(build_qwen4_qmd_v05(&spec, 0x2_1000_0010, 0x2_1101_0000, [1, 1, 1], [128, 1, 1]).is_err());
        assert!(build_qwen4_qmd_v05(&spec, 0x2_1000_0000, 0x2_1101_0080, [1, 1, 1], [128, 1, 1]).is_err());
        assert!(parse_cubin_kernel_spec(b"not-an-elf", "gemv_q8_0_sm120").is_err());
    }

    #[test]
    fn all_116_v22_sm120_kernel_names_are_unique_and_nonempty() {
        let total = QWEN4_SM120_KERNEL_NAMES.len()
            + QWEN4_V14_K2_KERNEL_NAMES.len()
            + QWEN4_V15_KERNEL_NAMES.len()
            + QWEN4_V16_KERNEL_NAMES.len()
            + QWEN4_V17_KERNEL_NAMES.len()
            + QWEN4_V21_KERNEL_NAMES.len()
            + QWEN4_V22_KERNEL_NAMES.len();
        assert_eq!(total, 116);

        let all_lists: [&[&str]; 7] = [
            &QWEN4_SM120_KERNEL_NAMES,
            &QWEN4_V14_K2_KERNEL_NAMES,
            &QWEN4_V15_KERNEL_NAMES,
            &QWEN4_V16_KERNEL_NAMES,
            &QWEN4_V17_KERNEL_NAMES,
            &QWEN4_V21_KERNEL_NAMES,
            &QWEN4_V22_KERNEL_NAMES,
        ];
        let mut flat: [&str; 116] = [""; 116];
        let mut idx = 0usize;
        for list in all_lists {
            for &name in list {
                assert!(!name.is_empty());
                flat[idx] = name;
                idx += 1;
            }
        }
        for i in 0..108 {
            for j in (i + 1)..108 {
                assert_ne!(flat[i], flat[j], "duplicate kernel name {}", flat[i]);
            }
        }
    }
}
