use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::json::JsonValue;
use crate::sysfs::normalize_bdf;

pub const DEFAULT_KERNEL_ELF: &str =
    "crucible/kernel/target/x86_64-unknown-none/release/crucible-kernel";

#[derive(Debug, Clone)]
pub struct KvmRunOptions {
    pub kernel: PathBuf,
    pub initrd: Option<PathBuf>,
    pub machine: String,
    pub vfio_bdf: Option<String>,
    pub require_gpu: bool,
    pub require_gsp: bool,
    pub require_v6: bool,
    pub require_v7: bool,
    pub require_v31: bool,
    pub mem_mb: u32,
}

#[derive(Debug, Clone)]
pub struct ParsedTrap {
    pub vector: u64,
    pub name: String,
    pub error_code: String,
    pub cr2: String,
    pub rip: String,
    pub rsp: String,
    pub recovered: bool,
}

impl ParsedTrap {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("vector", self.vector.into()),
            ("name", self.name.clone().into()),
            ("error_code", self.error_code.clone().into()),
            ("cr2", self.cr2.clone().into()),
            ("rip", self.rip.clone().into()),
            ("rsp", self.rsp.clone().into()),
            ("recovered", self.recovered.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedGb202 {
    pub bdf: String,
    pub bar0_phys: String,
    pub nv_pmc_boot_0: String,
    pub nv_pmc_boot_42: String,
    pub chip_id: String,
    pub arch: String,
    pub imp: String,
    pub major_rev: String,
    pub minor_rev: String,
}

impl ParsedGb202 {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("bar0_phys", self.bar0_phys.clone().into()),
            ("nv_pmc_boot_0", self.nv_pmc_boot_0.clone().into()),
            ("nv_pmc_boot_42", self.nv_pmc_boot_42.clone().into()),
            ("chip_id", self.chip_id.clone().into()),
            ("arch", self.arch.clone().into()),
            ("impl", self.imp.clone().into()),
            ("major_rev", self.major_rev.clone().into()),
            ("minor_rev", self.minor_rev.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedGspBoot {
    pub last_stage: String,
    pub error: String,
    pub vram_bytes: u64,
    pub fsp_resp_err: String,
    pub gsp_init_done_us: u64,
    pub total_boot_us: u64,
    pub init_done_rpc_result: String,
    pub post_wpr2_lo: String,
    pub post_wpr2_hi: String,
    pub post_wpr2_up: bool,
    pub post_gsp_riscv_active: bool,
    pub static_gpu_name: String,
    pub static_fb_length: u64,
    pub static_bar1_pde_base: String,
}

impl ParsedGspBoot {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("last_stage", self.last_stage.clone().into()),
            ("error", self.error.clone().into()),
            ("vram_bytes", self.vram_bytes.into()),
            ("fsp_resp_err", self.fsp_resp_err.clone().into()),
            ("gsp_init_done_us", self.gsp_init_done_us.into()),
            ("total_boot_us", self.total_boot_us.into()),
            ("init_done_rpc_result", self.init_done_rpc_result.clone().into()),
            ("post_wpr2_lo", self.post_wpr2_lo.clone().into()),
            ("post_wpr2_hi", self.post_wpr2_hi.clone().into()),
            ("post_wpr2_up", self.post_wpr2_up.into()),
            ("post_gsp_riscv_active", self.post_gsp_riscv_active.into()),
            ("static_gpu_name", self.static_gpu_name.clone().into()),
            ("static_fb_length", self.static_fb_length.into()),
            ("static_bar1_pde_base", self.static_bar1_pde_base.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedStageB {
    pub all_passed: bool,
    pub last_stage: String,
    pub error: String,
    pub tsc_mhz: u64,
    pub ptimer_delta_ns: u64,
    pub vram_alloc_phys: String,
    pub gmmu_root_phys: String,
    pub gmmu_mapped_pages: u64,
    pub gmmu_table_pages: u64,
    pub dma_bytes: u64,
    pub dma_src_fnv1a64: String,
    pub dma_dst_fnv1a64: String,
    pub dma_bit_exact: bool,
    pub dma_h2d_us: u64,
    pub dma_d2h_us: u64,
    pub gr_promoted_buffers: u64,
    pub axpy_gpu_fnv1a64: String,
    pub axpy_bit_exact: bool,
    pub axpy_us: u64,
    pub gemm_gpu_fnv1a64: String,
    pub gemm_bit_exact: bool,
    pub gemm_us: u64,
    pub dispatch_samples: u64,
    pub dispatch_min_ns: u64,
    pub dispatch_median_ns: u64,
    pub dispatch_p95_ns: u64,
    pub dispatch_max_ns: u64,
    pub dispatch_total_gpu_us: u64,
    pub fault_target_va: String,
    pub fault_captured: bool,
    pub fault_engine: u64,
    pub fault_chid: u64,
    pub fault_except_type: u64,
    pub fault_mmu_addr: String,
    pub fault_mmu_type: u64,
    pub mmu_fault_queued_count: u64,
    pub recovery_us: u64,
    pub recovery_chid: u64,
    pub recovery_axpy_fnv1a64: String,
    pub recovery_bit_exact: bool,
}

impl ParsedStageB {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("all_passed", self.all_passed.into()),
            ("last_stage", self.last_stage.clone().into()),
            ("error", self.error.clone().into()),
            ("tsc_mhz", self.tsc_mhz.into()),
            ("ptimer_delta_ns", self.ptimer_delta_ns.into()),
            ("vram_alloc_phys", self.vram_alloc_phys.clone().into()),
            ("gmmu_root_phys", self.gmmu_root_phys.clone().into()),
            ("gmmu_mapped_pages", self.gmmu_mapped_pages.into()),
            ("gmmu_table_pages", self.gmmu_table_pages.into()),
            ("dma_bytes", self.dma_bytes.into()),
            ("dma_src_fnv1a64", self.dma_src_fnv1a64.clone().into()),
            ("dma_dst_fnv1a64", self.dma_dst_fnv1a64.clone().into()),
            ("dma_bit_exact", self.dma_bit_exact.into()),
            ("dma_h2d_us", self.dma_h2d_us.into()),
            ("dma_d2h_us", self.dma_d2h_us.into()),
            ("gr_promoted_buffers", self.gr_promoted_buffers.into()),
            ("axpy_gpu_fnv1a64", self.axpy_gpu_fnv1a64.clone().into()),
            ("axpy_bit_exact", self.axpy_bit_exact.into()),
            ("axpy_us", self.axpy_us.into()),
            ("gemm_gpu_fnv1a64", self.gemm_gpu_fnv1a64.clone().into()),
            ("gemm_bit_exact", self.gemm_bit_exact.into()),
            ("gemm_us", self.gemm_us.into()),
            ("dispatch_samples", self.dispatch_samples.into()),
            ("dispatch_min_ns", self.dispatch_min_ns.into()),
            ("dispatch_median_ns", self.dispatch_median_ns.into()),
            ("dispatch_p95_ns", self.dispatch_p95_ns.into()),
            ("dispatch_max_ns", self.dispatch_max_ns.into()),
            ("dispatch_total_gpu_us", self.dispatch_total_gpu_us.into()),
            ("fault_target_va", self.fault_target_va.clone().into()),
            ("fault_captured", self.fault_captured.into()),
            ("fault_engine", self.fault_engine.into()),
            ("fault_chid", self.fault_chid.into()),
            ("fault_except_type", self.fault_except_type.into()),
            ("fault_mmu_addr", self.fault_mmu_addr.clone().into()),
            ("fault_mmu_type", self.fault_mmu_type.into()),
            ("mmu_fault_queued_count", self.mmu_fault_queued_count.into()),
            ("recovery_us", self.recovery_us.into()),
            ("recovery_chid", self.recovery_chid.into()),
            ("recovery_axpy_fnv1a64", self.recovery_axpy_fnv1a64.clone().into()),
            ("recovery_bit_exact", self.recovery_bit_exact.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedStageC {
    pub all_passed: bool,
    pub last_stage: String,
    pub error: String,
    pub bulk_dma_bytes: u64,
    pub gmmu_2m_pages: u64,
    pub bulk_src_fnv1a64: String,
    pub bulk_dst_fnv1a64: String,
    pub bulk_bit_exact: bool,
    pub bulk_h2d_ns: u64,
    pub bulk_d2h_ns: u64,
    pub bulk_h2d_mb_s: u64,
    pub bulk_d2h_mb_s: u64,
    pub rmsnorm_rope_fnv1a64: String,
    pub rmsnorm_rope_rel_l2_err: f64,
    pub bf16_mma_lora_fnv1a64: String,
    pub bf16_mma_lora_rel_l2_err: f64,
    pub fp8_e4m3_fnv1a64: String,
    pub fp8_e4m3_rel_l2_err: f64,
    pub q4_0_lora_fnv1a64: String,
    pub q4_0_lora_rel_l2_err: f64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub hybrid_total_us: u64,
    pub final_hidden_fnv1a64: String,
    pub final_hidden_rel_l2_err: f64,
    pub ssm_state_fnv1a64: String,
    pub ssm_state_rel_l2_err: f64,
    pub kv_pages_fnv1a64: String,
    pub kv_page0_fnv1a64: String,
    pub kv_page1_fnv1a64: String,
    pub kv_pages_rel_l2_err: f64,
    pub router_exact_match: bool,
    pub tokens_committed: u64,
    pub kv_num_pages: u64,
}

impl ParsedStageC {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("all_passed", self.all_passed.into()),
            ("last_stage", self.last_stage.clone().into()),
            ("error", self.error.clone().into()),
            ("bulk_dma_bytes", self.bulk_dma_bytes.into()),
            ("gmmu_2m_pages", self.gmmu_2m_pages.into()),
            ("bulk_src_fnv1a64", self.bulk_src_fnv1a64.clone().into()),
            ("bulk_dst_fnv1a64", self.bulk_dst_fnv1a64.clone().into()),
            ("bulk_bit_exact", self.bulk_bit_exact.into()),
            ("bulk_h2d_ns", self.bulk_h2d_ns.into()),
            ("bulk_d2h_ns", self.bulk_d2h_ns.into()),
            ("bulk_h2d_mb_s", self.bulk_h2d_mb_s.into()),
            ("bulk_d2h_mb_s", self.bulk_d2h_mb_s.into()),
            ("rmsnorm_rope_fnv1a64", self.rmsnorm_rope_fnv1a64.clone().into()),
            ("rmsnorm_rope_rel_l2_err", self.rmsnorm_rope_rel_l2_err.into()),
            ("bf16_mma_lora_fnv1a64", self.bf16_mma_lora_fnv1a64.clone().into()),
            ("bf16_mma_lora_rel_l2_err", self.bf16_mma_lora_rel_l2_err.into()),
            ("fp8_e4m3_fnv1a64", self.fp8_e4m3_fnv1a64.clone().into()),
            ("fp8_e4m3_rel_l2_err", self.fp8_e4m3_rel_l2_err.into()),
            ("q4_0_lora_fnv1a64", self.q4_0_lora_fnv1a64.clone().into()),
            ("q4_0_lora_rel_l2_err", self.q4_0_lora_rel_l2_err.into()),
            ("prefill_tokens", self.prefill_tokens.into()),
            ("decode_tokens", self.decode_tokens.into()),
            ("hybrid_total_us", self.hybrid_total_us.into()),
            ("final_hidden_fnv1a64", self.final_hidden_fnv1a64.clone().into()),
            ("final_hidden_rel_l2_err", self.final_hidden_rel_l2_err.into()),
            ("ssm_state_fnv1a64", self.ssm_state_fnv1a64.clone().into()),
            ("ssm_state_rel_l2_err", self.ssm_state_rel_l2_err.into()),
            ("kv_pages_fnv1a64", self.kv_pages_fnv1a64.clone().into()),
            ("kv_page0_fnv1a64", self.kv_page0_fnv1a64.clone().into()),
            ("kv_page1_fnv1a64", self.kv_page1_fnv1a64.clone().into()),
            ("kv_pages_rel_l2_err", self.kv_pages_rel_l2_err.into()),
            ("router_exact_match", self.router_exact_match.into()),
            ("tokens_committed", self.tokens_committed.into()),
            ("kv_num_pages", self.kv_num_pages.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedStageD {
    pub all_passed: bool,
    pub last_stage: String,
    pub error: String,
    pub cubin_bytes: u64,
    pub kernels_parsed: u64,
    pub rmsnorm_fnv1a64: String,
    pub rmsnorm_max_abs_err: f64,
    pub rmsnorm_rel_l2_err: f64,
    pub rmsnorm_gpu_ns: u64,
    pub rmsnorm_regs: u64,
    pub rmsnorm_bars: u64,
    pub rmsnorm_smem: u64,
    pub gemv_q4_k_fnv1a64: String,
    pub gemv_q4_k_max_abs_err: f64,
    pub gemv_q4_k_rel_l2_err: f64,
    pub gemv_q4_k_gpu_ns: u64,
    pub gemv_q4_k_regs: u64,
    pub gemv_q6_k_fnv1a64: String,
    pub gemv_q6_k_max_abs_err: f64,
    pub gemv_q6_k_rel_l2_err: f64,
    pub gemv_q6_k_gpu_ns: u64,
    pub gemv_q6_k_regs: u64,
    pub gemv_q8_0_fnv1a64: String,
    pub gemv_q8_0_max_abs_err: f64,
    pub gemv_q8_0_rel_l2_err: f64,
    pub gemv_q8_0_gpu_ns: u64,
    pub gemv_q8_0_regs: u64,
    pub swiglu_mul_fnv1a64: String,
    pub swiglu_mul_max_abs_err: f64,
    pub swiglu_mul_rel_l2_err: f64,
    pub swiglu_mul_gpu_ns: u64,
    pub swiglu_mul_regs: u64,
    pub gdn_step1_fnv1a64: String,
    pub gdn_step1_max_abs_err: f64,
    pub gdn_step1_rel_l2_err: f64,
    pub gdn_step1_gpu_ns: u64,
    pub gdn_step1_regs: u64,
    pub gdn_step1_bars: u64,
    pub gdn_step1_smem: u64,
    pub gdn_step2_fnv1a64: String,
    pub gdn_step2_max_abs_err: f64,
    pub gdn_step2_rel_l2_err: f64,
    pub gdn_step2_gpu_ns: u64,
    pub cow_ssm_bytes: u64,
    pub cow_fork_v2v_ns: u64,
    pub cow_rollback_v2v_ns: u64,
    pub cow_parent_fnv_before: String,
    pub cow_parent_fnv_after: String,
    pub cow_branch_fnv_after: String,
    pub cow_branch_fnv_restored: String,
    pub cow_parent_max_abs_err: f64,
    pub cow_rollback_max_abs_err: f64,
    pub cow_parent_bit_exact: bool,
    pub cow_branch_diverged: bool,
    pub cow_rollback_bit_exact: bool,
    pub total_us: u64,
    pub diag_rc_except: u64,
    pub diag_rc_addr: String,
}

impl ParsedStageD {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("all_passed", self.all_passed.into()),
            ("last_stage", self.last_stage.clone().into()),
            ("error", self.error.clone().into()),
            ("cubin_bytes", self.cubin_bytes.into()),
            ("kernels_parsed", self.kernels_parsed.into()),
            ("rmsnorm_fnv1a64", self.rmsnorm_fnv1a64.clone().into()),
            ("rmsnorm_max_abs_err", self.rmsnorm_max_abs_err.into()),
            ("rmsnorm_rel_l2_err", self.rmsnorm_rel_l2_err.into()),
            ("rmsnorm_gpu_ns", self.rmsnorm_gpu_ns.into()),
            ("rmsnorm_regs", self.rmsnorm_regs.into()),
            ("rmsnorm_bars", self.rmsnorm_bars.into()),
            ("rmsnorm_smem", self.rmsnorm_smem.into()),
            ("gemv_q4_k_fnv1a64", self.gemv_q4_k_fnv1a64.clone().into()),
            ("gemv_q4_k_max_abs_err", self.gemv_q4_k_max_abs_err.into()),
            ("gemv_q4_k_rel_l2_err", self.gemv_q4_k_rel_l2_err.into()),
            ("gemv_q4_k_gpu_ns", self.gemv_q4_k_gpu_ns.into()),
            ("gemv_q4_k_regs", self.gemv_q4_k_regs.into()),
            ("gemv_q6_k_fnv1a64", self.gemv_q6_k_fnv1a64.clone().into()),
            ("gemv_q6_k_max_abs_err", self.gemv_q6_k_max_abs_err.into()),
            ("gemv_q6_k_rel_l2_err", self.gemv_q6_k_rel_l2_err.into()),
            ("gemv_q6_k_gpu_ns", self.gemv_q6_k_gpu_ns.into()),
            ("gemv_q6_k_regs", self.gemv_q6_k_regs.into()),
            ("gemv_q8_0_fnv1a64", self.gemv_q8_0_fnv1a64.clone().into()),
            ("gemv_q8_0_max_abs_err", self.gemv_q8_0_max_abs_err.into()),
            ("gemv_q8_0_rel_l2_err", self.gemv_q8_0_rel_l2_err.into()),
            ("gemv_q8_0_gpu_ns", self.gemv_q8_0_gpu_ns.into()),
            ("gemv_q8_0_regs", self.gemv_q8_0_regs.into()),
            ("swiglu_mul_fnv1a64", self.swiglu_mul_fnv1a64.clone().into()),
            ("swiglu_mul_max_abs_err", self.swiglu_mul_max_abs_err.into()),
            ("swiglu_mul_rel_l2_err", self.swiglu_mul_rel_l2_err.into()),
            ("swiglu_mul_gpu_ns", self.swiglu_mul_gpu_ns.into()),
            ("swiglu_mul_regs", self.swiglu_mul_regs.into()),
            ("gdn_step1_fnv1a64", self.gdn_step1_fnv1a64.clone().into()),
            ("gdn_step1_max_abs_err", self.gdn_step1_max_abs_err.into()),
            ("gdn_step1_rel_l2_err", self.gdn_step1_rel_l2_err.into()),
            ("gdn_step1_gpu_ns", self.gdn_step1_gpu_ns.into()),
            ("gdn_step1_regs", self.gdn_step1_regs.into()),
            ("gdn_step1_bars", self.gdn_step1_bars.into()),
            ("gdn_step1_smem", self.gdn_step1_smem.into()),
            ("gdn_step2_fnv1a64", self.gdn_step2_fnv1a64.clone().into()),
            ("gdn_step2_max_abs_err", self.gdn_step2_max_abs_err.into()),
            ("gdn_step2_rel_l2_err", self.gdn_step2_rel_l2_err.into()),
            ("gdn_step2_gpu_ns", self.gdn_step2_gpu_ns.into()),
            ("cow_ssm_bytes", self.cow_ssm_bytes.into()),
            ("cow_fork_v2v_ns", self.cow_fork_v2v_ns.into()),
            ("cow_rollback_v2v_ns", self.cow_rollback_v2v_ns.into()),
            ("cow_parent_fnv_before", self.cow_parent_fnv_before.clone().into()),
            ("cow_parent_fnv_after", self.cow_parent_fnv_after.clone().into()),
            ("cow_branch_fnv_after", self.cow_branch_fnv_after.clone().into()),
            ("cow_branch_fnv_restored", self.cow_branch_fnv_restored.clone().into()),
            ("cow_parent_max_abs_err", self.cow_parent_max_abs_err.into()),
            ("cow_rollback_max_abs_err", self.cow_rollback_max_abs_err.into()),
            ("cow_parent_bit_exact", self.cow_parent_bit_exact.into()),
            ("cow_branch_diverged", self.cow_branch_diverged.into()),
            ("cow_rollback_bit_exact", self.cow_rollback_bit_exact.into()),
            ("total_us", self.total_us.into()),
            ("diag_rc_except", self.diag_rc_except.into()),
            ("diag_rc_addr", self.diag_rc_addr.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct KvmRunReport {
    pub kernel: String,
    pub machine: String,
    pub vfio_bdf: Option<String>,
    pub qemu_exit_code: i32,
    pub boot_to_banner_ms: Option<f64>,
    pub teardown_ms: Option<f64>,
    pub total_ms: f64,
    pub idt_loaded: bool,
    pub traps: Vec<ParsedTrap>,
    pub gb202: Option<ParsedGb202>,
    pub gsp_boot: Option<ParsedGspBoot>,
    pub stage_b: Option<ParsedStageB>,
    pub stage_c: Option<ParsedStageC>,
    pub stage_d: Option<ParsedStageD>,
    pub kernel_status: Option<String>,
    pub raw_json_events: Vec<String>,
    pub gate_passed: bool,
    pub gate_checks: Vec<(String, bool, String)>,
}

impl KvmRunReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("kernel", self.kernel.clone().into()),
            ("machine", self.machine.clone().into()),
            ("vfio_bdf", self.vfio_bdf.clone().into()),
            ("qemu_exit_code", (self.qemu_exit_code as i64).into()),
            ("boot_to_banner_ms", self.boot_to_banner_ms.into()),
            ("teardown_ms", self.teardown_ms.into()),
            ("total_ms", self.total_ms.into()),
            ("idt_loaded", self.idt_loaded.into()),
            (
                "traps",
                JsonValue::Array(self.traps.iter().map(ParsedTrap::to_json).collect()),
            ),
            (
                "gb202",
                self.gb202
                    .as_ref()
                    .map(ParsedGb202::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "gsp_boot",
                self.gsp_boot
                    .as_ref()
                    .map(ParsedGspBoot::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "stage_b",
                self.stage_b
                    .as_ref()
                    .map(ParsedStageB::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "stage_c",
                self.stage_c
                    .as_ref()
                    .map(ParsedStageC::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "stage_d",
                self.stage_d
                    .as_ref()
                    .map(ParsedStageD::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("kernel_status", self.kernel_status.clone().into()),
            (
                "raw_json_events",
                JsonValue::Array(
                    self.raw_json_events
                        .iter()
                        .map(|s| s.clone().into())
                        .collect(),
                ),
            ),
            ("gate_passed", self.gate_passed.into()),
            (
                "gate_checks",
                JsonValue::Array(
                    self.gate_checks
                        .iter()
                        .map(|(name, ok, detail)| {
                            JsonValue::obj(vec![
                                ("check", name.clone().into()),
                                ("ok", (*ok).into()),
                                ("detail", detail.clone().into()),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

/// Minimal key extractor for flat JSON objects emitted by `crucible-kernel`.
fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_json_bare(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    if rest.starts_with('"') {
        return extract_json_str(line, key);
    }
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

pub fn parse_kernel_events(
    lines: &[String],
) -> (
    bool,
    Vec<ParsedTrap>,
    Option<ParsedGb202>,
    Option<ParsedGspBoot>,
    Option<ParsedStageB>,
    Option<ParsedStageC>,
    Option<ParsedStageD>,
    Option<String>,
) {
    let mut idt_loaded = false;
    let mut traps = Vec::new();
    let mut gb202 = None;
    let mut gsp_boot = None;
    let mut stage_b = None;
    let mut stage_c = None;
    let mut stage_d = None;
    let mut status = None;

    for line in lines {
        let json_start = match line.find('{') {
            Some(pos) => pos,
            None => continue,
        };
        let obj = &line[json_start..];
        let event = match extract_json_str(obj, "event") {
            Some(e) => e,
            None => continue,
        };
        match event.as_str() {
            "idt" => {
                if extract_json_str(obj, "status").as_deref() == Some("loaded") {
                    idt_loaded = true;
                }
            }
            "trap" => {
                let vector = extract_json_bare(obj, "vector")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(255);
                let name = extract_json_str(obj, "name").unwrap_or_default();
                let error_code = extract_json_str(obj, "error_code").unwrap_or_default();
                let cr2 = extract_json_str(obj, "cr2").unwrap_or_default();
                let rip = extract_json_str(obj, "rip").unwrap_or_default();
                let rsp = extract_json_str(obj, "rsp").unwrap_or_default();
                let recovered = extract_json_bare(obj, "recovered").as_deref() == Some("true");
                traps.push(ParsedTrap {
                    vector,
                    name,
                    error_code,
                    cr2,
                    rip,
                    rsp,
                    recovered,
                });
            }
            "gb202_bar0" => {
                gb202 = Some(ParsedGb202 {
                    bdf: extract_json_str(obj, "bdf").unwrap_or_default(),
                    bar0_phys: extract_json_str(obj, "bar0_phys").unwrap_or_default(),
                    nv_pmc_boot_0: extract_json_str(obj, "nv_pmc_boot_0").unwrap_or_default(),
                    nv_pmc_boot_42: extract_json_str(obj, "nv_pmc_boot_42").unwrap_or_default(),
                    chip_id: extract_json_str(obj, "chip_id").unwrap_or_default(),
                    arch: extract_json_str(obj, "arch").unwrap_or_default(),
                    imp: extract_json_str(obj, "impl").unwrap_or_default(),
                    major_rev: extract_json_str(obj, "major_rev").unwrap_or_default(),
                    minor_rev: extract_json_str(obj, "minor_rev").unwrap_or_default(),
                });
            }
            "gb202_gsp_boot" => {
                gsp_boot = Some(ParsedGspBoot {
                    last_stage: extract_json_str(obj, "last_stage").unwrap_or_default(),
                    error: extract_json_str(obj, "error").unwrap_or_default(),
                    vram_bytes: extract_json_bare(obj, "vram_bytes")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    fsp_resp_err: extract_json_str(obj, "fsp_resp_err").unwrap_or_default(),
                    gsp_init_done_us: extract_json_bare(obj, "gsp_init_done_us")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    total_boot_us: extract_json_bare(obj, "total_boot_us")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    init_done_rpc_result: extract_json_str(obj, "init_done_rpc_result")
                        .unwrap_or_default(),
                    post_wpr2_lo: extract_json_str(obj, "post_wpr2_lo").unwrap_or_default(),
                    post_wpr2_hi: extract_json_str(obj, "post_wpr2_hi").unwrap_or_default(),
                    post_wpr2_up: extract_json_bare(obj, "post_wpr2_up").as_deref()
                        == Some("true"),
                    post_gsp_riscv_active: extract_json_bare(obj, "post_gsp_riscv_active")
                        .as_deref()
                        == Some("true"),
                    static_gpu_name: extract_json_str(obj, "static_gpu_name").unwrap_or_default(),
                    static_fb_length: extract_json_bare(obj, "static_fb_length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    static_bar1_pde_base: extract_json_str(obj, "static_bar1_pde_base")
                        .unwrap_or_default(),
                });
            }
            "gb202_stage_b" => {
                let u = |k: &str| {
                    extract_json_bare(obj, k)
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                };
                let b = |k: &str| extract_json_bare(obj, k).as_deref() == Some("true");
                let s = |k: &str| extract_json_str(obj, k).unwrap_or_default();
                stage_b = Some(ParsedStageB {
                    all_passed: b("all_passed"),
                    last_stage: s("last_stage"),
                    error: s("error"),
                    tsc_mhz: u("tsc_mhz"),
                    ptimer_delta_ns: u("ptimer_delta_ns"),
                    vram_alloc_phys: s("vram_alloc_phys"),
                    gmmu_root_phys: s("gmmu_root_phys"),
                    gmmu_mapped_pages: u("gmmu_mapped_pages"),
                    gmmu_table_pages: u("gmmu_table_pages"),
                    dma_bytes: u("dma_bytes"),
                    dma_src_fnv1a64: s("dma_src_fnv1a64"),
                    dma_dst_fnv1a64: s("dma_dst_fnv1a64"),
                    dma_bit_exact: b("dma_bit_exact"),
                    dma_h2d_us: u("dma_h2d_us"),
                    dma_d2h_us: u("dma_d2h_us"),
                    gr_promoted_buffers: u("gr_promoted_buffers"),
                    axpy_gpu_fnv1a64: s("axpy_gpu_fnv1a64"),
                    axpy_bit_exact: b("axpy_bit_exact"),
                    axpy_us: u("axpy_us"),
                    gemm_gpu_fnv1a64: s("gemm_gpu_fnv1a64"),
                    gemm_bit_exact: b("gemm_bit_exact"),
                    gemm_us: u("gemm_us"),
                    dispatch_samples: u("dispatch_samples"),
                    dispatch_min_ns: u("dispatch_min_ns"),
                    dispatch_median_ns: u("dispatch_median_ns"),
                    dispatch_p95_ns: u("dispatch_p95_ns"),
                    dispatch_max_ns: u("dispatch_max_ns"),
                    dispatch_total_gpu_us: u("dispatch_total_gpu_us"),
                    fault_target_va: s("fault_target_va"),
                    fault_captured: b("fault_captured"),
                    fault_engine: u("fault_engine"),
                    fault_chid: u("fault_chid"),
                    fault_except_type: u("fault_except_type"),
                    fault_mmu_addr: s("fault_mmu_addr"),
                    fault_mmu_type: u("fault_mmu_type"),
                    mmu_fault_queued_count: u("mmu_fault_queued_count"),
                    recovery_us: u("recovery_us"),
                    recovery_chid: u("recovery_chid"),
                    recovery_axpy_fnv1a64: s("recovery_axpy_fnv1a64"),
                    recovery_bit_exact: b("recovery_bit_exact"),
                });
            }
            "gb202_stage_c" => {
                let u = |k: &str| {
                    extract_json_bare(obj, k)
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                };
                let f = |k: &str| {
                    extract_json_bare(obj, k)
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(1.0)
                };
                let b = |k: &str| extract_json_bare(obj, k).as_deref() == Some("true");
                let s = |k: &str| extract_json_str(obj, k).unwrap_or_default();
                stage_c = Some(ParsedStageC {
                    all_passed: b("all_passed"),
                    last_stage: s("last_stage"),
                    error: s("error"),
                    bulk_dma_bytes: u("bulk_dma_bytes"),
                    gmmu_2m_pages: u("gmmu_2m_pages"),
                    bulk_src_fnv1a64: s("bulk_src_fnv1a64"),
                    bulk_dst_fnv1a64: s("bulk_dst_fnv1a64"),
                    bulk_bit_exact: b("bulk_bit_exact"),
                    bulk_h2d_ns: u("bulk_h2d_ns"),
                    bulk_d2h_ns: u("bulk_d2h_ns"),
                    bulk_h2d_mb_s: u("bulk_h2d_mb_s"),
                    bulk_d2h_mb_s: u("bulk_d2h_mb_s"),
                    rmsnorm_rope_fnv1a64: s("rmsnorm_rope_fnv1a64"),
                    rmsnorm_rope_rel_l2_err: f("rmsnorm_rope_rel_l2_err"),
                    bf16_mma_lora_fnv1a64: s("bf16_mma_lora_fnv1a64"),
                    bf16_mma_lora_rel_l2_err: f("bf16_mma_lora_rel_l2_err"),
                    fp8_e4m3_fnv1a64: s("fp8_e4m3_fnv1a64"),
                    fp8_e4m3_rel_l2_err: f("fp8_e4m3_rel_l2_err"),
                    q4_0_lora_fnv1a64: s("q4_0_lora_fnv1a64"),
                    q4_0_lora_rel_l2_err: f("q4_0_lora_rel_l2_err"),
                    prefill_tokens: u("prefill_tokens"),
                    decode_tokens: u("decode_tokens"),
                    hybrid_total_us: u("hybrid_total_us"),
                    final_hidden_fnv1a64: s("final_hidden_fnv1a64"),
                    final_hidden_rel_l2_err: f("final_hidden_rel_l2_err"),
                    ssm_state_fnv1a64: s("ssm_state_fnv1a64"),
                    ssm_state_rel_l2_err: f("ssm_state_rel_l2_err"),
                    kv_pages_fnv1a64: s("kv_pages_fnv1a64"),
                    kv_page0_fnv1a64: s("kv_page0_fnv1a64"),
                    kv_page1_fnv1a64: s("kv_page1_fnv1a64"),
                    kv_pages_rel_l2_err: f("kv_pages_rel_l2_err"),
                    router_exact_match: b("router_exact_match"),
                    tokens_committed: u("tokens_committed"),
                    kv_num_pages: u("kv_num_pages"),
                });
            }
            "gb202_stage_d_v31" => {
                let u = |k: &str| {
                    extract_json_bare(obj, k)
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                };
                let f = |k: &str| {
                    extract_json_bare(obj, k)
                        .and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(1.0)
                };
                let b = |k: &str| extract_json_bare(obj, k).as_deref() == Some("true");
                let s = |k: &str| extract_json_str(obj, k).unwrap_or_default();
                stage_d = Some(ParsedStageD {
                    all_passed: b("all_passed"),
                    last_stage: s("last_stage"),
                    error: s("error"),
                    cubin_bytes: u("cubin_bytes"),
                    kernels_parsed: u("kernels_parsed"),
                    rmsnorm_fnv1a64: s("rmsnorm_fnv1a64"),
                    rmsnorm_max_abs_err: f("rmsnorm_max_abs_err"),
                    rmsnorm_rel_l2_err: f("rmsnorm_rel_l2_err"),
                    rmsnorm_gpu_ns: u("rmsnorm_gpu_ns"),
                    rmsnorm_regs: u("rmsnorm_regs"),
                    rmsnorm_bars: u("rmsnorm_bars"),
                    rmsnorm_smem: u("rmsnorm_smem"),
                    gemv_q4_k_fnv1a64: s("gemv_q4_k_fnv1a64"),
                    gemv_q4_k_max_abs_err: f("gemv_q4_k_max_abs_err"),
                    gemv_q4_k_rel_l2_err: f("gemv_q4_k_rel_l2_err"),
                    gemv_q4_k_gpu_ns: u("gemv_q4_k_gpu_ns"),
                    gemv_q4_k_regs: u("gemv_q4_k_regs"),
                    gemv_q6_k_fnv1a64: s("gemv_q6_k_fnv1a64"),
                    gemv_q6_k_max_abs_err: f("gemv_q6_k_max_abs_err"),
                    gemv_q6_k_rel_l2_err: f("gemv_q6_k_rel_l2_err"),
                    gemv_q6_k_gpu_ns: u("gemv_q6_k_gpu_ns"),
                    gemv_q6_k_regs: u("gemv_q6_k_regs"),
                    gemv_q8_0_fnv1a64: s("gemv_q8_0_fnv1a64"),
                    gemv_q8_0_max_abs_err: f("gemv_q8_0_max_abs_err"),
                    gemv_q8_0_rel_l2_err: f("gemv_q8_0_rel_l2_err"),
                    gemv_q8_0_gpu_ns: u("gemv_q8_0_gpu_ns"),
                    gemv_q8_0_regs: u("gemv_q8_0_regs"),
                    swiglu_mul_fnv1a64: s("swiglu_mul_fnv1a64"),
                    swiglu_mul_max_abs_err: f("swiglu_mul_max_abs_err"),
                    swiglu_mul_rel_l2_err: f("swiglu_mul_rel_l2_err"),
                    swiglu_mul_gpu_ns: u("swiglu_mul_gpu_ns"),
                    swiglu_mul_regs: u("swiglu_mul_regs"),
                    gdn_step1_fnv1a64: s("gdn_step1_fnv1a64"),
                    gdn_step1_max_abs_err: f("gdn_step1_max_abs_err"),
                    gdn_step1_rel_l2_err: f("gdn_step1_rel_l2_err"),
                    gdn_step1_gpu_ns: u("gdn_step1_gpu_ns"),
                    gdn_step1_regs: u("gdn_step1_regs"),
                    gdn_step1_bars: u("gdn_step1_bars"),
                    gdn_step1_smem: u("gdn_step1_smem"),
                    gdn_step2_fnv1a64: s("gdn_step2_fnv1a64"),
                    gdn_step2_max_abs_err: f("gdn_step2_max_abs_err"),
                    gdn_step2_rel_l2_err: f("gdn_step2_rel_l2_err"),
                    gdn_step2_gpu_ns: u("gdn_step2_gpu_ns"),
                    cow_ssm_bytes: u("cow_ssm_bytes"),
                    cow_fork_v2v_ns: u("cow_fork_v2v_ns"),
                    cow_rollback_v2v_ns: u("cow_rollback_v2v_ns"),
                    cow_parent_fnv_before: s("cow_parent_fnv_before"),
                    cow_parent_fnv_after: s("cow_parent_fnv_after"),
                    cow_branch_fnv_after: s("cow_branch_fnv_after"),
                    cow_branch_fnv_restored: s("cow_branch_fnv_restored"),
                    cow_parent_max_abs_err: f("cow_parent_max_abs_err"),
                    cow_rollback_max_abs_err: f("cow_rollback_max_abs_err"),
                    cow_parent_bit_exact: b("cow_parent_bit_exact"),
                    cow_branch_diverged: b("cow_branch_diverged"),
                    cow_rollback_bit_exact: b("cow_rollback_bit_exact"),
                    total_us: u("total_us"),
                    diag_rc_except: u("diag_rc_except"),
                    diag_rc_addr: s("diag_rc_addr"),
                });
            }
            "done" => {
                status = extract_json_str(obj, "status");
            }
            _ => {}
        }
    }

    (idt_loaded, traps, gb202, gsp_boot, stage_b, stage_c, stage_d, status)
}

pub fn run_kvm_crucible(opts: &KvmRunOptions) -> Result<KvmRunReport, String> {
    if !Path::new(&opts.kernel).is_file() {
        return Err(format!(
            "kernel ELF not found at '{}'; build with `cargo build --release --manifest-path crucible/kernel/Cargo.toml`",
            opts.kernel.display()
        ));
    }

    let vfio_bdf_norm = match &opts.vfio_bdf {
        Some(b) => Some(normalize_bdf(b)?),
        None => None,
    };

    if vfio_bdf_norm.is_some() && opts.machine == "microvm" {
        return Err("vfio-pci PCIe passthrough requires -M q35 (microvm has no PCIe bus)".into());
    }

    let mut cmd = Command::new("qemu-system-x86_64");
    cmd.args([
        "-M",
        &format!("{},accel=kvm", opts.machine),
        "-cpu",
        if vfio_bdf_norm.is_some() {
            "host,host-phys-bits=on"
        } else {
            "host"
        },
        "-m",
        &format!("{}M", opts.mem_mb),
        "-nographic",
        "-no-reboot",
        "-nodefaults",
        "-chardev",
        "stdio,id=ser0,signal=off",
        "-serial",
        "chardev:ser0",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-kernel",
    ]);
    cmd.arg(&opts.kernel);

    if let Some(ref initrd) = opts.initrd {
        if !initrd.is_file() {
            return Err(format!(
                "initrd firmware bundle not found at '{}'; build with `crucible-bindgen pack-fw`",
                initrd.display()
            ));
        }
        cmd.arg("-initrd").arg(initrd);
    }

    let append = match (opts.require_gpu || vfio_bdf_norm.is_some(), opts.require_gsp) {
        (true, true) => "require_gpu require_gsp",
        (true, false) => "require_gpu",
        (false, true) => "require_gsp",
        (false, false) => "selftest",
    };
    cmd.args(["-append", append]);

    if let Some(ref bdf) = vfio_bdf_norm {
        cmd.args([
            "-global",
            "q35-pcihost.pci-hole64-size=64G",
            "-device",
            &format!("vfio-pci,host={bdf},rombar=0"),
        ]);
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let t0 = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch qemu-system-x86_64: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture QEMU stdout".to_string())?;
    let reader = BufReader::new(stdout);

    let mut boot_to_banner_ms: Option<f64> = None;
    let mut done_event_ms: Option<f64> = None;
    let mut raw_json_events = Vec::new();
    let mut all_lines = Vec::new();

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("error reading QEMU serial output: {e}"))?;
        if boot_to_banner_ms.is_none() && line.contains("\"event\":\"boot\"") {
            boot_to_banner_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if done_event_ms.is_none() && line.contains("\"event\":\"done\"") {
            done_event_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(pos) = line.find('{') {
            raw_json_events.push(line[pos..].to_string());
        }
        all_lines.push(line);
    }

    let output_status = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for QEMU: {e}"))?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let teardown_ms = done_event_ms.map(|d| (total_ms - d).max(0.0));
    let exit_code = output_status.status.code().unwrap_or(-1);

    let stderr_str = String::from_utf8_lossy(&output_status.stderr);
    if raw_json_events.is_empty() && !stderr_str.trim().is_empty() {
        return Err(format!(
            "QEMU exited with code {exit_code} and no kernel telemetry; stderr: {}",
            stderr_str.trim()
        ));
    }

    let (idt_loaded, traps, gb202, gsp_boot, stage_b, stage_c, stage_d, kernel_status) =
        parse_kernel_events(&all_lines);

    // Evaluate Horizon 1 exit gate checks
    let mut gate_checks = Vec::new();
    let has_vfio = vfio_bdf_norm.is_some();
    if has_vfio {
        let banner_ok = boot_to_banner_ms.is_some();
        let vm_teardown_ms = teardown_ms.unwrap_or_else(|| {
            boot_to_banner_ms
                .map(|b| (total_ms - b).max(0.0))
                .unwrap_or(total_ms)
        });
        gate_checks.push((
            "vfio_boot_and_init".into(),
            banner_ok,
            format!(
                "boot_to_banner={} (includes QEMU VFIO FLR + 32 GiB BAR1 setup)",
                boot_to_banner_ms
                    .map(|m| format!("{m:.2} ms"))
                    .unwrap_or_else(|| "missing".into())
            ),
        ));
        let reset_ok = vm_teardown_ms < 1000.0 && exit_code == 1;
        gate_checks.push((
            "vfio_teardown_under_1s".into(),
            reset_ok,
            format!(
                "teardown={vm_teardown_ms:.2} ms (total={total_ms:.2} ms), isa-debug-exit={exit_code} (expected 1)"
            ),
        ));
    } else {
        let boot_ok = boot_to_banner_ms.map(|ms| ms < 150.0).unwrap_or(false);
        gate_checks.push((
            "boot_under_150ms".into(),
            boot_ok,
            format!(
                "boot_to_banner={}",
                boot_to_banner_ms
                    .map(|m| format!("{m:.2} ms"))
                    .unwrap_or_else(|| "missing".into())
            ),
        ));

        let reset_ok = total_ms < 1000.0 && exit_code == 1;
        gate_checks.push((
            "clean_exit_under_1s".into(),
            reset_ok,
            format!("total={total_ms:.2} ms, isa-debug-exit={exit_code} (expected 1)"),
        ));
    }

    let de_ok = traps.iter().any(|t| t.vector == 0 && t.recovered);
    let ud_ok = traps.iter().any(|t| t.vector == 6 && t.recovered);
    let pf_ok = traps
        .iter()
        .any(|t| t.vector == 14 && t.cr2 == "0xdead0000" && t.recovered);
    gate_checks.push((
        "idt_fault_traps".into(),
        idt_loaded && de_ok && ud_ok && pf_ok,
        format!(
            "idt={idt_loaded}, #DE={de_ok}, #UD={ud_ok}, #PF(CR2=0xdead0000)={pf_ok} ({} trap(s))",
            traps.len()
        ),
    ));

    if opts.require_gpu || vfio_bdf_norm.is_some() {
        let gpu_ok = gb202
            .as_ref()
            .map(|g| {
                g.nv_pmc_boot_42 != "0x00000000"
                    && g.nv_pmc_boot_42 != "0xffffffff"
                    && !g.nv_pmc_boot_42.is_empty()
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_bar0_mmio".into(),
            gpu_ok,
            match &gb202 {
                Some(g) => format!(
                    "bdf={} bar0={} NV_PMC_BOOT_0={} NV_PMC_BOOT_42={} chip_id={}",
                    g.bdf, g.bar0_phys, g.nv_pmc_boot_0, g.nv_pmc_boot_42, g.chip_id
                ),
                None => "no GB202 BAR0 telemetry observed".into(),
            },
        ));
    }

    if opts.require_gsp {
        let gsp_ok = gsp_boot
            .as_ref()
            .map(|g| {
                g.error == "none"
                    && g.init_done_rpc_result == "0x0"
                    && g.post_wpr2_up
                    && g.post_gsp_riscv_active
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_gsp_init_done".into(),
            gsp_ok,
            match &gsp_boot {
                Some(g) => format!(
                    "stage={} err={} rpc_result={} wpr2={}..{} gpu='{}' init_done={:.2} ms",
                    g.last_stage,
                    g.error,
                    g.init_done_rpc_result,
                    g.post_wpr2_lo,
                    g.post_wpr2_hi,
                    g.static_gpu_name,
                    (g.gsp_init_done_us as f64) / 1000.0
                ),
                None => "no gb202_gsp_boot telemetry observed".into(),
            },
        ));
    }

    if opts.require_v6 {
        let v6_ok = stage_b
            .as_ref()
            .map(|s| {
                s.all_passed
                    && s.error == "none"
                    && s.last_stage == "recovery_dispatch_ok"
                    && s.dma_bit_exact
                    && s.dma_bytes >= 262_144
                    && s.axpy_bit_exact
                    && s.gemm_bit_exact
                    && s.dispatch_samples >= 100
                    && s.dispatch_median_ns < 1_000
                    && s.fault_captured
                    && s.fault_except_type == 31
                    && s.fault_mmu_addr == "0xdeadbee000"
                    && s.recovery_bit_exact
                    && s.recovery_us < 1_000_000
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_stage_b_v6".into(),
            v6_ok,
            match &stage_b {
                Some(s) => format!(
                    "stage={} err={} dma={}B(exact={}) axpy={} gemm={} dispatch={}x(med={}ns p95={}ns) fault=Xid{}@{} recov={:.2}ms(exact={})",
                    s.last_stage,
                    s.error,
                    s.dma_bytes,
                    s.dma_bit_exact,
                    s.axpy_bit_exact,
                    s.gemm_bit_exact,
                    s.dispatch_samples,
                    s.dispatch_median_ns,
                    s.dispatch_p95_ns,
                    s.fault_except_type,
                    s.fault_mmu_addr,
                    (s.recovery_us as f64) / 1000.0,
                    s.recovery_bit_exact
                ),
                None => "no gb202_stage_b telemetry observed".into(),
            },
        ));
    }

    if opts.require_v7 {
        let v7_ok = stage_c
            .as_ref()
            .map(|s| {
                s.all_passed
                    && s.error == "none"
                    && s.last_stage == "stage_c_complete"
                    && s.bulk_dma_bytes >= 16 * 1024 * 1024
                    && s.gmmu_2m_pages >= 24
                    && s.bulk_bit_exact
                    && s.bulk_h2d_ns > 0
                    && s.bulk_d2h_ns > 0
                    && s.rmsnorm_rope_rel_l2_err < 1e-5
                    && s.bf16_mma_lora_rel_l2_err < 1e-5
                    && s.fp8_e4m3_rel_l2_err < 1e-5
                    && s.q4_0_lora_rel_l2_err < 1e-5
                    && s.router_exact_match
                    && s.final_hidden_rel_l2_err < 1e-4
                    && s.ssm_state_rel_l2_err < 1e-4
                    && s.kv_pages_rel_l2_err < 1e-4
                    && s.tokens_committed == 8
                    && s.kv_num_pages == 2
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_stage_c_v7".into(),
            v7_ok,
            match &stage_c {
                Some(s) => format!(
                    "stage={} err={} bulk={}MiB(2M_pages={} exact={} h2d={}MB/s d2h={}MB/s) hybrid={}+{}tok(hidden={} ssm={} kv={} router={})",
                    s.last_stage,
                    s.error,
                    s.bulk_dma_bytes / (1024 * 1024),
                    s.gmmu_2m_pages,
                    s.bulk_bit_exact,
                    s.bulk_h2d_mb_s,
                    s.bulk_d2h_mb_s,
                    s.prefill_tokens,
                    s.decode_tokens,
                    s.final_hidden_fnv1a64,
                    s.ssm_state_fnv1a64,
                    s.kv_pages_fnv1a64,
                    s.router_exact_match
                ),
                None => "no gb202_stage_c telemetry observed".into(),
            },
        ));
    }

    if opts.require_v31 {
        let v31_ok = stage_d
            .as_ref()
            .map(|s| {
                s.all_passed
                    && s.error == "none"
                    && s.last_stage == "stage_d_complete"
                    && s.cubin_bytes > 0
                    && s.kernels_parsed == 6
                    && s.rmsnorm_rel_l2_err < 1e-4
                    && s.gemv_q4_k_rel_l2_err < 1e-4
                    && s.gemv_q6_k_rel_l2_err < 1e-4
                    && s.gemv_q8_0_rel_l2_err < 1e-4
                    && s.swiglu_mul_rel_l2_err < 1e-4
                    && s.gdn_step1_rel_l2_err < 1e-4
                    && s.gdn_step2_rel_l2_err < 1e-4
                    && s.cow_parent_bit_exact
                    && s.cow_branch_diverged
                    && s.cow_rollback_bit_exact
                    && s.cow_fork_v2v_ns > 0
                    && s.cow_rollback_v2v_ns > 0
                    && s.diag_rc_except == 0
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_stage_d_v31".into(),
            v31_ok,
            match &stage_d {
                Some(s) => format!(
                    "stage={} err={} cubin={}B kernels={}/6 rms={} q4k={} q6k={} q80={} swiglu={} gdn1={} gdn2={} cow_v2v=(fork={}ns rollback={}ns parent_exact={} diverged={} rollback_exact={})",
                    s.last_stage,
                    s.error,
                    s.cubin_bytes,
                    s.kernels_parsed,
                    s.rmsnorm_fnv1a64,
                    s.gemv_q4_k_fnv1a64,
                    s.gemv_q6_k_fnv1a64,
                    s.gemv_q8_0_fnv1a64,
                    s.swiglu_mul_fnv1a64,
                    s.gdn_step1_fnv1a64,
                    s.gdn_step2_fnv1a64,
                    s.cow_fork_v2v_ns,
                    s.cow_rollback_v2v_ns,
                    s.cow_parent_bit_exact,
                    s.cow_branch_diverged,
                    s.cow_rollback_bit_exact
                ),
                None => "no gb202_stage_d_v31 telemetry observed".into(),
            },
        ));
    }

    let gate_passed = gate_checks.iter().all(|(_, ok, _)| *ok)
        && kernel_status.as_deref() == Some("ok");

    Ok(KvmRunReport {
        kernel: opts.kernel.display().to_string(),
        machine: opts.machine.clone(),
        vfio_bdf: vfio_bdf_norm,
        qemu_exit_code: exit_code,
        boot_to_banner_ms,
        teardown_ms,
        total_ms,
        idt_loaded,
        traps,
        gb202,
        gsp_boot,
        stage_b,
        stage_c,
        stage_d,
        kernel_status,
        raw_json_events,
        gate_passed,
        gate_checks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kernel_json_telemetry_including_gb202_and_traps() {
        let lines = vec![
            "Booting from ROM..".to_string(),
            r#"{"event":"boot","kernel":"crucible-kernel","arch":"x86_64","mode":"pvh-long-mode","cmdline":"require_gpu"}"#.to_string(),
            r#"{"event":"idt","status":"loaded","entries":256}"#.to_string(),
            r##"{"event":"trap","vector":0,"name":"#DE","error_code":"0x0","cr2":"0x0","rip":"0x10159b","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r##"{"event":"trap","vector":6,"name":"#UD","error_code":"0x0","cr2":"0x0","rip":"0x1015ab","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r##"{"event":"trap","vector":14,"name":"#PF","error_code":"0x0","cr2":"0xdead0000","rip":"0x1015c5","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r#"{"event":"gb202_bar0","bdf":"00:02.0","bar0_phys":"0xc0000000","nv_pmc_boot_0":"0x00000000","nv_pmc_boot_42":"0x1b2000a1","chip_id":"0x1b2","arch":"0x1b","impl":"0x2","major_rev":"0xa","minor_rev":"0x1"}"#.to_string(),
            r#"{"event":"done","traps_caught":3,"gb202_found":true,"status":"ok"}"#.to_string(),
        ];

        let (idt, traps, gb202, _gsp_boot, _stage_b, _stage_c, _stage_d, status) =
            parse_kernel_events(&lines);
        assert!(idt);
        assert_eq!(traps.len(), 3);
        assert_eq!(traps[0].vector, 0);
        assert_eq!(traps[1].vector, 6);
        assert_eq!(traps[2].vector, 14);
        assert_eq!(traps[2].cr2, "0xdead0000");
        assert!(traps[2].recovered);
        let g = gb202.unwrap();
        assert_eq!(g.nv_pmc_boot_42, "0x1b2000a1");
        assert_eq!(g.chip_id, "0x1b2");
        assert_eq!(status.as_deref(), Some("ok"));
    }
}
