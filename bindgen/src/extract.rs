//! Version-pinned header extractor for NVIDIA `open-gpu-kernel-modules` `595.99.02`.
//!
//! Reads canonical `#define` constants and enum values directly from the
//! pinned `595.99.02` header tree (failing loudly if any expected header or
//! symbol is missing) and emits a self-contained `#![no_std]` Rust bindings
//! module (`bindings_595_99_02.rs`) with compile-time `size_of` / `offset_of`
//! assertions verified against `clang`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::{HORIZON2_REQUIRED_HEADER_DIRS, PINNED_DRIVER_VERSION};

/// A register or protocol macro parsed directly from a pinned C header.
struct ParsedConst {
    rust_name: &'static str,
    header_rel: &'static str,
    c_symbol: &'static str,
    value: u64,
    rust_type: &'static str,
}

/// Parse a simple `#define NAME <hex_or_dec_or_range>` or `#define NAME(i) (BASE+(i)*STRIDE)`
/// from a header file.
fn parse_header_macro(root: &Path, header_rel: &str, c_symbol: &str) -> Result<u64, String> {
    let path = root.join(header_rel);
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    let prefix = format!("#define {c_symbol}");
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.starts_with(&prefix) {
            continue;
        }
        let rest = &line[prefix.len()..];
        // Ensure exact symbol match (next char must be whitespace or '(')
        if let Some(first) = rest.chars().next() {
            if !first.is_whitespace() && first != '(' {
                continue;
            }
        }
        // Strip C block comments and line comments.
        let clean_owned = strip_c_comments(rest);
        let clean = clean_owned.trim();
        // If this is a function-like macro `#define FOO(i) (0xBASE+(i)*STRIDE)`, extract the base hex.
        if let Some(after_paren) = clean.strip_prefix("(i)") {
            let expr = after_paren.trim().trim_start_matches('(').trim();
            if let Some(tok) = expr.split(['+', ' ', ')']).next() {
                if let Ok(v) = parse_c_int(tok) {
                    return Ok(v);
                }
            }
        }
        // If this is a range macro `0x113fff:0x110000`, take the low base (after ':').
        if let Some((_hi, lo)) = clean.split_once(':') {
            let lo_tok = lo.split_whitespace().next().unwrap_or("");
            if let Ok(v) = parse_c_int(lo_tok) {
                return Ok(v);
            }
        }
        // Shift expression like `(96 << 10)` or `(22 << 20)` or `((48 << 10) * 2048)`
        if let Some(v) = eval_simple_c_expr(clean) {
            return Ok(v);
        }
        // Plain numeric token
        if let Some(tok) = clean.split_whitespace().next() {
            if let Ok(v) = parse_c_int(tok) {
                return Ok(v);
            }
        }
    }
    Err(format!(
        "symbol '{c_symbol}' not found or unparseable in {header_rel}"
    ))
}

/// Parse an `X(PREFIX, NAME, VALUE)` or `E(NAME, VALUE)` macro line from `rpc_global_enums.h`.
fn parse_rpc_enum(root: &Path, header_rel: &str, name: &str) -> Result<u64, String> {
    let path = root.join(header_rel);
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.contains(name) {
            continue;
        }
        if let (Some(l), Some(r)) = (line.find('('), line.rfind(')')) {
            let parts: Vec<&str> = line[l + 1..r].split(',').map(|s| s.trim()).collect();
            if parts.len() == 3 && parts[1] == name {
                return parse_c_int(parts[2]);
            }
            if parts.len() == 2 && parts[0] == name {
                return parse_c_int(parts[1]);
            }
        }
    }
    Err(format!("RPC enum '{name}' not found in {header_rel}"))
}

fn strip_c_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn parse_c_int(tok: &str) -> Result<u64, String> {
    let t = tok
        .trim()
        .trim_matches('(')
        .trim_matches(')')
        .trim_end_matches(['U', 'u', 'L', 'l']);
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("bad hex '{tok}': {e}"))
    } else {
        t.parse::<u64>().map_err(|e| format!("bad int '{tok}': {e}"))
    }
}

fn eval_simple_c_expr(expr: &str) -> Option<u64> {
    let e = expr.trim().trim_start_matches('(').trim_end_matches(')').trim();
    if let Some((lhs, rhs)) = e.split_once('*') {
        let a = eval_simple_c_expr(lhs).or_else(|| parse_c_int(lhs).ok())?;
        let b = eval_simple_c_expr(rhs).or_else(|| parse_c_int(rhs).ok())?;
        return a.checked_mul(b);
    }
    if let Some((lhs, rhs)) = e.split_once("<<") {
        let a = parse_c_int(lhs).ok()?;
        let b = parse_c_int(rhs).ok()?;
        return a.checked_shl(b as u32);
    }
    None
}

/// Extract pinned `595.99.02` register constants and `#[repr(C)]` GSP/FSP/RPC
/// bindings into `out_rs_file`.
pub fn generate_bindings(open_gpu_src: &Path, out_rs_file: &Path) -> Result<usize, String> {
    for rel in HORIZON2_REQUIRED_HEADER_DIRS {
        if !open_gpu_src.join(rel).is_dir() {
            return Err(format!(
                "missing required 595.99.02 directory {} under {}",
                rel,
                open_gpu_src.display()
            ));
        }
    }

    let macro_specs: &[(&str, &str, &str, &str)] = &[
        // Identity & PMC
        ("NV_PMC_BOOT_0", "src/common/inc/swref/published/nv_ref.h", "NV_PMC_BOOT_0", "u32"),
        ("NV_PMC_BOOT_42", "src/common/inc/swref/published/nv_ref.h", "NV_PMC_BOOT_42", "u32"),
        // PBUS scratch
        ("NV_PBUS_SW_SCRATCH_BASE", "src/common/inc/swref/published/blackwell/gb100/dev_bus.h", "NV_PBUS_SW_SCRATCH", "u32"),
        // FB / MMU / HUBMMU (Blackwell GB100/GB202)
        ("NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE", "src/common/inc/swref/published/blackwell/gb100/dev_fb.h", "NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE", "u32"),
        ("NV_HUBMMU0_PRI_BASE", "src/common/inc/swref/published/blackwell/gb100/hwproject.h", "NV_HUBMMU0_PRI_BASE", "u32"),
        ("NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO_OFF", "src/common/inc/swref/published/blackwell/gb100/dev_hubmmu_base.h", "NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO", "u32"),
        ("NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI_OFF", "src/common/inc/swref/published/blackwell/gb100/dev_hubmmu_base.h", "NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI", "u32"),
        ("NV_HUBMMU_PRI_MMU_WPR2_ADDR_ALIGNMENT", "src/common/inc/swref/published/blackwell/gb100/dev_hubmmu_base.h", "NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO_ALIGNMENT", "u32"),
        ("NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO", "src/common/inc/swref/published/blackwell/gb10b/dev_fbhub.h", "NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO", "u32"),
        ("NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI", "src/common/inc/swref/published/blackwell/gb10b/dev_fbhub.h", "NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI", "u32"),
        // THERM FSP boot-complete scratch
        ("NV_THERM_I2CS_SCRATCH", "src/common/inc/swref/published/blackwell/gb202/dev_therm.h", "NV_THERM_I2CS_SCRATCH", "u32"),
        ("NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE_STATUS_SUCCESS", "src/common/inc/swref/published/blackwell/gb202/dev_therm_addendum.h", "NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE_STATUS_SUCCESS", "u32"),
        // FSP EMEM & queues (Blackwell uses GH100 EMEM layout)
        ("NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE", "src/common/inc/swref/published/blackwell/gb100/dev_fsp_pri.h", "NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2", "u32"),
        ("NV_PFSP_EMEMC_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_EMEMC", "u32"),
        ("NV_PFSP_EMEMD_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_EMEMD", "u32"),
        ("NV_PFSP_QUEUE_HEAD_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_QUEUE_HEAD", "u32"),
        ("NV_PFSP_QUEUE_TAIL_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_QUEUE_TAIL", "u32"),
        ("NV_PFSP_MSGQ_HEAD_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_MSGQ_HEAD", "u32"),
        ("NV_PFSP_MSGQ_TAIL_BASE", "src/common/inc/swref/published/hopper/gh100/dev_fsp_pri.h", "NV_PFSP_MSGQ_TAIL", "u32"),
        // FSP MCTP/NVDM/EMEM protocol
        ("FSP_EMEM_CHANNEL_RM", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_emem_channels.h", "FSP_EMEM_CHANNEL_RM", "u32"),
        ("FSP_EMEM_CHANNEL_RM_SIZE", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_emem_channels.h", "FSP_EMEM_CHANNEL_RM_SIZE", "u32"),
        ("NVDM_TYPE_COT", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_nvdm_format.h", "NVDM_TYPE_COT", "u32"),
        ("NVDM_TYPE_FSP_RESPONSE", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_nvdm_format.h", "NVDM_TYPE_FSP_RESPONSE", "u32"),
        ("MCTP_MSG_HEADER_TYPE_VENDOR_PCI", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_mctp_format.h", "MCTP_MSG_HEADER_TYPE_VENDOR_PCI", "u32"),
        ("MCTP_MSG_HEADER_VENDOR_ID_NV", "src/nvidia/arch/nvalloc/common/inc/fsp/fsp_mctp_format.h", "MCTP_MSG_HEADER_VENDOR_ID_NV", "u32"),
        // PGSP / PSEC / Falcon / RISC-V bases & offsets
        ("NV_PGSP_BASE", "src/common/inc/swref/published/hopper/gh100/dev_gsp.h", "NV_PGSP", "u32"),
        ("NV_PGSP_FALCON_MAILBOX0", "src/common/inc/swref/published/hopper/gh100/dev_gsp.h", "NV_PGSP_FALCON_MAILBOX0", "u32"),
        ("NV_PGSP_FALCON_MAILBOX1", "src/common/inc/swref/published/hopper/gh100/dev_gsp.h", "NV_PGSP_FALCON_MAILBOX1", "u32"),
        ("NV_PGSP_QUEUE_HEAD_BASE", "src/common/inc/swref/published/ampere/ga102/dev_gsp.h", "NV_PGSP_QUEUE_HEAD", "u32"),
        ("NV_PGSP_RISCV_FAULT_CONTAINMENT_SRCSTAT", "src/common/inc/swref/published/blackwell/gb100/dev_gsp.h", "NV_PGSP_RISCV_FAULT_CONTAINMENT_SRCSTAT", "u32"),
        ("NV_PSEC_BASE", "src/common/inc/swref/published/ampere/ga102/dev_sec_pri.h", "NV_PSEC", "u32"),
        ("NV_FALCON2_GSP_BASE", "src/common/inc/swref/published/ampere/ga102/dev_falcon_second_pri.h", "NV_FALCON2_GSP_BASE", "u32"),
        ("NV_FALCON2_SEC_BASE", "src/common/inc/swref/published/ampere/ga102/dev_falcon_second_pri.h", "NV_FALCON2_SEC_BASE", "u32"),
        ("NV_PFALCON_FALCON_MAILBOX0", "src/common/inc/swref/published/hopper/gh100/dev_falcon_v4.h", "NV_PFALCON_FALCON_MAILBOX0", "u32"),
        ("NV_PFALCON_FALCON_MAILBOX1", "src/common/inc/swref/published/hopper/gh100/dev_falcon_v4.h", "NV_PFALCON_FALCON_MAILBOX1", "u32"),
        ("NV_PFALCON_FALCON_OS", "src/common/inc/swref/published/hopper/gh100/dev_falcon_v4.h", "NV_PFALCON_FALCON_OS", "u32"),
        ("NV_PFALCON_FALCON_HWCFG2", "src/common/inc/swref/published/hopper/gh100/dev_falcon_v4.h", "NV_PFALCON_FALCON_HWCFG2", "u32"),
        ("NV_PRISCV_RISCV_CPUCTL", "src/common/inc/swref/published/blackwell/gb202/dev_riscv_pri.h", "NV_PRISCV_RISCV_CPUCTL", "u32"),
        ("NV_PRISCV_RISCV_BCR_CTRL", "src/common/inc/swref/published/ampere/ga102/dev_riscv_pri.h", "NV_PRISCV_RISCV_BCR_CTRL", "u32"),
        // WPR2 meta & heap constants
        ("GSP_FW_WPR_META_MAGIC", "src/nvidia/arch/nvalloc/common/inc/gsp/gsp_fw_wpr_meta.h", "GSP_FW_WPR_META_MAGIC", "u64"),
        ("GSP_FW_WPR_META_REVISION", "src/nvidia/arch/nvalloc/common/inc/gsp/gsp_fw_wpr_meta.h", "GSP_FW_WPR_META_REVISION", "u64"),
        ("GSP_FW_WPR_META_VERIFIED", "src/nvidia/arch/nvalloc/common/inc/gsp/gsp_fw_wpr_meta.h", "GSP_FW_WPR_META_VERIFIED", "u64"),
        ("GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS3_BAREMETAL", "src/nvidia/inc/kernel/gpu/gsp/gsp_fw_heap.h", "GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS3_BAREMETAL", "u64"),
        ("GSP_FW_HEAP_PARAM_BASE_RM_SIZE_GH100", "src/nvidia/inc/kernel/gpu/gsp/gsp_fw_heap.h", "GSP_FW_HEAP_PARAM_BASE_RM_SIZE_GH100", "u64"),
        ("GSP_FW_HEAP_PARAM_SIZE_PER_GB", "src/nvidia/inc/kernel/gpu/gsp/gsp_fw_heap.h", "GSP_FW_HEAP_PARAM_SIZE_PER_GB", "u64"),
        ("GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE", "src/nvidia/inc/kernel/gpu/gsp/gsp_fw_heap.h", "GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE", "u64"),
        ("PMU_RESERVED_MEMORY_SURFACES_SIZE", "src/nvidia/generated/g_kern_pmu_nvoc.h", "PMU_RESERVED_MEMORY_SURFACES_SIZE", "u32"),
        // LibOS & MsgQ & RPC header constants
        ("LIBOS_MEMORY_REGION_INIT_ARGUMENTS_MAX", "src/common/uproc/os/common/include/libos_init_args.h", "LIBOS_MEMORY_REGION_INIT_ARGUMENTS_MAX", "usize"),
        ("MSGQ_VERSION", "src/nvidia/inc/libraries/msgq/msgq_priv.h", "MSGQ_VERSION", "u32"),
        ("NV_VGPU_MSG_SIGNATURE_VALID", "src/nvidia/inc/kernel/vgpu/rpc_headers.h", "NV_VGPU_MSG_SIGNATURE_VALID", "u32"),
        ("NV_VGPU_MSG_HEADER_VERSION_MAJOR_TOT", "src/nvidia/inc/kernel/vgpu/rpc_headers.h", "NV_VGPU_MSG_HEADER_VERSION_MAJOR_TOT", "u32"),
        ("NV_VGPU_MSG_HEADER_VERSION_MINOR_TOT", "src/nvidia/inc/kernel/vgpu/rpc_headers.h", "NV_VGPU_MSG_HEADER_VERSION_MINOR_TOT", "u32"),
    ];

    let mut parsed = Vec::with_capacity(macro_specs.len() + 8);
    for &(rust_name, header_rel, c_symbol, rust_type) in macro_specs {
        let value = parse_header_macro(open_gpu_src, header_rel, c_symbol)?;
        parsed.push(ParsedConst {
            rust_name,
            header_rel,
            c_symbol,
            value,
            rust_type,
        });
    }

    let rpc_enums: &[(&str, &str)] = &[
        ("NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO", "GET_GSP_STATIC_INFO"),
        ("NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO", "GSP_SET_SYSTEM_INFO"),
        ("NV_VGPU_MSG_FUNCTION_SET_REGISTRY", "SET_REGISTRY"),
        ("NV_VGPU_MSG_EVENT_GSP_INIT_DONE", "GSP_INIT_DONE"),
        ("NV_VGPU_MSG_EVENT_GSP_RUN_CPU_SEQUENCER", "GSP_RUN_CPU_SEQUENCER"),
        ("NV_VGPU_MSG_EVENT_GSP_POST_NOCAT_RECORD", "GSP_POST_NOCAT_RECORD"),
    ];
    let rpc_hdr = "src/nvidia/inc/kernel/vgpu/rpc_global_enums.h";
    for &(rust_name, enum_name) in rpc_enums {
        let value = parse_rpc_enum(open_gpu_src, rpc_hdr, enum_name)?;
        parsed.push(ParsedConst {
            rust_name,
            header_rel: rpc_hdr,
            c_symbol: enum_name,
            value,
            rust_type: "u32",
        });
    }

    let mut out = String::with_capacity(32 * 1024);
    let _ = writeln!(
        out,
        "//! AUTO-GENERATED by `crucible-bindgen extract` from NVIDIA `open-gpu-kernel-modules` `{PINNED_DRIVER_VERSION}`."
    );
    let _ = writeln!(
        out,
        "//! DO NOT EDIT BY HAND. Regenerate with `crucible-bindgen extract` and verify with `crucible-bindgen verify-layout`."
    );
    let _ = writeln!(out, "#![allow(non_camel_case_types, non_snake_case, dead_code)]");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "pub const BINDINGS_DRIVER_VERSION: &str = \"{PINNED_DRIVER_VERSION}\";"
    );
    let _ = writeln!(out);

    for c in &parsed {
        let _ = writeln!(
            out,
            "/// `{}` from `{}`",
            c.c_symbol, c.header_rel
        );
        let _ = writeln!(
            out,
            "pub const {}: {} = 0x{:X};",
            c.rust_name, c.rust_type, c.value
        );
    }

    out.push_str(STRUCTS_AND_ASSERTS_TEMPLATE);

    if let Some(parent) = out_rs_file.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_rs_file, &out)
        .map_err(|e| format!("failed to write {}: {e}", out_rs_file.display()))?;

    Ok(parsed.len())
}

const STRUCTS_AND_ASSERTS_TEMPLATE: &str = r#"
// ---------------------------------------------------------------------------
// Derived Blackwell GB202 register helpers & HAL constants (595.99.02)
// ---------------------------------------------------------------------------

pub const NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO: u32 =
    NV_HUBMMU0_PRI_BASE + NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO_OFF;
pub const NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI: u32 =
    NV_HUBMMU0_PRI_BASE + NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI_OFF;

pub const NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR: u32 = NV_PBUS_SW_SCRATCH_BASE + (0x37 * 4);
pub const NV_PGSP_FALCON_HWCFG2: u32 = NV_PGSP_BASE + NV_PFALCON_FALCON_HWCFG2;
pub const NV_PGSP_FALCON_OS: u32 = NV_PGSP_BASE + NV_PFALCON_FALCON_OS;
pub const NV_PGSP_RISCV_CPUCTL: u32 = NV_FALCON2_GSP_BASE + NV_PRISCV_RISCV_CPUCTL;
pub const NV_PGSP_RISCV_BCR_CTRL: u32 = NV_FALCON2_GSP_BASE + NV_PRISCV_RISCV_BCR_CTRL;
pub const NV_PSEC_FALCON_HWCFG2: u32 = NV_PSEC_BASE + NV_PFALCON_FALCON_HWCFG2;
pub const NV_PSEC_RISCV_CPUCTL: u32 = NV_FALCON2_SEC_BASE + NV_PRISCV_RISCV_CPUCTL;

pub const fn nv_pfsp_ememc(channel: u32) -> u32 {
    NV_PFSP_EMEMC_BASE + channel * 8
}
pub const fn nv_pfsp_ememd(channel: u32) -> u32 {
    NV_PFSP_EMEMD_BASE + channel * 8
}
pub const fn nv_pfsp_queue_head(channel: u32) -> u32 {
    NV_PFSP_QUEUE_HEAD_BASE + channel * 8
}
pub const fn nv_pfsp_queue_tail(channel: u32) -> u32 {
    NV_PFSP_QUEUE_TAIL_BASE + channel * 8
}
pub const fn nv_pfsp_msgq_head(channel: u32) -> u32 {
    NV_PFSP_MSGQ_HEAD_BASE + channel * 8
}
pub const fn nv_pfsp_msgq_tail(channel: u32) -> u32 {
    NV_PFSP_MSGQ_TAIL_BASE + channel * 8
}
pub const fn nv_pfsp_scratch_group2(idx: u32) -> u32 {
    NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2_BASE + idx * 4
}
pub const fn nv_pgsp_queue_head(idx: u32) -> u32 {
    NV_PGSP_QUEUE_HEAD_BASE + idx * 8
}

/// Bitfield helpers from `dev_falcon_v4.h`, `dev_riscv_pri.h`, `dev_fsp_pri.h`.
pub const NV_PFALCON_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK: u32 = 1 << 28;
pub const NV_PRISCV_RISCV_CPUCTL_ACTIVE_STAT_MASK: u32 = 1 << 7;
pub const NV_PFSP_EMEMC_AINCW_BIT: u32 = 1 << 24;
pub const NV_PFSP_EMEMC_AINCR_BIT: u32 = 1 << 25;
pub const DWORDS_PER_EMEM_BLOCK: u32 = 64;

/// Blackwell GB202 COT & WPR2 HAL parameters (`g_kern_fsp_nvoc.c`, `g_kernel_gsp_nvoc.c`, `mem_mgr_gb100.c`, `kern_pmu.c`).
pub const GB202_COT_PAYLOAD_VERSION: u16 = 2;
pub const GB202_COT_SIGNATURE_SIZE: usize = 96;
pub const GB202_COT_PUBLIC_KEY_SIZE: usize = 97;
pub const GB202_NON_WPR_HEAP_SIZE: u64 = 3 * 1024 * 1024;
pub const GB202_FRTS_SIZE: u64 = 1024 * 1024;
pub const GB202_VGA_WORKSPACE_SIZE: u64 = 128 * 1024;
pub const GB202_FB_END_RESERVE_ESTIMATE: u64 = 0x22_0000;
pub const GB202_FSP_EXTRA_RESERVED_MEM: u64 = 4 * 1024;
pub const GB202_PMU_BACKING_STORE_SIZE: u64 = 0x90_0000;
pub const GB202_PMU_MISC_SIZE: u64 = 4 * 1024;
pub const WPR_ALIGNMENT: u64 = 128 * 1024;

/// `kpmuReservedMemorySizeGet` on GB202 (`kpmuGetIsSelfInit == NV_TRUE`):
/// `align_up(0x900000 + 0x1000000 + 0x1000, 128 KiB) = 0x1920000`.
pub const GB202_PMU_RESERVED_SIZE: u64 =
    ((GB202_PMU_BACKING_STORE_SIZE + (PMU_RESERVED_MEMORY_SURFACES_SIZE as u64) + GB202_PMU_MISC_SIZE
        + (WPR_ALIGNMENT - 1))
        / WPR_ALIGNMENT)
        * WPR_ALIGNMENT;

/// `frtsOffsetFromEnd` on GB202 (`kern_fsp_gh100.c:1434-1474`):
/// `align_up(0x220000 + 0x1000 + 0x1920000, 128 KiB) = 0x1B60000`.
pub const GB202_FRTS_VIDMEM_OFFSET_FROM_END: u64 =
    ((GB202_FB_END_RESERVE_ESTIMATE + GB202_FSP_EXTRA_RESERVED_MEM + GB202_PMU_RESERVED_SIZE
        + (WPR_ALIGNMENT - 1))
        / WPR_ALIGNMENT)
        * WPR_ALIGNMENT;

/// `GSP_DMA_TARGET` enum (`gspifpub.h`).
pub const GSP_DMA_TARGET_LOCAL_FB: u32 = 0;
pub const GSP_DMA_TARGET_COHERENT_SYSTEM: u32 = 1;
pub const GSP_DMA_TARGET_NONCOHERENT_SYSTEM: u32 = 2;

/// `LibosMemoryRegionKind` / `LibosMemoryRegionLoc` (`libos_init_args.h`).
pub const LIBOS_MEMORY_REGION_NONE: u8 = 0;
pub const LIBOS_MEMORY_REGION_CONTIGUOUS: u8 = 1;
pub const LIBOS_MEMORY_REGION_RADIX3: u8 = 2;
pub const LIBOS_MEMORY_REGION_LOC_NONE: u8 = 0;
pub const LIBOS_MEMORY_REGION_LOC_SYSMEM: u8 = 1;
pub const LIBOS_MEMORY_REGION_LOC_FB: u8 = 2;

/// `NV_VGPU_MSG_HEADER_VERSION` (`rpc_headers.h`: major=3 in 31:24, minor=0 in 23:16).
pub const NV_VGPU_MSG_HEADER_VERSION: u32 =
    (NV_VGPU_MSG_HEADER_VERSION_MAJOR_TOT << 24) | (NV_VGPU_MSG_HEADER_VERSION_MINOR_TOT << 16);

// ---------------------------------------------------------------------------
// ABI-pinned #[repr(C)] wire structures (verified against clang on 595.99.02)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspFwWprMeta {
    pub magic: u64,
    pub revision: u64,
    pub sysmemAddrOfRadix3Elf: u64,
    pub sizeOfRadix3Elf: u64,
    pub sysmemAddrOfBootloader: u64,
    pub sizeOfBootloader: u64,
    pub bootloaderCodeOffset: u64,
    pub bootloaderDataOffset: u64,
    pub bootloaderManifestOffset: u64,
    pub sysmemAddrOfSignature: u64,
    pub sizeOfSignature: u64,
    pub gspFwRsvdStart: u64,
    pub nonWprHeapOffset: u64,
    pub nonWprHeapSize: u64,
    pub gspFwWprStart: u64,
    pub gspFwHeapOffset: u64,
    pub gspFwHeapSize: u64,
    pub gspFwOffset: u64,
    pub bootBinOffset: u64,
    pub frtsOffset: u64,
    pub frtsSize: u64,
    pub gspFwWprEnd: u64,
    pub fbSize: u64,
    pub vgaWorkspaceOffset: u64,
    pub vgaWorkspaceSize: u64,
    pub bootCount: u64,
    pub partitionRpcPadding: [u32; 4],
    pub sysmemAddrOfCrashReportQueue: u64,
    pub sizeOfCrashReportQueue: u32,
    pub lsUcodeVersionPadding: u32,
    pub gspFwHeapVfPartitionCount: u8,
    pub flags: u8,
    pub padding: [u8; 2],
    pub pmuReservedSize: u32,
    pub verified: u64,
}

impl GspFwWprMeta {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct NvdmPayloadCot {
    pub version: u16,
    pub size: u16,
    pub gspFmcSysmemOffset: u64,
    pub frtsSysmemOffset: u64,
    pub frtsSysmemSize: u32,
    pub frtsVidmemOffset: u64,
    pub frtsVidmemSize: u32,
    pub hash384: [u32; 12],
    pub publicKey: [u32; 96],
    pub signature: [u32; 96],
    pub gspBootArgsSysmemOffset: u64,
}

impl NvdmPayloadCot {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspFmcInitParams {
    pub regkeys: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspAcrBootGspRmParams {
    pub target: u32,
    pub gspRmDescSize: u32,
    pub gspRmDescOffset: u64,
    pub wprCarveoutOffset: u64,
    pub wprCarveoutSize: u32,
    pub bIsGspRmBoot: u8,
    pub bInstInSysMode: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspRmParams {
    pub target: u32,
    pub _pad: u32,
    pub bootArgsOffset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspSpdmParams {
    pub target: u32,
    pub _pad0: u32,
    pub payloadBufferOffset: u64,
    pub payloadBufferSize: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspRmMemParams {
    pub flushSysmemAddrValLo: u32,
    pub flushSysmemAddrValHi: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspFmcBootParams {
    pub initParams: GspFmcInitParams,
    pub _pad0: u32,
    pub bootGspRmParams: GspAcrBootGspRmParams,
    pub gspRmParams: GspRmParams,
    pub gspSpdmParams: GspSpdmParams,
    pub gspRmMemParams: GspRmMemParams,
}

impl GspFmcBootParams {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibosMemoryRegionInitArgument {
    pub id8: u64,
    pub pa: u64,
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub _pad: [u8; 6],
}

impl LibosMemoryRegionInitArgument {
    pub const fn zeroed() -> Self {
        Self {
            id8: 0,
            pa: 0,
            size: 0,
            kind: 0,
            loc: 0,
            _pad: [0; 6],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MessageQueueInitArguments {
    pub sharedMemPhysAddr: u64,
    pub pageTableEntryCount: u32,
    pub _pad0: u32,
    pub cmdQueueOffset: u64,
    pub statQueueOffset: u64,
    pub queueElementHdrSize: u64,
    pub queueElementSizeMin: u64,
    pub queueElementSizeMax: u64,
    pub queueHeaderAlign: u32,
    pub queueElementAlign: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspSrInitArguments {
    pub oldLevel: u32,
    pub flags: u32,
    pub bInPMTransition: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspPaSizePair {
    pub pa: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspArgumentsCached {
    pub messageQueueInitArguments: MessageQueueInitArguments,
    pub srInitArguments: GspSrInitArguments,
    pub gpuInstance: u32,
    pub bDmemStack: u8,
    pub _pad0: [u8; 7],
    pub profilerArgs: GspPaSizePair,
    pub sysmemHeapArgs: GspPaSizePair,
    pub rmStateMonitorBufferArgs: GspPaSizePair,
}

impl GspArgumentsCached {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MsgqTxHeader {
    pub version: u32,
    pub size: u32,
    pub msgSize: u32,
    pub msgCount: u32,
    pub writePtr: u32,
    pub flags: u32,
    pub rxHdrOff: u32,
    pub entryOff: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MsgqRxHeader {
    pub readPtr: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcMessageHeaderV03_00 {
    pub header_version: u32,
    pub signature: u32,
    pub length: u32,
    pub function: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub u_spare_or_gfid: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GspMsgQueueElement {
    pub authTagBuffer: [u8; 16],
    pub aadBuffer: [u8; 16],
    pub checkSum: u32,
    pub seqNum: u32,
    pub elemCount: u32,
    pub _pad_align8: u32,
    pub rpc: RpcMessageHeaderV03_00,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmRiscvUcodeDesc {
    pub version: u32,
    pub bootloaderOffset: u32,
    pub bootloaderSize: u32,
    pub bootloaderParamOffset: u32,
    pub bootloaderParamSize: u32,
    pub riscvElfOffset: u32,
    pub riscvElfSize: u32,
    pub appVersion: u32,
    pub manifestOffset: u32,
    pub manifestSize: u32,
    pub monitorDataOffset: u32,
    pub monitorDataSize: u32,
    pub monitorCodeOffset: u32,
    pub monitorCodeSize: u32,
    pub bIsMonitorEnabled: u32,
    pub swLoggerOffset: u32,
    pub swLoggerSize: u32,
    pub dmemDataOffset: u32,
    pub dmemDataSize: u32,
    pub imemCodeOffset: u32,
    pub imemCodeSize: u32,
    pub fbCodeOffset: u32,
    pub fbCodeSize: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackedRegistryEntry {
    pub nameOffset: u32,
    pub entryType: u8,
    pub _pad: [u8; 3],
    pub data: u32,
    pub length: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackedRegistryTable {
    pub size: u32,
    pub numEntries: u32,
}

/// Exact byte-layout buffer for `GspSystemInfo` (`595.99.02`, `sizeof == 944`).
pub const GSP_SYSTEM_INFO_SIZE: usize = 944;
pub const GSP_SYSTEM_INFO_OFF_GPU_PHYS_ADDR: usize = 0;
pub const GSP_SYSTEM_INFO_OFF_GPU_PHYS_FB_ADDR: usize = 8;
pub const GSP_SYSTEM_INFO_OFF_GPU_PHYS_INST_ADDR: usize = 16;
pub const GSP_SYSTEM_INFO_OFF_GPU_PHYS_IO_ADDR: usize = 24;
pub const GSP_SYSTEM_INFO_OFF_NV_DOMAIN_BDF: usize = 32;
pub const GSP_SYSTEM_INFO_OFF_MAX_USER_VA: usize = 72;
pub const GSP_SYSTEM_INFO_OFF_PCI_DEVICE_ID: usize = 88;
pub const GSP_SYSTEM_INFO_OFF_PCI_SUB_DEVICE_ID: usize = 92;
pub const GSP_SYSTEM_INFO_OFF_PCI_REVISION_ID: usize = 96;
pub const GSP_SYSTEM_INFO_OFF_FLR_SUPPORTED: usize = 125;
pub const GSP_SYSTEM_INFO_OFF_64B_BAR0_SUPPORTED: usize = 126;
pub const GSP_SYSTEM_INFO_OFF_IS_PASSTHRU: usize = 842;
pub const GSP_SYSTEM_INFO_OFF_HOST_PAGE_SIZE: usize = 920;

/// Exact byte-layout constants for `GspStaticConfigInfo` (`595.99.02`, `sizeof == 1592`).
pub const GSP_STATIC_CONFIG_INFO_SIZE: usize = 1592;
pub const GSP_STATIC_CONFIG_OFF_FB_LENGTH: usize = 1344;
pub const GSP_STATIC_CONFIG_OFF_GPU_NAME_STRING: usize = 1352;
pub const GSP_STATIC_CONFIG_OFF_GPU_SHORT_NAME_STRING: usize = 1416;
pub const GSP_STATIC_CONFIG_OFF_BAR1_PDE_BASE: usize = 1504;
pub const GSP_STATIC_CONFIG_OFF_BAR2_PDE_BASE: usize = 1512;
pub const GSP_STATIC_CONFIG_OFF_ECID_INFO: usize = 1552;
pub const GSP_STATIC_CONFIG_OFF_FW_WPR_LAYOUT_OFFSET: usize = 1568;

// ---------------------------------------------------------------------------
// Compile-time ABI layout invariants (cross-checked against clang in tests)
// ---------------------------------------------------------------------------

const _: () = {
    use core::mem::{offset_of, size_of};

    assert!(size_of::<GspFwWprMeta>() == 256);
    assert!(offset_of!(GspFwWprMeta, magic) == 0);
    assert!(offset_of!(GspFwWprMeta, sysmemAddrOfRadix3Elf) == 16);
    assert!(offset_of!(GspFwWprMeta, sysmemAddrOfSignature) == 72);
    assert!(offset_of!(GspFwWprMeta, nonWprHeapSize) == 104);
    assert!(offset_of!(GspFwWprMeta, gspFwHeapSize) == 128);
    assert!(offset_of!(GspFwWprMeta, frtsSize) == 160);
    assert!(offset_of!(GspFwWprMeta, vgaWorkspaceSize) == 192);
    assert!(offset_of!(GspFwWprMeta, sysmemAddrOfCrashReportQueue) == 224);
    assert!(offset_of!(GspFwWprMeta, gspFwHeapVfPartitionCount) == 240);
    assert!(offset_of!(GspFwWprMeta, flags) == 241);
    assert!(offset_of!(GspFwWprMeta, pmuReservedSize) == 244);
    assert!(offset_of!(GspFwWprMeta, verified) == 248);

    assert!(size_of::<NvdmPayloadCot>() == 860);
    assert!(offset_of!(NvdmPayloadCot, version) == 0);
    assert!(offset_of!(NvdmPayloadCot, size) == 2);
    assert!(offset_of!(NvdmPayloadCot, gspFmcSysmemOffset) == 4);
    assert!(offset_of!(NvdmPayloadCot, frtsSysmemOffset) == 12);
    assert!(offset_of!(NvdmPayloadCot, frtsVidmemOffset) == 24);
    assert!(offset_of!(NvdmPayloadCot, hash384) == 36);
    assert!(offset_of!(NvdmPayloadCot, publicKey) == 84);
    assert!(offset_of!(NvdmPayloadCot, signature) == 468);
    assert!(offset_of!(NvdmPayloadCot, gspBootArgsSysmemOffset) == 852);

    assert!(size_of::<GspFmcBootParams>() == 88);
    assert!(offset_of!(GspFmcBootParams, initParams) == 0);
    assert!(offset_of!(GspFmcBootParams, bootGspRmParams) == 8);
    assert!(offset_of!(GspFmcBootParams, gspRmParams) == 40);
    assert!(offset_of!(GspFmcBootParams, gspSpdmParams) == 56);
    assert!(offset_of!(GspFmcBootParams, gspRmMemParams) == 80);

    assert!(size_of::<LibosMemoryRegionInitArgument>() == 32);
    assert!(offset_of!(LibosMemoryRegionInitArgument, id8) == 0);
    assert!(offset_of!(LibosMemoryRegionInitArgument, pa) == 8);
    assert!(offset_of!(LibosMemoryRegionInitArgument, size) == 16);
    assert!(offset_of!(LibosMemoryRegionInitArgument, kind) == 24);
    assert!(offset_of!(LibosMemoryRegionInitArgument, loc) == 25);

    assert!(size_of::<MessageQueueInitArguments>() == 64);
    assert!(offset_of!(MessageQueueInitArguments, sharedMemPhysAddr) == 0);
    assert!(offset_of!(MessageQueueInitArguments, pageTableEntryCount) == 8);
    assert!(offset_of!(MessageQueueInitArguments, cmdQueueOffset) == 16);
    assert!(offset_of!(MessageQueueInitArguments, statQueueOffset) == 24);
    assert!(offset_of!(MessageQueueInitArguments, queueHeaderAlign) == 56);
    assert!(offset_of!(MessageQueueInitArguments, queueElementAlign) == 60);

    assert!(size_of::<GspArgumentsCached>() == 136);
    assert!(offset_of!(GspArgumentsCached, srInitArguments) == 64);
    assert!(offset_of!(GspArgumentsCached, gpuInstance) == 76);
    assert!(offset_of!(GspArgumentsCached, bDmemStack) == 80);
    assert!(offset_of!(GspArgumentsCached, profilerArgs) == 88);
    assert!(offset_of!(GspArgumentsCached, sysmemHeapArgs) == 104);
    assert!(offset_of!(GspArgumentsCached, rmStateMonitorBufferArgs) == 120);

    assert!(size_of::<MsgqTxHeader>() == 32);
    assert!(offset_of!(MsgqTxHeader, rxHdrOff) == 24);
    assert!(offset_of!(MsgqTxHeader, entryOff) == 28);
    assert!(size_of::<MsgqRxHeader>() == 4);

    assert!(size_of::<RpcMessageHeaderV03_00>() == 32);
    assert!(offset_of!(RpcMessageHeaderV03_00, length) == 8);
    assert!(offset_of!(RpcMessageHeaderV03_00, function) == 12);
    assert!(offset_of!(RpcMessageHeaderV03_00, rpc_result) == 16);
    assert!(offset_of!(RpcMessageHeaderV03_00, sequence) == 24);
    assert!(offset_of!(RpcMessageHeaderV03_00, u_spare_or_gfid) == 28);

    assert!(size_of::<GspMsgQueueElement>() == 80);
    assert!(offset_of!(GspMsgQueueElement, checkSum) == 32);
    assert!(offset_of!(GspMsgQueueElement, seqNum) == 36);
    assert!(offset_of!(GspMsgQueueElement, elemCount) == 40);
    assert!(offset_of!(GspMsgQueueElement, rpc) == 48);

    assert!(size_of::<RmRiscvUcodeDesc>() == 92);
    assert!(offset_of!(RmRiscvUcodeDesc, version) == 0);
    assert!(offset_of!(RmRiscvUcodeDesc, appVersion) == 28);
    assert!(offset_of!(RmRiscvUcodeDesc, manifestOffset) == 32);
    assert!(offset_of!(RmRiscvUcodeDesc, monitorDataOffset) == 40);
    assert!(offset_of!(RmRiscvUcodeDesc, monitorCodeOffset) == 48);

    assert!(size_of::<PackedRegistryEntry>() == 16);
    assert!(offset_of!(PackedRegistryEntry, data) == 8);
    assert!(size_of::<PackedRegistryTable>() == 8);
};
"#;
