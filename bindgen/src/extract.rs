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

/// Parse a `#define NAME MW(hi:lo)` bitfield macro from `clcec0qmd.h`.
fn parse_qmd_mw_macro(root: &Path, header_rel: &str, c_symbol: &str) -> Result<(u32, u32), String> {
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
        if let Some(first) = rest.chars().next() {
            if !first.is_whitespace() && first != '(' {
                continue;
            }
        }
        if let Some(mw_idx) = rest.find("MW(") {
            let inside = &rest[mw_idx + 3..];
            if let Some(end_idx) = inside.find(')') {
                let range_str = &inside[..end_idx];
                if let Some((hi_s, lo_s)) = range_str.split_once(':') {
                    let hi = parse_c_int(hi_s)? as u32;
                    let lo = parse_c_int(lo_s)? as u32;
                    return Ok((hi, lo));
                }
            }
        }
    }
    Err(format!(
        "QMD MW macro '{c_symbol}' not found or unparseable in {header_rel}"
    ))
}

/// Parse a `#define NAME <hex_or_dec_or_range>` or `#define NAME(i) (BASE+(i)*STRIDE)`
/// from a header file.
fn parse_header_macro(root: &Path, header_rel: &str, c_symbol: &str) -> Result<u64, String> {
    let path = root.join(header_rel);
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        let Some(after_define) = line.strip_prefix("#define") else {
            continue;
        };
        let after_ws = after_define.trim_start();
        if !after_ws.starts_with(c_symbol) {
            continue;
        }
        let rest = &after_ws[c_symbol.len()..];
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
        // If this is a BIT(n) macro
        if let Some(bit_arg) = clean.strip_prefix("BIT(").and_then(|s| s.strip_suffix(')')) {
            if let Ok(n) = parse_c_int(bit_arg) {
                return Ok(1u64 << n);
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
        // PTIMER & Usermode Doorbell (Stage B hot path & calibrated latency timing)
        ("NV_PTIMER_TIME_0", "src/common/inc/swref/published/volta/gv100/dev_timer.h", "NV_PTIMER_TIME_0", "u32"),
        ("NV_PTIMER_TIME_1", "src/common/inc/swref/published/volta/gv100/dev_timer.h", "NV_PTIMER_TIME_1", "u32"),
        ("NV_VIRTUAL_FUNCTION_BASE", "src/common/inc/swref/published/blackwell/gb100/dev_vm.h", "NV_VIRTUAL_FUNCTION", "u32"),
        ("NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET", "src/common/inc/swref/published/blackwell/gb100/dev_vm.h", "NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET", "u32"),
        ("NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB", "src/common/inc/swref/published/blackwell/gb100/dev_vm.h", "NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB", "u32"),
        ("NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPPER_PDB", "src/common/inc/swref/published/blackwell/gb100/dev_vm.h", "NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPPER_PDB", "u32"),
        ("NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE", "src/common/inc/swref/published/blackwell/gb100/dev_vm.h", "NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE", "u32"),
        ("NV_VIRTUAL_FUNCTION_DOORBELL", "src/common/inc/swref/published/blackwell/gb202/dev_vm.h", "NV_VIRTUAL_FUNCTION_DOORBELL", "u32"),
        // Blackwell GB202 RM Class IDs (g_allclasses.h)
        ("NV01_ROOT_CLIENT", "src/nvidia/generated/g_allclasses.h", "NV01_ROOT_CLIENT", "u32"),
        ("NV01_DEVICE_0", "src/nvidia/generated/g_allclasses.h", "NV01_DEVICE_0", "u32"),
        ("NV20_SUBDEVICE_0", "src/nvidia/generated/g_allclasses.h", "NV20_SUBDEVICE_0", "u32"),
        ("FERMI_VASPACE_A", "src/nvidia/generated/g_allclasses.h", "FERMI_VASPACE_A", "u32"),
        ("NV01_MEMORY_LOCAL_USER", "src/nvidia/generated/g_allclasses.h", "NV01_MEMORY_LOCAL_USER", "u32"),
        ("NV01_MEMORY_SYSTEM", "src/nvidia/generated/g_allclasses.h", "NV01_MEMORY_SYSTEM", "u32"),
        ("BLACKWELL_USERMODE_A", "src/nvidia/generated/g_allclasses.h", "BLACKWELL_USERMODE_A", "u32"),
        ("KEPLER_CHANNEL_GROUP_A", "src/nvidia/generated/g_allclasses.h", "KEPLER_CHANNEL_GROUP_A", "u32"),
        ("BLACKWELL_CHANNEL_GPFIFO_B", "src/nvidia/generated/g_allclasses.h", "BLACKWELL_CHANNEL_GPFIFO_B", "u32"),
        ("BLACKWELL_DMA_COPY_B", "src/nvidia/generated/g_allclasses.h", "BLACKWELL_DMA_COPY_B", "u32"),
        ("BLACKWELL_COMPUTE_B", "src/nvidia/generated/g_allclasses.h", "BLACKWELL_COMPUTE_B", "u32"),
        // RM Control Command IDs
        ("NV906F_CTRL_GET_CLASS_ENGINEID", "src/common/sdk/nvidia/inc/ctrl/ctrl906f.h", "NV906F_CTRL_GET_CLASS_ENGINEID", "u32"),
        ("NVA06C_CTRL_CMD_GPFIFO_SCHEDULE", "src/common/sdk/nvidia/inc/ctrl/ctrla06c.h", "NVA06C_CTRL_CMD_GPFIFO_SCHEDULE", "u32"),
        ("NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN", "src/common/sdk/nvidia/inc/ctrl/ctrlc36f.h", "NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN", "u32"),
        ("NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080ce.h", "NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE", "u32"),
        ("NV2080_CTRL_CMD_GPU_PROMOTE_CTX", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_CMD_GPU_PROMOTE_CTX", "u32"),
        ("NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gr.h", "NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO", "u32"),
        ("NV2080_CTRL_GR_MAX_CTX_BUFFER_COUNT", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gr.h", "NV2080_CTRL_GR_MAX_CTX_BUFFER_COUNT", "usize"),
        ("NV2080_CTRL_CMD_DMA_INVALIDATE_TLB", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080dma.h", "NV2080_CTRL_CMD_DMA_INVALIDATE_TLB", "u32"),
        ("NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080internal.h", "NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO", "u32"),
        // Engine Types & Context Buffer IDs
        ("NV2080_ENGINE_TYPE_GRAPHICS", "src/common/sdk/nvidia/inc/class/cl2080_notification.h", "NV2080_ENGINE_TYPE_GRAPHICS", "u32"),
        ("NV2080_ENGINE_TYPE_COPY0", "src/common/sdk/nvidia/inc/class/cl2080_notification.h", "NV2080_ENGINE_TYPE_COPY0", "u32"),
        ("NV2080_ENGINE_TYPE_COPY1", "src/common/sdk/nvidia/inc/class/cl2080_notification.h", "NV2080_ENGINE_TYPE_COPY1", "u32"),
        ("NV2080_ENGINE_TYPE_COPY2", "src/common/sdk/nvidia/inc/class/cl2080_notification.h", "NV2080_ENGINE_TYPE_COPY2", "u32"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_MAIN", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_MAIN", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PM", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PM", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PATCH", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PATCH", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_FECS_EVENT", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_FECS_EVENT", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_PRIV_ACCESS_MAP", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_UNRESTRICTED_PRIV_ACCESS_MAP", "u16"),
        ("NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES", "usize"),
        ("NV2080_CTRL_GPU_INITIALIZE_CTX_APERTURE_VIDMEM", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_INITIALIZE_CTX_APERTURE_VIDMEM", "u32"),
        ("NV2080_CTRL_GPU_INITIALIZE_CTX_APERTURE_COH_SYS", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080gpu.h", "NV2080_CTRL_GPU_INITIALIZE_CTX_APERTURE_COH_SYS", "u32"),
        ("NV2080_CTRL_INTERNAL_GR_MAX_ENGINES", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080internal.h", "NV2080_CTRL_INTERNAL_GR_MAX_ENGINES", "usize"),
        ("NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_COUNT", "src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080internal.h", "NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_COUNT", "usize"),
        ("NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080fifo.h", "NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS", "usize"),
        ("NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS_PM", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080fifo.h", "NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_PM", "usize"),
        ("NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS_PATCH", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080fifo.h", "NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_PATCH", "usize"),
        ("NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS_FECS_EVENT", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080fifo.h", "NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_FECS_EVENT", "usize"),
        ("NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS_PRIV_ACCESS_MAP", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080fifo.h", "NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_PRIV_ACCESS_MAP", "usize"),
        // Memory & VASpace flags
        ("ADDR_SYSMEM", "src/nvidia/generated/g_mem_desc_nvoc.h", "ADDR_SYSMEM", "u32"),
        ("ADDR_FBMEM", "src/nvidia/generated/g_mem_desc_nvoc.h", "ADDR_FBMEM", "u32"),
        ("NV_MEMORY_CACHED", "src/nvidia/inc/kernel/os/nv_memory_type.h", "NV_MEMORY_CACHED", "u32"),
        ("NV_MEMORY_UNCACHED", "src/nvidia/inc/kernel/os/nv_memory_type.h", "NV_MEMORY_UNCACHED", "u32"),
        ("NV_VASPACE_ALLOCATION_INDEX_GPU_NEW", "src/common/sdk/nvidia/inc/nvos.h", "NV_VASPACE_ALLOCATION_INDEX_GPU_NEW", "u32"),
        ("NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED", "src/common/sdk/nvidia/inc/nvos.h", "NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED", "u32"),
        ("NV_PROC_NAME_MAX_LENGTH", "src/common/sdk/nvidia/inc/nvlimits.h", "NV_PROC_NAME_MAX_LENGTH", "usize"),
        ("NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_VIDMEM", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080dma.h", "NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_VIDMEM", "u32"),
        ("NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_SYSMEM_COH", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080dma.h", "NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_SYSMEM_COH", "u32"),
        ("NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS_TRUE", "src/common/sdk/nvidia/inc/ctrl/ctrl0080/ctrl0080dma.h", "NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS_TRUE", "u32"),
        ("NVOS32_TYPE_IMAGE", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_TYPE_IMAGE", "u32"),
        ("NVOS32_ATTR_PAGE_SIZE_4KB", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ATTR_PAGE_SIZE_4KB", "u32"),
        ("NVOS32_ATTR_LOCATION_VIDMEM", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ATTR_LOCATION_VIDMEM", "u32"),
        ("NVOS32_ATTR_PHYSICALITY_CONTIGUOUS", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ATTR_PHYSICALITY_CONTIGUOUS", "u32"),
        ("NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE", "u32"),
        ("NVOS32_ALLOC_FLAGS_NO_SCANOUT", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ALLOC_FLAGS_NO_SCANOUT", "u32"),
        ("NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM", "src/common/sdk/nvidia/inc/nvos.h", "NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM", "u32"),
        // GMMU V3 57-bit 5-level Page Table constants (gh100/dev_mmu.h used by GB202)
        ("NV_MMU_VER3_PDE_APERTURE_VIDEO_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PDE_APERTURE_VIDEO_MEMORY", "u64"),
        ("NV_MMU_VER3_PDE_APERTURE_SYSTEM_COHERENT_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PDE_APERTURE_SYSTEM_COHERENT_MEMORY", "u64"),
        ("NV_MMU_VER3_PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED", "u64"),
        ("NV_MMU_VER3_PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED", "u64"),
        ("NV_MMU_VER3_DUAL_PDE_IS_PTE_TRUE", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_DUAL_PDE_IS_PTE_TRUE", "u64"),
        ("NV_MMU_VER3_DUAL_PDE_APERTURE_SMALL_SYSTEM_COHERENT_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_DUAL_PDE_APERTURE_SMALL_SYSTEM_COHERENT_MEMORY", "u64"),
        ("NV_MMU_VER3_DUAL_PDE_PCF_SMALL_VALID_CACHED_ATS_NOT_ALLOWED", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_DUAL_PDE_PCF_SMALL_VALID_CACHED_ATS_NOT_ALLOWED", "u64"),
        ("NV_MMU_VER3_DUAL_PDE_PCF_SMALL_VALID_UNCACHED_ATS_NOT_ALLOWED", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_DUAL_PDE_PCF_SMALL_VALID_UNCACHED_ATS_NOT_ALLOWED", "u64"),
        ("NV_MMU_VER3_PTE_VALID_TRUE", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_VALID_TRUE", "u64"),
        ("NV_MMU_VER3_PTE_APERTURE_VIDEO_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_APERTURE_VIDEO_MEMORY", "u64"),
        ("NV_MMU_VER3_PTE_APERTURE_SYSTEM_COHERENT_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_APERTURE_SYSTEM_COHERENT_MEMORY", "u64"),
        ("NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD", "u64"),
        ("NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD", "u64"),
        ("NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_CACHED_ACD", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_CACHED_ACD", "u64"),
        ("NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_UNCACHED_ACD", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_UNCACHED_ACD", "u64"),
        ("NV_MMU_PTE_KIND_PITCH", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_PTE_KIND_PITCH", "u64"),
        ("NV_MMU_PTE_KIND_GENERIC_MEMORY", "src/common/inc/swref/published/hopper/gh100/dev_mmu.h", "NV_MMU_PTE_KIND_GENERIC_MEMORY", "u64"),
        // GPFIFO Channel methods (clca6f.h)
        ("NVCA6F_SET_OBJECT", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SET_OBJECT", "u32"),
        ("NVCA6F_SEM_ADDR_LO", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_ADDR_LO", "u32"),
        ("NVCA6F_SEM_ADDR_HI", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_ADDR_HI", "u32"),
        ("NVCA6F_SEM_PAYLOAD_LO", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_PAYLOAD_LO", "u32"),
        ("NVCA6F_SEM_PAYLOAD_HI", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_PAYLOAD_HI", "u32"),
        ("NVCA6F_SEM_EXECUTE", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_EXECUTE", "u32"),
        ("NVCA6F_SEM_EXECUTE_OPERATION_RELEASE", "src/common/sdk/nvidia/inc/class/clca6f.h", "NVCA6F_SEM_EXECUTE_OPERATION_RELEASE", "u32"),
    ];

    let mut parsed = Vec::with_capacity(macro_specs.len() + 64);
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

    // Official NVIDIA open-gpu-doc Blackwell class & QMDV05_00 headers
    let open_gpu_doc = open_gpu_src
        .parent()
        .ok_or_else(|| "cannot resolve parent of open_gpu_src".to_string())?
        .join("open-gpu-doc");
    if !open_gpu_doc.is_dir() {
        return Err(format!(
            "missing required Blackwell class/QMD header cache {}",
            open_gpu_doc.display()
        ));
    }

    let doc_macro_specs: &[(&str, &str, &str, &str)] = &[
        // Copy Engine BLACKWELL_DMA_COPY_B (clcab5.h)
        ("NVCAB5_NOP", "clcab5.h", "NVCAB5_NOP", "u32"),
        ("NVCAB5_SET_SEMAPHORE_A", "clcab5.h", "NVCAB5_SET_SEMAPHORE_A", "u32"),
        ("NVCAB5_SET_SEMAPHORE_B", "clcab5.h", "NVCAB5_SET_SEMAPHORE_B", "u32"),
        ("NVCAB5_SET_SEMAPHORE_PAYLOAD", "clcab5.h", "NVCAB5_SET_SEMAPHORE_PAYLOAD", "u32"),
        ("NVCAB5_SET_SEMAPHORE_PAYLOAD_UPPER", "clcab5.h", "NVCAB5_SET_SEMAPHORE_PAYLOAD_UPPER", "u32"),
        ("NVCAB5_LAUNCH_DMA", "clcab5.h", "NVCAB5_LAUNCH_DMA", "u32"),
        ("NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED", "clcab5.h", "NVCAB5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED", "u32"),
        ("NVCAB5_LAUNCH_DMA_FLUSH_ENABLE_TRUE", "clcab5.h", "NVCAB5_LAUNCH_DMA_FLUSH_ENABLE_TRUE", "u32"),
        ("NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE", "clcab5.h", "NVCAB5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE", "u32"),
        ("NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH", "clcab5.h", "NVCAB5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH", "u32"),
        ("NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH", "clcab5.h", "NVCAB5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH", "u32"),
        ("NVCAB5_OFFSET_IN_UPPER", "clcab5.h", "NVCAB5_OFFSET_IN_UPPER", "u32"),
        ("NVCAB5_OFFSET_IN_LOWER", "clcab5.h", "NVCAB5_OFFSET_IN_LOWER", "u32"),
        ("NVCAB5_OFFSET_OUT_UPPER", "clcab5.h", "NVCAB5_OFFSET_OUT_UPPER", "u32"),
        ("NVCAB5_OFFSET_OUT_LOWER", "clcab5.h", "NVCAB5_OFFSET_OUT_LOWER", "u32"),
        ("NVCAB5_PITCH_IN", "clcab5.h", "NVCAB5_PITCH_IN", "u32"),
        ("NVCAB5_PITCH_OUT", "clcab5.h", "NVCAB5_PITCH_OUT", "u32"),
        ("NVCAB5_LINE_LENGTH_IN", "clcab5.h", "NVCAB5_LINE_LENGTH_IN", "u32"),
        ("NVCAB5_LINE_COUNT", "clcab5.h", "NVCAB5_LINE_COUNT", "u32"),
        // Compute BLACKWELL_COMPUTE_B (clcec0.h)
        ("NVCEC0_SET_OBJECT", "clcec0.h", "NVCEC0_SET_OBJECT", "u32"),
        ("NVCEC0_WAIT_FOR_IDLE", "clcec0.h", "NVCEC0_WAIT_FOR_IDLE", "u32"),
        ("NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_A", "clcec0.h", "NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_A", "u32"),
        ("NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_B", "clcec0.h", "NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_B", "u32"),
        ("NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_C", "clcec0.h", "NVCEC0_SET_VALID_SPAN_OVERFLOW_AREA_C", "u32"),
        ("NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A", "clcec0.h", "NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_A", "u32"),
        ("NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_B", "clcec0.h", "NVCEC0_SET_SHADER_SHARED_MEMORY_WINDOW_B", "u32"),
        ("NVCEC0_SET_CWD_SLOT_COUNT", "clcec0.h", "NVCEC0_SET_CWD_SLOT_COUNT", "u32"),
        ("NVCEC0_SEND_PCAS_A", "clcec0.h", "NVCEC0_SEND_PCAS_A", "u32"),
        ("NVCEC0_SEND_PCAS_B", "clcec0.h", "NVCEC0_SEND_PCAS_B", "u32"),
        ("NVCEC0_SEND_SIGNALING_PCAS_B", "clcec0.h", "NVCEC0_SEND_SIGNALING_PCAS_B", "u32"),
        ("NVCEC0_SEND_SIGNALING_PCAS2_B", "clcec0.h", "NVCEC0_SEND_SIGNALING_PCAS2_B", "u32"),
        ("NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE", "clcec0.h", "NVCEC0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C", "u32"),
        ("NVCEC0_SET_SPA_VERSION", "clcec0.h", "NVCEC0_SET_SPA_VERSION", "u32"),
        ("NVCEC0_SET_INLINE_QMD_ADDRESS_A", "clcec0.h", "NVCEC0_SET_INLINE_QMD_ADDRESS_A", "u32"),
        ("NVCEC0_SET_INLINE_QMD_ADDRESS_B", "clcec0.h", "NVCEC0_SET_INLINE_QMD_ADDRESS_B", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_A", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_A", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_B", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_B", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_A", "u32"),
        ("NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_B", "clcec0.h", "NVCEC0_SET_SHADER_LOCAL_MEMORY_WINDOW_B", "u32"),
        ("NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI", "clcec0.h", "NVCEC0_INVALIDATE_SHADER_CACHES_NO_WFI", "u32"),
        ("NVCEC0_SET_REPORT_SEMAPHORE_A", "clcec0.h", "NVCEC0_SET_REPORT_SEMAPHORE_A", "u32"),
        ("NVCEC0_SET_REPORT_SEMAPHORE_B", "clcec0.h", "NVCEC0_SET_REPORT_SEMAPHORE_B", "u32"),
        ("NVCEC0_SET_REPORT_SEMAPHORE_C", "clcec0.h", "NVCEC0_SET_REPORT_SEMAPHORE_C", "u32"),
        ("NVCEC0_SET_REPORT_SEMAPHORE_D", "clcec0.h", "NVCEC0_SET_REPORT_SEMAPHORE_D", "u32"),
        // QMDV05_00 enum values (clcec0qmd.h)
        ("NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA", "clcec0qmd.h", "NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA", "u32"),
        ("NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD", "clcec0qmd.h", "NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD", "u32"),
        ("NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR", "clcec0qmd.h", "NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR", "u32"),
        ("NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT_NO_CHECK", "clcec0qmd.h", "NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT_NO_CHECK", "u32"),
        ("NVCEC0_QMDV05_00_SAMPLER_INDEX_INDEPENDENTLY", "clcec0qmd.h", "NVCEC0_QMDV05_00_SAMPLER_INDEX_INDEPENDENTLY", "u32"),
    ];

    for &(rust_name, header_rel, c_symbol, rust_type) in doc_macro_specs {
        let value = parse_header_macro(&open_gpu_doc, header_rel, c_symbol)?;
        parsed.push(ParsedConst {
            rust_name,
            header_rel,
            c_symbol,
            value,
            rust_type,
        });
    }

    // QMDV05_00 bitfield ranges parsed directly from `clcec0qmd.h` MW(hi:lo)
    let qmd_mw_specs: &[(&str, &str)] = &[
        ("QMDV05_QMD_TYPE", "NVCEC0_QMDV05_00_QMD_TYPE"),
        ("QMDV05_SASS_VERSION", "NVCEC0_QMDV05_00_SASS_VERSION"),
        ("QMDV05_API_VISIBLE_CALL_LIMIT", "NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT"),
        ("QMDV05_SAMPLER_INDEX", "NVCEC0_QMDV05_00_SAMPLER_INDEX"),
        ("QMDV05_QMD_MINOR_VERSION", "NVCEC0_QMDV05_00_QMD_MINOR_VERSION"),
        ("QMDV05_QMD_MAJOR_VERSION", "NVCEC0_QMDV05_00_QMD_MAJOR_VERSION"),
        ("QMDV05_INVALIDATE_SHADER_DATA_CACHE", "NVCEC0_QMDV05_00_INVALIDATE_SHADER_DATA_CACHE"),
        ("QMDV05_INVALIDATE_INSTRUCTION_CACHE", "NVCEC0_QMDV05_00_INVALIDATE_INSTRUCTION_CACHE"),
        ("QMDV05_INVALIDATE_SHADER_CONSTANT_CACHE", "NVCEC0_QMDV05_00_INVALIDATE_SHADER_CONSTANT_CACHE"),
        ("QMDV05_RELEASE_SEMAPHORE0_ADDR_LOWER", "NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_LOWER"),
        ("QMDV05_RELEASE_SEMAPHORE0_ADDR_UPPER", "NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_ADDR_UPPER"),
        ("QMDV05_RELEASE_SEMAPHORE0_PAYLOAD_LOWER", "NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_LOWER"),
        ("QMDV05_RELEASE_SEMAPHORE0_PAYLOAD_UPPER", "NVCEC0_QMDV05_00_RELEASE_SEMAPHORE0_PAYLOAD_UPPER"),
        ("QMDV05_PROGRAM_ADDRESS_LOWER_SHIFTED4", "NVCEC0_QMDV05_00_PROGRAM_ADDRESS_LOWER_SHIFTED4"),
        ("QMDV05_PROGRAM_ADDRESS_UPPER_SHIFTED4", "NVCEC0_QMDV05_00_PROGRAM_ADDRESS_UPPER_SHIFTED4"),
        ("QMDV05_CTA_THREAD_DIMENSION0", "NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION0"),
        ("QMDV05_CTA_THREAD_DIMENSION1", "NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION1"),
        ("QMDV05_CTA_THREAD_DIMENSION2", "NVCEC0_QMDV05_00_CTA_THREAD_DIMENSION2"),
        ("QMDV05_REGISTER_COUNT", "NVCEC0_QMDV05_00_REGISTER_COUNT"),
        ("QMDV05_BARRIER_COUNT", "NVCEC0_QMDV05_00_BARRIER_COUNT"),
        ("QMDV05_SHARED_MEMORY_SIZE_SHIFTED7", "NVCEC0_QMDV05_00_SHARED_MEMORY_SIZE_SHIFTED7"),
        ("QMDV05_MIN_SM_CONFIG_SHARED_MEM_SIZE", "NVCEC0_QMDV05_00_MIN_SM_CONFIG_SHARED_MEM_SIZE"),
        ("QMDV05_MAX_SM_CONFIG_SHARED_MEM_SIZE", "NVCEC0_QMDV05_00_MAX_SM_CONFIG_SHARED_MEM_SIZE"),
        ("QMDV05_TARGET_SM_CONFIG_SHARED_MEM_SIZE", "NVCEC0_QMDV05_00_TARGET_SM_CONFIG_SHARED_MEM_SIZE"),
        ("QMDV05_GRID_WIDTH", "NVCEC0_QMDV05_00_GRID_WIDTH"),
        ("QMDV05_GRID_HEIGHT", "NVCEC0_QMDV05_00_GRID_HEIGHT"),
        ("QMDV05_GRID_DEPTH", "NVCEC0_QMDV05_00_GRID_DEPTH"),
    ];
    let mut parsed_qmd_mw: Vec<(&'static str, &'static str, u32, u32)> = Vec::new();
    for &(rust_name, c_symbol) in qmd_mw_specs {
        let (hi, lo) = parse_qmd_mw_macro(&open_gpu_doc, "clcec0qmd.h", c_symbol)?;
        parsed_qmd_mw.push((rust_name, c_symbol, hi, lo));
    }

    let rpc_enums: &[(&str, &str)] = &[
        ("NV_VGPU_MSG_FUNCTION_ALLOC_MEMORY", "ALLOC_MEMORY"),
        ("NV_VGPU_MSG_FUNCTION_ALLOC_CHANNEL_DMA", "ALLOC_CHANNEL_DMA"),
        ("NV_VGPU_MSG_FUNCTION_FREE", "FREE"),
        ("NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY", "SET_PAGE_DIRECTORY"),
        ("NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL", "GSP_RM_CONTROL"),
        ("NV_VGPU_MSG_FUNCTION_UNSET_PAGE_DIRECTORY", "UNSET_PAGE_DIRECTORY"),
        ("NV_VGPU_MSG_FUNCTION_CTRL_RESET_CHANNEL", "CTRL_RESET_CHANNEL"),
        ("NV_VGPU_MSG_FUNCTION_CTRL_RESET_ISOLATED_CHANNEL", "CTRL_RESET_ISOLATED_CHANNEL"),
        ("NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC", "GSP_RM_ALLOC"),
        ("NV_VGPU_MSG_FUNCTION_CTRL_GPU_PROMOTE_CTX", "CTRL_GPU_PROMOTE_CTX"),
        ("NV_VGPU_MSG_FUNCTION_CTRL_STOP_CHANNEL", "CTRL_STOP_CHANNEL"),
        ("NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO", "GET_GSP_STATIC_INFO"),
        ("NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO", "GSP_SET_SYSTEM_INFO"),
        ("NV_VGPU_MSG_FUNCTION_SET_REGISTRY", "SET_REGISTRY"),
        ("NV_VGPU_MSG_FUNCTION_INVALIDATE_TLB", "INVALIDATE_TLB"),
        ("NV_VGPU_MSG_EVENT_RC_TRIGGERED", "RC_TRIGGERED"),
        ("NV_VGPU_MSG_EVENT_OS_ERROR_LOG", "OS_ERROR_LOG"),
        ("NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED", "MMU_FAULT_QUEUED"),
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

    let mut out = String::with_capacity(64 * 1024);
    let _ = writeln!(
        out,
        "//! AUTO-GENERATED by `crucible-bindgen extract` from NVIDIA `open-gpu-kernel-modules` `{PINNED_DRIVER_VERSION}` + `open-gpu-doc`."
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

    let _ = writeln!(out);
    let _ = writeln!(out, "// QMDV05_00 MW(hi:lo) bitfield ranges parsed from `clcec0qmd.h`");
    for &(rust_name, c_symbol, hi, lo) in &parsed_qmd_mw {
        let _ = writeln!(out, "/// `{c_symbol}` from `clcec0qmd.h`");
        let _ = writeln!(out, "pub const {rust_name}: (u32, u32) = ({hi}, {lo});");
    }

    out.push_str(STRUCTS_AND_ASSERTS_TEMPLATE);

    if let Some(parent) = out_rs_file.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_rs_file, &out)
        .map_err(|e| format!("failed to write {}: {e}", out_rs_file.display()))?;

    Ok(parsed.len() + parsed_qmd_mw.len())
}

const STRUCTS_AND_ASSERTS_TEMPLATE: &str = r#"
// ---------------------------------------------------------------------------
// Derived Blackwell GB202 register helpers & HAL constants (595.99.02)
// ---------------------------------------------------------------------------

pub const NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO: u32 =
    NV_HUBMMU0_PRI_BASE + NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO_OFF;
pub const NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI: u32 =
    NV_HUBMMU0_PRI_BASE + NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI_OFF;
pub const NV_PF_USERMODE_DOORBELL: u32 =
    NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_DOORBELL;
pub const NV_PF_MMU_INVALIDATE_PDB: u32 =
    NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB;
pub const NV_PF_MMU_INVALIDATE_UPPER_PDB: u32 =
    NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_UPPER_PDB;
pub const NV_PF_MMU_INVALIDATE: u32 =
    NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE;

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

    // Stage B RM / GMMU / Channel / QMD ABI invariants (595.99.02)
    assert!(size_of::<RpcGspRmAllocV03_00>() == 32);
    assert!(offset_of!(RpcGspRmAllocV03_00, hClass) == 12);
    assert!(offset_of!(RpcGspRmAllocV03_00, paramsSize) == 20);
    assert!(offset_of!(RpcGspRmAllocV03_00, flags) == 24);

    assert!(size_of::<RpcGspRmControlV03_00>() == 40);
    assert!(offset_of!(RpcGspRmControlV03_00, cmd) == 8);
    assert!(offset_of!(RpcGspRmControlV03_00, status) == 12);
    assert!(offset_of!(RpcGspRmControlV03_00, paramsSize) == 16);
    assert!(offset_of!(RpcGspRmControlV03_00, reserved0) == 32);

    assert!(size_of::<RpcFreeV03_00>() == 16);
    assert!(size_of::<NvMemoryDescParams>() == 24);
    assert!(offset_of!(NvMemoryDescParams, size) == 8);
    assert!(offset_of!(NvMemoryDescParams, addressSpace) == 16);
    assert!(offset_of!(NvMemoryDescParams, cacheAttrib) == 20);

    assert!(size_of::<NvChannelAllocParams>() == 368);
    assert!(offset_of!(NvChannelAllocParams, gpFifoOffset) == 8);
    assert!(offset_of!(NvChannelAllocParams, hVASpace) == 28);
    assert!(offset_of!(NvChannelAllocParams, hUserdMemory) == 32);
    assert!(offset_of!(NvChannelAllocParams, userdOffset) == 64);
    assert!(offset_of!(NvChannelAllocParams, engineType) == 128);
    assert!(offset_of!(NvChannelAllocParams, cid) == 132);
    assert!(offset_of!(NvChannelAllocParams, instanceMem) == 144);
    assert!(offset_of!(NvChannelAllocParams, userdMem) == 168);
    assert!(offset_of!(NvChannelAllocParams, ramfcMem) == 192);
    assert!(offset_of!(NvChannelAllocParams, mthdbufMem) == 216);
    assert!(offset_of!(NvChannelAllocParams, hPhysChannelGroup) == 240);
    assert!(offset_of!(NvChannelAllocParams, internalFlags) == 244);
    assert!(offset_of!(NvChannelAllocParams, errorNotifierMem) == 248);

    assert!(size_of::<NvChannelAllocParamsV1F_04>() == 216);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, gpFifoOffset) == 8);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, hVASpace) == 28);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, userdOffset) == 40);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, engineType) == 48);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, instanceMem) == 56);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, ramfcMem) == 80);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, userdMem) == 104);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, mthdbufMem) == 128);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, hPhysChannelGroup) == 152);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, internalFlags) == 160);
    assert!(offset_of!(NvChannelAllocParamsV1F_04, errorNotifierMem) == 168);

    assert!(size_of::<RpcAllocChannelDmaV1F_04>() == 248);
    assert!(offset_of!(RpcAllocChannelDmaV1F_04, hClass) == 12);
    assert!(offset_of!(RpcAllocChannelDmaV1F_04, params) == 24);
    assert!(offset_of!(RpcAllocChannelDmaV1F_04, chid) == 240);

    assert!(size_of::<Nv0080CtrlDmaSetPageDirectoryParams>() == 32);
    assert!(offset_of!(Nv0080CtrlDmaSetPageDirectoryParams, physAddress) == 0);
    assert!(offset_of!(Nv0080CtrlDmaSetPageDirectoryParams, numEntries) == 8);
    assert!(offset_of!(Nv0080CtrlDmaSetPageDirectoryParams, flags) == 12);
    assert!(offset_of!(Nv0080CtrlDmaSetPageDirectoryParams, hVASpace) == 16);

    assert!(size_of::<RpcSetPageDirectoryV1E_05>() == 48);
    assert!(offset_of!(RpcSetPageDirectoryV1E_05, pasid) == 8);
    assert!(offset_of!(RpcSetPageDirectoryV1E_05, params) == 16);

    assert!(size_of::<RpcRcTriggeredV17_02>() == 48);
    assert!(offset_of!(RpcRcTriggeredV17_02, nv2080EngineType) == 0);
    assert!(offset_of!(RpcRcTriggeredV17_02, chid) == 4);
    assert!(offset_of!(RpcRcTriggeredV17_02, exceptType) == 16);
    assert!(offset_of!(RpcRcTriggeredV17_02, partitionAttributionId) == 24);
    assert!(offset_of!(RpcRcTriggeredV17_02, mmuFaultAddrLo) == 28);
    assert!(offset_of!(RpcRcTriggeredV17_02, mmuFaultAddrHi) == 32);
    assert!(offset_of!(RpcRcTriggeredV17_02, mmuFaultType) == 36);
    assert!(offset_of!(RpcRcTriggeredV17_02, rcJournalBufferSize) == 44);

    assert!(size_of::<RpcOsErrorLogV17_00>() == 272);
    assert!(offset_of!(RpcOsErrorLogV17_00, exceptType) == 0);
    assert!(offset_of!(RpcOsErrorLogV17_00, runlistId) == 8);
    assert!(offset_of!(RpcOsErrorLogV17_00, chid) == 12);
    assert!(offset_of!(RpcOsErrorLogV17_00, errString) == 16);

    assert!(size_of::<Nv0000AllocParameters>() == 120);
    assert!(offset_of!(Nv0000AllocParameters, processName) == 8);
    assert!(offset_of!(Nv0000AllocParameters, pOsPidInfo) == 112);

    assert!(size_of::<Nv0080AllocParameters>() == 56);
    assert!(offset_of!(Nv0080AllocParameters, vaSpaceSize) == 24);
    assert!(offset_of!(Nv0080AllocParameters, vaMode) == 48);

    assert!(size_of::<Nv2080AllocParameters>() == 4);
    assert!(size_of::<NvVaspaceAllocationParameters>() == 56);
    assert!(offset_of!(NvVaspaceAllocationParameters, vaSize) == 8);
    assert!(offset_of!(NvVaspaceAllocationParameters, bigPageSize) == 32);
    assert!(offset_of!(NvVaspaceAllocationParameters, vaBase) == 40);
    assert!(offset_of!(NvVaspaceAllocationParameters, pasid) == 48);

    assert!(size_of::<NvChannelGroupAllocationParameters>() == 20);
    assert!(offset_of!(NvChannelGroupAllocationParameters, hVASpace) == 8);
    assert!(offset_of!(NvChannelGroupAllocationParameters, engineType) == 12);

    assert!(size_of::<NvMemoryAllocationParams>() == 128);
    assert!(offset_of!(NvMemoryAllocationParams, rangeLo) == 48);
    assert!(offset_of!(NvMemoryAllocationParams, size) == 64);
    assert!(offset_of!(NvMemoryAllocationParams, offset) == 80);
    assert!(offset_of!(NvMemoryAllocationParams, hVASpace) == 108);
    assert!(offset_of!(NvMemoryAllocationParams, numaNode) == 120);

    assert!(size_of::<NvB0B5AllocationParameters>() == 8);
    assert!(size_of::<NvGrAllocationParameters>() == 16);
    assert!(size_of::<NvA06cCtrlGpfifoScheduleParams>() == 3);
    assert!(size_of::<NvC36fCtrlGpfifoGetWorkSubmitTokenParams>() == 4);
    assert!(size_of::<Nv2080CtrlCeGetFaultMethodBufferSizeParams>() == 4);

    assert!(size_of::<Nv2080CtrlGpuPromoteCtxBufferEntry>() == 32);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxBufferEntry, physAttr) == 24);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxBufferEntry, bufferId) == 28);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxBufferEntry, bInitialize) == 30);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxBufferEntry, bNonmapped) == 31);

    assert!(size_of::<Nv2080CtrlGpuPromoteCtxParams>() == 560);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxParams, virtAddress) == 24);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxParams, entryCount) == 40);
    assert!(offset_of!(Nv2080CtrlGpuPromoteCtxParams, promoteEntry) == 48);

    assert!(size_of::<Nv2080CtrlInternalStaticGrGetContextBuffersInfoParams>() == 1664);
    assert!(size_of::<Nvca6fControl>() == 512);
    assert!(offset_of!(Nvca6fControl, GPPut) == 140);
    assert!(size_of::<QmdV05_00>() == 384);
};

// ---------------------------------------------------------------------------
// Stage B ABI-pinned #[repr(C)] RM, GPFIFO, GMMU, PromoteCtx, Fault & QMD structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcGspRmAllocV03_00 {
    pub hClient: u32,
    pub hParent: u32,
    pub hObject: u32,
    pub hClass: u32,
    pub status: u32,
    pub paramsSize: u32,
    pub flags: u32,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcGspRmControlV03_00 {
    pub hClient: u32,
    pub hObject: u32,
    pub cmd: u32,
    pub status: u32,
    pub paramsSize: u32,
    pub rmapiRpcFlags: u32,
    pub rmctrlFlags: u32,
    pub rmctrlAccessRight: u32,
    pub reserved0: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nvos00ParametersV03_00 {
    pub hRoot: u32,
    pub hObjectParent: u32,
    pub hObjectOld: u32,
    pub status: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcFreeV03_00 {
    pub params: Nvos00ParametersV03_00,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvMemoryDescParams {
    pub base: u64,
    pub size: u64,
    pub addressSpace: u32,
    pub cacheAttrib: u32,
}

impl NvMemoryDescParams {
    pub const fn zeroed() -> Self {
        Self { base: 0, size: 0, addressSpace: 0, cacheAttrib: 0 }
    }
}

/// GSP-RM (`IS_FW_CLIENT`) channel allocation parameters (`alloc/alloc_channel.h`, `sizeof == 368`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvChannelAllocParams {
    pub hObjectError: u32,
    pub hObjectBuffer: u32,
    pub gpFifoOffset: u64,
    pub gpFifoEntries: u32,
    pub flags: u32,
    pub hContextShare: u32,
    pub hVASpace: u32,
    pub hUserdMemory: [u32; 8],
    pub userdOffset: [u64; 8],
    pub engineType: u32,
    pub cid: u32,
    pub subDeviceId: u32,
    pub hObjectEccError: u32,
    pub instanceMem: NvMemoryDescParams,
    pub userdMem: NvMemoryDescParams,
    pub ramfcMem: NvMemoryDescParams,
    pub mthdbufMem: NvMemoryDescParams,
    pub hPhysChannelGroup: u32,
    pub internalFlags: u32,
    pub errorNotifierMem: NvMemoryDescParams,
    pub eccErrorNotifierMem: NvMemoryDescParams,
    pub ProcessID: u32,
    pub SubProcessID: u32,
    pub encryptIv: [u32; 3],
    pub decryptIv: [u32; 3],
    pub hmacNonce: [u32; 8],
    pub tpcConfigID: u32,
    pub _pad_tail: u32,
}

impl NvChannelAllocParams {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvChannelAllocParamsV1F_04 {
    pub hObjectError: u32,
    pub hObjectBuffer: u32,
    pub gpFifoOffset: u64,
    pub gpFifoEntries: u32,
    pub flags: u32,
    pub hContextShare: u32,
    pub hVASpace: u32,
    pub hUserdMemory: [u32; 1],
    pub _pad0: u32,
    pub userdOffset: [u64; 1],
    pub engineType: u32,
    pub hObjectEccError: u32,
    pub instanceMem: NvMemoryDescParams,
    pub ramfcMem: NvMemoryDescParams,
    pub userdMem: NvMemoryDescParams,
    pub mthdbufMem: NvMemoryDescParams,
    pub hPhysChannelGroup: u32,
    pub subDeviceId: u32,
    pub internalFlags: u32,
    pub _pad1: u32,
    pub errorNotifierMem: NvMemoryDescParams,
    pub eccErrorNotifierMem: NvMemoryDescParams,
}

impl NvChannelAllocParamsV1F_04 {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcAllocChannelDmaV1F_04 {
    pub hClient: u32,
    pub hDevice: u32,
    pub hChannel: u32,
    pub hClass: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub params: NvChannelAllocParamsV1F_04,
    pub chid: u32,
    pub _pad1: u32,
}

impl RpcAllocChannelDmaV1F_04 {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv0080CtrlDmaSetPageDirectoryParams {
    pub physAddress: u64,
    pub numEntries: u32,
    pub flags: u32,
    pub hVASpace: u32,
    pub chId: u32,
    pub subDeviceId: u32,
    pub pasid: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcSetPageDirectoryV1E_05 {
    pub hClient: u32,
    pub hDevice: u32,
    pub pasid: u32,
    pub _pad0: u32,
    pub params: Nv0080CtrlDmaSetPageDirectoryParams,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcRcTriggeredV17_02 {
    pub nv2080EngineType: u32,
    pub chid: u32,
    pub gfid: u32,
    pub exceptLevel: u32,
    pub exceptType: u32,
    pub scope: u32,
    pub partitionAttributionId: u16,
    pub _pad0: u16,
    pub mmuFaultAddrLo: u32,
    pub mmuFaultAddrHi: u32,
    pub mmuFaultType: u32,
    pub bCallbackNeeded: u8,
    pub _pad1: [u8; 3],
    pub rcJournalBufferSize: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RpcOsErrorLogV17_00 {
    pub exceptType: u32,
    pub preemptiveRemovalPreviousXid: u32,
    pub runlistId: u32,
    pub chid: u32,
    pub errString: [u8; 0x100],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv0000AllocParameters {
    pub hClient: u32,
    pub processID: u32,
    pub processName: [u8; NV_PROC_NAME_MAX_LENGTH],
    pub _pad0: u32,
    pub pOsPidInfo: u64,
}

impl Nv0000AllocParameters {
    pub const fn zeroed() -> Self {
        Self {
            hClient: 0,
            processID: 0,
            processName: [0; NV_PROC_NAME_MAX_LENGTH],
            _pad0: 0,
            pOsPidInfo: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv0080AllocParameters {
    pub deviceId: u32,
    pub hClientShare: u32,
    pub hTargetClient: u32,
    pub hTargetDevice: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub vaSpaceSize: u64,
    pub vaStartInternal: u64,
    pub vaLimitInternal: u64,
    pub vaMode: u32,
    pub _pad1: u32,
}

impl Nv0080AllocParameters {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080AllocParameters {
    pub subDeviceId: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvVaspaceAllocationParameters {
    pub index: u32,
    pub flags: u32,
    pub vaSize: u64,
    pub vaStartInternal: u64,
    pub vaLimitInternal: u64,
    pub bigPageSize: u32,
    pub _pad0: u32,
    pub vaBase: u64,
    pub pasid: u32,
    pub _pad1: u32,
}

impl NvVaspaceAllocationParameters {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvChannelGroupAllocationParameters {
    pub hObjectError: u32,
    pub hObjectEccError: u32,
    pub hVASpace: u32,
    pub engineType: u32,
    pub bIsCallingContextVgpuPlugin: u8,
    pub _pad: [u8; 3],
}

impl NvChannelGroupAllocationParameters {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvMemoryAllocationParams {
    pub owner: u32,
    pub r#type: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: i32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub comprCovg: u32,
    pub zcullCovg: u32,
    pub _pad0: u32,
    pub rangeLo: u64,
    pub rangeHi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub ctagOffset: u32,
    pub hVASpace: u32,
    pub internalflags: u32,
    pub tag: u32,
    pub numaNode: i32,
    pub _pad1: u32,
}

impl NvMemoryAllocationParams {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvB0B5AllocationParameters {
    pub version: u32,
    pub engineType: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvGrAllocationParameters {
    pub version: u32,
    pub flags: u32,
    pub size: u32,
    pub caps: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvA06cCtrlGpfifoScheduleParams {
    pub bEnable: u8,
    pub bSkipSubmit: u8,
    pub bSkipEnable: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NvC36fCtrlGpfifoGetWorkSubmitTokenParams {
    pub workSubmitToken: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlCeGetFaultMethodBufferSizeParams {
    pub size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlGpuPromoteCtxBufferEntry {
    pub gpuPhysAddr: u64,
    pub gpuVirtAddr: u64,
    pub size: u64,
    pub physAttr: u32,
    pub bufferId: u16,
    pub bInitialize: u8,
    pub bNonmapped: u8,
}

impl Nv2080CtrlGpuPromoteCtxBufferEntry {
    pub const fn zeroed() -> Self {
        Self {
            gpuPhysAddr: 0,
            gpuVirtAddr: 0,
            size: 0,
            physAttr: 0,
            bufferId: 0,
            bInitialize: 0,
            bNonmapped: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlGpuPromoteCtxParams {
    pub engineType: u32,
    pub hClient: u32,
    pub ChID: u32,
    pub hChanClient: u32,
    pub hObject: u32,
    pub hVirtMemory: u32,
    pub virtAddress: u64,
    pub size: u64,
    pub entryCount: u32,
    pub _pad0: u32,
    pub promoteEntry: [Nv2080CtrlGpuPromoteCtxBufferEntry; NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES],
}

impl Nv2080CtrlGpuPromoteCtxParams {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlInternalEngineContextBufferInfo {
    pub size: u32,
    pub alignment: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlInternalStaticGrContextBuffersInfo {
    pub engine: [Nv2080CtrlInternalEngineContextBufferInfo; NV2080_CTRL_INTERNAL_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_COUNT],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlInternalStaticGrGetContextBuffersInfoParams {
    pub engineContextBuffersInfo: [Nv2080CtrlInternalStaticGrContextBuffersInfo; NV2080_CTRL_INTERNAL_GR_MAX_ENGINES],
}

impl Nv2080CtrlInternalStaticGrGetContextBuffersInfoParams {
    pub const fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlGrCtxBufferInfo {
    pub alignment: u64,
    pub size: u64,
    pub bufferHandle: u64,
    pub pageCount: u64,
    pub physAddr: u64,
    pub bufferType: u32,
    pub aperture: u32,
    pub kind: u32,
    pub pageSize: u32,
    pub bIsContigous: u8,
    pub bGlobalBuffer: u8,
    pub bLocalBuffer: u8,
    pub bDeviceDescendant: u8,
    pub uuid: [u8; 16],
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlGrGetCtxBufferInfoParams {
    pub hUserClient: u32,
    pub hChannel: u32,
    pub bufferCount: u32,
    pub _pad0: u32,
    pub ctxBufferInfo: [Nv2080CtrlGrCtxBufferInfo; NV2080_CTRL_GR_MAX_CTX_BUFFER_COUNT],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv906fCtrlGetClassEngineidParams {
    pub hObject: u32,
    pub classEngineID: u32,
    pub classID: u32,
    pub engineID: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nv2080CtrlDmaInvalidateTlbParams {
    pub hClient: u32,
    pub hDevice: u32,
    pub engine: u32,
    pub hVASpace: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nvca6fControl {
    pub Ignored00: [u32; 0x23],
    pub GPPut: u32,
    pub Ignored01: [u32; 0x5c],
}

/// Blackwell `NVCEC0_QMDV05_00` Queue Meta Data (384 bytes; must be placed at a 256-byte aligned GPU VA).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QmdV05_00 {
    pub words: [u32; 96],
}

impl QmdV05_00 {
    pub const fn zeroed() -> Self {
        Self { words: [0; 96] }
    }

    /// Set bits `hi..=lo` (matching `MW(hi:lo)` in `clcec0qmd.h`) across 32-bit words.
    pub fn set_field(&mut self, range: (u32, u32), val: u32) {
        let (hi, lo) = range;
        debug_assert!(hi >= lo && hi < 96 * 32);
        let word = (lo / 32) as usize;
        let bit = lo % 32;
        let width = hi - lo + 1;
        debug_assert!(bit + width <= 32, "QMDV05_00 field spans 32-bit word boundary");
        let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
        self.words[word] = (self.words[word] & !(mask << bit)) | ((val & mask) << bit);
    }

    /// Set indexed release field `i` (stride 16 bits starting at bit 288).
    pub fn set_release_enable(&mut self, idx: u32, enable: bool) {
        let bit = 288 + idx * 16;
        self.set_field((bit, bit), if enable { 1 } else { 0 });
    }

    pub fn set_release_structure_size(&mut self, idx: u32, size_code: u32) {
        let lo = 289 + idx * 16;
        self.set_field((lo + 1, lo), size_code);
    }

    pub fn set_release_membar_type(&mut self, idx: u32, membar_type: u32) {
        let bit = 291 + idx * 16;
        self.set_field((bit, bit), membar_type);
    }

    /// Set constant buffer slot `idx` (0..=7) in `QMDV05_00`:
    /// addr_lo_shifted6 = MW((1375 + i*64):(1344 + i*64))
    /// addr_hi_shifted6 = MW((1394 + i*64):(1376 + i*64))
    /// size_shifted4    = MW((1407 + i*64):(1395 + i*64))
    /// valid            = MW((1856 + i*4):(1856 + i*4))
    pub fn set_constant_buffer(&mut self, idx: u32, gpu_va: u64, size_bytes: u32) {
        debug_assert!(idx < 8);
        debug_assert!(gpu_va & 0x3F == 0, "QMDV05_00 constant buffer VA must be 64-byte aligned");
        debug_assert!(size_bytes & 0xF == 0, "QMDV05_00 constant buffer size must be 16-byte aligned");
        let shifted_addr = gpu_va >> 6;
        let lo = 1344 + idx * 64;
        self.set_field((lo + 31, lo), shifted_addr as u32);
        self.set_field((lo + 50, lo + 32), (shifted_addr >> 32) as u32);
        self.set_field((lo + 63, lo + 51), size_bytes >> 4);
        let vbit = 1856 + idx * 4;
        self.set_field((vbit, vbit), 1);
        let invbit = 1859 + idx * 4;
        self.set_field((invbit, invbit), 1);
    }
}
"#;
