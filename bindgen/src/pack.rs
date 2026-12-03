//! Packs the pinned `595.99.02` GB202 firmware components into a single
//! 4 KiB-aligned `CRUCIBLE_FW_BUNDLE_V1` image suitable for QEMU `-initrd`.
//!
//! Sources (all verified against the `595.99.02` pin):
//! 1. `/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin` (ELF64):
//!    - `.fwimage` (~72.8 MiB GSP-RM ELF)
//!    - `.fwsignature_gb20x` (4 KiB GB20x signature)
//! 2. `g_bindata_kgspGetBinArchiveGspRmFmcGfwProdSigned_GB202.c`:
//!    - `UCODE_IMAGE`, `UCODE_HASH`, `UCODE_SIG`, `UCODE_PKEY`
//! 3. `g_bindata_kgspGetBinArchiveGspRmBoot_GB202.c`:
//!    - `UCODE_IMAGE_PROD`, `UCODE_DESC_PROD`

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crucible_gb202::bundle::{
    FwBundleHeader, SassKernelDesc, FW_BUNDLE_MAGIC, FW_BUNDLE_VERSION, STAGE_C_KERNEL_COUNT,
    STAGE_C_KERNEL_NAMES,
};

use crate::{sha256, PINNED_GSP_FIRMWARE_BYTES, PINNED_GSP_FIRMWARE_SHA256};

const PTXAS_PATH: &str = "/usr/local/cuda/bin/ptxas";
const SM120_PARAM_CB_OFFSET: u32 = 0x380;

#[derive(Debug, Clone)]
pub struct PackSummary {
    pub out_path: String,
    pub total_bytes: u64,
    pub gsp_fw_elf_len: u64,
    pub gsp_fw_sig_len: u64,
    pub gsp_fmc_img_len: u64,
    pub gsp_fmc_hash_len: u64,
    pub gsp_fmc_sig_len: u64,
    pub gsp_fmc_pkey_len: u64,
    pub gsp_boot_img_len: u64,
    pub gsp_boot_desc_len: u64,
    pub kernel_axpy: SassKernelDesc,
    pub kernel_gemm: SassKernelDesc,
    pub kernel_fault: SassKernelDesc,
    pub stage_c_kernels: [SassKernelDesc; STAGE_C_KERNEL_COUNT],
    pub qwen4_cubin_len: u64,
    pub qwen4_cubin_sha256: Option<String>,
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Extract a named section from a 64-bit little-endian ELF image.
fn extract_elf64_section<'a>(elf: &'a [u8], wanted: &str) -> Result<&'a [u8], String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err("not a 64-bit little-endian ELF".into());
    }
    let e_shoff = read_u64_le(elf, 40) as usize;
    let e_shentsize = read_u16_le(elf, 58) as usize;
    let e_shnum = read_u16_le(elf, 60) as usize;
    let e_shstrndx = read_u16_le(elf, 62) as usize;
    if e_shstrndx >= e_shnum || e_shentsize < 64 {
        return Err("malformed ELF section header table".into());
    }
    let strtab_hdr = e_shoff + e_shstrndx * e_shentsize;
    let strtab_off = read_u64_le(elf, strtab_hdr + 24) as usize;
    let strtab_sz = read_u64_le(elf, strtab_hdr + 32) as usize;
    if strtab_off + strtab_sz > elf.len() {
        return Err("ELF shstrtab out of bounds".into());
    }
    let strtab = &elf[strtab_off..strtab_off + strtab_sz];

    for i in 0..e_shnum {
        let sh = e_shoff + i * e_shentsize;
        if sh + 64 > elf.len() {
            return Err("ELF section header out of bounds".into());
        }
        let sh_name = read_u32_le(elf, sh) as usize;
        let sh_off = read_u64_le(elf, sh + 24) as usize;
        let sh_size = read_u64_le(elf, sh + 32) as usize;
        if sh_name >= strtab.len() {
            continue;
        }
        let nul = strtab[sh_name..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(strtab.len() - sh_name);
        let name = core::str::from_utf8(&strtab[sh_name..sh_name + nul]).unwrap_or("");
        if name == wanted {
            if sh_off + sh_size > elf.len() {
                return Err(format!("ELF section '{wanted}' out of bounds"));
            }
            return Ok(&elf[sh_off..sh_off + sh_size]);
        }
    }
    Err(format!("ELF section '{wanted}' not found"))
}

/// Extract a named bindata array from an NVIDIA generated `g_bindata_*.c` file,
/// respecting the file's own `BINDATA_STORAGE_PVT_DEFN` compression flag.
fn extract_bindata_blob(c_path: &Path, array_name: &str) -> Result<Vec<u8>, String> {
    let txt = fs::read_to_string(c_path)
        .map_err(|e| format!("failed to read {}: {e}", c_path.display()))?;

    // Locate `array_name[] = { ... };`
    let needle = format!("{array_name}[]");
    let start_pos = txt
        .find(&needle)
        .ok_or_else(|| format!("array '{array_name}' not found in {}", c_path.display()))?;
    let brace_open = txt[start_pos..]
        .find('{')
        .ok_or_else(|| format!("missing '{{' for '{array_name}'"))?
        + start_pos
        + 1;
    let brace_close = txt[brace_open..]
        .find('}')
        .ok_or_else(|| format!("missing '}}' for '{array_name}'"))?
        + brace_open;

    let mut raw = Vec::new();
    for tok in txt[brace_open..brace_close].split(|c: char| !c.is_ascii_alphanumeric() && c != 'x' && c != 'X') {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            if !hex.is_empty() {
                let b = u8::from_str_radix(hex, 16)
                    .map_err(|e| format!("bad hex byte '{tok}' in {array_name}: {e}"))?;
                raw.push(b);
            }
        }
    }

    // Find the `BINDATA_STORAGE_PVT_DEFN` block referencing `array_name` to check compression & expected size.
    let mut is_compressed = false;
    let mut expected_uncompressed: Option<usize> = None;
    let mut search_from = brace_close;
    while let Some(rel_idx) = txt[search_from..].find(array_name) {
        let abs_idx = search_from + rel_idx;
        // Walk back to nearest '{' and forward to nearest '}'
        if let (Some(bo), Some(bc)) = (
            txt[..abs_idx].rfind('{'),
            txt[abs_idx..].find('}').map(|x| x + abs_idx),
        ) {
            let block = &txt[bo + 1..bc];
            if block.contains("uncompressed data size") {
                is_compressed = block.contains("NV_TRUE,")
                    && block
                        .lines()
                        .any(|l| l.contains("is pData compressed?") && l.contains("NV_TRUE"));
                if let Some(first_line) = block
                    .lines()
                    .find(|l| l.contains("uncompressed data size"))
                {
                    if let Some(num) = first_line.trim().split(',').next() {
                        expected_uncompressed = num.trim().parse::<usize>().ok();
                    }
                }
                break;
            }
        }
        search_from = abs_idx + array_name.len();
    }

    let out = if is_compressed {
        inflate_raw_deflate(&raw)?
    } else {
        raw
    };

    if let Some(exp) = expected_uncompressed {
        if out.len() != exp {
            return Err(format!(
                "{array_name}: decoded {} bytes, expected {exp}",
                out.len()
            ));
        }
    }

    Ok(out)
}

fn inflate_raw_deflate(compressed: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = Command::new("python3")
        .args([
            "-c",
            "import sys, zlib; sys.stdout.buffer.write(zlib.decompress(sys.stdin.buffer.read(), -15))",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn python3 for raw deflate: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(compressed)
            .map_err(|e| format!("failed to write compressed stream: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("python3 inflate wait failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "raw deflate inflate failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(output.stdout)
}

/// Return the `sh_size` of an optional ELF64 section (including `SHT_NOBITS` like `.nv.shared.<fn>`).
fn find_elf64_section_size(elf: &[u8], wanted: &str) -> Result<Option<u64>, String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err("not a 64-bit little-endian ELF".into());
    }
    let e_shoff = read_u64_le(elf, 40) as usize;
    let e_shentsize = read_u16_le(elf, 58) as usize;
    let e_shnum = read_u16_le(elf, 60) as usize;
    let e_shstrndx = read_u16_le(elf, 62) as usize;
    if e_shstrndx >= e_shnum || e_shentsize < 64 {
        return Err("malformed ELF section header table".into());
    }
    let strtab_hdr = e_shoff + e_shstrndx * e_shentsize;
    let strtab_off = read_u64_le(elf, strtab_hdr + 24) as usize;
    let strtab_sz = read_u64_le(elf, strtab_hdr + 32) as usize;
    if strtab_off + strtab_sz > elf.len() {
        return Err("ELF shstrtab out of bounds".into());
    }
    let strtab = &elf[strtab_off..strtab_off + strtab_sz];

    for i in 0..e_shnum {
        let sh = e_shoff + i * e_shentsize;
        if sh + 64 > elf.len() {
            return Err("ELF section header out of bounds".into());
        }
        let sh_name = read_u32_le(elf, sh) as usize;
        let sh_size = read_u64_le(elf, sh + 32);
        if sh_name >= strtab.len() {
            continue;
        }
        let nul = strtab[sh_name..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(strtab.len() - sh_name);
        let name = core::str::from_utf8(&strtab[sh_name..sh_name + nul]).unwrap_or("");
        if name == wanted {
            return Ok(Some(sh_size));
        }
    }
    Ok(None)
}

struct CompiledSassKernel {
    code: Vec<u8>,
    reg_count: u32,
    barrier_count: u32,
    shared_mem_bytes: u32,
    param_cb_offset: u32,
}

/// Assemble a PTX source file via host `ptxas -arch=sm_120 -O2 -v` and extract
/// the raw `.text.<name>` SASS blobs plus register/barrier/smem metadata for each
/// requested entry function. Optionally persists the compiled `.cubin` to `save_cubin_path`.
fn assemble_sm120_ptx(
    ptx_path: &Path,
    fn_names: &[&str],
    save_cubin_path: Option<&Path>,
) -> Result<Vec<CompiledSassKernel>, String> {
    let tmp_cubin = std::env::temp_dir().join(format!(
        "crucible-sm120-{}-{}.cubin",
        std::process::id(),
        fn_names.first().copied().unwrap_or("k")
    ));
    let out = Command::new(PTXAS_PATH)
        .args(["-arch=sm_120", "-O2", "-v"])
        .arg(ptx_path)
        .arg("-o")
        .arg(&tmp_cubin)
        .output()
        .map_err(|e| format!("failed to run {PTXAS_PATH}: {e}"))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp_cubin);
        return Err(format!(
            "ptxas failed on {}:\n{}",
            ptx_path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let cubin = fs::read(&tmp_cubin)
        .map_err(|e| format!("failed to read compiled cubin {}: {e}", tmp_cubin.display()))?;
    if let Some(save_p) = save_cubin_path {
        if let Some(parent) = save_p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(save_p, &cubin)
            .map_err(|e| format!("failed to save cubin {}: {e}", save_p.display()))?;
    }
    let _ = fs::remove_file(&tmp_cubin);

    // Parse `Used N registers, used M barriers` per function from ptxas -v output.
    let parse_stats = |fn_name: &str| -> Result<(u32, u32), String> {
        let marker = format!("Compiling entry function '{fn_name}'");
        let mut active = false;
        for line in stderr.lines() {
            if line.contains(&marker) {
                active = true;
                continue;
            }
            if active && line.contains("Compiling entry function") {
                break;
            }
            if active && line.contains("Used ") && line.contains("registers") {
                let mut regs: Option<u32> = None;
                let mut bars: u32 = 0;
                let toks: Vec<&str> = line.split_whitespace().collect();
                for w in toks.windows(2) {
                    if w[1].starts_with("registers") {
                        regs = w[0].parse::<u32>().ok();
                    } else if w[1].starts_with("barriers") {
                        bars = w[0].parse::<u32>().unwrap_or(0);
                    }
                }
                if let Some(r) = regs {
                    return Ok((r, bars));
                }
            }
        }
        Err(format!("could not parse ptxas register/barrier count for '{fn_name}'"))
    };

    let mut compiled = Vec::with_capacity(fn_names.len());
    for &fn_name in fn_names {
        let text_sec = format!(".text.{fn_name}");
        let code = extract_elf64_section(&cubin, &text_sec)?.to_vec();
        let (reg_count, barrier_count) = parse_stats(fn_name)?;
        let smem_sec = format!(".nv.shared.{fn_name}");
        let shared_mem_bytes = find_elf64_section_size(&cubin, &smem_sec)?.unwrap_or(0) as u32;
        compiled.push(CompiledSassKernel {
            code,
            reg_count,
            barrier_count,
            shared_mem_bytes,
            param_cb_offset: SM120_PARAM_CB_OFFSET,
        });
    }
    Ok(compiled)
}

fn align_up_4k(v: usize) -> usize {
    (v + 4095) & !4095
}

pub fn pack_gb202_firmware_bundle(
    open_gpu_src: &Path,
    gsp_bin_path: &Path,
    out_bundle_path: &Path,
    qwen4_cubin_path: Option<&Path>,
) -> Result<PackSummary, String> {
    // 1. Verify pinned gsp_ga10x.bin SHA-256 before packing.
    let (fw_len, fw_sha) = sha256::sha256_file(gsp_bin_path)
        .map_err(|e| format!("failed to hash {}: {e}", gsp_bin_path.display()))?;
    if fw_len != PINNED_GSP_FIRMWARE_BYTES || fw_sha != PINNED_GSP_FIRMWARE_SHA256 {
        return Err(format!(
            "firmware pin mismatch for {}: got {} bytes sha256={}, expected {} bytes sha256={}",
            gsp_bin_path.display(),
            fw_len,
            fw_sha,
            PINNED_GSP_FIRMWARE_BYTES,
            PINNED_GSP_FIRMWARE_SHA256
        ));
    }

    let gsp_elf_file = fs::read(gsp_bin_path)
        .map_err(|e| format!("failed to read {}: {e}", gsp_bin_path.display()))?;
    let gsp_fw_elf = extract_elf64_section(&gsp_elf_file, ".fwimage")?;
    let gsp_fw_sig = extract_elf64_section(&gsp_elf_file, ".fwsignature_gb20x")?;

    // 2. Extract GB202 signed GSP-FMC & GSP-RM booter from open-gpu-kernel-modules bindata.
    let gen_dir = open_gpu_src.join("src/nvidia/generated");
    let fmc_c = gen_dir.join("g_bindata_kgspGetBinArchiveGspRmFmcGfwProdSigned_GB202.c");
    let boot_c = gen_dir.join("g_bindata_kgspGetBinArchiveGspRmBoot_GB202.c");

    let gsp_fmc_img = extract_bindata_blob(
        &fmc_c,
        "kgspBinArchiveGspRmFmcGfwProdSigned_GB202_BINDATA_LABEL_UCODE_IMAGE_data",
    )?;
    let gsp_fmc_hash = extract_bindata_blob(
        &fmc_c,
        "kgspBinArchiveGspRmFmcGfwProdSigned_GB202_BINDATA_LABEL_UCODE_HASH_data",
    )?;
    let gsp_fmc_sig = extract_bindata_blob(
        &fmc_c,
        "kgspBinArchiveGspRmFmcGfwProdSigned_GB202_BINDATA_LABEL_UCODE_SIG_data",
    )?;
    let gsp_fmc_pkey = extract_bindata_blob(
        &fmc_c,
        "kgspBinArchiveGspRmFmcGfwProdSigned_GB202_BINDATA_LABEL_UCODE_PKEY_data",
    )?;
    let gsp_boot_img = extract_bindata_blob(
        &boot_c,
        "kgspBinArchiveGspRmBoot_GB202_BINDATA_LABEL_UCODE_IMAGE_PROD_data",
    )?;
    let gsp_boot_desc = extract_bindata_blob(
        &boot_c,
        "kgspBinArchiveGspRmBoot_GB202_BINDATA_LABEL_UCODE_DESC_PROD_data",
    )?;

    // Sanity-check key component sizes against GB202 595.99.02 invariants.
    if gsp_fmc_hash.len() != 48 || gsp_fmc_sig.len() != 96 || gsp_fmc_pkey.len() != 97 {
        return Err(format!(
            "unexpected GB202 FMC crypto blob sizes: hash={} sig={} pkey={}",
            gsp_fmc_hash.len(),
            gsp_fmc_sig.len(),
            gsp_fmc_pkey.len()
        ));
    }
    if gsp_boot_desc.len() != 92 {
        return Err(format!(
            "unexpected RM_RISCV_UCODE_DESC size: {} (expected 92)",
            gsp_boot_desc.len()
        ));
    }

    // 3. Assemble real sm_120 SASS kernels (Stage B + Stage C primitive suite).
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or_else(|| "cannot resolve repo root".to_string())?;
    let ptx_b_path = repo_root.join("crucible/gb202/kernels/sm120_kernels.ptx");
    let stage_b_compiled = assemble_sm120_ptx(
        &ptx_b_path,
        &["crucible_axpy", "crucible_gemm_tiled", "crucible_fault_trigger"],
        Some(&repo_root.join(".cache/sm120_kernels.cubin")),
    )?;
    let ptx_c_path = repo_root.join("crucible/gb202/kernels/sm120_stage_c.ptx");
    let stage_c_compiled = assemble_sm120_ptx(
        &ptx_c_path,
        &STAGE_C_KERNEL_NAMES,
        Some(&repo_root.join(".cache/sm120_stage_c.cubin")),
    )?;

    // 4. Assemble 4 KiB-aligned bundle buffer.
    let mut buf = vec![0u8; 4096];
    let append_aligned = |buf: &mut Vec<u8>, data: &[u8]| -> (u64, u64) {
        let aligned = align_up_4k(buf.len());
        buf.resize(aligned, 0);
        let off = buf.len() as u64;
        buf.extend_from_slice(data);
        (off, data.len() as u64)
    };

    let (gsp_fw_elf_off, gsp_fw_elf_len) = append_aligned(&mut buf, gsp_fw_elf);
    let (gsp_fw_sig_off, gsp_fw_sig_len) = append_aligned(&mut buf, gsp_fw_sig);
    let (gsp_fmc_img_off, gsp_fmc_img_len) = append_aligned(&mut buf, &gsp_fmc_img);
    let (gsp_fmc_hash_off, gsp_fmc_hash_len) = append_aligned(&mut buf, &gsp_fmc_hash);
    let (gsp_fmc_sig_off, gsp_fmc_sig_len) = append_aligned(&mut buf, &gsp_fmc_sig);
    let (gsp_fmc_pkey_off, gsp_fmc_pkey_len) = append_aligned(&mut buf, &gsp_fmc_pkey);
    let (gsp_boot_img_off, gsp_boot_img_len) = append_aligned(&mut buf, &gsp_boot_img);
    let (gsp_boot_desc_off, gsp_boot_desc_len) = append_aligned(&mut buf, &gsp_boot_desc);

    let pack_kernel = |buf: &mut Vec<u8>, k: &CompiledSassKernel| -> SassKernelDesc {
        let (off, len) = append_aligned(buf, &k.code);
        SassKernelDesc {
            code_off: off,
            code_len: len,
            reg_count: k.reg_count,
            barrier_count: k.barrier_count,
            shared_mem_bytes: k.shared_mem_bytes,
            param_cb_offset: k.param_cb_offset,
        }
    };

    let kernel_axpy = pack_kernel(&mut buf, &stage_b_compiled[0]);
    let kernel_gemm = pack_kernel(&mut buf, &stage_b_compiled[1]);
    let kernel_fault = pack_kernel(&mut buf, &stage_b_compiled[2]);
    let mut stage_c_kernels = [SassKernelDesc::zeroed(); STAGE_C_KERNEL_COUNT];
    for i in 0..STAGE_C_KERNEL_COUNT {
        stage_c_kernels[i] = pack_kernel(&mut buf, &stage_c_compiled[i]);
    }
    let (qwen4_cubin_off, qwen4_cubin_len, qwen4_cubin_sha256) = if let Some(cubin_p) = qwen4_cubin_path {
        let cubin_bytes = fs::read(cubin_p)
            .map_err(|e| format!("failed to read --qwen4-cubin {}: {e}", cubin_p.display()))?;
        if cubin_bytes.len() < 64 || cubin_bytes[0..4] != [0x7F, b'E', b'L', b'F'] || cubin_bytes[4] != 2 {
            return Err(format!("{} is not a valid 64-bit CUBIN ELF", cubin_p.display()));
        }
        let (_, sha) = sha256::sha256_file(cubin_p)
            .map_err(|e| format!("failed to hash {}: {e}", cubin_p.display()))?;
        let (off, len) = append_aligned(&mut buf, &cubin_bytes);
        (off, len, Some(sha))
    } else {
        (0u64, 0u64, None)
    };
    let final_len = align_up_4k(buf.len());
    buf.resize(final_len, 0);

    let header = FwBundleHeader {
        magic: FW_BUNDLE_MAGIC,
        version: FW_BUNDLE_VERSION,
        header_size: core::mem::size_of::<FwBundleHeader>() as u32,
        total_size: buf.len() as u64,
        gsp_fw_elf_off,
        gsp_fw_elf_len,
        gsp_fw_sig_off,
        gsp_fw_sig_len,
        gsp_fmc_img_off,
        gsp_fmc_img_len,
        gsp_fmc_hash_off,
        gsp_fmc_hash_len,
        gsp_fmc_sig_off,
        gsp_fmc_sig_len,
        gsp_fmc_pkey_off,
        gsp_fmc_pkey_len,
        gsp_boot_img_off,
        gsp_boot_img_len,
        gsp_boot_desc_off,
        gsp_boot_desc_len,
        kernel_axpy,
        kernel_gemm,
        kernel_fault,
        stage_c_kernels,
        qwen4_cubin_off,
        qwen4_cubin_len,
    };

    let hdr_bytes = unsafe {
        core::slice::from_raw_parts(
            (&header as *const FwBundleHeader) as *const u8,
            core::mem::size_of::<FwBundleHeader>(),
        )
    };
    buf[..hdr_bytes.len()].copy_from_slice(hdr_bytes);

    if let Some(parent) = out_bundle_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_bundle_path, &buf)
        .map_err(|e| format!("failed to write {}: {e}", out_bundle_path.display()))?;

    Ok(PackSummary {
        out_path: out_bundle_path.display().to_string(),
        total_bytes: buf.len() as u64,
        gsp_fw_elf_len,
        gsp_fw_sig_len,
        gsp_fmc_img_len,
        gsp_fmc_hash_len,
        gsp_fmc_sig_len,
        gsp_fmc_pkey_len,
        gsp_boot_img_len,
        gsp_boot_desc_len,
        kernel_axpy,
        kernel_gemm,
        kernel_fault,
        stage_c_kernels,
        qwen4_cubin_len,
        qwen4_cubin_sha256,
    })
}
