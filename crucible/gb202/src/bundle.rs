//! Compact page-aligned firmware bundle (`CRUCIBLE_FW_BUNDLE_V1`) passed to
//! the bare-metal Crucible guest via QEMU `-initrd` (PVH `modlist`).
//!
//! All binary payloads inside this bundle are extracted unmodified from
//! `/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin` and the pinned `595.99.02`
//! `open-gpu-kernel-modules` bindata archives by `crucible-bindgen pack-fw`.

pub const FW_BUNDLE_MAGIC: [u8; 8] = *b"CRUCFW01";
pub const FW_BUNDLE_VERSION: u32 = 4;
pub const STAGE_C_KERNEL_COUNT: usize = 8;

/// Index of each Horizon 2 Stage C (`V7`) `sm_120` primitive kernel inside
/// `FwBundleHeader::stage_c_kernels`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum StageCKernel {
    RmsNormRope = 0,
    MatMulBf16MmaLora = 1,
    MatMulFp8E4m3 = 2,
    MatMulQ4Lora = 3,
    MoeRouterTopK = 4,
    MoeSwigluCombine = 5,
    PagedCausalAttn = 6,
    SsmRecurrentStep = 7,
}

pub const STAGE_C_KERNEL_NAMES: [&str; STAGE_C_KERNEL_COUNT] = [
    "crucible_rmsnorm_rope",
    "crucible_matmul_bf16_mma_lora",
    "crucible_matmul_fp8_e4m3",
    "crucible_matmul_q4_0_lora",
    "crucible_moe_router_topk",
    "crucible_moe_swiglu_combine",
    "crucible_paged_causal_attn",
    "crucible_ssm_recurrent_step",
];

/// Metadata for a host-assembled `sm_120` SASS kernel packed into the guest
/// initrd bundle (zero `libcuda.so` inside the guest).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SassKernelDesc {
    pub code_off: u64,
    pub code_len: u64,
    pub reg_count: u32,
    pub barrier_count: u32,
    pub shared_mem_bytes: u32,
    pub param_cb_offset: u32,
}

impl SassKernelDesc {
    pub const fn zeroed() -> Self {
        Self {
            code_off: 0,
            code_len: 0,
            reg_count: 0,
            barrier_count: 0,
            shared_mem_bytes: 0,
            param_cb_offset: 0,
        }
    }
}

/// Fixed header at offset 0 of the initrd bundle (`CRUCIBLE_FW_BUNDLE_V2`).
/// Every blob offset is 4 KiB-aligned inside the bundle so the guest can point
/// GPU DMA directly at the in-place physical memory without copying 72 MiB!
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FwBundleHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub header_size: u32,
    pub total_size: u64,
    /// Offset and size of `.fwimage` from `gsp_ga10x.bin` (~72.8 MiB, 4 KiB aligned).
    pub gsp_fw_elf_off: u64,
    pub gsp_fw_elf_len: u64,
    /// Offset and size of `.fwsignature_gb20x` from `gsp_ga10x.bin` (4 KiB).
    pub gsp_fw_sig_off: u64,
    pub gsp_fw_sig_len: u64,
    /// Offset and size of signed GB202 GSP-FMC image (`g_bindata_...FmcGfwProdSigned_GB202`).
    pub gsp_fmc_img_off: u64,
    pub gsp_fmc_img_len: u64,
    /// Offset and size of signed GB202 GSP-FMC SHA-384 hash (48 B).
    pub gsp_fmc_hash_off: u64,
    pub gsp_fmc_hash_len: u64,
    /// Offset and size of signed GB202 GSP-FMC ECDSA P-384 signature (96 B).
    pub gsp_fmc_sig_off: u64,
    pub gsp_fmc_sig_len: u64,
    /// Offset and size of signed GB202 GSP-FMC ECDSA P-384 public key (97 B).
    pub gsp_fmc_pkey_off: u64,
    pub gsp_fmc_pkey_len: u64,
    /// Offset and size of GB202 GSP-RM bootloader image (`GspRmBoot_GB202` PROD, 290,816 B).
    pub gsp_boot_img_off: u64,
    pub gsp_boot_img_len: u64,
    /// Offset and size of GB202 GSP-RM bootloader `RM_RISCV_UCODE_DESC` (92 B).
    pub gsp_boot_desc_off: u64,
    pub gsp_boot_desc_len: u64,
    /// Stage B (`sm_120`) SASS compute kernels (assembled via host `ptxas -arch=sm_120`).
    pub kernel_axpy: SassKernelDesc,
    pub kernel_gemm: SassKernelDesc,
    pub kernel_fault: SassKernelDesc,
    /// Stage C (`V7`) model-agnostic `sm_120` primitive suite (8 kernels).
    pub stage_c_kernels: [SassKernelDesc; STAGE_C_KERNEL_COUNT],
    /// Stage D (`V31`) unmodified production `qwen4_sm120.cubin` ELF image
    /// (4 KiB-aligned inside the bundle; `0` when omitted).
    pub qwen4_cubin_off: u64,
    pub qwen4_cubin_len: u64,
}

const _: () = assert!(core::mem::size_of::<SassKernelDesc>() == 32);
const _: () = assert!(core::mem::size_of::<FwBundleHeader>() == 248 + STAGE_C_KERNEL_COUNT * 32 + 16);

/// Validated view over a firmware bundle residing at guest physical address `base_phys`.
#[derive(Debug, Clone, Copy)]
pub struct FwBundleView<'a> {
    pub base_phys: u64,
    pub bytes: &'a [u8],
    pub header: FwBundleHeader,
}

impl<'a> FwBundleView<'a> {
    pub fn parse(base_phys: u64, bytes: &'a [u8]) -> Result<Self, &'static str> {
        if bytes.len() < core::mem::size_of::<FwBundleHeader>() {
            return Err("bundle smaller than header");
        }
        // Read header safely via unaligned copy.
        let header = unsafe {
            core::ptr::read_unaligned(bytes.as_ptr() as *const FwBundleHeader)
        };
        if header.magic != FW_BUNDLE_MAGIC {
            return Err("bad bundle magic");
        }
        if header.version != FW_BUNDLE_VERSION {
            return Err("unsupported bundle version");
        }
        if (header.total_size as usize) > bytes.len() {
            return Err("bundle truncated");
        }

        let checks = [
            (header.gsp_fw_elf_off, header.gsp_fw_elf_len),
            (header.gsp_fw_sig_off, header.gsp_fw_sig_len),
            (header.gsp_fmc_img_off, header.gsp_fmc_img_len),
            (header.gsp_fmc_hash_off, header.gsp_fmc_hash_len),
            (header.gsp_fmc_sig_off, header.gsp_fmc_sig_len),
            (header.gsp_fmc_pkey_off, header.gsp_fmc_pkey_len),
            (header.gsp_boot_img_off, header.gsp_boot_img_len),
            (header.gsp_boot_desc_off, header.gsp_boot_desc_len),
            (header.kernel_axpy.code_off, header.kernel_axpy.code_len),
            (header.kernel_gemm.code_off, header.kernel_gemm.code_len),
            (header.kernel_fault.code_off, header.kernel_fault.code_len),
        ];
        for (off, len) in checks {
            if len == 0 {
                return Err("empty firmware component");
            }
            let end = off.checked_add(len).ok_or("offset overflow")?;
            if (end as usize) > bytes.len() {
                return Err("component out of bounds");
            }
            if (base_phys + off) & 0xFFF != 0 {
                return Err("component not 4 KiB aligned");
            }
        }
        for k in &header.stage_c_kernels {
            if k.code_len == 0 {
                return Err("empty stage C kernel");
            }
            let end = k.code_off.checked_add(k.code_len).ok_or("offset overflow")?;
            if (end as usize) > bytes.len() {
                return Err("stage C kernel out of bounds");
            }
            if (base_phys + k.code_off) & 0xFFF != 0 {
                return Err("stage C kernel not 4 KiB aligned");
            }
        }
        if header.qwen4_cubin_len > 0 {
            let end = header
                .qwen4_cubin_off
                .checked_add(header.qwen4_cubin_len)
                .ok_or("qwen4_cubin offset overflow")?;
            if (end as usize) > bytes.len() {
                return Err("qwen4_cubin out of bounds");
            }
            if (base_phys + header.qwen4_cubin_off) & 0xFFF != 0 {
                return Err("qwen4_cubin not 4 KiB aligned");
            }
        }
        Ok(Self {
            base_phys,
            bytes,
            header,
        })
    }

    pub fn slice(&self, off: u64, len: u64) -> &'a [u8] {
        let s = off as usize;
        let e = (off + len) as usize;
        &self.bytes[s..e]
    }

    pub fn phys(&self, off: u64) -> u64 {
        self.base_phys + off
    }

    pub fn gsp_fw_elf_phys(&self) -> u64 {
        self.phys(self.header.gsp_fw_elf_off)
    }

    pub fn gsp_fw_sig_phys(&self) -> u64 {
        self.phys(self.header.gsp_fw_sig_off)
    }

    pub fn gsp_fmc_img_phys(&self) -> u64 {
        self.phys(self.header.gsp_fmc_img_off)
    }

    pub fn gsp_boot_img_phys(&self) -> u64 {
        self.phys(self.header.gsp_boot_img_off)
    }

    pub fn gsp_fmc_hash(&self) -> &'a [u8] {
        self.slice(self.header.gsp_fmc_hash_off, self.header.gsp_fmc_hash_len)
    }

    pub fn gsp_fmc_sig(&self) -> &'a [u8] {
        self.slice(self.header.gsp_fmc_sig_off, self.header.gsp_fmc_sig_len)
    }

    pub fn gsp_fmc_pkey(&self) -> &'a [u8] {
        self.slice(self.header.gsp_fmc_pkey_off, self.header.gsp_fmc_pkey_len)
    }

    pub fn gsp_boot_desc_bytes(&self) -> &'a [u8] {
        self.slice(self.header.gsp_boot_desc_off, self.header.gsp_boot_desc_len)
    }

    pub fn kernel_axpy(&self) -> (SassKernelDesc, &'a [u8], u64) {
        let d = self.header.kernel_axpy;
        (d, self.slice(d.code_off, d.code_len), self.phys(d.code_off))
    }

    pub fn kernel_gemm(&self) -> (SassKernelDesc, &'a [u8], u64) {
        let d = self.header.kernel_gemm;
        (d, self.slice(d.code_off, d.code_len), self.phys(d.code_off))
    }

    pub fn kernel_fault(&self) -> (SassKernelDesc, &'a [u8], u64) {
        let d = self.header.kernel_fault;
        (d, self.slice(d.code_off, d.code_len), self.phys(d.code_off))
    }

    pub fn stage_c_kernel(&self, which: StageCKernel) -> (SassKernelDesc, &'a [u8], u64) {
        let d = self.header.stage_c_kernels[which as usize];
        (d, self.slice(d.code_off, d.code_len), self.phys(d.code_off))
    }

    pub fn has_stage_c_kernels(&self) -> bool {
        self.header.stage_c_kernels[0].code_len > 0
    }

    pub fn has_qwen4_cubin(&self) -> bool {
        self.header.qwen4_cubin_len > 0
    }

    pub fn qwen4_cubin(&self) -> Option<&'a [u8]> {
        if self.header.qwen4_cubin_len == 0 {
            return None;
        }
        Some(self.slice(self.header.qwen4_cubin_off, self.header.qwen4_cubin_len))
    }
}
