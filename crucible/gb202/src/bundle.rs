//! Compact page-aligned firmware bundle (`CRUCIBLE_FW_BUNDLE_V1`) passed to
//! the bare-metal Crucible guest via QEMU `-initrd` (PVH `modlist`).
//!
//! All binary payloads inside this bundle are extracted unmodified from
//! `/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin` and the pinned `595.99.02`
//! `open-gpu-kernel-modules` bindata archives by `crucible-bindgen pack-fw`.

pub const FW_BUNDLE_MAGIC: [u8; 8] = *b"CRUCFW01";
pub const FW_BUNDLE_VERSION: u32 = 1;

/// Fixed 128-byte header at offset 0 of the initrd bundle.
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
}

const _: () = assert!(core::mem::size_of::<FwBundleHeader>() == 152);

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
}
