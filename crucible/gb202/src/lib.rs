#![no_std]

pub mod bindings_595_99_02;
pub mod bundle;
pub mod fsp;
pub mod gb202;
pub mod limb;
pub mod msgq;

#[cfg(test)]
mod tests {
    use crate::bindings_595_99_02::*;
    use crate::gb202::{
        calculate_gb202_fw_heap_size, decode_local_memory_range, decode_wpr2_addr, libos_id8,
        Gb202Limb, PciDeviceInfo,
    };
    use crate::limb::{ComputeLimb, MmioBus};
    use crate::msgq::checksum32;

    struct MockBus {
        boot0: u32,
        boot42: u32,
        local_mem_range: u32,
        fsp_scratch: u32,
        wpr2_lo: u32,
        wpr2_hi: u32,
        gsp_cpuctl: u32,
    }

    impl MmioBus for MockBus {
        fn read32(&self, offset: u32) -> u32 {
            match offset {
                NV_PMC_BOOT_0 => self.boot0,
                NV_PMC_BOOT_42 => self.boot42,
                NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE => self.local_mem_range,
                NV_THERM_I2CS_SCRATCH => self.fsp_scratch,
                NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO => self.wpr2_lo,
                NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI => self.wpr2_hi,
                NV_PGSP_RISCV_CPUCTL => self.gsp_cpuctl,
                _ => 0,
            }
        }
        fn write32(&self, _offset: u32, _val: u32) {}
        fn bar1_read64(&self, _offset: u64) -> Option<u64> {
            Some(0x1122_3344_5566_7788)
        }
        fn bar1_write64(&self, _offset: u64, _val: u64) -> bool {
            true
        }
        fn now_us(&self) -> u64 {
            0
        }
    }

    #[test]
    fn gb202_vram_and_heap_formulas_match_595_99_02() {
        // 32 GiB = 32768 MiB = mag 0x8000 (32768) << (scale 0 + 20)
        let reg_32g = 0x8000u32 << 4;
        assert_eq!(decode_local_memory_range(reg_32g), 32 * 1024 * 1024 * 1024);
        // 22 MiB OS + 14 MiB base + 3 MiB (32 * 96 KiB) + 96 MiB client = 135 MiB
        assert_eq!(
            calculate_gb202_fw_heap_size(32 * 1024 * 1024 * 1024),
            135 * 1024 * 1024
        );
        assert_eq!(GB202_PMU_RESERVED_SIZE, 0x0192_0000);
        assert_eq!(GB202_FRTS_VIDMEM_OFFSET_FROM_END, 0x01B6_0000);
        assert_eq!(decode_wpr2_addr(0x0001_0000), 0x0100_0000);
    }

    #[test]
    fn libos_id8_and_msgq_checksum_are_exact() {
        assert_eq!(libos_id8(b"RMARGS"), 0x0000_524D_4152_4753);
        assert_eq!(libos_id8(b"LOGINIT"), 0x004C_4F47_494E_4954);
        assert_eq!(libos_id8(b"LOGRM"), 0x0000_004C_4F47_524D);

        let mut buf = [0u8; 64];
        buf[0..8].copy_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
        buf[48..56].copy_from_slice(&0x4350_5256_0300_0000u64.to_le_bytes());
        let c = checksum32(&buf);
        buf[32..36].copy_from_slice(&c.to_le_bytes());
        assert_eq!(checksum32(&buf), 0);
    }

    #[test]
    fn mock_gb202_compute_limb_probe_and_health() {
        let bus = MockBus {
            boot0: 0x1b20_00a1,
            boot42: 0x1b2a_1000,
            local_mem_range: 0x8000 << 4,
            fsp_scratch: 0xFF,
            wpr2_lo: 0,
            wpr2_hi: 0,
            gsp_cpuctl: 0x80,
        };
        let pci = PciDeviceInfo {
            vendor_id: 0x10de,
            device_id: 0x2b85,
            subsystem_vendor_id: 0x10de,
            subsystem_device_id: 0x2015,
            revision_id: 0xa1,
            bus: 0,
            dev: 1,
            func: 0,
            bar0_phys: 0x8000_0000,
            bar1_phys: 0x10_0000_0000,
            bar1_size_bytes: 32 * 1024 * 1024 * 1024,
            bar3_phys: 0x8400_0000,
        };
        let mut limb = Gb202Limb::new(bus, pci);
        assert_eq!(limb.backend_kind(), "nvidia-gb202");
        let id = limb.probe().expect("probe succeeds");
        assert_eq!(id.boot_id_0, 0x1b20_00a1);
        assert_eq!(id.vram_bytes, 32 * 1024 * 1024 * 1024);
        let h = limb.health_snapshot();
        assert!(h.fsp_boot_complete);
        assert!(!h.wpr2_up);
        assert!(h.gsp_riscv_active);
    }
}
