// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

#![no_std]

pub mod bindings_595_99_02;
pub mod bundle;
pub mod channel;
pub mod fsp;
pub mod gb202;
pub mod gmmu;
pub mod kernels_qwen4;
pub mod limb;
pub mod msgq;
pub mod qwen4_dispatch;
pub mod rm;
pub mod stage_b;
pub mod stage_c;
pub mod stage_d;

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

    #[test]
    fn gmmu_v3_five_level_mapping_and_qmdv05_encoding() {
        use crate::gb202::DmaArena;
        use crate::gmmu::{va_indices_57, GmmuAperture, GmmuV3Space};

        // Verify 57-bit VA decomposition for 0x0000_0001_1000_0000 (4 GiB + 256 MiB)
        let va = 0x0000_0001_1000_0000u64;
        assert_eq!(va_indices_57(va), (0, 0, 0, 8, 128, 0));

        // Build a real 5-level page table in a heap-like static buffer
        let mut backing = [0u8; 64 * 1024];
        let base_ptr = backing.as_mut_ptr();
        let align_off = (4096 - ((base_ptr as usize) & 4095)) & 4095;
        let aligned_ptr = unsafe { base_ptr.add(align_off) };
        let fake_phys = 0x2000_0000u64;
        let mut arena = unsafe { DmaArena::new(aligned_ptr, fake_phys, 48 * 1024) };
        let mut gmmu = GmmuV3Space::new(&mut arena).expect("gmmu init");
        gmmu.map_range_4k(&mut arena, va, 0x3000_0000, 8192, GmmuAperture::VidMem, true)
            .expect("map 2 pages");
        assert_eq!(gmmu.mapped_pages(), 2);
        // 1 PD4 + 1 PD3 + 1 PD2 + 1 PD1 + 1 PD0 + 1 PT = 6 pages
        assert_eq!(gmmu.table_pages_alloc(), 6);

        // Verify QMDV05_00 bitfield setter matches clcec0qmd.h MW(hi:lo)
        let mut q = QmdV05_00::zeroed();
        q.set_field(QMDV05_QMD_MAJOR_VERSION, 5);
        q.set_field(QMDV05_SASS_VERSION, 0xC0);
        q.set_constant_buffer(0, 0x0000_0001_1101_0000, 0x400);
        // Bit 471:468 -> word 14 bits 23:20 == 5; bit 455:448 -> word 14 bits 7:0 == 0xC0
        assert_eq!((q.words[14] >> 20) & 0xF, 5);
        assert_eq!(q.words[14] & 0xFF, 0xC0);
        // Constant buffer 0 valid bit 1856 -> word 58 bit 0 == 1
        assert_eq!(q.words[58] & 1, 1);

        // Verify 2 MiB large leaf PTE mapping directly in PD0 (IS_PTE = 1, hi = 0)
        gmmu.map_range_2m(
            &mut arena,
            0x0000_0002_0000_0000,
            0x4000_0000,
            16 * 1024 * 1024,
            GmmuAperture::VidMem,
            true,
        )
        .expect("map 16 MiB via 2 MiB pages");
        assert_eq!(gmmu.mapped_pages_2m(), 8);
    }

    #[test]
    fn stage_c_nostd_math_and_rope_tables_match_std() {
        use crate::stage_c::{
            build_e4m3_lut, exp_f64, f64_to_e4m3, fill_rope_tables, sincos_f64, sqrt_f64,
            HEAD_DIM, TOTAL_TOKENS,
        };
        for &x in &[0.0001f64, 0.25, 1.0, 2.0, 10.0, 128.0, 10000.0] {
            assert!((sqrt_f64(x) - x.sqrt()).abs() <= 1e-12 * x.sqrt().max(1.0));
        }
        for &x in &[-8.0f64, -1.5, -0.1, 0.0, 0.35, 1.7, 5.5] {
            let e = x.exp();
            assert!((exp_f64(x) - e).abs() <= 1e-13 * e.max(1.0));
        }
        for &x in &[-10.0f64, -3.14, -0.5, 0.0, 0.7, 2.9, 12.34] {
            let (s, c) = sincos_f64(x);
            assert!((s - x.sin()).abs() < 1e-13);
            assert!((c - x.cos()).abs() < 1e-13);
        }
        // Verify bit-exact f32 RoPE tables against std::f64 powf/cos/sin
        let half = HEAD_DIM / 2;
        let mut cos_tab = [0.0f32; TOTAL_TOKENS * (HEAD_DIM / 2)];
        let mut sin_tab = [0.0f32; TOTAL_TOKENS * (HEAD_DIM / 2)];
        fill_rope_tables(TOTAL_TOKENS, HEAD_DIM, &mut cos_tab, &mut sin_tab);
        for pos in 0..TOTAL_TOKENS {
            for i in 0..half {
                let freq = 1.0f64 / 10000.0f64.powf((2.0 * i as f64) / (HEAD_DIM as f64));
                let ang = (pos as f64) * freq;
                assert_eq!(
                    cos_tab[pos * half + i].to_bits(),
                    (ang.cos() as f32).to_bits(),
                    "cos mismatch at pos={pos}, i={i}"
                );
                assert_eq!(
                    sin_tab[pos * half + i].to_bits(),
                    (ang.sin() as f32).to_bits(),
                    "sin mismatch at pos={pos}, i={i}"
                );
            }
        }
        // Spot-check E4M3FN round-trip for exact representable values
        let lut = build_e4m3_lut();
        assert_eq!(lut[f64_to_e4m3(0.0, &lut) as usize], 0.0);
        assert_eq!(lut[f64_to_e4m3(1.5, &lut) as usize], 1.5);
        assert_eq!(lut[f64_to_e4m3(-448.0, &lut) as usize], -448.0);
    }
}
