#![no_std]
#![no_main]

mod boot;
mod idt;
mod pci;
mod serial;

use core::panic::PanicInfo;

use serial::qemu_exit;

#[unsafe(no_mangle)]
pub extern "C" fn kmain(hvm_start_info_ptr: u64) -> ! {
    serial::init();
    serial::write_byte(b'\n');

    let mut cmd_buf = [0u8; 128];
    let cmdline = boot::read_cmdline(hvm_start_info_ptr, &mut cmd_buf);
    let initrd = boot::read_initrd_module(hvm_start_info_ptr);

    serial_println!(
        "{{\"event\":\"boot\",\"kernel\":\"crucible-kernel\",\"arch\":\"x86_64\",\"mode\":\"pvh-long-mode\",\"cmdline\":\"{}\",\"has_initrd\":{}}}",
        cmdline,
        initrd.is_some()
    );

    idt::init();

    let traps_caught = idt::run_fault_injection_selftests();
    let gb202 = pci::scan_and_probe_gb202(initrd);
    let gb202_found = gb202.is_some();
    let gb202_valid = gb202
        .map(|g| g.nv_pmc_boot_42 != 0 && g.nv_pmc_boot_42 != 0xFFFF_FFFF)
        .unwrap_or(false);
    let gsp_init_done = gb202.map(|g| g.gsp_init_done).unwrap_or(false);
    let gsp_stage = gb202
        .and_then(|g| g.gsp_stage)
        .map(|s| s.as_str())
        .unwrap_or("skipped");

    let ok = traps_caught == 3
        && (!cmdline.contains("require_gpu") || (gb202_found && gb202_valid))
        && (!cmdline.contains("require_gsp") || gsp_init_done);

    serial_println!(
        "{{\"event\":\"done\",\"traps_caught\":{},\"gb202_found\":{},\"gsp_stage\":\"{}\",\"gsp_init_done\":{},\"status\":\"{}\"}}",
        traps_caught,
        gb202_found,
        gsp_stage,
        gsp_init_done,
        if ok { "ok" } else { "fail" }
    );

    qemu_exit(if ok { 0 } else { 1 })
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    serial_println!("{{\"event\":\"panic\",\"status\":\"fatal\"}}");
    qemu_exit(3)
}
