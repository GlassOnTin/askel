//! Runtime `dlopen("libnvidia-ml.so.1")` GPU Telemetry Probe (`V35`).
//!
//! Zero build-time link dependency (`ldd` stays pure `libgcc_s`/`libm`/`libc`). Falls back
//! cleanly when `libnvidia-ml.so.1` is absent on CPU-only laptops. Queries per-GPU PCI BDF,
//! name, VRAM (`used`/`total` MiB), power (`W`), temperature (`C`), fan (`%`), performance state
//! (`P0`..`P15`), and clock-throttle bitmask in `< 10 ms` (replacing the ~`2.8 s` `nvidia-smi`
//! subprocess in `crucible doctor` and powering live `crucible --gpu` `/status`).

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

const RTLD_LAZY: c_int = 0x00001;
const RTLD_LOCAL: c_int = 0x00000;
const NVML_SUCCESS: c_int = 0;
const NVML_TEMPERATURE_GPU: u32 = 0;
const NVML_INIT_FLAG_NO_ATTACH: u32 = 2;
const NVML_MEMORY_V2_VERSION: u32 = (2u32 << 24) | 40u32; // sizeof(nvmlMemory_v2_t) == 40

// Standard NVML throttle reason bits (`nvmlClocksThrottleReason*`).
pub const NVML_THROTTLE_GPU_IDLE: u64 = 0x0000_0000_0000_0001;
pub const NVML_THROTTLE_APPLICATIONS_CLOCKS_SETTING: u64 = 0x0000_0000_0000_0002;
pub const NVML_THROTTLE_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
pub const NVML_THROTTLE_HW_SLOWDOWN: u64 = 0x0000_0000_0000_0008;
pub const NVML_THROTTLE_SYNC_BOOST: u64 = 0x0000_0000_0000_0010;
pub const NVML_THROTTLE_SW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0020;
pub const NVML_THROTTLE_HW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0040;
pub const NVML_THROTTLE_HW_POWER_BRAKE_SLOWDOWN: u64 = 0x0000_0000_0000_0080;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
    fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn FreeLibrary(handle: *mut c_void) -> c_int;
}

#[cfg(windows)]
unsafe fn dlopen(filename: *const c_char, _flag: c_int) -> *mut c_void {
    unsafe { LoadLibraryA(filename) }
}
#[cfg(windows)]
unsafe fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void {
    unsafe { GetProcAddress(handle, symbol) }
}
#[cfg(windows)]
unsafe fn dlclose(handle: *mut c_void) -> c_int {
    unsafe { FreeLibrary(handle) }
}

type NvmlDevice = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmlPciInfo {
    bus_id_legacy: [u8; 16],
    domain: u32,
    bus: u32,
    device: u32,
    pci_device_id: u32,
    pci_sub_system_id: u32,
    bus_id: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlMemoryV2 {
    version: u32,
    _pad: u32,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

type FnInitV2 = unsafe extern "C" fn() -> c_int;
type FnInitWithFlags = unsafe extern "C" fn(u32) -> c_int;
type FnShutdown = unsafe extern "C" fn() -> c_int;
type FnGetCountV2 = unsafe extern "C" fn(*mut u32) -> c_int;
type FnGetHandleByIndexV2 = unsafe extern "C" fn(u32, *mut NvmlDevice) -> c_int;
type FnGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, u32) -> c_int;
type FnGetPciInfoV3 = unsafe extern "C" fn(NvmlDevice, *mut NvmlPciInfo) -> c_int;
type FnGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;
type FnGetMemoryInfoV2 = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemoryV2) -> c_int;
type FnGetTemperature = unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> c_int;
type FnGetPowerUsage = unsafe extern "C" fn(NvmlDevice, *mut u32) -> c_int;
type FnGetFanSpeed = unsafe extern "C" fn(NvmlDevice, *mut u32) -> c_int;
type FnGetPstate = unsafe extern "C" fn(NvmlDevice, *mut u32) -> c_int;
type FnGetThrottleReasons = unsafe extern "C" fn(NvmlDevice, *mut u64) -> c_int;
type FnGetComputeCap = unsafe extern "C" fn(NvmlDevice, *mut c_int, *mut c_int) -> c_int;

#[derive(Debug, Clone)]
pub struct NvmlGpuTelemetry {
    pub index: u32,
    pub pci_bus_id: String,
    pub name: String,
    pub used_mib: u64,
    pub total_mib: u64,
    pub temp_c: Option<u32>,
    pub power_watts: Option<f32>,
    pub fan_pct: Option<u32>,
    pub pstate: Option<u32>,
    pub throttle_reasons: u64,
    pub compute_cap: Option<(u32, u32)>,
}

impl NvmlGpuTelemetry {
    /// Human-readable active throttle reasons (excluding benign `gpu_idle`).
    pub fn throttle_summary(&self) -> String {
        format_throttle_reasons(self.throttle_reasons)
    }

    /// Compact single-line status string for `crucible doctor` and `crucible --gpu` `/status`.
    pub fn format_compact(&self) -> String {
        if self.total_mib == 0 && self.power_watts.is_none() && self.temp_c.is_none() {
            return format!(
                "{}, {}, {} MiB (unattached/idle)",
                self.pci_bus_id, self.name, self.used_mib
            );
        }
        let p_str = self
            .pstate
            .map(|p| format!("P{p}"))
            .unwrap_or_else(|| "P?".into());
        let w_str = self
            .power_watts
            .map(|w| format!("{w:.0}W"))
            .unwrap_or_else(|| "?W".into());
        let t_str = self
            .temp_c
            .map(|t| format!("{t}C"))
            .unwrap_or_else(|| "?C".into());
        let f_str = self
            .fan_pct
            .map(|f| format!("fan {f}%"))
            .unwrap_or_else(|| "fan ?".into());
        let thr = self.throttle_summary();
        if thr == "none" || thr == "idle" {
            format!(
                "{}, {}, {}/{} MiB, {w_str}, {t_str}, {f_str}, {p_str}",
                self.pci_bus_id, self.name, self.used_mib, self.total_mib
            )
        } else {
            format!(
                "{}, {}, {}/{} MiB, {w_str}, {t_str}, {f_str}, {p_str}, throttle={thr}",
                self.pci_bus_id, self.name, self.used_mib, self.total_mib
            )
        }
    }
}

pub fn format_throttle_reasons(mask: u64) -> String {
    if mask == 0 {
        return "none".into();
    }
    let mut parts = Vec::new();
    if mask & NVML_THROTTLE_SW_POWER_CAP != 0 {
        parts.push("sw_pwr");
    }
    if mask & NVML_THROTTLE_HW_SLOWDOWN != 0 {
        parts.push("hw_slow");
    }
    if mask & NVML_THROTTLE_SW_THERMAL_SLOWDOWN != 0 {
        parts.push("sw_therm");
    }
    if mask & NVML_THROTTLE_HW_THERMAL_SLOWDOWN != 0 {
        parts.push("hw_therm");
    }
    if mask & NVML_THROTTLE_HW_POWER_BRAKE_SLOWDOWN != 0 {
        parts.push("pwr_brake");
    }
    if mask & NVML_THROTTLE_SYNC_BOOST != 0 {
        parts.push("sync_boost");
    }
    if mask & NVML_THROTTLE_APPLICATIONS_CLOCKS_SETTING != 0 {
        parts.push("app_clk");
    }
    if parts.is_empty() {
        if mask & NVML_THROTTLE_GPU_IDLE != 0 {
            "idle".into()
        } else {
            format!("0x{mask:x}")
        }
    } else {
        parts.join("+")
    }
}

pub struct NvmlProbe {
    handle: *mut c_void,
    shutdown: FnShutdown,
    get_count: FnGetCountV2,
    get_handle: FnGetHandleByIndexV2,
    get_name: FnGetName,
    get_pci: FnGetPciInfoV3,
    get_mem: FnGetMemoryInfo,
    get_mem_v2: Option<FnGetMemoryInfoV2>,
    get_temp: Option<FnGetTemperature>,
    get_power: Option<FnGetPowerUsage>,
    get_fan: Option<FnGetFanSpeed>,
    get_pstate: Option<FnGetPstate>,
    get_throttle: Option<FnGetThrottleReasons>,
    get_compute_cap: Option<FnGetComputeCap>,
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let p = dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

impl NvmlProbe {
    /// Open `libnvidia-ml.so.1` via `dlopen` and call `nvmlInit_v2()` (full attach).
    pub fn open() -> Result<Self, String> {
        Self::open_inner(false)
    }

    /// Open `libnvidia-ml.so.1` via `dlopen` with `NVML_INIT_FLAG_NO_ATTACH` (`< 5 ms`,
    /// never cold-boots unattached idle GPUs when persistence mode is off).
    pub fn open_no_attach() -> Result<Self, String> {
        Self::open_inner(true)
    }

    fn open_inner(no_attach: bool) -> Result<Self, String> {
        #[cfg(windows)]
        let candidates: [&[u8]; 1] = [b"nvml.dll\0"];
        #[cfg(not(windows))]
        let candidates: [&[u8]; 4] = [
            b"libnvidia-ml.so.1\0",
            b"/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1\0",
            b"/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1\0",
            b"/usr/lib64/libnvidia-ml.so.1\0",
        ];
        let mut handle = ptr::null_mut();
        for c in candidates {
            handle = unsafe { dlopen(c.as_ptr() as *const c_char, RTLD_LAZY | RTLD_LOCAL) };
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err("libnvidia-ml.so.1 not available".into());
        }

        let init_flags: Option<FnInitWithFlags> =
            unsafe { load_sym(handle, b"nvmlInitWithFlags\0") };
        let init: FnInitV2 = unsafe { load_sym(handle, b"nvmlInit_v2\0") }
            .or_else(|| unsafe { load_sym(handle, b"nvmlInit\0") })
            .ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlInit_v2 symbol".to_string()
            })?;
        let shutdown: FnShutdown = unsafe { load_sym(handle, b"nvmlShutdown\0") }.ok_or_else(|| {
            unsafe { dlclose(handle) };
            "missing nvmlShutdown symbol".to_string()
        })?;
        let get_count: FnGetCountV2 = unsafe { load_sym(handle, b"nvmlDeviceGetCount_v2\0") }
            .ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlDeviceGetCount_v2 symbol".to_string()
            })?;
        let get_handle: FnGetHandleByIndexV2 =
            unsafe { load_sym(handle, b"nvmlDeviceGetHandleByIndex_v2\0") }.ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlDeviceGetHandleByIndex_v2 symbol".to_string()
            })?;
        let get_name: FnGetName =
            unsafe { load_sym(handle, b"nvmlDeviceGetName\0") }.ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlDeviceGetName symbol".to_string()
            })?;
        let get_pci: FnGetPciInfoV3 = unsafe { load_sym(handle, b"nvmlDeviceGetPciInfo_v3\0") }
            .or_else(|| unsafe { load_sym(handle, b"nvmlDeviceGetPciInfo_v2\0") })
            .ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlDeviceGetPciInfo_v3 symbol".to_string()
            })?;
        let get_mem: FnGetMemoryInfo = unsafe { load_sym(handle, b"nvmlDeviceGetMemoryInfo\0") }
            .ok_or_else(|| {
                unsafe { dlclose(handle) };
                "missing nvmlDeviceGetMemoryInfo symbol".to_string()
            })?;

        let rc = if no_attach {
            if let Some(f) = init_flags {
                unsafe { f(NVML_INIT_FLAG_NO_ATTACH) }
            } else {
                unsafe { init() }
            }
        } else {
            unsafe { init() }
        };
        if rc != NVML_SUCCESS {
            unsafe { dlclose(handle) };
            return Err(format!("nvmlInit failed (rc={rc})"));
        }

        let get_mem_v2 = unsafe { load_sym(handle, b"nvmlDeviceGetMemoryInfo_v2\0") };
        let get_temp = unsafe { load_sym(handle, b"nvmlDeviceGetTemperature\0") };
        let get_power = unsafe { load_sym(handle, b"nvmlDeviceGetPowerUsage\0") };
        let get_fan = unsafe { load_sym(handle, b"nvmlDeviceGetFanSpeed\0") };
        let get_pstate = unsafe { load_sym(handle, b"nvmlDeviceGetPerformanceState\0") };
        let get_throttle =
            unsafe { load_sym(handle, b"nvmlDeviceGetCurrentClocksThrottleReasons\0") }
                .or_else(|| unsafe { load_sym(handle, b"nvmlDeviceGetCurrentClocksEventReasons\0") });
        let get_compute_cap =
            unsafe { load_sym(handle, b"nvmlDeviceGetCudaComputeCapability\0") };

        Ok(Self {
            handle,
            shutdown,
            get_count,
            get_handle,
            get_name,
            get_pci,
            get_mem,
            get_mem_v2,
            get_temp,
            get_power,
            get_fan,
            get_pstate,
            get_throttle,
            get_compute_cap,
        })
    }

    pub fn query_all(&self) -> Result<Vec<NvmlGpuTelemetry>, String> {
        let mut count: u32 = 0;
        let rc = unsafe { (self.get_count)(&mut count) };
        if rc != NVML_SUCCESS {
            return Err(format!("nvmlDeviceGetCount_v2 failed (rc={rc})"));
        }
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let mut dev: NvmlDevice = ptr::null_mut();
            if unsafe { (self.get_handle)(idx, &mut dev) } != NVML_SUCCESS {
                continue;
            }
            let mut name_buf = [0 as c_char; 96];
            let name = if unsafe { (self.get_name)(dev, name_buf.as_mut_ptr(), 96) } == NVML_SUCCESS
            {
                unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                "NVIDIA GPU".into()
            };

            let mut pci = NvmlPciInfo {
                bus_id_legacy: [0; 16],
                domain: 0,
                bus: 0,
                device: 0,
                pci_device_id: 0,
                pci_sub_system_id: 0,
                bus_id: [0; 32],
            };
            let pci_bus_id = if unsafe { (self.get_pci)(dev, &mut pci) } == NVML_SUCCESS {
                let nul = pci.bus_id.iter().position(|&b| b == 0).unwrap_or(32);
                let s = String::from_utf8_lossy(&pci.bus_id[..nul]).into_owned();
                if s.is_empty() {
                    format!("{:08X}:{:02X}:{:02X}.0", pci.domain, pci.bus, pci.device)
                } else {
                    s
                }
            } else {
                format!("gpu:{idx}")
            };

            let (used_mib, total_mib) = if let Some(f2) = self.get_mem_v2 {
                let mut m2 = NvmlMemoryV2 {
                    version: NVML_MEMORY_V2_VERSION,
                    ..Default::default()
                };
                if unsafe { f2(dev, &mut m2) } == NVML_SUCCESS {
                    (m2.used / (1024 * 1024), m2.total / (1024 * 1024))
                } else {
                    let mut mem = NvmlMemory::default();
                    if unsafe { (self.get_mem)(dev, &mut mem) } == NVML_SUCCESS {
                        (mem.used / (1024 * 1024), mem.total / (1024 * 1024))
                    } else {
                        (0, 0)
                    }
                }
            } else {
                let mut mem = NvmlMemory::default();
                if unsafe { (self.get_mem)(dev, &mut mem) } == NVML_SUCCESS {
                    (mem.used / (1024 * 1024), mem.total / (1024 * 1024))
                } else {
                    (0, 0)
                }
            };

            let temp_c = self.get_temp.and_then(|f| {
                let mut t = 0u32;
                (unsafe { f(dev, NVML_TEMPERATURE_GPU, &mut t) } == NVML_SUCCESS).then_some(t)
            });
            let power_watts = self.get_power.and_then(|f| {
                let mut mw = 0u32;
                (unsafe { f(dev, &mut mw) } == NVML_SUCCESS).then_some(mw as f32 / 1000.0)
            });
            let fan_pct = self.get_fan.and_then(|f| {
                let mut pct = 0u32;
                (unsafe { f(dev, &mut pct) } == NVML_SUCCESS).then_some(pct)
            });
            let pstate = self.get_pstate.and_then(|f| {
                let mut ps = 0u32;
                (unsafe { f(dev, &mut ps) } == NVML_SUCCESS).then_some(ps)
            });
            let throttle_reasons = self
                .get_throttle
                .and_then(|f| {
                    let mut mask = 0u64;
                    (unsafe { f(dev, &mut mask) } == NVML_SUCCESS).then_some(mask)
                })
                .unwrap_or(0);

            let compute_cap = self.get_compute_cap.and_then(|f| {
                let mut maj: c_int = 0;
                let mut min: c_int = 0;
                (unsafe { f(dev, &mut maj, &mut min) } == NVML_SUCCESS && maj > 0)
                    .then_some((maj as u32, min as u32))
            });

            out.push(NvmlGpuTelemetry {
                index: idx,
                pci_bus_id,
                name,
                used_mib,
                total_mib,
                temp_c,
                power_watts,
                fan_pct,
                pstate,
                throttle_reasons,
                compute_cap,
            });
        }
        Ok(out)
    }

    /// Convenience one-shot full-attach query (`dlopen` -> `nvmlInit_v2` -> query -> `nvmlShutdown`).
    pub fn snapshot() -> Result<Vec<NvmlGpuTelemetry>, String> {
        let probe = Self::open()?;
        probe.query_all()
    }

    /// Sub-15ms doctor snapshot: tries `NVML_INIT_FLAG_NO_ATTACH` first (`< 5 ms`, returns full
    /// live NVML telemetry for all already-attached GPUs without cold-booting idle GSPs), and
    /// merges any unattached idle NVIDIA GPUs from `/proc/driver/nvidia/gpus/*/information` (`< 1 ms`).
    pub fn doctor_snapshot() -> Vec<NvmlGpuTelemetry> {
        let mut live = Self::open_no_attach()
            .and_then(|p| p.query_all())
            .unwrap_or_default();
        let proc_gpus = query_proc_nvidia_gpus();
        for pg in proc_gpus {
            let norm = pg.pci_bus_id.to_ascii_lowercase();
            let already = live.iter().any(|g| {
                let gl = g.pci_bus_id.to_ascii_lowercase();
                gl == norm || gl.ends_with(&norm) || norm.ends_with(&gl)
            });
            if !already {
                live.push(pg);
            }
        }
        live.sort_by(|a, b| a.pci_bus_id.cmp(&b.pci_bus_id));
        live
    }
}

fn query_proc_nvidia_gpus() -> Vec<NvmlGpuTelemetry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/proc/driver/nvidia/gpus") else {
        return out;
    };
    let mut dirs: Vec<_> = rd.flatten().collect();
    dirs.sort_by_key(|e| e.file_name());
    for (idx, ent) in dirs.into_iter().enumerate() {
        let info_path = ent.path().join("information");
        let Ok(text) = std::fs::read_to_string(&info_path) else {
            continue;
        };
        let mut name = String::from("NVIDIA GPU");
        let mut bdf = ent.file_name().to_string_lossy().into_owned();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("Model:") {
                let s = rest.trim();
                if !s.is_empty() {
                    name = s.to_string();
                }
            } else if let Some(rest) = line.strip_prefix("Bus Location:") {
                let s = rest.trim();
                if !s.is_empty() {
                    bdf = s.to_string();
                }
            }
        }
        out.push(NvmlGpuTelemetry {
            index: idx as u32,
            pci_bus_id: bdf,
            name,
            used_mib: 0,
            total_mib: 0,
            temp_c: None,
            power_watts: None,
            fan_pct: None,
            pstate: None,
            throttle_reasons: NVML_THROTTLE_GPU_IDLE,
            compute_cap: None,
        });
    }
    out
}

impl Drop for NvmlProbe {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.shutdown)();
            if !self.handle.is_null() {
                let _ = dlclose(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_reason_formatter_covers_idle_none_and_active_bits() {
        assert_eq!(format_throttle_reasons(0), "none");
        assert_eq!(format_throttle_reasons(NVML_THROTTLE_GPU_IDLE), "idle");
        assert_eq!(
            format_throttle_reasons(NVML_THROTTLE_SW_POWER_CAP | NVML_THROTTLE_SW_THERMAL_SLOWDOWN),
            "sw_pwr+sw_therm"
        );
        let sample = NvmlGpuTelemetry {
            index: 0,
            pci_bus_id: "00000000:01:00.0".into(),
            name: "NVIDIA GeForce RTX 5090".into(),
            used_mib: 0,
            total_mib: 32607,
            temp_c: Some(36),
            power_watts: Some(28.5),
            fan_pct: Some(0),
            pstate: Some(8),
            throttle_reasons: NVML_THROTTLE_GPU_IDLE,
            compute_cap: Some((12, 0)),
        };
        let line = sample.format_compact();
        assert!(line.contains("0/32607 MiB"));
        assert!(line.contains("28W") || line.contains("29W"));
        assert!(line.contains("36C"));
        assert!(line.contains("P8"));
    }
}
