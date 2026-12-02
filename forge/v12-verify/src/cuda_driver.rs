//! Minimal pure-Rust `dlopen("libcuda.so.1")` CUDA Driver API wrapper strictly isolated inside
//! the `crucible-v12-verify` Plane C (`0000:01:00.0`) parity harness.
//!
//! `crucible-runtime` NEVER links or loads this module or `libcuda.so.1`.
//! All GPU allocations, modules, events, and contexts are RAII-cleaned on Drop so `nvidia-smi`
//! returns cleanly to `0 MiB` VRAM on exit.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;

const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetPciBusId = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type FnCuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventDestroy = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;

pub struct CudaApi {
    cu_init: FnCuInit,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_pci_bus_id: FnCuDeviceGetPciBusId,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memset_d8: FnCuMemsetD8,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_elapsed_time: FnCuEventElapsedTime,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(lib, c.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("dlsym({name}) failed"));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

fn cu_check(res: CUresult, op: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("CUDA Driver API {op} failed with CUresult={res}"))
    }
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let lib_name = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(lib_name.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen(libcuda.so.1) failed: {err}"));
        }
        unsafe {
            Ok(Self {
                cu_init: load_sym(lib, "cuInit")?,
                cu_device_get: load_sym(lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                cu_device_get_pci_bus_id: load_sym(lib, "cuDeviceGetPCIBusId")?,
                cu_ctx_create: load_sym(lib, "cuCtxCreate_v2")?,
                cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize")?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                cu_memset_d8: load_sym(lib, "cuMemsetD8_v2")?,
                cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
                cu_event_create: load_sym(lib, "cuEventCreate")?,
                cu_event_destroy: load_sym(lib, "cuEventDestroy_v2")?,
                cu_event_record: load_sym(lib, "cuEventRecord")?,
                cu_event_synchronize: load_sym(lib, "cuEventSynchronize")?,
                cu_event_elapsed_time: load_sym(lib, "cuEventElapsedTime")?,
            })
        }
    }
}

pub struct CudaContext {
    pub api: CudaApi,
    pub ctx: CUcontext,
    pub device_name: String,
    pub pci_bus_id: String,
}

impl CudaContext {
    pub fn init_device0() -> Result<Self, String> {
        let api = CudaApi::load()?;
        cu_check(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut dev: CUdevice = 0;
        cu_check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet(0)")?;

        let mut name_buf = [0u8; 128];
        cu_check(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = CStr::from_bytes_until_nul(&name_buf)
            .unwrap()
            .to_string_lossy()
            .into_owned();

        let mut pci_buf = [0u8; 64];
        cu_check(
            unsafe { (api.cu_device_get_pci_bus_id)(pci_buf.as_mut_ptr() as *mut c_char, 64, dev) },
            "cuDeviceGetPCIBusId",
        )?;
        let pci_bus_id = CStr::from_bytes_until_nul(&pci_buf)
            .unwrap()
            .to_string_lossy()
            .into_owned();

        let mut ctx: CUcontext = ptr::null_mut();
        cu_check(
            unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) },
            "cuCtxCreate_v2",
        )?;

        Ok(Self {
            api,
            ctx,
            device_name,
            pci_bus_id,
        })
    }

    pub fn load_cubin(&self, cubin: &[u8]) -> Result<CudaModule<'_>, String> {
        let mut module: CUmodule = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_module_load_data)(&mut module, cubin.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(CudaModule { ctx: self, module })
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevBuf<'_>, String> {
        let mut dptr: CUdeviceptr = 0;
        let alloc_sz = bytes.max(4);
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut dptr, alloc_sz) },
            "cuMemAlloc_v2",
        )?;
        Ok(DevBuf {
            ctx: self,
            ptr: dptr,
            len: bytes,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<DevBuf<'_>, String> {
        let buf = self.alloc(bytes)?;
        if bytes > 0 {
            cu_check(
                unsafe { (self.api.cu_memset_d8)(buf.ptr, 0, bytes) },
                "cuMemsetD8_v2",
            )?;
        }
        Ok(buf)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<DevBuf<'_>, String> {
        let buf = self.alloc(data.len())?;
        if !data.is_empty() {
            cu_check(
                unsafe { (self.api.cu_memcpy_htod)(buf.ptr, data.as_ptr() as *const c_void, data.len()) },
                "cuMemcpyHtoD_v2",
            )?;
        }
        Ok(buf)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<DevBuf<'_>, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes)
    }

    pub fn copy_htod_f32(&self, dst: &DevBuf<'_>, data: &[f32]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes > dst.len {
            return Err(format!("upload_f32 overflow: {nbytes} > {}", dst.len));
        }
        cu_check(
            unsafe {
                (self.api.cu_memcpy_htod)(
                    dst.ptr,
                    data.as_ptr() as *const c_void,
                    nbytes,
                )
            },
            "cuMemcpyHtoD_v2(f32)",
        )
    }

    pub fn download_f32(&self, src: &DevBuf<'_>, count: usize) -> Result<Vec<f32>, String> {
        let nbytes = count * std::mem::size_of::<f32>();
        if nbytes > src.len {
            return Err(format!("download_f32 overflow: {nbytes} > {}", src.len));
        }
        let mut out = vec![0.0f32; count];
        cu_check(
            unsafe {
                (self.api.cu_memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    nbytes,
                )
            },
            "cuMemcpyDtoH_v2(f32)",
        )?;
        Ok(out)
    }

    pub fn download_i32(&self, src: &DevBuf<'_>, count: usize) -> Result<Vec<i32>, String> {
        let nbytes = count * std::mem::size_of::<i32>();
        if nbytes > src.len {
            return Err(format!("download_i32 overflow: {nbytes} > {}", src.len));
        }
        let mut out = vec![0i32; count];
        cu_check(
            unsafe {
                (self.api.cu_memcpy_dtoh)(
                    out.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    nbytes,
                )
            },
            "cuMemcpyDtoH_v2(i32)",
        )?;
        Ok(out)
    }

    pub fn download_u8(&self, src: &DevBuf<'_>, count: usize) -> Result<Vec<u8>, String> {
        if count > src.len {
            return Err(format!("download_u8 overflow: {count} > {}", src.len));
        }
        let mut out = vec![0u8; count];
        cu_check(
            unsafe { (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, src.ptr, count) },
            "cuMemcpyDtoH_v2(u8)",
        )?;
        Ok(out)
    }

    pub fn sync(&self) -> Result<(), String> {
        cu_check(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    pub fn launch(
        &self,
        func: CUfunction,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        cu_check(
            unsafe {
                (self.api.cu_launch_kernel)(
                    func,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    smem,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// Time a closure of GPU launches using hardware CUDA events (`µs`).
    pub fn time_us<F: FnMut() -> Result<(), String>>(
        &self,
        iters: usize,
        mut f: F,
    ) -> Result<f64, String> {
        let mut ev0: CUevent = ptr::null_mut();
        let mut ev1: CUevent = ptr::null_mut();
        cu_check(unsafe { (self.api.cu_event_create)(&mut ev0, 0) }, "cuEventCreate")?;
        cu_check(unsafe { (self.api.cu_event_create)(&mut ev1, 0) }, "cuEventCreate")?;
        let res = (|| -> Result<f64, String> {
            // Warmup
            f()?;
            self.sync()?;
            cu_check(unsafe { (self.api.cu_event_record)(ev0, ptr::null_mut()) }, "cuEventRecord")?;
            for _ in 0..iters {
                f()?;
            }
            cu_check(unsafe { (self.api.cu_event_record)(ev1, ptr::null_mut()) }, "cuEventRecord")?;
            cu_check(unsafe { (self.api.cu_event_synchronize)(ev1) }, "cuEventSynchronize")?;
            let mut ms = 0.0f32;
            cu_check(
                unsafe { (self.api.cu_event_elapsed_time)(&mut ms, ev0, ev1) },
                "cuEventElapsedTime",
            )?;
            Ok((ms as f64) * 1000.0 / (iters as f64))
        })();
        unsafe {
            let _ = (self.api.cu_event_destroy)(ev0);
            let _ = (self.api.cu_event_destroy)(ev1);
        }
        res
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.api.cu_ctx_synchronize)();
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

pub struct CudaModule<'a> {
    ctx: &'a CudaContext,
    module: CUmodule,
}

impl<'a> CudaModule<'a> {
    pub fn get_fn(&self, name: &str) -> Result<CUfunction, String> {
        let cname = CString::new(name).unwrap();
        let mut f: CUfunction = ptr::null_mut();
        cu_check(
            unsafe { (self.ctx.api.cu_module_get_function)(&mut f, self.module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(f)
    }
}

impl Drop for CudaModule<'_> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.ctx.api.cu_module_unload)(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}

pub struct DevBuf<'a> {
    ctx: &'a CudaContext,
    pub ptr: CUdeviceptr,
    pub len: usize,
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.ctx.api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}
