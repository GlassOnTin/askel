//! Strictly isolated runtime `dlopen("libcuda.so.1")` Driver API wrapper for Plane C
//! (`0000:01:00.0`, `CUDA_VISIBLE_DEVICES=0`) verification in `forge/v13-verify`.
//!
//! `crucible-runtime` never imports or links this module (`0` `libcuda`, `0` `libpython`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetPciBusId = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type FnCuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyDtoD = unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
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

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("libcuda.so.1 missing symbol '{name}'"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn cu_check(rc: CUresult, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed with CUresult={rc}"))
    }
}

pub struct CudaApi {
    lib: *mut c_void,
    cu_init: FnCuInit,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_pci: FnCuDeviceGetPciBusId,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memset_d8: FnCuMemsetD8,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_dtod: FnCuMemcpyDtoD,
    cu_launch_kernel: FnCuLaunchKernel,
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        let soname = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(soname.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if lib.is_null() {
            return Err("dlopen(\"libcuda.so.1\") failed".into());
        }
        unsafe {
            Ok(Self {
                lib,
                cu_init: load_sym(lib, "cuInit")?,
                cu_device_get: load_sym(lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                cu_device_get_pci: load_sym(lib, "cuDeviceGetPCIBusId")?,
                cu_ctx_create: load_sym(lib, "cuCtxCreate_v2")?,
                cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize")?,
                cu_mem_get_info: load_sym(lib, "cuMemGetInfo_v2")?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                cu_memset_d8: load_sym(lib, "cuMemsetD8_v2")?,
                cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cu_memcpy_dtod: load_sym(lib, "cuMemcpyDtoD_v2")?,
                cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
            })
        }
    }
}

impl Drop for CudaApi {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            unsafe {
                let _ = dlclose(self.lib);
            }
            self.lib = ptr::null_mut();
        }
    }
}

pub struct CudaContext {
    pub api: CudaApi,
    ctx: CUcontext,
    pub device_name: String,
    pub pci_bus_id: String,
}

impl CudaContext {
    pub fn init_device0() -> Result<Self, String> {
        let api = CudaApi::load()?;
        cu_check(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut dev: CUdevice = 0;
        cu_check(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet(0)")?;

        let mut name_buf = [0i8; 128];
        cu_check(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 128, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut pci_buf = [0i8; 32];
        cu_check(
            unsafe { (api.cu_device_get_pci)(pci_buf.as_mut_ptr(), 32, dev) },
            "cuDeviceGetPCIBusId",
        )?;
        let pci_bus_id = unsafe { CStr::from_ptr(pci_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut ctx: CUcontext = ptr::null_mut();
        cu_check(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;
        Ok(Self {
            api,
            ctx,
            device_name,
            pci_bus_id,
        })
    }

    pub fn mem_info_mib(&self) -> Result<(f64, f64), String> {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        cu_check(
            unsafe { (self.api.cu_mem_get_info)(&mut free_b, &mut total_b) },
            "cuMemGetInfo_v2",
        )?;
        let used_mib = (total_b.saturating_sub(free_b)) as f64 / (1024.0 * 1024.0);
        let total_mib = total_b as f64 / (1024.0 * 1024.0);
        Ok((used_mib, total_mib))
    }

    pub fn load_cubin<'a>(&'a self, cubin: &[u8]) -> Result<CudaModule<'a>, String> {
        let mut module: CUmodule = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_module_load_data)(&mut module, cubin.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(CudaModule { ctx: self, module })
    }

    pub fn alloc_zeroed<'a>(&'a self, len: usize) -> Result<DevBuf<'a>, String> {
        let alloc_len = len.max(16);
        let mut ptr_dev: CUdeviceptr = 0;
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut ptr_dev, alloc_len) },
            "cuMemAlloc_v2",
        )?;
        cu_check(
            unsafe { (self.api.cu_memset_d8)(ptr_dev, 0, alloc_len) },
            "cuMemsetD8_v2",
        )?;
        Ok(DevBuf {
            ctx: self,
            ptr: ptr_dev,
            len: alloc_len,
        })
    }

    pub fn upload_bytes<'a>(&'a self, data: &[u8]) -> Result<DevBuf<'a>, String> {
        let alloc_len = data.len().max(16);
        let mut ptr_dev: CUdeviceptr = 0;
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut ptr_dev, alloc_len) },
            "cuMemAlloc_v2",
        )?;
        if !data.is_empty() {
            cu_check(
                unsafe {
                    (self.api.cu_memcpy_htod)(ptr_dev, data.as_ptr() as *const c_void, data.len())
                },
                "cuMemcpyHtoD_v2",
            )?;
        }
        Ok(DevBuf {
            ctx: self,
            ptr: ptr_dev,
            len: alloc_len,
        })
    }

    pub fn copy_htod_f32(&self, dst: &DevBuf<'_>, data: &[f32]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes > dst.len {
            return Err(format!("copy_htod_f32 overflow: {nbytes} > {}", dst.len));
        }
        cu_check(
            unsafe { (self.api.cu_memcpy_htod)(dst.ptr, data.as_ptr() as *const c_void, nbytes) },
            "cuMemcpyHtoD_v2(f32)",
        )
    }

    pub fn copy_dtoh_f32(&self, src: &DevBuf<'_>, dst: &mut [f32]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes > src.len {
            return Err(format!("copy_dtoh_f32 overflow: {nbytes} > {}", src.len));
        }
        cu_check(
            unsafe { (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src.ptr, nbytes) },
            "cuMemcpyDtoH_v2(f32)",
        )
    }

    pub fn copy_dtoh_i32(&self, src: &DevBuf<'_>, dst: &mut [i32]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes > src.len {
            return Err(format!("copy_dtoh_i32 overflow: {nbytes} > {}", src.len));
        }
        cu_check(
            unsafe { (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src.ptr, nbytes) },
            "cuMemcpyDtoH_v2(i32)",
        )
    }

    pub fn copy_dtod(&self, dst: &DevBuf<'_>, src: &DevBuf<'_>, nbytes: usize) -> Result<(), String> {
        if nbytes > dst.len || nbytes > src.len {
            return Err(format!(
                "copy_dtod overflow: {nbytes} > dst({}) or src({})",
                dst.len, src.len
            ));
        }
        cu_check(
            unsafe { (self.api.cu_memcpy_dtod)(dst.ptr, src.ptr, nbytes) },
            "cuMemcpyDtoD_v2",
        )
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
