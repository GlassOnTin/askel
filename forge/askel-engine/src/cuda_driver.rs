//! Strictly isolated runtime `dlopen("libcuda.so.1")` Driver API wrapper for `forge/v17-verify`.
//!
//! Supports explicit multi-GPU device selection (hard-blocking `0000:49:00.0` to keep the VFIO
//! bare-metal slot untouched), `cuCtxSetCurrent`, page-locked pinned host memory, non-blocking
//! streams, `cuMemsetD32Async`, async HtoD/DtoH/DtoD transfers, and static CUDA Graphs
//! (`cuStreamBeginCapture_v2` -> `cuStreamEndCapture` -> `cuGraphInstantiateWithFlags` -> `cuGraphLaunch`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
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
unsafe fn dlopen(filename: *const c_char, _flags: c_int) -> *mut c_void {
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

type FnCuInit = unsafe extern "C" fn(c_uint) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuDeviceGetPciBusId = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxDestroy = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnCuMemsetD8 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemsetD32 = unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult;
type FnCuMemsetD32Async = unsafe extern "C" fn(CUdeviceptr, c_uint, usize, CUstream) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type FnCuStreamDestroy = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CUstream, c_int) -> CUresult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult;
type FnCuEventDestroy = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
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
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_pci: FnCuDeviceGetPciBusId,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_memset_d8: FnCuMemsetD8,
    cu_memset_d32: FnCuMemsetD32,
    cu_memset_d32_async: FnCuMemsetD32Async,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_launch_kernel: FnCuLaunchKernel,
}

impl CudaApi {
    pub fn load() -> Result<Self, String> {
        #[cfg(windows)]
        let soname = CString::new("nvcuda.dll").unwrap();
        #[cfg(not(windows))]
        let soname = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(soname.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if lib.is_null() {
            return Err("dlopen(\"libcuda.so.1\" / \"nvcuda.dll\") failed".into());
        }
        unsafe {
            Ok(Self {
                lib,
                cu_init: load_sym(lib, "cuInit")?,
                cu_device_get_count: load_sym(lib, "cuDeviceGetCount")?,
                cu_device_get: load_sym(lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                cu_device_get_pci: load_sym(lib, "cuDeviceGetPCIBusId")?,
                cu_ctx_create: load_sym(lib, "cuCtxCreate_v2")?,
                cu_ctx_set_current: load_sym(lib, "cuCtxSetCurrent")?,
                cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                cu_ctx_synchronize: load_sym(lib, "cuCtxSynchronize")?,
                cu_mem_get_info: load_sym(lib, "cuMemGetInfo_v2")?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                cu_mem_host_alloc: load_sym(lib, "cuMemHostAlloc")?,
                cu_mem_free_host: load_sym(lib, "cuMemFreeHost")?,
                cu_memset_d8: load_sym(lib, "cuMemsetD8_v2")?,
                cu_memset_d32: load_sym(lib, "cuMemsetD32_v2")?,
                cu_memset_d32_async: load_sym(lib, "cuMemsetD32Async")?,
                cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cu_memcpy_htod_async: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                cu_memcpy_dtoh_async: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                cu_memcpy_dtod_async: load_sym(lib, "cuMemcpyDtoDAsync_v2")?,
                cu_stream_create: load_sym(lib, "cuStreamCreate")?,
                cu_stream_destroy: load_sym(lib, "cuStreamDestroy_v2")?,
                cu_stream_synchronize: load_sym(lib, "cuStreamSynchronize")?,
                cu_stream_begin_capture: load_sym(lib, "cuStreamBeginCapture_v2")?,
                cu_stream_end_capture: load_sym(lib, "cuStreamEndCapture")?,
                cu_graph_instantiate_with_flags: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                cu_graph_launch: load_sym(lib, "cuGraphLaunch")?,
                cu_graph_exec_destroy: load_sym(lib, "cuGraphExecDestroy")?,
                cu_graph_destroy: load_sym(lib, "cuGraphDestroy")?,
                cu_event_create: load_sym(lib, "cuEventCreate")?,
                cu_event_destroy: load_sym(lib, "cuEventDestroy_v2")?,
                cu_event_record: load_sym(lib, "cuEventRecord")?,
                cu_event_synchronize: load_sym(lib, "cuEventSynchronize")?,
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
    /// Open a CUDA context on `ordinal`, refusing to touch `0000:49:00.0` (bare-metal VFIO slot).
    pub fn init_device(ordinal: i32, expected_bdf_substr: &str) -> Result<Self, String> {
        Self::init_device_inner(ordinal, expected_bdf_substr, false)
    }

    /// Open a CUDA context on `ordinal` for explicit multi-GPU topologies (including `0000:49:00.0`
    /// when released back to the `nvidia` driver for `3×` RTX 5090 `TriQwen4Engine` mode).
    pub fn init_device_allow_all(ordinal: i32, expected_bdf_substr: &str) -> Result<Self, String> {
        Self::init_device_inner(ordinal, expected_bdf_substr, true)
    }

    fn init_device_inner(
        ordinal: i32,
        expected_bdf_substr: &str,
        allow_49: bool,
    ) -> Result<Self, String> {
        let api = CudaApi::load()?;
        cu_check(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut count: c_int = 0;
        cu_check(unsafe { (api.cu_device_get_count)(&mut count) }, "cuDeviceGetCount")?;
        if ordinal < 0 || ordinal >= count {
            return Err(format!("requested GPU ordinal {ordinal}, only {count} visible"));
        }
        let mut dev: CUdevice = 0;
        cu_check(unsafe { (api.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;

        let mut name_buf = [0 as c_char; 128];
        cu_check(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 128, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut pci_buf = [0 as c_char; 32];
        cu_check(
            unsafe { (api.cu_device_get_pci)(pci_buf.as_mut_ptr(), 32, dev) },
            "cuDeviceGetPCIBusId",
        )?;
        let pci_bus_id = unsafe { CStr::from_ptr(pci_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let low = pci_bus_id.to_ascii_lowercase();
        if !allow_49 && low.contains("49:00.0") {
            return Err(format!("Safety abort: refusing to touch reserved GPU {pci_bus_id}"));
        }
        if !expected_bdf_substr.is_empty() && !low.contains(&expected_bdf_substr.to_ascii_lowercase()) {
            return Err(format!(
                "Safety abort: ordinal {ordinal} is {pci_bus_id}, expected {expected_bdf_substr}"
            ));
        }

        let mut ctx: CUcontext = ptr::null_mut();
        cu_check(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;
        Ok(Self {
            api,
            ctx,
            device_name,
            pci_bus_id,
        })
    }

    pub fn mem_info_bytes(&self) -> Result<(usize, usize), String> {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        cu_check(
            unsafe { (self.api.cu_mem_get_info)(&mut free_b, &mut total_b) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_b, total_b))
    }

    pub fn set_current(&self) -> Result<(), String> {
        cu_check(unsafe { (self.api.cu_ctx_set_current)(self.ctx) }, "cuCtxSetCurrent")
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

    pub fn create_stream<'a>(&'a self) -> Result<CudaStream<'a>, String> {
        let mut stream: CUstream = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(CudaStream { ctx: self, stream })
    }

    pub fn create_event<'a>(&'a self) -> Result<CudaEvent<'a>, String> {
        let mut ev: CUevent = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate",
        )?;
        Ok(CudaEvent { ctx: self, event: ev })
    }

    pub fn record_event(&self, ev: &CudaEvent<'_>, stream: CUstream) -> Result<(), String> {
        cu_check(unsafe { (self.api.cu_event_record)(ev.event, stream) }, "cuEventRecord")
    }

    pub fn sync_event(&self, ev: &CudaEvent<'_>) -> Result<(), String> {
        cu_check(unsafe { (self.api.cu_event_synchronize)(ev.event) }, "cuEventSynchronize")
    }

    pub fn begin_capture(&self, stream: CUstream) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn end_capture_and_instantiate<'a>(&'a self, stream: CUstream) -> Result<CudaGraphExec<'a>, String> {
        let mut graph: CUgraph = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_stream_end_capture)(stream, &mut graph) },
            "cuStreamEndCapture",
        )?;
        let mut exec: CUgraphExec = ptr::null_mut();
        let rc = unsafe { (self.api.cu_graph_instantiate_with_flags)(&mut exec, graph, 0) };
        unsafe {
            let _ = (self.api.cu_graph_destroy)(graph);
        }
        cu_check(rc, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec { ctx: self, exec })
    }

    pub fn launch_graph(&self, graph_exec: &CudaGraphExec<'_>, stream: CUstream) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_graph_launch)(graph_exec.exec, stream) },
            "cuGraphLaunch",
        )
    }

    pub fn alloc_pinned<'a, T: Copy>(&'a self, count: usize) -> Result<PinnedBuf<'a, T>, String> {
        let nbytes = (count * std::mem::size_of::<T>()).max(64);
        let mut host_ptr: *mut c_void = ptr::null_mut();
        cu_check(
            unsafe { (self.api.cu_mem_host_alloc)(&mut host_ptr, nbytes, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc",
        )?;
        unsafe {
            ptr::write_bytes(host_ptr as *mut u8, 0, nbytes);
        }
        Ok(PinnedBuf {
            ctx: self,
            ptr: host_ptr as *mut T,
            len: count,
            _marker: PhantomData,
        })
    }

    pub fn load_cubin<'a>(&'a self, cubin: &[u8]) -> Result<CudaModule<'a>, String> {
        self.set_current()?;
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
        // Default stream 0 does not implicitly synchronize with `CU_STREAM_NON_BLOCKING` streams!
        self.stream_sync(ptr::null_mut())?;
        Ok(DevBuf {
            ctx: self,
            ptr: ptr_dev,
            len: alloc_len,
        })
    }

    pub fn alloc_uninit<'a>(&'a self, len: usize) -> Result<DevBuf<'a>, String> {
        let alloc_len = len.max(16);
        let mut ptr_dev: CUdeviceptr = 0;
        cu_check(
            unsafe { (self.api.cu_mem_alloc)(&mut ptr_dev, alloc_len) },
            "cuMemAlloc_v2",
        )?;
        Ok(DevBuf {
            ctx: self,
            ptr: ptr_dev,
            len: alloc_len,
        })
    }

    pub fn memset_u32(&self, dst: &DevBuf<'_>, val: u32, count: usize) -> Result<(), String> {
        if count * 4 > dst.len {
            return Err("memset_u32 overflow".into());
        }
        cu_check(
            unsafe { (self.api.cu_memset_d32)(dst.ptr, val, count) },
            "cuMemsetD32_v2",
        )?;
        self.stream_sync(ptr::null_mut())
    }

    pub fn memset_u32_async(
        &self,
        dst: &DevBuf<'_>,
        val: u32,
        count: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if count * 4 > dst.len {
            return Err("memset_u32_async overflow".into());
        }
        cu_check(
            unsafe { (self.api.cu_memset_d32_async)(dst.ptr, val, count, stream) },
            "cuMemsetD32Async",
        )
    }

    pub fn memset_u32_ptr_async(
        &self,
        dst_ptr: CUdeviceptr,
        val: u32,
        count: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_memset_d32_async)(dst_ptr, val, count, stream) },
            "cuMemsetD32Async",
        )
    }

    pub fn memset_zero(&self, dst: &DevBuf<'_>) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_memset_d8)(dst.ptr, 0, dst.len) },
            "cuMemsetD8_v2",
        )?;
        self.stream_sync(ptr::null_mut())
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
            self.stream_sync(ptr::null_mut())?;
        }
        Ok(DevBuf {
            ctx: self,
            ptr: ptr_dev,
            len: alloc_len,
        })
    }

    pub fn upload_f32<'a>(&'a self, data: &[f32]) -> Result<DevBuf<'a>, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes)
    }

    pub fn copy_htod_sync<T: Copy>(&self, dst_ptr: CUdeviceptr, src: &[T]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        cu_check(
            unsafe { (self.api.cu_memcpy_htod)(dst_ptr, src.as_ptr() as *const c_void, nbytes) },
            "cuMemcpyHtoD_v2",
        )?;
        self.stream_sync(ptr::null_mut())
    }

    pub fn copy_dtoh_sync<T: Copy>(&self, dst: &mut [T], src_ptr: CUdeviceptr) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        cu_check(
            unsafe { (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src_ptr, nbytes) },
            "cuMemcpyDtoH_v2",
        )
    }

    pub fn copy_htod_async<T: Copy>(
        &self,
        dst_ptr: CUdeviceptr,
        src: &[T],
        stream: CUstream,
    ) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        cu_check(
            unsafe {
                (self.api.cu_memcpy_htod_async)(dst_ptr, src.as_ptr() as *const c_void, nbytes, stream)
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn copy_dtoh_async<T: Copy>(
        &self,
        dst: &mut [T],
        src_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        cu_check(
            unsafe {
                (self.api.cu_memcpy_dtoh_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    src_ptr,
                    nbytes,
                    stream,
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }

    pub fn copy_dtod_async(
        &self,
        dst: &DevBuf<'_>,
        src: &DevBuf<'_>,
        nbytes: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if nbytes > dst.len || nbytes > src.len {
            return Err(format!(
                "copy_dtod_async overflow: {nbytes} > dst({}) or src({})",
                dst.len, src.len
            ));
        }
        cu_check(
            unsafe { (self.api.cu_memcpy_dtod_async)(dst.ptr, src.ptr, nbytes, stream) },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    pub fn copy_dtod_ptr_async(
        &self,
        dst_ptr: CUdeviceptr,
        src_ptr: CUdeviceptr,
        nbytes: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_memcpy_dtod_async)(dst_ptr, src_ptr, nbytes, stream) },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    pub fn stream_sync(&self, stream: CUstream) -> Result<(), String> {
        cu_check(
            unsafe { (self.api.cu_stream_synchronize)(stream) },
            "cuStreamSynchronize",
        )
    }

    #[allow(dead_code)]
    pub fn sync(&self) -> Result<(), String> {
        cu_check(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    pub fn launch_on(
        &self,
        stream: CUstream,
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
                    stream,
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
                let _ = (self.api.cu_ctx_set_current)(self.ctx);
                let _ = (self.api.cu_ctx_synchronize)();
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

pub struct CudaStream<'a> {
    ctx: &'a CudaContext,
    pub stream: CUstream,
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (self.ctx.api.cu_stream_synchronize)(self.stream);
                let _ = (self.ctx.api.cu_stream_destroy)(self.stream);
            }
            self.stream = ptr::null_mut();
        }
    }
}

pub struct CudaEvent<'a> {
    ctx: &'a CudaContext,
    pub event: CUevent,
}

impl Drop for CudaEvent<'_> {
    fn drop(&mut self) {
        if !self.event.is_null() {
            unsafe {
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (self.ctx.api.cu_event_destroy)(self.event);
            }
            self.event = ptr::null_mut();
        }
    }
}

pub struct CudaGraphExec<'a> {
    ctx: &'a CudaContext,
    pub exec: CUgraphExec,
}

impl Drop for CudaGraphExec<'_> {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (self.ctx.api.cu_graph_exec_destroy)(self.exec);
            }
            self.exec = ptr::null_mut();
        }
    }
}

pub struct PinnedBuf<'a, T: Copy> {
    ctx: &'a CudaContext,
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> PinnedBuf<'_, T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for PinnedBuf<'_, T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (self.ctx.api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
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
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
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
                let _ = (self.ctx.api.cu_ctx_set_current)(self.ctx.ctx);
                let _ = (self.ctx.api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}
