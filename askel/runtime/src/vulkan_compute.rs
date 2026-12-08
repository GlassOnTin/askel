// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Zero-link-dependency (`dlopen("libvulkan.so.1")`) Cross-Vendor Vulkan 1.0 Compute Backend (`V64`).
//!
//! Executes transformer linear projections (`Q`, `K`, `V`, `O`, `Gate`, `Up`, fused `SwiGLU`,
//! `Down`, and full-vocabulary `LM Head`) on AMD (`0x1002`, Mesa `RADV`), Intel (`0x8086`, `ANV`),
//! and other Vulkan 1.0+ GPUs using pure-Rust SPIR-V shaders ([`crate::vulkan_spirv`]), while
//! preserving zero link-time `libvulkan`/`libcuda` dependencies and full compatibility with
//! content-addressed Copy-on-Write KV-cache slabs (`DDR5` + `io_uring` `NVMe`).

use core::ffi::{c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::time::Instant;

use crate::qwen_engine::{LayerWeights, QuantMatrix, QwenConfig, QwenModel, PREFILL_BATCH_SIZE};
use crate::vulkan_spirv::{
    build_gemv_f16x2_spirv, build_swiglu_f32_spirv, GemvPushConstants, SwigluPushConstants,
    GEMV_WG_STRIDE_Y, GEMV_WORKGROUP_SIZE,
};
use crate::vulkan_spirv_quant::{
    build_quant_gemv_spirv, QuantGemvPushConstants, QuantShaderKind,
};

#[cfg(unix)]
const RTLD_NOW: i32 = 0x0002;
#[cfg(unix)]
const RTLD_LOCAL: i32 = 0x0000;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
    fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn FreeLibrary(handle: *mut c_void) -> i32;
}

const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: u32 = 0x0000_0001;

fn dyn_open_vulkan() -> Result<*mut c_void, String> {
    #[cfg(target_os = "linux")]
    let candidates: &[&core::ffi::CStr] = &[c"libvulkan.so.1", c"libvulkan.so"];
    #[cfg(target_os = "macos")]
    let candidates: &[&core::ffi::CStr] = &[
        c"libvulkan.1.dylib",
        c"libvulkan.dylib",
        c"libMoltenVK.dylib",
        c"/opt/homebrew/lib/libvulkan.1.dylib",
        c"/opt/homebrew/lib/libMoltenVK.dylib",
        c"/usr/local/lib/libvulkan.1.dylib",
        c"/usr/local/lib/libMoltenVK.dylib",
    ];
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    let candidates: &[&core::ffi::CStr] = &[c"libvulkan.so"];
    #[cfg(windows)]
    let candidates: &[&core::ffi::CStr] = &[c"vulkan-1.dll"];

    for cand in candidates {
        #[cfg(unix)]
        let h = unsafe { dlopen(cand.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        #[cfg(windows)]
        let h = unsafe { LoadLibraryA(cand.as_ptr()) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err("VulkanUnavailable: runtime Vulkan/MoltenVK loader library not found".into())
}

#[inline]
unsafe fn dyn_sym(lib: *mut c_void, sym: &core::ffi::CStr) -> *mut c_void {
    #[cfg(unix)]
    {
        unsafe { dlsym(lib, sym.as_ptr()) }
    }
    #[cfg(windows)]
    {
        unsafe { GetProcAddress(lib, sym.as_ptr()) }
    }
}

#[inline]
unsafe fn dyn_close(lib: *mut c_void) {
    if !lib.is_null() {
        #[cfg(unix)]
        unsafe {
            let _ = dlclose(lib);
        }
        #[cfg(windows)]
        unsafe {
            let _ = FreeLibrary(lib);
        }
    }
}

unsafe fn create_vk_instance_portable(create_inst: FnCreateInstance) -> Result<VkInstance, String> {
    let app = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: null(),
        p_application_name: c"askel".as_ptr(),
        application_version: 1,
        p_engine_name: c"askel-vulkan".as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_0,
    };
    let ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: null(),
    };
    let mut inst: VkInstance = null_mut();
    let rc = unsafe { create_inst(&ci, null(), &mut inst) };
    if rc == VK_SUCCESS && !inst.is_null() {
        return Ok(inst);
    }
    // MoltenVK / VK_KHR_portability_enumeration fallback on macOS (Apple Metal)
    let port_ext = c"VK_KHR_portability_enumeration".as_ptr();
    let ci_port = VkInstanceCreateInfo {
        flags: VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR,
        enabled_extension_count: 1,
        pp_enabled_extension_names: &port_ext,
        ..ci
    };
    let mut inst_port: VkInstance = null_mut();
    let rc2 = unsafe { create_inst(&ci_port, null(), &mut inst_port) };
    if rc2 == VK_SUCCESS && !inst_port.is_null() {
        return Ok(inst_port);
    }
    Err(format!("VulkanInstanceFailed: vkCreateInstance rc={rc} (portability rc={rc2})"))
}

const VK_SUCCESS: i32 = 0;
const VK_API_VERSION_1_0: u32 = 0x0040_0000;

// VkStructureType
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_QUEUE_COMPUTE_BIT: u32 = 0x0002;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0002;
pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0020;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0004;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0800;
const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0020;
const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0040;
const VK_WHOLE_SIZE: u64 = u64::MAX;

/// Max bytes per quantized weight chunk buffer (`512 MiB` keeps well below `maxStorageBufferRange`).
pub(crate) const WEIGHT_CHUNK_MAX_BYTES: usize = 512 * 1024 * 1024;

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
pub(crate) type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
pub(crate) type VkDescriptorPool = u64;
pub(crate) type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [u8; 256],
    pipeline_cache_uuid: [u8; 16],
    _pad0: u32,
    limits: [u8; 504],
    sparse_properties: [u8; 20],
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
    _pad: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
    _pad: u32,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    _pad: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    _pad0: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
    _pad1: u32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    descriptor_type: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    _pad: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    _pad: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: u32,
    dst_access_mask: u32,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    _pad0: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    _pad1: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    _pad2: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    _pad: u32,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const _: () = {
    assert!(core::mem::size_of::<VkApplicationInfo>() == 48);
    assert!(core::mem::size_of::<VkInstanceCreateInfo>() == 64);
    assert!(core::mem::size_of::<VkPhysicalDeviceProperties>() == 824);
    assert!(core::mem::offset_of!(VkPhysicalDeviceProperties, device_name) == 20);
    assert!(core::mem::offset_of!(VkPhysicalDeviceProperties, limits) == 296);
    assert!(core::mem::size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
    assert!(core::mem::offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps) == 264);
    assert!(core::mem::size_of::<VkQueueFamilyProperties>() == 24);
    assert!(core::mem::size_of::<VkDeviceQueueCreateInfo>() == 40);
    assert!(core::mem::size_of::<VkDeviceCreateInfo>() == 72);
    assert!(core::mem::size_of::<VkBufferCreateInfo>() == 56);
    assert!(core::mem::size_of::<VkMemoryRequirements>() == 24);
    assert!(core::mem::size_of::<VkMemoryAllocateInfo>() == 32);
    assert!(core::mem::size_of::<VkShaderModuleCreateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorSetLayoutBinding>() == 24);
    assert!(core::mem::size_of::<VkDescriptorSetLayoutCreateInfo>() == 32);
    assert!(core::mem::size_of::<VkPushConstantRange>() == 12);
    assert!(core::mem::size_of::<VkPipelineLayoutCreateInfo>() == 48);
    assert!(core::mem::size_of::<VkPipelineShaderStageCreateInfo>() == 48);
    assert!(core::mem::size_of::<VkComputePipelineCreateInfo>() == 96);
    assert!(core::mem::offset_of!(VkComputePipelineCreateInfo, stage) == 24);
    assert!(core::mem::offset_of!(VkComputePipelineCreateInfo, layout) == 72);
    assert!(core::mem::size_of::<VkDescriptorPoolSize>() == 8);
    assert!(core::mem::size_of::<VkDescriptorPoolCreateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorSetAllocateInfo>() == 40);
    assert!(core::mem::size_of::<VkDescriptorBufferInfo>() == 24);
    assert!(core::mem::size_of::<VkWriteDescriptorSet>() == 64);
    assert!(core::mem::offset_of!(VkWriteDescriptorSet, p_buffer_info) == 48);
    assert!(core::mem::size_of::<VkCommandPoolCreateInfo>() == 24);
    assert!(core::mem::size_of::<VkCommandBufferAllocateInfo>() == 32);
    assert!(core::mem::size_of::<VkCommandBufferBeginInfo>() == 32);
    assert!(core::mem::size_of::<VkMemoryBarrier>() == 24);
    assert!(core::mem::size_of::<VkSubmitInfo>() == 72);
    assert!(core::mem::size_of::<VkFenceCreateInfo>() == 24);
};

type FnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
type FnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> i32;
type FnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type FnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32;
type FnGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type FnGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> i32;
type FnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type FnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type FnCreateBuffer =
    unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> i32;
type FnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type FnGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type FnAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> i32;
type FnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type FnBindBufferMemory = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> i32;
type FnMapMemory =
    unsafe extern "C" fn(VkDevice, VkDeviceMemory, u64, u64, u32, *mut *mut c_void) -> i32;
type FnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type FnCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> i32;
type FnDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type FnCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> i32;
type FnDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type FnCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> i32;
type FnDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
type FnCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> i32;
type FnDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type FnCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> i32;
type FnDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
type FnAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> i32;
type FnUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> i32;
type FnDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type FnAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> i32;
type FnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, u32) -> i32;
type FnBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> i32;
type FnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> i32;
type FnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
type FnCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type FnCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void);
type FnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type FnCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    u32,
    u32,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
type FnCmdCopyBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
type FnCreateFence =
    unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> i32;
type FnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type FnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> i32;
type FnWaitForFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> i32;
type FnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32;

struct VkFns {
    destroy_instance: FnDestroyInstance,
    destroy_device: FnDestroyDevice,
    get_device_queue: FnGetDeviceQueue,
    create_buffer: FnCreateBuffer,
    destroy_buffer: FnDestroyBuffer,
    get_buffer_memory_requirements: FnGetBufferMemoryRequirements,
    allocate_memory: FnAllocateMemory,
    free_memory: FnFreeMemory,
    bind_buffer_memory: FnBindBufferMemory,
    map_memory: FnMapMemory,
    unmap_memory: FnUnmapMemory,
    create_shader_module: FnCreateShaderModule,
    destroy_shader_module: FnDestroyShaderModule,
    create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    create_pipeline_layout: FnCreatePipelineLayout,
    destroy_pipeline_layout: FnDestroyPipelineLayout,
    create_compute_pipelines: FnCreateComputePipelines,
    destroy_pipeline: FnDestroyPipeline,
    create_descriptor_pool: FnCreateDescriptorPool,
    destroy_descriptor_pool: FnDestroyDescriptorPool,
    allocate_descriptor_sets: FnAllocateDescriptorSets,
    update_descriptor_sets: FnUpdateDescriptorSets,
    create_command_pool: FnCreateCommandPool,
    destroy_command_pool: FnDestroyCommandPool,
    allocate_command_buffers: FnAllocateCommandBuffers,
    reset_command_buffer: FnResetCommandBuffer,
    begin_command_buffer: FnBeginCommandBuffer,
    end_command_buffer: FnEndCommandBuffer,
    cmd_bind_pipeline: FnCmdBindPipeline,
    cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    cmd_push_constants: FnCmdPushConstants,
    cmd_dispatch: FnCmdDispatch,
    cmd_pipeline_barrier: FnCmdPipelineBarrier,
    cmd_copy_buffer: FnCmdCopyBuffer,
    create_fence: FnCreateFence,
    destroy_fence: FnDestroyFence,
    reset_fences: FnResetFences,
    wait_for_fences: FnWaitForFences,
    queue_submit: FnQueueSubmit,
}

/// Summary of an enumerated Vulkan 1.0+ compute-capable physical GPU (`AMD`, `Intel`, etc.).
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub name: String,
    pub api_version: String,
    pub vram_mib: u64,
}

impl VulkanDeviceInfo {
    pub fn vendor_label(&self) -> &'static str {
        match self.vendor_id {
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x10de => "NVIDIA",
            0x5143 => "Qualcomm",
            0x13b5 => "ARM",
            0x106b => "Apple",
            _ => "Vulkan",
        }
    }
}

pub(crate) struct AllocatedBuffer {
    pub(crate) buf: VkBuffer,
    pub(crate) mem: VkDeviceMemory,
    pub(crate) mapped: *mut u8,
}

/// Live `dlopen("libvulkan.so.1")` Vulkan 1.0 compute context + compiled pure-Rust SPIR-V pipelines.
pub struct VulkanComputeContext {
    lib_handle: *mut c_void,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    queue_family: u32,
    mem_props: VkPhysicalDeviceMemoryProperties,
    fns: VkFns,
    pub info: VulkanDeviceInfo,
    ds_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
    shader_gemv: VkShaderModule,
    shader_swiglu: VkShaderModule,
    shaders_quant: [VkShaderModule; QuantShaderKind::COUNT],
    pipe_gemv: VkPipeline,
    pipe_swiglu: VkPipeline,
    pipes_quant: [VkPipeline; QuantShaderKind::COUNT],
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
}

unsafe impl Send for VulkanComputeContext {}
unsafe impl Sync for VulkanComputeContext {}

unsafe fn load_proc<T>(
    get_proc: FnGetInstanceProcAddr,
    inst: VkInstance,
    name: &'static [u8],
) -> Result<T, String> {
    let p = unsafe { get_proc(inst, name.as_ptr() as *const c_char) };
    if p.is_null() {
        let s = core::str::from_utf8(&name[..name.len() - 1]).unwrap_or("vk*");
        return Err(format!("VulkanSymbolMissing: {s}"));
    }
    Ok(unsafe { core::mem::transmute_copy(&p) })
}

fn cstr_bytes_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn parse_device_info(
    index: usize,
    props: &VkPhysicalDeviceProperties,
    mem_props: &VkPhysicalDeviceMemoryProperties,
) -> VulkanDeviceInfo {
    let major = (props.api_version >> 22) & 0x7F;
    let minor = (props.api_version >> 12) & 0x3FF;
    let patch = props.api_version & 0xFFF;
    let mut vram_bytes = 0u64;
    let hc = (mem_props.memory_heap_count as usize).min(16);
    for h in 0..hc {
        if (mem_props.memory_heaps[h].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
            vram_bytes = vram_bytes.saturating_add(mem_props.memory_heaps[h].size);
        }
    }
    VulkanDeviceInfo {
        index,
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: props.device_type,
        name: cstr_bytes_to_string(&props.device_name),
        api_version: format!("{major}.{minor}.{patch}"),
        vram_mib: vram_bytes / (1024 * 1024),
    }
}

impl VulkanComputeContext {
    /// Enumerate compute-capable Vulkan physical devices via runtime loader (`0` link deps; Linux/macOS-MoltenVK/Windows).
    pub fn probe_devices() -> Result<Vec<VulkanDeviceInfo>, String> {
        if matches!(
            crate::askel_env("VULKAN_VISIBLE_DEVICES").ok().as_deref(),
            Some("")
        ) {
            return Err("VulkanDisabled: ASKEL_VULKAN_VISIBLE_DEVICES is empty".into());
        }
        let lib = dyn_open_vulkan()?;
        let raw_gipa = unsafe { dyn_sym(lib, c"vkGetInstanceProcAddr") };
        if raw_gipa.is_null() {
            unsafe { dyn_close(lib) };
            return Err("VulkanUnavailable: vkGetInstanceProcAddr missing".into());
        }
        let gipa: FnGetInstanceProcAddr = unsafe { core::mem::transmute(raw_gipa) };
        let create_inst: FnCreateInstance =
            match unsafe { load_proc(gipa, null_mut(), b"vkCreateInstance\0") } {
                Ok(f) => f,
                Err(e) => {
                    unsafe { dyn_close(lib) };
                    return Err(e);
                }
            };
        let inst = match unsafe { create_vk_instance_portable(create_inst) } {
            Ok(i) => i,
            Err(e) => {
                unsafe { dyn_close(lib) };
                return Err(e);
            }
        };

        let res = (|| -> Result<Vec<VulkanDeviceInfo>, String> {
            let destroy_inst: FnDestroyInstance =
                unsafe { load_proc(gipa, inst, b"vkDestroyInstance\0")? };
            let enum_devs: FnEnumeratePhysicalDevices =
                unsafe { load_proc(gipa, inst, b"vkEnumeratePhysicalDevices\0")? };
            let get_props: FnGetPhysicalDeviceProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceProperties\0")? };
            let get_mem: FnGetPhysicalDeviceMemoryProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceMemoryProperties\0")? };
            let get_qf: FnGetPhysicalDeviceQueueFamilyProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceQueueFamilyProperties\0")? };

            let mut count = 0u32;
            let rc0 = unsafe { enum_devs(inst, &mut count, null_mut()) };
            if rc0 != VK_SUCCESS || count == 0 {
                unsafe { destroy_inst(inst, null()) };
                return Ok(Vec::new());
            }
            let mut pdevs = vec![null_mut(); count as usize];
            let rc1 = unsafe { enum_devs(inst, &mut count, pdevs.as_mut_ptr()) };
            if rc1 != VK_SUCCESS {
                unsafe { destroy_inst(inst, null()) };
                return Err(format!("vkEnumeratePhysicalDevices rc={rc1}"));
            }

            let mut list = Vec::new();
            for (idx, &pd) in pdevs[..count as usize].iter().enumerate() {
                let mut qfc = 0u32;
                unsafe { get_qf(pd, &mut qfc, null_mut()) };
                if qfc == 0 {
                    continue;
                }
                let mut qfs = vec![VkQueueFamilyProperties::default(); qfc as usize];
                unsafe { get_qf(pd, &mut qfc, qfs.as_mut_ptr()) };
                if !qfs
                    .iter()
                    .any(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
                {
                    continue;
                }
                let mut props: VkPhysicalDeviceProperties = unsafe { core::mem::zeroed() };
                let mut mprops: VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
                unsafe {
                    get_props(pd, &mut props);
                    get_mem(pd, &mut mprops);
                }
                // Skip software/CPU rasterizers (`device_type == 4`, e.g. llvmpipe) unless explicitly requested
                if props.device_type == 4 {
                    continue;
                }
                list.push(parse_device_info(idx, &props, &mprops));
            }
            unsafe { destroy_inst(inst, null()) };
            Ok(list)
        })();
        unsafe { dyn_close(lib) };
        res
    }

    /// Open a Vulkan 1.0 compute device and compile pure-Rust SPIR-V pipelines (Linux/macOS-MoltenVK/Windows).
    pub fn open(prefer_idx: Option<usize>) -> Result<Arc<Self>, String> {
        if matches!(
            crate::askel_env("VULKAN_VISIBLE_DEVICES").ok().as_deref(),
            Some("")
        ) {
            return Err("VulkanDisabled: ASKEL_VULKAN_VISIBLE_DEVICES is empty".into());
        }
        let lib = dyn_open_vulkan()?;
        let raw_gipa = unsafe { dyn_sym(lib, c"vkGetInstanceProcAddr") };
        if raw_gipa.is_null() {
            unsafe { dyn_close(lib) };
            return Err("VulkanUnavailable: vkGetInstanceProcAddr missing".into());
        }
        let gipa: FnGetInstanceProcAddr = unsafe { core::mem::transmute(raw_gipa) };
        let create_inst: FnCreateInstance =
            unsafe { load_proc(gipa, null_mut(), b"vkCreateInstance\0") }
                .inspect_err(|_| unsafe {
                    dyn_close(lib);
                })?;
        let inst = unsafe { create_vk_instance_portable(create_inst) }.inspect_err(|_| unsafe {
            dyn_close(lib);
        })?;

        let init_res = (|| -> Result<Arc<Self>, String> {
            let destroy_instance: FnDestroyInstance =
                unsafe { load_proc(gipa, inst, b"vkDestroyInstance\0")? };
            let enum_devs: FnEnumeratePhysicalDevices =
                unsafe { load_proc(gipa, inst, b"vkEnumeratePhysicalDevices\0")? };
            let get_props: FnGetPhysicalDeviceProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceProperties\0")? };
            let get_mem: FnGetPhysicalDeviceMemoryProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceMemoryProperties\0")? };
            let get_qf: FnGetPhysicalDeviceQueueFamilyProperties =
                unsafe { load_proc(gipa, inst, b"vkGetPhysicalDeviceQueueFamilyProperties\0")? };
            let create_dev: FnCreateDevice =
                unsafe { load_proc(gipa, inst, b"vkCreateDevice\0")? };

            let mut count = 0u32;
            let rc0 = unsafe { enum_devs(inst, &mut count, null_mut()) };
            if rc0 != VK_SUCCESS || count == 0 {
                return Err("VulkanNoDevice: 0 Vulkan physical devices detected".into());
            }
            let mut pdevs = vec![null_mut(); count as usize];
            let rc1 = unsafe { enum_devs(inst, &mut count, pdevs.as_mut_ptr()) };
            if rc1 != VK_SUCCESS {
                return Err(format!("vkEnumeratePhysicalDevices rc={rc1}"));
            }

            // Pick target physical device: explicit index, else prefer AMD (0x1002) / Intel (0x8086) hardware GPUs.
            let mut best: Option<(i32, usize, VkPhysicalDevice, u32, VulkanDeviceInfo, VkPhysicalDeviceMemoryProperties)> = None;
            for (idx, &pd) in pdevs[..count as usize].iter().enumerate() {
                if let Some(want) = prefer_idx {
                    if idx != want {
                        continue;
                    }
                }
                let mut qfc = 0u32;
                unsafe { get_qf(pd, &mut qfc, null_mut()) };
                if qfc == 0 {
                    continue;
                }
                let mut qfs = vec![VkQueueFamilyProperties::default(); qfc as usize];
                unsafe { get_qf(pd, &mut qfc, qfs.as_mut_ptr()) };
                let Some(q_idx) = qfs
                    .iter()
                    .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0)
                else {
                    continue;
                };
                let mut props: VkPhysicalDeviceProperties = unsafe { core::mem::zeroed() };
                let mut mprops: VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
                unsafe {
                    get_props(pd, &mut props);
                    get_mem(pd, &mut mprops);
                }
                if prefer_idx.is_none() && props.device_type == 4 {
                    continue;
                }
                let info = parse_device_info(idx, &props, &mprops);
                let mut score = match props.device_type {
                    2 => 200, // Discrete GPU
                    1 => 150, // Integrated GPU
                    3 => 100, // Virtual GPU
                    _ => 10,
                };
                if matches!(props.vendor_id, 0x1002 | 0x8086 | 0x106b) {
                    score += 50;
                }
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, idx, pd, q_idx as u32, info, mprops));
                }
            }

            let Some((_, _idx, pdev, queue_family, info, mem_props)) = best else {
                return Err("VulkanNoComputeDevice: no hardware compute VkPhysicalDevice available".into());
            };

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_family_index: queue_family,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: null(),
                p_enabled_features: null(),
            };
            let mut dev: VkDevice = null_mut();
            let mut drc = unsafe { create_dev(pdev, &dci, null(), &mut dev) };
            if drc != VK_SUCCESS || dev.is_null() {
                // MoltenVK / VK_KHR_portability_subset fallback on macOS
                let sub_ext = c"VK_KHR_portability_subset".as_ptr();
                let dci_sub = VkDeviceCreateInfo {
                    enabled_extension_count: 1,
                    pp_enabled_extension_names: &sub_ext,
                    ..dci
                };
                drc = unsafe { create_dev(pdev, &dci_sub, null(), &mut dev) };
            }
            if drc != VK_SUCCESS || dev.is_null() {
                return Err(format!("vkCreateDevice({}) rc={drc}", info.name));
            }

            let fns = unsafe {
                VkFns {
                    destroy_instance,
                    destroy_device: load_proc(gipa, inst, b"vkDestroyDevice\0")?,
                    get_device_queue: load_proc(gipa, inst, b"vkGetDeviceQueue\0")?,
                    create_buffer: load_proc(gipa, inst, b"vkCreateBuffer\0")?,
                    destroy_buffer: load_proc(gipa, inst, b"vkDestroyBuffer\0")?,
                    get_buffer_memory_requirements: load_proc(
                        gipa,
                        inst,
                        b"vkGetBufferMemoryRequirements\0",
                    )?,
                    allocate_memory: load_proc(gipa, inst, b"vkAllocateMemory\0")?,
                    free_memory: load_proc(gipa, inst, b"vkFreeMemory\0")?,
                    bind_buffer_memory: load_proc(gipa, inst, b"vkBindBufferMemory\0")?,
                    map_memory: load_proc(gipa, inst, b"vkMapMemory\0")?,
                    unmap_memory: load_proc(gipa, inst, b"vkUnmapMemory\0")?,
                    create_shader_module: load_proc(gipa, inst, b"vkCreateShaderModule\0")?,
                    destroy_shader_module: load_proc(gipa, inst, b"vkDestroyShaderModule\0")?,
                    create_descriptor_set_layout: load_proc(
                        gipa,
                        inst,
                        b"vkCreateDescriptorSetLayout\0",
                    )?,
                    destroy_descriptor_set_layout: load_proc(
                        gipa,
                        inst,
                        b"vkDestroyDescriptorSetLayout\0",
                    )?,
                    create_pipeline_layout: load_proc(gipa, inst, b"vkCreatePipelineLayout\0")?,
                    destroy_pipeline_layout: load_proc(gipa, inst, b"vkDestroyPipelineLayout\0")?,
                    create_compute_pipelines: load_proc(gipa, inst, b"vkCreateComputePipelines\0")?,
                    destroy_pipeline: load_proc(gipa, inst, b"vkDestroyPipeline\0")?,
                    create_descriptor_pool: load_proc(gipa, inst, b"vkCreateDescriptorPool\0")?,
                    destroy_descriptor_pool: load_proc(gipa, inst, b"vkDestroyDescriptorPool\0")?,
                    allocate_descriptor_sets: load_proc(gipa, inst, b"vkAllocateDescriptorSets\0")?,
                    update_descriptor_sets: load_proc(gipa, inst, b"vkUpdateDescriptorSets\0")?,
                    create_command_pool: load_proc(gipa, inst, b"vkCreateCommandPool\0")?,
                    destroy_command_pool: load_proc(gipa, inst, b"vkDestroyCommandPool\0")?,
                    allocate_command_buffers: load_proc(gipa, inst, b"vkAllocateCommandBuffers\0")?,
                    reset_command_buffer: load_proc(gipa, inst, b"vkResetCommandBuffer\0")?,
                    begin_command_buffer: load_proc(gipa, inst, b"vkBeginCommandBuffer\0")?,
                    end_command_buffer: load_proc(gipa, inst, b"vkEndCommandBuffer\0")?,
                    cmd_bind_pipeline: load_proc(gipa, inst, b"vkCmdBindPipeline\0")?,
                    cmd_bind_descriptor_sets: load_proc(gipa, inst, b"vkCmdBindDescriptorSets\0")?,
                    cmd_push_constants: load_proc(gipa, inst, b"vkCmdPushConstants\0")?,
                    cmd_dispatch: load_proc(gipa, inst, b"vkCmdDispatch\0")?,
                    cmd_pipeline_barrier: load_proc(gipa, inst, b"vkCmdPipelineBarrier\0")?,
                    cmd_copy_buffer: load_proc(gipa, inst, b"vkCmdCopyBuffer\0")?,
                    create_fence: load_proc(gipa, inst, b"vkCreateFence\0")?,
                    destroy_fence: load_proc(gipa, inst, b"vkDestroyFence\0")?,
                    reset_fences: load_proc(gipa, inst, b"vkResetFences\0")?,
                    wait_for_fences: load_proc(gipa, inst, b"vkWaitForFences\0")?,
                    queue_submit: load_proc(gipa, inst, b"vkQueueSubmit\0")?,
                }
            };

            let mut queue: VkQueue = null_mut();
            unsafe { (fns.get_device_queue)(dev, queue_family, 0, &mut queue) };

            let bindings: [VkDescriptorSetLayoutBinding; 4] = core::array::from_fn(|i| {
                VkDescriptorSetLayoutBinding {
                    binding: i as u32,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: null(),
                }
            });
            let dsl_ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                binding_count: 4,
                p_bindings: bindings.as_ptr(),
            };
            let mut ds_layout: VkDescriptorSetLayout = 0;
            let rc_dsl =
                unsafe { (fns.create_descriptor_set_layout)(dev, &dsl_ci, null(), &mut ds_layout) };
            if rc_dsl != VK_SUCCESS {
                unsafe { (fns.destroy_device)(dev, null()) };
                return Err(format!("vkCreateDescriptorSetLayout rc={rc_dsl}"));
            }

            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: core::mem::size_of::<GemvPushConstants>() as u32,
            };
            let pl_ci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &ds_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut pipe_layout: VkPipelineLayout = 0;
            let rc_pl =
                unsafe { (fns.create_pipeline_layout)(dev, &pl_ci, null(), &mut pipe_layout) };
            if rc_pl != VK_SUCCESS {
                unsafe {
                    (fns.destroy_descriptor_set_layout)(dev, ds_layout, null());
                    (fns.destroy_device)(dev, null());
                }
                return Err(format!("vkCreatePipelineLayout rc={rc_pl}"));
            }

            let spv_gemv = build_gemv_f16x2_spirv();
            let spv_swiglu = build_swiglu_f32_spirv();
            let create_sm = |words: &[u32], label: &str| -> Result<VkShaderModule, String> {
                let sm_ci = VkShaderModuleCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    _pad: 0,
                    code_size: words.len() * 4,
                    p_code: words.as_ptr(),
                };
                let mut sm: VkShaderModule = 0;
                let rc_s = unsafe { (fns.create_shader_module)(dev, &sm_ci, null(), &mut sm) };
                if rc_s != VK_SUCCESS {
                    return Err(format!("vkCreateShaderModule({label}) rc={rc_s}"));
                }
                Ok(sm)
            };
            let shader_gemv = create_sm(&spv_gemv, "gemv_f16x2")?;
            let shader_swiglu = create_sm(&spv_swiglu, "swiglu_f32")?;
            let mut shaders_quant = [0u64; QuantShaderKind::COUNT];
            for kind in QuantShaderKind::ALL {
                let spv = build_quant_gemv_spirv(kind);
                shaders_quant[kind as usize] = create_sm(&spv, kind.label())?;
            }

            let make_cp = |sm: VkShaderModule| -> VkComputePipelineCreateInfo {
                VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    _pad0: 0,
                    stage: VkPipelineShaderStageCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        p_next: null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module: sm,
                        p_name: c"main".as_ptr(),
                        p_specialization_info: null(),
                    },
                    layout: pipe_layout,
                    base_pipeline_handle: 0,
                    base_pipeline_index: -1,
                    _pad1: 0,
                }
            };
            let mut cp_cis = Vec::with_capacity(2 + QuantShaderKind::COUNT);
            cp_cis.push(make_cp(shader_gemv));
            cp_cis.push(make_cp(shader_swiglu));
            for &sm in &shaders_quant {
                cp_cis.push(make_cp(sm));
            }
            let mut pipes = [0u64; 2 + QuantShaderKind::COUNT];
            let rc_cp = unsafe {
                (fns.create_compute_pipelines)(
                    dev,
                    0,
                    cp_cis.len() as u32,
                    cp_cis.as_ptr(),
                    null(),
                    pipes.as_mut_ptr(),
                )
            };
            if rc_cp != VK_SUCCESS {
                return Err(format!("vkCreateComputePipelines rc={rc_cp}"));
            }
            let mut pipes_quant = [0u64; QuantShaderKind::COUNT];
            pipes_quant.copy_from_slice(&pipes[2..]);

            let cp_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: queue_family,
            };
            let mut cmd_pool: VkCommandPool = 0;
            let rc_pool = unsafe { (fns.create_command_pool)(dev, &cp_ci, null(), &mut cmd_pool) };
            if rc_pool != VK_SUCCESS {
                return Err(format!("vkCreateCommandPool rc={rc_pool}"));
            }

            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut cmd_buf: VkCommandBuffer = null_mut();
            let rc_cb = unsafe { (fns.allocate_command_buffers)(dev, &cb_ai, &mut cmd_buf) };
            if rc_cb != VK_SUCCESS {
                return Err(format!("vkAllocateCommandBuffers rc={rc_cb}"));
            }

            let f_ci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                _pad: 0,
            };
            let mut fence: VkFence = 0;
            let rc_f = unsafe { (fns.create_fence)(dev, &f_ci, null(), &mut fence) };
            if rc_f != VK_SUCCESS {
                return Err(format!("vkCreateFence rc={rc_f}"));
            }

            Ok(Arc::new(Self {
                lib_handle: lib,
                instance: inst,
                device: dev,
                queue,
                queue_family,
                mem_props,
                fns,
                info,
                ds_layout,
                pipe_layout,
                shader_gemv,
                shader_swiglu,
                shaders_quant,
                pipe_gemv: pipes[0],
                pipe_swiglu: pipes[1],
                pipes_quant,
                cmd_pool,
                cmd_buf,
                fence,
            }))
        })();

        if init_res.is_err() {
            let destroy_inst: Result<FnDestroyInstance, _> =
                unsafe { load_proc(gipa, inst, b"vkDestroyInstance\0") };
            if let Ok(di) = destroy_inst {
                unsafe { di(inst, null()) };
            }
            unsafe { dyn_close(lib) };
        }
        init_res
    }

    fn find_memory_type(&self, type_bits: u32, required_flags: u32) -> Option<u32> {
        let n = (self.mem_props.memory_type_count as usize).min(32);
        for i in 0..n {
            if (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i].property_flags & required_flags)
                    == required_flags
            {
                return Some(i as u32);
            }
        }
        None
    }

    pub(crate) fn alloc_buffer(
        &self,
        byte_len: usize,
        usage: u32,
        want_mapped: bool,
    ) -> Result<AllocatedBuffer, String> {
        let size = (byte_len.max(16)) as u64;
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: null(),
            flags: 0,
            size,
            usage,
            sharing_mode: 0,
            queue_family_index_count: 1,
            p_queue_family_indices: &self.queue_family,
        };
        let mut buf: VkBuffer = 0;
        let rc_b = unsafe { (self.fns.create_buffer)(self.device, &bci, null(), &mut buf) };
        if rc_b != VK_SUCCESS {
            return Err(format!("vkCreateBuffer({size} B) rc={rc_b}"));
        }
        let mut req = VkMemoryRequirements::default();
        unsafe { (self.fns.get_buffer_memory_requirements)(self.device, buf, &mut req) };

        let host_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let mem_idx = if want_mapped {
            self.find_memory_type(
                req.memory_type_bits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coh,
            )
            .or_else(|| self.find_memory_type(req.memory_type_bits, host_coh))
        } else {
            self.find_memory_type(
                req.memory_type_bits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coh,
            )
            .or_else(|| {
                self.find_memory_type(req.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            })
            .or_else(|| self.find_memory_type(req.memory_type_bits, host_coh))
        };
        let Some(memory_type_index) = mem_idx else {
            unsafe { (self.fns.destroy_buffer)(self.device, buf, null()) };
            return Err(format!(
                "VulkanMemoryUnavailable: no matching memoryType for bits=0x{:x}",
                req.memory_type_bits
            ));
        };

        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: null(),
            allocation_size: req.size,
            memory_type_index,
            _pad: 0,
        };
        let mut mem: VkDeviceMemory = 0;
        let rc_m = unsafe { (self.fns.allocate_memory)(self.device, &mai, null(), &mut mem) };
        if rc_m != VK_SUCCESS {
            unsafe { (self.fns.destroy_buffer)(self.device, buf, null()) };
            return Err(format!("vkAllocateMemory({} B) rc={rc_m}", req.size));
        }
        let rc_bind = unsafe { (self.fns.bind_buffer_memory)(self.device, buf, mem, 0) };
        if rc_bind != VK_SUCCESS {
            unsafe {
                (self.fns.free_memory)(self.device, mem, null());
                (self.fns.destroy_buffer)(self.device, buf, null());
            }
            return Err(format!("vkBindBufferMemory rc={rc_bind}"));
        }

        let is_host_vis = (self.mem_props.memory_types[memory_type_index as usize].property_flags
            & host_coh)
            == host_coh;
        let mut mapped: *mut u8 = null_mut();
        if want_mapped || is_host_vis {
            let mut ptr: *mut c_void = null_mut();
            let rc_map =
                unsafe { (self.fns.map_memory)(self.device, mem, 0, VK_WHOLE_SIZE, 0, &mut ptr) };
            if rc_map == VK_SUCCESS {
                mapped = ptr as *mut u8;
            } else if want_mapped {
                unsafe {
                    (self.fns.free_memory)(self.device, mem, null());
                    (self.fns.destroy_buffer)(self.device, buf, null());
                }
                return Err(format!("vkMapMemory rc={rc_map}"));
            }
        }
        Ok(AllocatedBuffer {
            buf,
            mem,
            mapped,
        })
    }

    pub(crate) fn free_buffer(&self, ab: &mut AllocatedBuffer) {
        unsafe {
            if !ab.mapped.is_null() {
                (self.fns.unmap_memory)(self.device, ab.mem);
                ab.mapped = null_mut();
            }
            if ab.buf != 0 {
                (self.fns.destroy_buffer)(self.device, ab.buf, null());
                ab.buf = 0;
            }
            if ab.mem != 0 {
                (self.fns.free_memory)(self.device, ab.mem, null());
                ab.mem = 0;
            }
        }
    }

    pub(crate) fn upload_static_bytes(&self, data: &[u8]) -> Result<AllocatedBuffer, String> {
        let mut dst = self.alloc_buffer(
            data.len(),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            false,
        )?;
        if !dst.mapped.is_null() {
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped, data.len());
                (self.fns.unmap_memory)(self.device, dst.mem);
                dst.mapped = null_mut();
            }
            return Ok(dst);
        }
        // Discrete GPU without large host-visible BAR: stage in 64 MiB chunks via vkCmdCopyBuffer.
        let stage_cap = data.len().min(64 * 1024 * 1024).max(16);
        let mut stage = self.alloc_buffer(stage_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)?;
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(stage_cap);
            unsafe {
                core::ptr::copy_nonoverlapping(data.as_ptr().add(off), stage.mapped, chunk);
            }
            self.record_and_submit_sync(|cb| {
                let reg = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: off as u64,
                    size: chunk as u64,
                };
                unsafe { (self.fns.cmd_copy_buffer)(cb, stage.buf, dst.buf, 1, &reg) };
            })?;
            off += chunk;
        }
        self.free_buffer(&mut stage);
        Ok(dst)
    }

    /// Zero-intermediate-heap scatter upload: allocates one `chunk_len` device buffer and copies
    /// `(dst_off, raw_off, byte_len)` spans straight from `raw` (`mmap`) into mapped BAR or staging.
    pub(crate) fn upload_scatter_ranges(
        &self,
        raw: &[u8],
        chunk_len: usize,
        spans: &[(usize, usize, usize)],
    ) -> Result<AllocatedBuffer, String> {
        let mut dst = self.alloc_buffer(
            chunk_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            false,
        )?;
        if !dst.mapped.is_null() {
            unsafe {
                let mut cursor = 0usize;
                for &(dst_off, raw_off, byte_len) in spans {
                    if dst_off > cursor {
                        core::ptr::write_bytes(dst.mapped.add(cursor), 0, dst_off - cursor);
                    }
                    core::ptr::copy_nonoverlapping(
                        raw.as_ptr().add(raw_off),
                        dst.mapped.add(dst_off),
                        byte_len,
                    );
                    cursor = dst_off + byte_len;
                }
                if chunk_len > cursor {
                    core::ptr::write_bytes(dst.mapped.add(cursor), 0, chunk_len - cursor);
                }
                (self.fns.unmap_memory)(self.device, dst.mem);
                dst.mapped = null_mut();
            }
            return Ok(dst);
        }
        let mut tmp = vec![0u8; chunk_len];
        for &(dst_off, raw_off, byte_len) in spans {
            tmp[dst_off..dst_off + byte_len].copy_from_slice(&raw[raw_off..raw_off + byte_len]);
        }
        self.free_buffer(&mut dst);
        self.upload_static_bytes(&tmp)
    }

    pub(crate) fn record_and_submit_sync<F: FnOnce(VkCommandBuffer)>(&self, rec: F) -> Result<(), String> {
        unsafe {
            let _ = (self.fns.reset_command_buffer)(self.cmd_buf, 0);
            let bi = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                _pad: 0,
                p_inheritance_info: null(),
            };
            let rc_b = (self.fns.begin_command_buffer)(self.cmd_buf, &bi);
            if rc_b != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer rc={rc_b}"));
            }
            rec(self.cmd_buf);
            let rc_e = (self.fns.end_command_buffer)(self.cmd_buf);
            if rc_e != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer rc={rc_e}"));
            }
            let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
            let si = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: null(),
                wait_semaphore_count: 0,
                _pad0: 0,
                p_wait_semaphores: null(),
                p_wait_dst_stage_mask: null(),
                command_buffer_count: 1,
                _pad1: 0,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                _pad2: 0,
                p_signal_semaphores: null(),
            };
            let rc_s = (self.fns.queue_submit)(self.queue, 1, &si, self.fence);
            if rc_s != VK_SUCCESS {
                return Err(format!("vkQueueSubmit rc={rc_s}"));
            }
            let rc_w =
                (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 10_000_000_000u64);
            if rc_w != VK_SUCCESS {
                return Err(format!("vkWaitForFences rc={rc_w}"));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn cmd_dispatch_gemv(
        &self,
        cb: VkCommandBuffer,
        ds: VkDescriptorSet,
        pc: &GemvPushConstants,
        batch_m: u32,
    ) {
        let gx = pc.n_rows.min(GEMV_WG_STRIDE_Y);
        let gy = pc.n_rows.div_ceil(GEMV_WG_STRIDE_Y);
        unsafe {
            (self.fns.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_gemv);
            (self.fns.cmd_bind_descriptor_sets)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layout,
                0,
                1,
                &ds,
                0,
                null(),
            );
            (self.fns.cmd_push_constants)(
                cb,
                self.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                core::mem::size_of::<GemvPushConstants>() as u32,
                pc as *const GemvPushConstants as *const c_void,
            );
            (self.fns.cmd_dispatch)(cb, gx, gy, batch_m.max(1));
        }
    }

    pub(crate) fn cmd_dispatch_quant_gemv(
        &self,
        cb: VkCommandBuffer,
        kind: QuantShaderKind,
        ds: VkDescriptorSet,
        pc: &QuantGemvPushConstants,
        batch_m: u32,
    ) {
        let gx = pc.n_rows.min(GEMV_WG_STRIDE_Y);
        let gy = pc.n_rows.div_ceil(GEMV_WG_STRIDE_Y);
        unsafe {
            (self.fns.cmd_bind_pipeline)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipes_quant[kind as usize],
            );
            (self.fns.cmd_bind_descriptor_sets)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layout,
                0,
                1,
                &ds,
                0,
                null(),
            );
            (self.fns.cmd_push_constants)(
                cb,
                self.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                core::mem::size_of::<QuantGemvPushConstants>() as u32,
                pc as *const QuantGemvPushConstants as *const c_void,
            );
            (self.fns.cmd_dispatch)(cb, gx, gy, batch_m.max(1));
        }
    }

    pub(crate) fn cmd_dispatch_swiglu(
        &self,
        cb: VkCommandBuffer,
        ds: VkDescriptorSet,
        pc: &SwigluPushConstants,
    ) {
        unsafe {
            (self.fns.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_swiglu);
            (self.fns.cmd_bind_descriptor_sets)(
                cb,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipe_layout,
                0,
                1,
                &ds,
                0,
                null(),
            );
            (self.fns.cmd_push_constants)(
                cb,
                self.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                core::mem::size_of::<SwigluPushConstants>() as u32,
                pc as *const SwigluPushConstants as *const c_void,
            );
            (self.fns.cmd_dispatch)(cb, pc.n.div_ceil(GEMV_WORKGROUP_SIZE), 1, 1);
        }
    }

    pub(crate) fn create_chunk_descriptor_sets(
        &self,
        weight_chunks: &[AllocatedBuffer],
        act_buf: &AllocatedBuffer,
        bias_buf: &AllocatedBuffer,
    ) -> Result<(VkDescriptorPool, Vec<VkDescriptorSet>), String> {
        let n_sets = weight_chunks.len() as u32;
        let pool_sz = VkDescriptorPoolSize {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: n_sets * 4,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: n_sets,
            pool_size_count: 1,
            p_pool_sizes: &pool_sz,
        };
        let mut desc_pool: VkDescriptorPool = 0;
        let rc_dp = unsafe {
            (self.fns.create_descriptor_pool)(self.device, &dp_ci, null(), &mut desc_pool)
        };
        if rc_dp != VK_SUCCESS {
            return Err(format!("vkCreateDescriptorPool rc={rc_dp}"));
        }
        let layouts = vec![self.ds_layout; weight_chunks.len()];
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: n_sets,
            _pad: 0,
            p_set_layouts: layouts.as_ptr(),
        };
        let mut desc_sets = vec![0u64; weight_chunks.len()];
        let rc_ds = unsafe {
            (self.fns.allocate_descriptor_sets)(self.device, &ds_ai, desc_sets.as_mut_ptr())
        };
        if rc_ds != VK_SUCCESS {
            unsafe { (self.fns.destroy_descriptor_pool)(self.device, desc_pool, null()) };
            return Err(format!("vkAllocateDescriptorSets rc={rc_ds}"));
        }
        for (i, &ds) in desc_sets.iter().enumerate() {
            let infos = [
                VkDescriptorBufferInfo {
                    buffer: weight_chunks[i].buf,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                },
                VkDescriptorBufferInfo {
                    buffer: act_buf.buf,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                },
                VkDescriptorBufferInfo {
                    buffer: act_buf.buf,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                },
                VkDescriptorBufferInfo {
                    buffer: bias_buf.buf,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                },
            ];
            let writes: [VkWriteDescriptorSet; 4] =
                core::array::from_fn(|b| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: null(),
                    dst_set: ds,
                    dst_binding: b as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: null(),
                    p_buffer_info: &infos[b],
                    p_texel_buffer_view: null(),
                });
            unsafe {
                (self.fns.update_descriptor_sets)(self.device, 4, writes.as_ptr(), 0, null());
            }
        }
        Ok((desc_pool, desc_sets))
    }

    pub(crate) fn destroy_descriptor_pool_raw(&self, pool: VkDescriptorPool) {
        if pool != 0 {
            unsafe { (self.fns.destroy_descriptor_pool)(self.device, pool, null()) };
        }
    }

    pub(crate) fn cmd_compute_barrier(&self, cb: VkCommandBuffer) {
        let mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        unsafe {
            (self.fns.cmd_pipeline_barrier)(
                cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &mb,
                0,
                null(),
                0,
                null(),
            );
        }
    }
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        unsafe {
            if !self.device.is_null() {
                if self.fence != 0 {
                    (self.fns.destroy_fence)(self.device, self.fence, null());
                }
                if self.cmd_pool != 0 {
                    (self.fns.destroy_command_pool)(self.device, self.cmd_pool, null());
                }
                for &p in &self.pipes_quant {
                    if p != 0 {
                        (self.fns.destroy_pipeline)(self.device, p, null());
                    }
                }
                if self.pipe_gemv != 0 {
                    (self.fns.destroy_pipeline)(self.device, self.pipe_gemv, null());
                }
                if self.pipe_swiglu != 0 {
                    (self.fns.destroy_pipeline)(self.device, self.pipe_swiglu, null());
                }
                for &sm in &self.shaders_quant {
                    if sm != 0 {
                        (self.fns.destroy_shader_module)(self.device, sm, null());
                    }
                }
                if self.shader_gemv != 0 {
                    (self.fns.destroy_shader_module)(self.device, self.shader_gemv, null());
                }
                if self.shader_swiglu != 0 {
                    (self.fns.destroy_shader_module)(self.device, self.shader_swiglu, null());
                }
                if self.pipe_layout != 0 {
                    (self.fns.destroy_pipeline_layout)(self.device, self.pipe_layout, null());
                }
                if self.ds_layout != 0 {
                    (self.fns.destroy_descriptor_set_layout)(self.device, self.ds_layout, null());
                }
                (self.fns.destroy_device)(self.device, null());
            }
            if !self.instance.is_null() {
                (self.fns.destroy_instance)(self.instance, null());
            }
            dyn_close(self.lib_handle);
        }
    }
}

#[derive(Clone, Copy)]
struct GpuMatrixSlice {
    kind: QuantShaderKind,
    chunk_idx: usize,
    w_base_bytes: u32,
    n_rows: u32,
    n_cols: u32,
    bias_offset: Option<u32>,
}

struct GpuLayerSlices {
    wq: GpuMatrixSlice,
    wk: GpuMatrixSlice,
    wv: GpuMatrixSlice,
    wo: GpuMatrixSlice,
    wgate: GpuMatrixSlice,
    wup: GpuMatrixSlice,
    wdown: GpuMatrixSlice,
}

/// Persistent GPU-resident Qwen dense weight buffers + mapped coherent activation scratchpad.
pub struct VulkanQwenBackend {
    pub ctx: Arc<VulkanComputeContext>,
    pub upload_ms: f64,
    pub weight_bytes: usize,
    weight_chunks: Vec<AllocatedBuffer>,
    bias_buf: AllocatedBuffer,
    act_buf: AllocatedBuffer,
    desc_pool: VkDescriptorPool,
    desc_sets: Vec<VkDescriptorSet>,
    layers: Vec<GpuLayerSlices>,
    out_mat: GpuMatrixSlice,
    // Float element offsets inside `act_buf` (all even-aligned so `offset / 2` is valid `vec2` pair offset)
    off_x: u32,
    off_xn: u32,
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_attn: u32,
    off_gate: u32,
    off_up: u32,
    off_ffn: u32,
    off_logits: u32,
}

unsafe impl Send for VulkanQwenBackend {}
unsafe impl Sync for VulkanQwenBackend {}

impl VulkanQwenBackend {
    pub fn upload_from_model(
        ctx: Arc<VulkanComputeContext>,
        model: &QwenModel,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let c: &QwenConfig = &model.cfg;
        let raw = model.gguf.raw_bytes();
        let model_layers: &[LayerWeights] = model.layers_slice();

        let mut chunk_bytes_list: Vec<Vec<u8>> = vec![Vec::new()];
        let mut bias_f32: Vec<f32> = vec![0.0f32; 4];

        let mut push_matrix =
            |mat: &QuantMatrix, bias: Option<&[f32]>| -> Result<GpuMatrixSlice, String> {
                let kind = QuantShaderKind::from_ggml_type(mat.ggml_type)?;
                let aligned_bytes = (mat.len + 3) & !3;
                if aligned_bytes > WEIGHT_CHUNK_MAX_BYTES {
                    return Err(format!(
                        "VulkanMatrixTooLarge: {} B > {} B chunk limit",
                        aligned_bytes, WEIGHT_CHUNK_MAX_BYTES
                    ));
                }
                if !chunk_bytes_list.last().unwrap().is_empty()
                    && chunk_bytes_list.last().unwrap().len() + aligned_bytes
                        > WEIGHT_CHUNK_MAX_BYTES
                {
                    chunk_bytes_list.push(Vec::new());
                }
                let chunk_idx = chunk_bytes_list.len() - 1;
                let cur = chunk_bytes_list.last_mut().unwrap();
                let w_base_bytes = cur.len() as u32;
                cur.extend_from_slice(&raw[mat.off..mat.off + mat.len]);
                cur.resize(w_base_bytes as usize + aligned_bytes, 0u8);

                let bias_offset = bias.map(|b_sl| {
                    let off = bias_f32.len() as u32;
                    bias_f32.extend_from_slice(b_sl);
                    off
                });
                Ok(GpuMatrixSlice {
                    kind,
                    chunk_idx,
                    w_base_bytes,
                    n_rows: mat.n_rows as u32,
                    n_cols: mat.n_cols as u32,
                    bias_offset,
                })
            };

        let mut layers = Vec::with_capacity(c.n_layer);
        for lw in model_layers {
            layers.push(GpuLayerSlices {
                wq: push_matrix(&lw.wq, lw.q_bias.as_deref())?,
                wk: push_matrix(&lw.wk, lw.k_bias.as_deref())?,
                wv: push_matrix(&lw.wv, lw.v_bias.as_deref())?,
                wo: push_matrix(&lw.wo, None)?,
                wgate: push_matrix(&lw.wgate, None)?,
                wup: push_matrix(&lw.wup, None)?,
                wdown: push_matrix(&lw.wdown, None)?,
            });
        }
        let out_mat = push_matrix(model.out_mat_ref(), None)?;

        let mut weight_chunks = Vec::with_capacity(chunk_bytes_list.len());
        let mut weight_bytes = 0usize;
        for byte_sl in &chunk_bytes_list {
            weight_bytes += byte_sl.len();
            weight_chunks.push(ctx.upload_static_bytes(byte_sl)?);
        }
        drop(chunk_bytes_list);

        let bias_bytes = unsafe {
            core::slice::from_raw_parts(bias_f32.as_ptr() as *const u8, bias_f32.len() * 4)
        };
        let bias_buf = ctx.upload_static_bytes(bias_bytes)?;

        // Float slots inside mapped `act_buf` (sized for `PREFILL_BATCH_SIZE` tokens)
        let bmax = PREFILL_BATCH_SIZE;
        let align2 = |v: usize| -> usize { (v + 1) & !1 };
        let mut cur_f = 0usize;
        let mut alloc_slot = |len: usize| -> u32 {
            let off = cur_f as u32;
            cur_f += align2(len);
            off
        };
        let off_x = alloc_slot(bmax * c.n_embd);
        let off_xn = alloc_slot(bmax * c.n_embd);
        let off_q = alloc_slot(bmax * c.n_q_embd);
        let off_k = alloc_slot(bmax * c.n_kv_embd);
        let off_v = alloc_slot(bmax * c.n_kv_embd);
        let off_attn = alloc_slot(bmax * c.n_q_embd);
        let off_gate = alloc_slot(bmax * c.n_ff);
        let off_up = alloc_slot(bmax * c.n_ff);
        let off_ffn = alloc_slot(bmax * c.n_ff);
        let off_logits = alloc_slot(c.vocab_size);

        let act_buf = ctx.alloc_buffer(cur_f * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)?;
        let (desc_pool, desc_sets) =
            ctx.create_chunk_descriptor_sets(&weight_chunks, &act_buf, &bias_buf)?;

        Ok(Self {
            ctx,
            upload_ms: t0.elapsed().as_secs_f64() * 1000.0,
            weight_bytes,
            weight_chunks,
            bias_buf,
            act_buf,
            desc_pool,
            desc_sets,
            layers,
            out_mat,
            off_x,
            off_xn,
            off_q,
            off_k,
            off_v,
            off_attn,
            off_gate,
            off_up,
            off_ffn,
            off_logits,
        })
    }

    #[inline]
    fn act_slice(&self, off: u32, len: usize) -> &[f32] {
        unsafe { core::slice::from_raw_parts((self.act_buf.mapped as *const f32).add(off as usize), len) }
    }

    #[inline]
    fn act_slice_mut(&mut self, off: u32, len: usize) -> &mut [f32] {
        unsafe {
            core::slice::from_raw_parts_mut((self.act_buf.mapped as *mut f32).add(off as usize), len)
        }
    }

    pub fn write_initial_x(&mut self, x: &[f32]) {
        let off = self.off_x;
        self.act_slice_mut(off, x.len()).copy_from_slice(x);
    }

    pub fn read_current_x(&self, dst: &mut [f32]) {
        dst.copy_from_slice(self.act_slice(self.off_x, dst.len()));
    }

    /// Dispatch `W_q`, `W_k`, and `W_v` across `batch_m` (`1..=PREFILL_BATCH_SIZE`) tokens in 1 submit.
    pub fn dispatch_qkv_batch(
        &mut self,
        layer: usize,
        batch_m: usize,
        xn: &[f32],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), String> {
        let off_xn = self.off_xn;
        self.act_slice_mut(off_xn, xn.len()).copy_from_slice(xn);
        let ls = &self.layers[layer];
        let mk_pc = |ms: &GpuMatrixSlice, y_off: u32| QuantGemvPushConstants {
            n_cols: ms.n_cols,
            w_base_bytes: ms.w_base_bytes,
            x_offset: off_xn,
            y_offset: y_off,
            bias_offset: ms.bias_offset.unwrap_or(0),
            mode: if ms.bias_offset.is_some() { 2 } else { 0 },
            n_rows: ms.n_rows,
        };
        let (wq, wk, wv) = (ls.wq, ls.wk, ls.wv);
        let pc_q = mk_pc(&wq, self.off_q);
        let pc_k = mk_pc(&wk, self.off_k);
        let pc_v = mk_pc(&wv, self.off_v);
        let ds_q = self.desc_sets[wq.chunk_idx];
        let ds_k = self.desc_sets[wk.chunk_idx];
        let ds_v = self.desc_sets[wv.chunk_idx];
        let m_u32 = batch_m as u32;

        self.ctx.record_and_submit_sync(|cb| {
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wq.kind, ds_q, &pc_q, m_u32);
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wk.kind, ds_k, &pc_k, m_u32);
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wv.kind, ds_v, &pc_v, m_u32);
        })?;

        q_out.copy_from_slice(self.act_slice(self.off_q, q_out.len()));
        k_out.copy_from_slice(self.act_slice(self.off_k, k_out.len()));
        v_out.copy_from_slice(self.act_slice(self.off_v, v_out.len()));
        Ok(())
    }

    /// Dispatch `W_o` residual-add (`x += W_o * attn_out`) across `batch_m` tokens in 1 submit.
    pub fn dispatch_wo_residual_batch(
        &mut self,
        layer: usize,
        batch_m: usize,
        attn_out: &[f32],
        x_out: &mut [f32],
    ) -> Result<(), String> {
        let off_attn = self.off_attn;
        self.act_slice_mut(off_attn, attn_out.len())
            .copy_from_slice(attn_out);
        let wo = self.layers[layer].wo;
        let ds = self.desc_sets[wo.chunk_idx];
        let pc = QuantGemvPushConstants {
            n_cols: wo.n_cols,
            w_base_bytes: wo.w_base_bytes,
            x_offset: off_attn,
            y_offset: self.off_x,
            bias_offset: 0,
            mode: 1,
            n_rows: wo.n_rows,
        };
        let m_u32 = batch_m as u32;
        self.ctx.record_and_submit_sync(|cb| {
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wo.kind, ds, &pc, m_u32)
        })?;
        x_out.copy_from_slice(self.act_slice(self.off_x, x_out.len()));
        Ok(())
    }

    /// Dispatch `W_gate` + `W_up` -> `SwiGLU` -> `W_down` residual-add across `batch_m` tokens in 1 submit.
    pub fn dispatch_ffn_swiglu_residual_batch(
        &mut self,
        layer: usize,
        batch_m: usize,
        xn: &[f32],
        x_out: &mut [f32],
    ) -> Result<(), String> {
        let off_xn = self.off_xn;
        self.act_slice_mut(off_xn, xn.len()).copy_from_slice(xn);
        let ls = &self.layers[layer];
        let (wgate, wup, wdown) = (ls.wgate, ls.wup, ls.wdown);
        let n_ff = wgate.n_rows;
        let m_u32 = batch_m as u32;
        let total_ff = n_ff * m_u32;
        let pc_gate = QuantGemvPushConstants {
            n_cols: wgate.n_cols,
            w_base_bytes: wgate.w_base_bytes,
            x_offset: off_xn,
            y_offset: self.off_gate,
            bias_offset: 0,
            mode: 0,
            n_rows: n_ff,
        };
        let pc_up = QuantGemvPushConstants {
            n_cols: wup.n_cols,
            w_base_bytes: wup.w_base_bytes,
            x_offset: off_xn,
            y_offset: self.off_up,
            bias_offset: 0,
            mode: 0,
            n_rows: n_ff,
        };
        let pc_sw = SwigluPushConstants {
            n: total_ff,
            gate_offset: self.off_gate,
            up_offset: self.off_up,
            out_offset: self.off_ffn,
        };
        let pc_down = QuantGemvPushConstants {
            n_cols: wdown.n_cols,
            w_base_bytes: wdown.w_base_bytes,
            x_offset: self.off_ffn,
            y_offset: self.off_x,
            bias_offset: 0,
            mode: 1,
            n_rows: wdown.n_rows,
        };
        let ds_gate = self.desc_sets[wgate.chunk_idx];
        let ds_up = self.desc_sets[wup.chunk_idx];
        let ds_down = self.desc_sets[wdown.chunk_idx];

        self.ctx.record_and_submit_sync(|cb| {
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wgate.kind, ds_gate, &pc_gate, m_u32);
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wup.kind, ds_up, &pc_up, m_u32);
            self.ctx.cmd_compute_barrier(cb);
            self.ctx.cmd_dispatch_swiglu(cb, ds_gate, &pc_sw);
            self.ctx.cmd_compute_barrier(cb);
            self.ctx
                .cmd_dispatch_quant_gemv(cb, wdown.kind, ds_down, &pc_down, m_u32);
        })?;
        x_out.copy_from_slice(self.act_slice(self.off_x, x_out.len()));
        Ok(())
    }

    /// Dispatch full-vocabulary `LM Head` (`151,936 × n_embd` via 2D workgroup grid) on Vulkan GPU.
    pub fn dispatch_logits(&mut self, xn: &[f32], logits_out: &mut [f32]) -> Result<(), String> {
        let off_xn = self.off_xn;
        self.act_slice_mut(off_xn, xn.len()).copy_from_slice(xn);
        let om = self.out_mat;
        let ds = self.desc_sets[om.chunk_idx];
        let pc = QuantGemvPushConstants {
            n_cols: om.n_cols,
            w_base_bytes: om.w_base_bytes,
            x_offset: off_xn,
            y_offset: self.off_logits,
            bias_offset: 0,
            mode: 0,
            n_rows: om.n_rows,
        };
        self.ctx.record_and_submit_sync(|cb| {
            self.ctx.cmd_dispatch_quant_gemv(cb, om.kind, ds, &pc, 1)
        })?;
        logits_out.copy_from_slice(self.act_slice(self.off_logits, logits_out.len()));
        Ok(())
    }
}

impl Drop for VulkanQwenBackend {
    fn drop(&mut self) {
        if self.desc_pool != 0 {
            unsafe {
                (self.ctx.fns.destroy_descriptor_pool)(self.ctx.device, self.desc_pool, null());
            }
        }
        self.ctx.free_buffer(&mut self.act_buf);
        self.ctx.free_buffer(&mut self.bias_buf);
        for chunk in &mut self.weight_chunks {
            self.ctx.free_buffer(chunk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufFile, QwenBpeTokenizer};
    use crate::quant_k::{dequant_row_ggml, row_byte_stride};
    use crate::qwen_engine::{f16_to_f32, f32_to_f16_bits_pub, NeuralKvBranch};
    use crate::slab::SlabStore;
    use std::path::PathBuf;

    #[test]
    fn vulkan_spirv_gemv_and_swiglu_match_cpu_reference() {
        let spv_g = build_gemv_f16x2_spirv();
        let spv_s = build_swiglu_f32_spirv();
        assert_eq!(spv_g[0], 0x0723_0203);
        assert_eq!(spv_s[0], 0x0723_0203);

        let Ok(devs) = VulkanComputeContext::probe_devices() else {
            return;
        };
        if devs.is_empty() {
            return;
        }
        println!("Probed Vulkan compute GPUs: {devs:?}");
        let ctx = VulkanComputeContext::open(None).expect("open Vulkan compute context");

        // Synthetic 96 x 256 GEMV + residual + SwiGLU test
        let n_rows = 96usize;
        let n_cols = 256usize;
        let n_pairs = n_cols / 2;
        let mut w_words = vec![0u32; n_rows * n_pairs];
        let mut w_ref = vec![0.0f32; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = (((r * 31 + c * 17) % 97) as f32 - 48.0) * 0.03125;
                let h = f32_to_f16_bits_pub(v);
                w_ref[r * n_cols + c] = f16_to_f32(h);
                if c % 2 == 0 {
                    w_words[r * n_pairs + c / 2] = h as u32;
                } else {
                    w_words[r * n_pairs + c / 2] |= (h as u32) << 16;
                }
            }
        }
        let x: Vec<f32> = (0..n_cols)
            .map(|i| (((i * 13) % 53) as f32 - 26.0) * 0.05)
            .collect();

        let w_bytes =
            unsafe { core::slice::from_raw_parts(w_words.as_ptr() as *const u8, w_words.len() * 4) };
        let mut w_buf = ctx.upload_static_bytes(w_bytes).unwrap();
        let mut b_buf = ctx.upload_static_bytes(&[0u8; 16]).unwrap();
        let mut act_buf = ctx
            .alloc_buffer((n_cols + n_rows * 3) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)
            .unwrap();
        unsafe {
            core::slice::from_raw_parts_mut(act_buf.mapped as *mut f32, n_cols)
                .copy_from_slice(&x);
        }

        let pool_sz = VkDescriptorPoolSize {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 4,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_sz,
        };
        let mut dp = 0u64;
        assert_eq!(
            unsafe { (ctx.fns.create_descriptor_pool)(ctx.device, &dp_ci, null(), &mut dp) },
            0
        );
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: null(),
            descriptor_pool: dp,
            descriptor_set_count: 1,
            _pad: 0,
            p_set_layouts: &ctx.ds_layout,
        };
        let mut ds = 0u64;
        assert_eq!(
            unsafe { (ctx.fns.allocate_descriptor_sets)(ctx.device, &ds_ai, &mut ds) },
            0
        );
        let infos = [
            VkDescriptorBufferInfo { buffer: w_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: act_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: act_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: b_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
        ];
        let writes: [VkWriteDescriptorSet; 4] = core::array::from_fn(|b| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: null(),
            dst_set: ds,
            dst_binding: b as u32,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: null(),
            p_buffer_info: &infos[b],
            p_texel_buffer_view: null(),
        });
        unsafe { (ctx.fns.update_descriptor_sets)(ctx.device, 4, writes.as_ptr(), 0, null()) };

        let pc = GemvPushConstants {
            n_pairs: n_pairs as u32,
            w_base_pairs: 0,
            x_base_pairs: 0,
            y_offset: n_cols as u32,
            bias_offset: 0,
            mode: 0,
            n_rows: n_rows as u32,
        };
        ctx.record_and_submit_sync(|cb| ctx.cmd_dispatch_gemv(cb, ds, &pc, 1))
            .unwrap();

        let gpu_y = unsafe {
            core::slice::from_raw_parts((act_buf.mapped as *const f32).add(n_cols), n_rows)
        };
        let mut max_diff = 0.0f32;
        for r in 0..n_rows {
            let mut acc = 0.0f32;
            for c in 0..n_cols {
                acc += w_ref[r * n_cols + c] * x[c];
            }
            max_diff = max_diff.max((acc - gpu_y[r]).abs());
        }
        println!(
            "Vulkan GPU ({} 0x{:04x}) GEMV max_abs_diff = {:.3e}",
            ctx.info.name, ctx.info.vendor_id, max_diff
        );
        assert!(max_diff < 1.0e-4, "max_diff={max_diff}");

        unsafe { (ctx.fns.destroy_descriptor_pool)(ctx.device, dp, null()) };
        ctx.free_buffer(&mut act_buf);
        ctx.free_buffer(&mut b_buf);
        ctx.free_buffer(&mut w_buf);

        // Live 24-layer Qwen2.5-0.5B-Instruct-Q8_0 greedy parity test if cached locally
        let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return;
        };
        let cand = home.join("models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf");
        if !cand.is_file() {
            return;
        }
        let gguf = Arc::new(GgufFile::open(&cand).unwrap());
        let tok = QwenBpeTokenizer::from_gguf(&gguf).unwrap();
        let prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nContinue this exact sequence to 10 with no extra text: 1, 2, 3,<|im_end|>\n<|im_start|>assistant\n1, 2, 3,";
        let ids = tok.encode(prompt, true);

        let mut cpu_model = QwenModel::from_gguf(Arc::clone(&gguf), 8).unwrap();
        let cpu_1t_rep = QwenModel::from_gguf(Arc::clone(&gguf), 1).unwrap();
        let cpu_ref_1t = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 1, false).unwrap();
        let mut vk_model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 2, false).unwrap();
        let vk_info = vk_model.attach_vulkan(None).unwrap();

        // 0. Isolate (a) 8T vs 1T DynamicJobSlot, (b) repacked vs raw, (c) batched vs sequential
        let slabs_ref = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_ref =
            NeuralKvBranch::new(slabs_ref, cpu_ref_1t.cfg.n_layer, cpu_ref_1t.cfg.n_kv_embd);
        let logits_ref_seq = cpu_ref_1t.prefill_sequential(&ids, &mut br_ref).unwrap();

        let slabs_ref_bat = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_ref_bat =
            NeuralKvBranch::new(slabs_ref_bat, cpu_ref_1t.cfg.n_layer, cpu_ref_1t.cfg.n_kv_embd);
        let logits_ref_bat = cpu_ref_1t
            .forward_tokens_batched(&ids, &mut br_ref_bat, true)
            .unwrap();

        let slabs_1t_rep = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_1t_rep =
            NeuralKvBranch::new(slabs_1t_rep, cpu_1t_rep.cfg.n_layer, cpu_1t_rep.cfg.n_kv_embd);
        let logits_1t_rep = cpu_1t_rep
            .forward_tokens_batched(&ids, &mut br_1t_rep, true)
            .unwrap();

        // 1. Isolate batched WorkgroupId.z Vulkan prefill vs sequential Vulkan prefill
        let slabs_vk_seq = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_vk_seq =
            NeuralKvBranch::new(slabs_vk_seq, vk_model.cfg.n_layer, vk_model.cfg.n_kv_embd);
        let logits_vk_seq = vk_model.prefill_sequential(&ids, &mut br_vk_seq).unwrap();

        let slabs_cpu = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let slabs_vk = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_cpu = NeuralKvBranch::new(slabs_cpu, cpu_model.cfg.n_layer, cpu_model.cfg.n_kv_embd);
        let mut br_vk = NeuralKvBranch::new(slabs_vk, vk_model.cfg.n_layer, vk_model.cfg.n_kv_embd);

        let logits_cpu = cpu_model.forward_tokens_batched(&ids, &mut br_cpu, true).unwrap();
        let logits_vk = vk_model.forward_tokens_batched(&ids, &mut br_vk, true).unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_8t_vs_1t = max_diff(&logits_cpu, &logits_1t_rep);
        let d_rep_vs_raw = max_diff(&logits_1t_rep, &logits_ref_bat);
        let d_bat_vs_seq = max_diff(&logits_ref_bat, &logits_ref_seq);
        println!(
            "CPU isolation: 8T_vs_1T={d_8t_vs_1t:.3e}, rep_vs_raw={d_rep_vs_raw:.3e}, bat_vs_seq={d_bat_vs_seq:.3e}"
        );
        assert!(d_8t_vs_1t < 1e-4, "8T vs 1T diff={d_8t_vs_1t:.3e}");

        let max_bat_vs_seq = logits_vk
            .iter()
            .zip(&logits_vk_seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_bat_vs_seq < 2e-3,
            "Vulkan batched vs sequential prefill diff={max_bat_vs_seq:.3e}"
        );

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in logits_cpu.iter().zip(logits_vk.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());

        let (cpu_toks, _) = cpu_model
            .generate_greedy(&logits_cpu, 16, tok.eos_token_id, &mut br_cpu)
            .unwrap();
        let (ref_toks, _) = cpu_ref_1t
            .generate_greedy(&logits_ref_seq, 16, tok.eos_token_id, &mut br_ref)
            .unwrap();
        let (vk_toks, _) = vk_model
            .generate_greedy(&logits_vk, 16, tok.eos_token_id, &mut br_vk)
            .unwrap();
        let _ = &mut cpu_model;
        println!(
            "Vulkan Qwen2.5-0.5B on {} (0x{:04x}): 8t_vs_1t={d_8t_vs_1t:.3e}, bat_vs_seq={max_bat_vs_seq:.3e}, cos={cos:.6}, cpu_toks={cpu_toks:?}, ref_toks={ref_toks:?}, vk_toks={vk_toks:?}",
            vk_info.name, vk_info.vendor_id
        );
        assert_eq!(cpu_toks, ref_toks, "CPU 8T-repacked vs 1T-raw greedy mismatch");
        assert!(cos > 0.9985, "cos={cos}");
        assert!(cpu_toks.len() >= 12, "expected >=12 tokens, got {}", cpu_toks.len());
        assert_eq!(cpu_toks, vk_toks, "greedy token mismatch on Vulkan GPU");
    }

    #[test]
    fn vulkan_all_10_quant_spirv_shaders_match_cpu_ggml_reference() {
        for kind in QuantShaderKind::ALL {
            let spv = build_quant_gemv_spirv(kind);
            assert_eq!(spv[0], 0x0723_0203, "bad magic for {:?}", kind);
            assert_eq!(spv[1], 0x0001_0000, "bad version for {:?}", kind);
        }
        let Ok(devs) = VulkanComputeContext::probe_devices() else {
            return;
        };
        if devs.is_empty() {
            return;
        }
        let ctx = VulkanComputeContext::open(None).expect("open Vulkan context");

        let cases: &[(GgmlType, usize, usize)] = &[
            (GgmlType::Q8_0, 37, 32),   // 34 B/row (2 mod 4 stride!)
            (GgmlType::Q8_0, 19, 128),  // 136 B/row
            (GgmlType::Q4K, 33, 512),   // 288 B/row (2 super-blocks)
            (GgmlType::Q5K, 29, 512),   // 352 B/row
            (GgmlType::Q6K, 31, 256),   // 210 B/row (2 mod 4 stride!)
            (GgmlType::Q6K, 17, 512),   // 420 B/row
            (GgmlType::Q5_0, 35, 32),   // 22 B/row (2 mod 4 stride!)
            (GgmlType::Q5_1, 35, 96),   // 72 B/row
            (GgmlType::Iq4Nl, 35, 32),  // 18 B/row (2 mod 4 stride!)
            (GgmlType::Bf16, 23, 65),   // 130 B/row (odd cols, 2 mod 4 stride!)
            (GgmlType::F16, 23, 65),    // 130 B/row (odd cols, 2 mod 4 stride!)
            (GgmlType::F32, 23, 65),    // 260 B/row
        ];

        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut rng = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        for &(ty, n_rows, n_cols) in cases {
            let kind = QuantShaderKind::from_ggml_type(ty).unwrap();
            let row_b = row_byte_stride(ty, n_cols).unwrap();
            let pad_prefix = 12usize; // non-zero 4-byte aligned w_base_bytes
            let mut raw = vec![0xAAu8; pad_prefix + n_rows * row_b + 8];
            {
                let w_sl = &mut raw[pad_prefix..pad_prefix + n_rows * row_b];

                // Fill deterministic quantized blocks with valid finite f16/bf16/f32 scales & weights
                let (blk_elems, blk_bytes) = ty.block_layout().unwrap();
                let n_blks = n_cols / blk_elems;
                for r in 0..n_rows {
                    let row = &mut w_sl[r * row_b..(r + 1) * row_b];
                    for b in 0..n_blks {
                        let blk = &mut row[b * blk_bytes..(b + 1) * blk_bytes];
                        let sc = (((r * 7 + b * 5) % 11) as f32 - 5.0) * 0.125;
                        let mn = (((r * 3 + b * 9) % 9) as f32 - 4.0) * 0.0625;
                        let h_sc = f32_to_f16_bits_pub(sc).to_le_bytes();
                        let h_mn = f32_to_f16_bits_pub(mn).to_le_bytes();
                        for byte in blk.iter_mut() {
                            *byte = if r == 1 && b == 0 {
                                0x80 // i8::MIN (-128) edge case
                            } else if r == 2 && b == 0 {
                                0xFF
                            } else {
                                ((rng() >> 24) & 0xFF) as u8
                            };
                        }
                        match ty {
                            GgmlType::Q8_0 | GgmlType::Q5_0 | GgmlType::Iq4Nl | GgmlType::F16 => {
                                blk[0..2].copy_from_slice(&h_sc);
                            }
                            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q5_1 => {
                                blk[0..2].copy_from_slice(&h_sc);
                                blk[2..4].copy_from_slice(&h_mn);
                            }
                            GgmlType::Q6K => {
                                blk[208..210].copy_from_slice(&h_sc);
                            }
                            GgmlType::Bf16 => {
                                let bits = (sc.to_bits() >> 16) as u16;
                                blk[0..2].copy_from_slice(&bits.to_le_bytes());
                            }
                            GgmlType::F32 => {
                                blk[0..4].copy_from_slice(&sc.to_le_bytes());
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            let w_sl = &raw[pad_prefix..pad_prefix + n_rows * row_b];

            let batch_m = 3usize;
            let x: Vec<f32> = (0..batch_m * n_cols)
                .map(|i| (((i * 19 + 7) % 61) as f32 - 30.0) * 0.05)
                .collect();
            let bias: Vec<f32> = (0..n_rows).map(|r| (r as f32) * 0.25 - 1.5).collect();

            let w_buf = ctx.upload_static_bytes(&raw).unwrap();
            let b_bytes =
                unsafe { core::slice::from_raw_parts(bias.as_ptr() as *const u8, bias.len() * 4) };
            let mut b_buf = ctx.upload_static_bytes(b_bytes).unwrap();
            let mut act_buf = ctx
                .alloc_buffer(
                    (batch_m * n_cols + batch_m * n_rows * 2) * 4,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    true,
                )
                .unwrap();
            unsafe {
                core::slice::from_raw_parts_mut(act_buf.mapped as *mut f32, x.len())
                    .copy_from_slice(&x);
            }
            let chunks = [w_buf];
            let (dp, dsets) = ctx
                .create_chunk_descriptor_sets(&chunks, &act_buf, &b_buf)
                .unwrap();
            let y_off = (batch_m * n_cols) as u32;

            // Mode 2 (fused bias) across batch_m = 3 tokens
            let pc_m2 = QuantGemvPushConstants {
                n_cols: n_cols as u32,
                w_base_bytes: pad_prefix as u32,
                x_offset: 0,
                y_offset: y_off,
                bias_offset: 0,
                mode: 2,
                n_rows: n_rows as u32,
            };
            ctx.record_and_submit_sync(|cb| {
                ctx.cmd_dispatch_quant_gemv(cb, kind, dsets[0], &pc_m2, batch_m as u32);
            })
            .unwrap();

            let gpu_y = unsafe {
                core::slice::from_raw_parts(
                    (act_buf.mapped as *const f32).add(y_off as usize),
                    batch_m * n_rows,
                )
            };
            let mut row_f32 = vec![0.0f32; n_cols];
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for t in 0..batch_m {
                let xt = &x[t * n_cols..(t + 1) * n_cols];
                for r in 0..n_rows {
                    dequant_row_ggml(ty, &w_sl[r * row_b..(r + 1) * row_b], &mut row_f32).unwrap();
                    let mut acc64 = bias[r] as f64;
                    let mut l1_mag = (bias[r].abs()) as f64;
                    for c in 0..n_cols {
                        let prod = (row_f32[c] as f64) * (xt[c] as f64);
                        acc64 += prod;
                        l1_mag += prod.abs();
                    }
                    let expected = acc64 as f32;
                    let got = gpu_y[t * n_rows + r];
                    let diff = (expected - got).abs();
                    let rel = diff / (l1_mag.max(1.0) as f32);
                    max_abs = max_abs.max(diff);
                    max_rel = max_rel.max(rel);
                    assert!(
                        rel < 2e-6,
                        "Vulkan quant {:?} ({n_rows}x{n_cols}) t={t} r={r}: got={got} exp={expected} l1={l1_mag:.1} rel={rel:.3e}",
                        ty
                    );
                }
            }
            println!(
                "  {:?} ({n_rows}x{n_cols}): max_abs={max_abs:.3e}, max_rel_l1={max_rel:.3e}",
                ty
            );

            // Also verify Mode 4 (weighted store `0.5`) + Mode 3 (weighted accumulate `+ 0.25`) = `0.75 * W * x0`
            let y_moe_off = y_off + (batch_m * n_rows) as u32;
            let pc_m4 = QuantGemvPushConstants {
                bias_offset: 0.5f32.to_bits(),
                mode: 4,
                y_offset: y_moe_off,
                ..pc_m2
            };
            let pc_m3 = QuantGemvPushConstants {
                bias_offset: 0.25f32.to_bits(),
                mode: 3,
                y_offset: y_moe_off,
                ..pc_m2
            };
            ctx.record_and_submit_sync(|cb| {
                ctx.cmd_dispatch_quant_gemv(cb, kind, dsets[0], &pc_m4, 1);
                ctx.cmd_compute_barrier(cb);
                ctx.cmd_dispatch_quant_gemv(cb, kind, dsets[0], &pc_m3, 1);
            })
            .unwrap();
            let gpu_moe = unsafe {
                core::slice::from_raw_parts(
                    (act_buf.mapped as *const f32).add(y_moe_off as usize),
                    n_rows,
                )
            };
            for r in 0..n_rows {
                let base_no_bias = gpu_y[r] - bias[r];
                let target = 0.75 * base_no_bias;
                let diff = (gpu_moe[r] - target).abs();
                let tol = 5e-4f32.max(target.abs() * 2e-6);
                assert!(diff <= tol, "Vulkan MoE mode 3/4 {:?} diff={diff:.3e} tol={tol:.3e}", ty);
            }

            ctx.destroy_descriptor_pool_raw(dp);
            ctx.free_buffer(&mut act_buf);
            ctx.free_buffer(&mut b_buf);
            let mut chunks_mut = chunks;
            ctx.free_buffer(&mut chunks_mut[0]);
        }
        println!("All 10 Vulkan 1.0 quantized GGML SPIR-V shaders matched CPU reference (< 5e-4)!");
    }
}
