//! Empirical C-vs-Rust ABI layout verifier using `clang`.
//!
//! Compiles a C probe directly against the pinned `NVIDIA/open-gpu-kernel-modules`
//! `595.99.02` headers and asserts bit-exact `sizeof` and `offsetof` parity
//! against `crucible_gb202::bindings_595_99_02`.

use std::collections::BTreeMap;
use std::fs;
use std::mem::{offset_of, size_of};
use std::path::Path;
use std::process::Command;

use crucible_gb202::bindings_595_99_02 as b;

#[derive(Debug, Clone)]
pub struct LayoutCheckReport {
    pub checks_passed: usize,
    pub clang_version: String,
    pub details: Vec<String>,
}

const C_PROBE_SRC: &str = r#"
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#define NV_KERNEL_BUILD 1
#define PORT_IS_KERNEL_BUILD 1
#define PORT_IS_CHECKED_BUILD 0
#define PORT_MODULE_atomic 1
#define PORT_MODULE_core 1
#define PORT_MODULE_cpu 1
#define PORT_MODULE_crypto 0
#define PORT_MODULE_debug 1
#define PORT_MODULE_memory 1
#define PORT_MODULE_safe 1
#define PORT_MODULE_string 1
#define PORT_MODULE_sync 1
#define PORT_MODULE_thread 1
#define PORT_MODULE_util 1
#define PORT_ATOMIC_64_BIT_SUPPORTED 1
#define NV_CPU_INTRINSICS_KERNEL 0
#define RMCFG_FEATURE_PLATFORM_UNIX 1
#define NV_RM_ARCH_64BIT 1
#define _G_GPU_NVOC_H_ 1
#define _G_CHIPSET_NVOC_H_ 1

#include "nvtypes.h"
#include "nvmisc.h"
#include "nvstatus.h"
#include "nvos.h"
#include "class/cl0000.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/clb0b5sw.h"
#include "class/clca6f.h"
#include "ctrl/ctrl906f.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrlc36f.h"
#include "ctrl/ctrl0080/ctrl0080dma.h"
#include "ctrl/ctrl2080/ctrl2080ce.h"
#include "ctrl/ctrl2080/ctrl2080dma.h"
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080gr.h"
#include "ctrl/ctrl2080/ctrl2080internal.h"
#include "ctrl/ctrl2080/ctrl2080perf.h"
#include "gsp/gsp_fw_wpr_meta.h"
#include "gsp/gspifpub.h"
#include "gpu/fsp/kern_fsp_cot_payload.h"
#include "gpu/gsp/gsp_init_args.h"
#include "libos_init_args.h"
#include "msgq/msgq_priv.h"
#include "rmRiscvUcode.h"

#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrl2080/ctrl2080bios.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl0073/ctrl0073system.h"
#include "nvacpitypes.h"
#include "gpu/gpu_acpi_data.h"
#include "gpu/nvbitmask.h"

typedef struct {
    NvU16 deviceID;
    NvU16 vendorID;
    NvU16 subdeviceID;
    NvU16 subvendorID;
    NvU8  revisionID;
} BUSINFO;

#include "gpu/gsp/gsp_static_config.h"

#define RPC_STRUCTURES
#include "vgpu/sdk-structures.h"
#include "g_sdk-structures.h"
#include "vgpu/rpc_headers.h"
#include "g_rpc-structures.h"

#define RPC_MESSAGE_STRUCTURES
typedef union { NvU32 dummy; } rpc_generic_union;
#include "g_rpc-message-header.h"

typedef struct GSP_MSG_QUEUE_ELEMENT_CHECK {
    NvU8  authTagBuffer[16];
    NvU8  aadBuffer[16];
    NvU32 checkSum;
    NvU32 seqNum;
    NvU32 elemCount;
    NV_DECLARE_ALIGNED(rpc_message_header_v rpc, 8);
} GSP_MSG_QUEUE_ELEMENT_CHECK;

typedef struct PACKED_REGISTRY_ENTRY_CHECK {
    NvU32 nameOffset;
    NvU8  type;
    NvU32 data;
    NvU32 length;
} PACKED_REGISTRY_ENTRY_CHECK;

typedef struct PACKED_REGISTRY_TABLE_CHECK {
    NvU32 size;
    NvU32 numEntries;
} PACKED_REGISTRY_TABLE_CHECK;

#define P(T) printf("SIZE %s %zu\n", #T, sizeof(T))
#define O(T, F) printf("OFF %s.%s %zu\n", #T, #F, offsetof(T, F))

int main(void) {
    P(GspFwWprMeta);
    O(GspFwWprMeta, magic);
    O(GspFwWprMeta, sysmemAddrOfRadix3Elf);
    O(GspFwWprMeta, sysmemAddrOfSignature);
    O(GspFwWprMeta, nonWprHeapSize);
    O(GspFwWprMeta, gspFwHeapSize);
    O(GspFwWprMeta, frtsSize);
    O(GspFwWprMeta, vgaWorkspaceSize);
    O(GspFwWprMeta, sysmemAddrOfCrashReportQueue);
    O(GspFwWprMeta, gspFwHeapVfPartitionCount);
    O(GspFwWprMeta, flags);
    O(GspFwWprMeta, pmuReservedSize);
    O(GspFwWprMeta, verified);

    P(NVDM_PAYLOAD_COT);
    O(NVDM_PAYLOAD_COT, version);
    O(NVDM_PAYLOAD_COT, size);
    O(NVDM_PAYLOAD_COT, gspFmcSysmemOffset);
    O(NVDM_PAYLOAD_COT, frtsSysmemOffset);
    O(NVDM_PAYLOAD_COT, frtsVidmemOffset);
    O(NVDM_PAYLOAD_COT, hash384);
    O(NVDM_PAYLOAD_COT, publicKey);
    O(NVDM_PAYLOAD_COT, signature);
    O(NVDM_PAYLOAD_COT, gspBootArgsSysmemOffset);

    P(GSP_FMC_BOOT_PARAMS);
    O(GSP_FMC_BOOT_PARAMS, initParams);
    O(GSP_FMC_BOOT_PARAMS, bootGspRmParams);
    O(GSP_FMC_BOOT_PARAMS, gspRmParams);
    O(GSP_FMC_BOOT_PARAMS, gspSpdmParams);
    O(GSP_FMC_BOOT_PARAMS, gspRmMemParams);

    P(LibosMemoryRegionInitArgument);
    O(LibosMemoryRegionInitArgument, id8);
    O(LibosMemoryRegionInitArgument, pa);
    O(LibosMemoryRegionInitArgument, size);
    O(LibosMemoryRegionInitArgument, kind);
    O(LibosMemoryRegionInitArgument, loc);

    P(MESSAGE_QUEUE_INIT_ARGUMENTS);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, sharedMemPhysAddr);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, pageTableEntryCount);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, cmdQueueOffset);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, statQueueOffset);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, queueHeaderAlign);
    O(MESSAGE_QUEUE_INIT_ARGUMENTS, queueElementAlign);

    P(GSP_ARGUMENTS_CACHED);
    O(GSP_ARGUMENTS_CACHED, srInitArguments);
    O(GSP_ARGUMENTS_CACHED, gpuInstance);
    O(GSP_ARGUMENTS_CACHED, bDmemStack);
    O(GSP_ARGUMENTS_CACHED, profilerArgs);
    O(GSP_ARGUMENTS_CACHED, sysmemHeapArgs);
    O(GSP_ARGUMENTS_CACHED, rmStateMonitorBufferArgs);

    P(msgqTxHeader);
    O(msgqTxHeader, rxHdrOff);
    O(msgqTxHeader, entryOff);
    P(msgqRxHeader);

    P(rpc_message_header_v03_00);
    O(rpc_message_header_v03_00, length);
    O(rpc_message_header_v03_00, function);
    O(rpc_message_header_v03_00, rpc_result);
    O(rpc_message_header_v03_00, sequence);
    O(rpc_message_header_v03_00, u);

    P(GSP_MSG_QUEUE_ELEMENT_CHECK);
    O(GSP_MSG_QUEUE_ELEMENT_CHECK, checkSum);
    O(GSP_MSG_QUEUE_ELEMENT_CHECK, seqNum);
    O(GSP_MSG_QUEUE_ELEMENT_CHECK, elemCount);
    O(GSP_MSG_QUEUE_ELEMENT_CHECK, rpc);

    P(RM_RISCV_UCODE_DESC);
    O(RM_RISCV_UCODE_DESC, version);
    O(RM_RISCV_UCODE_DESC, appVersion);
    O(RM_RISCV_UCODE_DESC, manifestOffset);
    O(RM_RISCV_UCODE_DESC, monitorDataOffset);
    O(RM_RISCV_UCODE_DESC, monitorCodeOffset);

    P(PACKED_REGISTRY_ENTRY_CHECK);
    O(PACKED_REGISTRY_ENTRY_CHECK, data);
    P(PACKED_REGISTRY_TABLE_CHECK);

    P(GspSystemInfo);
    O(GspSystemInfo, gpuPhysAddr);
    O(GspSystemInfo, gpuPhysFbAddr);
    O(GspSystemInfo, gpuPhysInstAddr);
    O(GspSystemInfo, gpuPhysIoAddr);
    O(GspSystemInfo, nvDomainBusDeviceFunc);
    O(GspSystemInfo, maxUserVa);
    O(GspSystemInfo, PCIDeviceID);
    O(GspSystemInfo, PCISubDeviceID);
    O(GspSystemInfo, PCIRevisionID);
    O(GspSystemInfo, bFlrSupported);
    O(GspSystemInfo, b64bBar0Supported);
    O(GspSystemInfo, bIsPassthru);
    O(GspSystemInfo, hostPageSize);

    P(GspStaticConfigInfo);
    O(GspStaticConfigInfo, fb_length);
    O(GspStaticConfigInfo, gpuNameString);
    O(GspStaticConfigInfo, gpuShortNameString);
    O(GspStaticConfigInfo, bar1PdeBase);
    O(GspStaticConfigInfo, bar2PdeBase);
    O(GspStaticConfigInfo, ecidInfo);
    O(GspStaticConfigInfo, fwWprLayoutOffset);

    P(rpc_gsp_rm_alloc_v03_00);
    O(rpc_gsp_rm_alloc_v03_00, hClass);
    O(rpc_gsp_rm_alloc_v03_00, paramsSize);
    O(rpc_gsp_rm_alloc_v03_00, flags);

    P(rpc_gsp_rm_control_v03_00);
    O(rpc_gsp_rm_control_v03_00, cmd);
    O(rpc_gsp_rm_control_v03_00, status);
    O(rpc_gsp_rm_control_v03_00, paramsSize);
    O(rpc_gsp_rm_control_v03_00, reserved0);

    P(rpc_free_v03_00);
    P(NV_MEMORY_DESC_PARAMS_v18_01);
    O(NV_MEMORY_DESC_PARAMS_v18_01, size);
    O(NV_MEMORY_DESC_PARAMS_v18_01, addressSpace);
    O(NV_MEMORY_DESC_PARAMS_v18_01, cacheAttrib);

    P(NV_CHANNEL_ALLOC_PARAMS);
    O(NV_CHANNEL_ALLOC_PARAMS, gpFifoOffset);
    O(NV_CHANNEL_ALLOC_PARAMS, hVASpace);
    O(NV_CHANNEL_ALLOC_PARAMS, hUserdMemory);
    O(NV_CHANNEL_ALLOC_PARAMS, userdOffset);
    O(NV_CHANNEL_ALLOC_PARAMS, engineType);
    O(NV_CHANNEL_ALLOC_PARAMS, cid);
    O(NV_CHANNEL_ALLOC_PARAMS, instanceMem);
    O(NV_CHANNEL_ALLOC_PARAMS, userdMem);
    O(NV_CHANNEL_ALLOC_PARAMS, ramfcMem);
    O(NV_CHANNEL_ALLOC_PARAMS, mthdbufMem);
    O(NV_CHANNEL_ALLOC_PARAMS, hPhysChannelGroup);
    O(NV_CHANNEL_ALLOC_PARAMS, internalFlags);
    O(NV_CHANNEL_ALLOC_PARAMS, errorNotifierMem);

    P(NV_CHANNEL_ALLOC_PARAMS_v1F_04);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, gpFifoOffset);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, hVASpace);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, userdOffset);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, engineType);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, instanceMem);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, ramfcMem);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, userdMem);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, mthdbufMem);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, hPhysChannelGroup);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, internalFlags);
    O(NV_CHANNEL_ALLOC_PARAMS_v1F_04, errorNotifierMem);

    P(rpc_alloc_channel_dma_v1F_04);
    O(rpc_alloc_channel_dma_v1F_04, hClass);
    O(rpc_alloc_channel_dma_v1F_04, params);
    O(rpc_alloc_channel_dma_v1F_04, chid);

    P(NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05);
    O(NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05, physAddress);
    O(NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05, numEntries);
    O(NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05, flags);
    O(NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05, hVASpace);

    P(rpc_set_page_directory_v1E_05);
    O(rpc_set_page_directory_v1E_05, pasid);
    O(rpc_set_page_directory_v1E_05, params);

    P(rpc_rc_triggered_v17_02);
    O(rpc_rc_triggered_v17_02, nv2080EngineType);
    O(rpc_rc_triggered_v17_02, chid);
    O(rpc_rc_triggered_v17_02, exceptType);
    O(rpc_rc_triggered_v17_02, partitionAttributionId);
    O(rpc_rc_triggered_v17_02, mmuFaultAddrLo);
    O(rpc_rc_triggered_v17_02, mmuFaultAddrHi);
    O(rpc_rc_triggered_v17_02, mmuFaultType);
    O(rpc_rc_triggered_v17_02, rcJournalBufferSize);

    P(rpc_os_error_log_v17_00);
    O(rpc_os_error_log_v17_00, exceptType);
    O(rpc_os_error_log_v17_00, runlistId);
    O(rpc_os_error_log_v17_00, chid);
    O(rpc_os_error_log_v17_00, errString);

    P(NV0000_ALLOC_PARAMETERS);
    O(NV0000_ALLOC_PARAMETERS, processName);
    O(NV0000_ALLOC_PARAMETERS, pOsPidInfo);

    P(NV0080_ALLOC_PARAMETERS);
    O(NV0080_ALLOC_PARAMETERS, vaSpaceSize);
    O(NV0080_ALLOC_PARAMETERS, vaMode);
    P(NV2080_ALLOC_PARAMETERS);
    P(NV_VASPACE_ALLOCATION_PARAMETERS);
    O(NV_VASPACE_ALLOCATION_PARAMETERS, vaSize);
    O(NV_VASPACE_ALLOCATION_PARAMETERS, bigPageSize);
    O(NV_VASPACE_ALLOCATION_PARAMETERS, vaBase);
    O(NV_VASPACE_ALLOCATION_PARAMETERS, pasid);
    P(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS);
    O(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS, hVASpace);
    O(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS, engineType);
    P(NV_MEMORY_ALLOCATION_PARAMS);
    O(NV_MEMORY_ALLOCATION_PARAMS, rangeLo);
    O(NV_MEMORY_ALLOCATION_PARAMS, size);
    O(NV_MEMORY_ALLOCATION_PARAMS, offset);
    O(NV_MEMORY_ALLOCATION_PARAMS, hVASpace);
    O(NV_MEMORY_ALLOCATION_PARAMS, numaNode);
    P(NVB0B5_ALLOCATION_PARAMETERS);
    P(NV_GR_ALLOCATION_PARAMETERS);
    P(NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS);
    P(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS);
    P(NV2080_CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE_PARAMS);
    P(NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY, physAttr);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY, bufferId);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY, bInitialize);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY, bNonmapped);
    P(NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS, virtAddress);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS, entryCount);
    O(NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS, promoteEntry);
    P(NV2080_CTRL_INTERNAL_STATIC_GR_GET_CONTEXT_BUFFERS_INFO_PARAMS);
    P(NV2080_CTRL_GR_CTX_BUFFER_INFO);
    O(NV2080_CTRL_GR_CTX_BUFFER_INFO, physAddr);
    O(NV2080_CTRL_GR_CTX_BUFFER_INFO, bufferType);
    O(NV2080_CTRL_GR_CTX_BUFFER_INFO, aperture);
    O(NV2080_CTRL_GR_CTX_BUFFER_INFO, bIsContigous);
    O(NV2080_CTRL_GR_CTX_BUFFER_INFO, uuid);
    P(NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS);
    O(NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS, bufferCount);
    O(NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS, ctxBufferInfo);
    P(NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS);
    O(NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS, classEngineID);
    P(NV2080_CTRL_DMA_INVALIDATE_TLB_PARAMS);
    O(NV2080_CTRL_DMA_INVALIDATE_TLB_PARAMS, hVASpace);
    P(NV2080_CTRL_PERF_BOOST_PARAMS);
    O(NV2080_CTRL_PERF_BOOST_PARAMS, flags);
    O(NV2080_CTRL_PERF_BOOST_PARAMS, duration);
    P(Nvca6fControl);
    O(Nvca6fControl, GPPut);
    return 0;
}
"#;

pub fn verify_c_vs_rust_layout(open_gpu_src: &Path) -> Result<LayoutCheckReport, String> {
    let ver_out = Command::new("clang")
        .arg("--version")
        .output()
        .map_err(|e| format!("failed to run clang --version: {e}"))?;
    let clang_version = String::from_utf8_lossy(&ver_out.stdout)
        .lines()
        .next()
        .unwrap_or("clang")
        .trim()
        .to_string();

    let tmp_dir = std::env::temp_dir().join(format!(
        "crucible-layout-check-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed to create {}: {e}", tmp_dir.display()))?;

    let c_file = tmp_dir.join("probe.c");
    let bin_file = tmp_dir.join("probe");
    fs::write(&c_file, C_PROBE_SRC)
        .map_err(|e| format!("failed to write C probe: {e}"))?;

    let include_dirs = [
        "src/common/sdk/nvidia/inc",
        "src/common/inc",
        "src/common/uproc/os/common/include",
        "src/nvidia/inc",
        "src/nvidia/inc/kernel",
        "src/nvidia/inc/libraries",
        "src/nvidia/arch/nvalloc/common/inc",
        "src/nvidia/generated",
        "src/common/shared/inc",
        "src/nvidia/interface",
    ];

    let mut cmd = Command::new("clang");
    cmd.args(["-O0", "-x", "c"])
        .arg(&c_file)
        .arg("-o")
        .arg(&bin_file);
    for rel in include_dirs {
        cmd.arg("-I").arg(open_gpu_src.join(rel));
    }

    let comp = cmd
        .output()
        .map_err(|e| format!("failed to execute clang: {e}"))?;
    if !comp.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "clang failed to compile 595.99.02 layout probe:\n{}",
            String::from_utf8_lossy(&comp.stderr)
        ));
    }

    let run = Command::new(&bin_file)
        .output()
        .map_err(|e| format!("failed to execute layout probe: {e}"))?;
    let _ = fs::remove_dir_all(&tmp_dir);
    if !run.status.success() {
        return Err(format!(
            "layout probe exited with status {:?}",
            run.status.code()
        ));
    }

    let mut c_map: BTreeMap<String, usize> = BTreeMap::new();
    for line in String::from_utf8_lossy(&run.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() == 3 {
            let key = format!("{}:{}", parts[0], parts[1]);
            let val = parts[2]
                .parse::<usize>()
                .map_err(|e| format!("bad probe integer '{}': {e}", parts[2]))?;
            c_map.insert(key, val);
        }
    }

    let expected: &[(&str, usize)] = &[
        ("SIZE:GspFwWprMeta", size_of::<b::GspFwWprMeta>()),
        ("OFF:GspFwWprMeta.magic", offset_of!(b::GspFwWprMeta, magic)),
        ("OFF:GspFwWprMeta.sysmemAddrOfRadix3Elf", offset_of!(b::GspFwWprMeta, sysmemAddrOfRadix3Elf)),
        ("OFF:GspFwWprMeta.sysmemAddrOfSignature", offset_of!(b::GspFwWprMeta, sysmemAddrOfSignature)),
        ("OFF:GspFwWprMeta.nonWprHeapSize", offset_of!(b::GspFwWprMeta, nonWprHeapSize)),
        ("OFF:GspFwWprMeta.gspFwHeapSize", offset_of!(b::GspFwWprMeta, gspFwHeapSize)),
        ("OFF:GspFwWprMeta.frtsSize", offset_of!(b::GspFwWprMeta, frtsSize)),
        ("OFF:GspFwWprMeta.vgaWorkspaceSize", offset_of!(b::GspFwWprMeta, vgaWorkspaceSize)),
        ("OFF:GspFwWprMeta.sysmemAddrOfCrashReportQueue", offset_of!(b::GspFwWprMeta, sysmemAddrOfCrashReportQueue)),
        ("OFF:GspFwWprMeta.gspFwHeapVfPartitionCount", offset_of!(b::GspFwWprMeta, gspFwHeapVfPartitionCount)),
        ("OFF:GspFwWprMeta.flags", offset_of!(b::GspFwWprMeta, flags)),
        ("OFF:GspFwWprMeta.pmuReservedSize", offset_of!(b::GspFwWprMeta, pmuReservedSize)),
        ("OFF:GspFwWprMeta.verified", offset_of!(b::GspFwWprMeta, verified)),

        ("SIZE:NVDM_PAYLOAD_COT", size_of::<b::NvdmPayloadCot>()),
        ("OFF:NVDM_PAYLOAD_COT.version", offset_of!(b::NvdmPayloadCot, version)),
        ("OFF:NVDM_PAYLOAD_COT.size", offset_of!(b::NvdmPayloadCot, size)),
        ("OFF:NVDM_PAYLOAD_COT.gspFmcSysmemOffset", offset_of!(b::NvdmPayloadCot, gspFmcSysmemOffset)),
        ("OFF:NVDM_PAYLOAD_COT.frtsSysmemOffset", offset_of!(b::NvdmPayloadCot, frtsSysmemOffset)),
        ("OFF:NVDM_PAYLOAD_COT.frtsVidmemOffset", offset_of!(b::NvdmPayloadCot, frtsVidmemOffset)),
        ("OFF:NVDM_PAYLOAD_COT.hash384", offset_of!(b::NvdmPayloadCot, hash384)),
        ("OFF:NVDM_PAYLOAD_COT.publicKey", offset_of!(b::NvdmPayloadCot, publicKey)),
        ("OFF:NVDM_PAYLOAD_COT.signature", offset_of!(b::NvdmPayloadCot, signature)),
        ("OFF:NVDM_PAYLOAD_COT.gspBootArgsSysmemOffset", offset_of!(b::NvdmPayloadCot, gspBootArgsSysmemOffset)),

        ("SIZE:GSP_FMC_BOOT_PARAMS", size_of::<b::GspFmcBootParams>()),
        ("OFF:GSP_FMC_BOOT_PARAMS.initParams", offset_of!(b::GspFmcBootParams, initParams)),
        ("OFF:GSP_FMC_BOOT_PARAMS.bootGspRmParams", offset_of!(b::GspFmcBootParams, bootGspRmParams)),
        ("OFF:GSP_FMC_BOOT_PARAMS.gspRmParams", offset_of!(b::GspFmcBootParams, gspRmParams)),
        ("OFF:GSP_FMC_BOOT_PARAMS.gspSpdmParams", offset_of!(b::GspFmcBootParams, gspSpdmParams)),
        ("OFF:GSP_FMC_BOOT_PARAMS.gspRmMemParams", offset_of!(b::GspFmcBootParams, gspRmMemParams)),

        ("SIZE:LibosMemoryRegionInitArgument", size_of::<b::LibosMemoryRegionInitArgument>()),
        ("OFF:LibosMemoryRegionInitArgument.id8", offset_of!(b::LibosMemoryRegionInitArgument, id8)),
        ("OFF:LibosMemoryRegionInitArgument.pa", offset_of!(b::LibosMemoryRegionInitArgument, pa)),
        ("OFF:LibosMemoryRegionInitArgument.size", offset_of!(b::LibosMemoryRegionInitArgument, size)),
        ("OFF:LibosMemoryRegionInitArgument.kind", offset_of!(b::LibosMemoryRegionInitArgument, kind)),
        ("OFF:LibosMemoryRegionInitArgument.loc", offset_of!(b::LibosMemoryRegionInitArgument, loc)),

        ("SIZE:MESSAGE_QUEUE_INIT_ARGUMENTS", size_of::<b::MessageQueueInitArguments>()),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.sharedMemPhysAddr", offset_of!(b::MessageQueueInitArguments, sharedMemPhysAddr)),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.pageTableEntryCount", offset_of!(b::MessageQueueInitArguments, pageTableEntryCount)),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.cmdQueueOffset", offset_of!(b::MessageQueueInitArguments, cmdQueueOffset)),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.statQueueOffset", offset_of!(b::MessageQueueInitArguments, statQueueOffset)),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.queueHeaderAlign", offset_of!(b::MessageQueueInitArguments, queueHeaderAlign)),
        ("OFF:MESSAGE_QUEUE_INIT_ARGUMENTS.queueElementAlign", offset_of!(b::MessageQueueInitArguments, queueElementAlign)),

        ("SIZE:GSP_ARGUMENTS_CACHED", size_of::<b::GspArgumentsCached>()),
        ("OFF:GSP_ARGUMENTS_CACHED.srInitArguments", offset_of!(b::GspArgumentsCached, srInitArguments)),
        ("OFF:GSP_ARGUMENTS_CACHED.gpuInstance", offset_of!(b::GspArgumentsCached, gpuInstance)),
        ("OFF:GSP_ARGUMENTS_CACHED.bDmemStack", offset_of!(b::GspArgumentsCached, bDmemStack)),
        ("OFF:GSP_ARGUMENTS_CACHED.profilerArgs", offset_of!(b::GspArgumentsCached, profilerArgs)),
        ("OFF:GSP_ARGUMENTS_CACHED.sysmemHeapArgs", offset_of!(b::GspArgumentsCached, sysmemHeapArgs)),
        ("OFF:GSP_ARGUMENTS_CACHED.rmStateMonitorBufferArgs", offset_of!(b::GspArgumentsCached, rmStateMonitorBufferArgs)),

        ("SIZE:msgqTxHeader", size_of::<b::MsgqTxHeader>()),
        ("OFF:msgqTxHeader.rxHdrOff", offset_of!(b::MsgqTxHeader, rxHdrOff)),
        ("OFF:msgqTxHeader.entryOff", offset_of!(b::MsgqTxHeader, entryOff)),
        ("SIZE:msgqRxHeader", size_of::<b::MsgqRxHeader>()),

        ("SIZE:rpc_message_header_v03_00", size_of::<b::RpcMessageHeaderV03_00>()),
        ("OFF:rpc_message_header_v03_00.length", offset_of!(b::RpcMessageHeaderV03_00, length)),
        ("OFF:rpc_message_header_v03_00.function", offset_of!(b::RpcMessageHeaderV03_00, function)),
        ("OFF:rpc_message_header_v03_00.rpc_result", offset_of!(b::RpcMessageHeaderV03_00, rpc_result)),
        ("OFF:rpc_message_header_v03_00.sequence", offset_of!(b::RpcMessageHeaderV03_00, sequence)),
        ("OFF:rpc_message_header_v03_00.u", offset_of!(b::RpcMessageHeaderV03_00, u_spare_or_gfid)),

        ("SIZE:GSP_MSG_QUEUE_ELEMENT_CHECK", size_of::<b::GspMsgQueueElement>()),
        ("OFF:GSP_MSG_QUEUE_ELEMENT_CHECK.checkSum", offset_of!(b::GspMsgQueueElement, checkSum)),
        ("OFF:GSP_MSG_QUEUE_ELEMENT_CHECK.seqNum", offset_of!(b::GspMsgQueueElement, seqNum)),
        ("OFF:GSP_MSG_QUEUE_ELEMENT_CHECK.elemCount", offset_of!(b::GspMsgQueueElement, elemCount)),
        ("OFF:GSP_MSG_QUEUE_ELEMENT_CHECK.rpc", offset_of!(b::GspMsgQueueElement, rpc)),

        ("SIZE:RM_RISCV_UCODE_DESC", size_of::<b::RmRiscvUcodeDesc>()),
        ("OFF:RM_RISCV_UCODE_DESC.version", offset_of!(b::RmRiscvUcodeDesc, version)),
        ("OFF:RM_RISCV_UCODE_DESC.appVersion", offset_of!(b::RmRiscvUcodeDesc, appVersion)),
        ("OFF:RM_RISCV_UCODE_DESC.manifestOffset", offset_of!(b::RmRiscvUcodeDesc, manifestOffset)),
        ("OFF:RM_RISCV_UCODE_DESC.monitorDataOffset", offset_of!(b::RmRiscvUcodeDesc, monitorDataOffset)),
        ("OFF:RM_RISCV_UCODE_DESC.monitorCodeOffset", offset_of!(b::RmRiscvUcodeDesc, monitorCodeOffset)),

        ("SIZE:PACKED_REGISTRY_ENTRY_CHECK", size_of::<b::PackedRegistryEntry>()),
        ("OFF:PACKED_REGISTRY_ENTRY_CHECK.data", offset_of!(b::PackedRegistryEntry, data)),
        ("SIZE:PACKED_REGISTRY_TABLE_CHECK", size_of::<b::PackedRegistryTable>()),

        ("SIZE:GspSystemInfo", b::GSP_SYSTEM_INFO_SIZE),
        ("OFF:GspSystemInfo.gpuPhysAddr", b::GSP_SYSTEM_INFO_OFF_GPU_PHYS_ADDR),
        ("OFF:GspSystemInfo.gpuPhysFbAddr", b::GSP_SYSTEM_INFO_OFF_GPU_PHYS_FB_ADDR),
        ("OFF:GspSystemInfo.gpuPhysInstAddr", b::GSP_SYSTEM_INFO_OFF_GPU_PHYS_INST_ADDR),
        ("OFF:GspSystemInfo.gpuPhysIoAddr", b::GSP_SYSTEM_INFO_OFF_GPU_PHYS_IO_ADDR),
        ("OFF:GspSystemInfo.nvDomainBusDeviceFunc", b::GSP_SYSTEM_INFO_OFF_NV_DOMAIN_BDF),
        ("OFF:GspSystemInfo.maxUserVa", b::GSP_SYSTEM_INFO_OFF_MAX_USER_VA),
        ("OFF:GspSystemInfo.PCIDeviceID", b::GSP_SYSTEM_INFO_OFF_PCI_DEVICE_ID),
        ("OFF:GspSystemInfo.PCISubDeviceID", b::GSP_SYSTEM_INFO_OFF_PCI_SUB_DEVICE_ID),
        ("OFF:GspSystemInfo.PCIRevisionID", b::GSP_SYSTEM_INFO_OFF_PCI_REVISION_ID),
        ("OFF:GspSystemInfo.bFlrSupported", b::GSP_SYSTEM_INFO_OFF_FLR_SUPPORTED),
        ("OFF:GspSystemInfo.b64bBar0Supported", b::GSP_SYSTEM_INFO_OFF_64B_BAR0_SUPPORTED),
        ("OFF:GspSystemInfo.bIsPassthru", b::GSP_SYSTEM_INFO_OFF_IS_PASSTHRU),
        ("OFF:GspSystemInfo.hostPageSize", b::GSP_SYSTEM_INFO_OFF_HOST_PAGE_SIZE),

        ("SIZE:GspStaticConfigInfo", b::GSP_STATIC_CONFIG_INFO_SIZE),
        ("OFF:GspStaticConfigInfo.fb_length", b::GSP_STATIC_CONFIG_OFF_FB_LENGTH),
        ("OFF:GspStaticConfigInfo.gpuNameString", b::GSP_STATIC_CONFIG_OFF_GPU_NAME_STRING),
        ("OFF:GspStaticConfigInfo.gpuShortNameString", b::GSP_STATIC_CONFIG_OFF_GPU_SHORT_NAME_STRING),
        ("OFF:GspStaticConfigInfo.bar1PdeBase", b::GSP_STATIC_CONFIG_OFF_BAR1_PDE_BASE),
        ("OFF:GspStaticConfigInfo.bar2PdeBase", b::GSP_STATIC_CONFIG_OFF_BAR2_PDE_BASE),
        ("OFF:GspStaticConfigInfo.ecidInfo", b::GSP_STATIC_CONFIG_OFF_ECID_INFO),
        ("OFF:GspStaticConfigInfo.fwWprLayoutOffset", b::GSP_STATIC_CONFIG_OFF_FW_WPR_LAYOUT_OFFSET),

        ("SIZE:rpc_gsp_rm_alloc_v03_00", size_of::<b::RpcGspRmAllocV03_00>()),
        ("OFF:rpc_gsp_rm_alloc_v03_00.hClass", offset_of!(b::RpcGspRmAllocV03_00, hClass)),
        ("OFF:rpc_gsp_rm_alloc_v03_00.paramsSize", offset_of!(b::RpcGspRmAllocV03_00, paramsSize)),
        ("OFF:rpc_gsp_rm_alloc_v03_00.flags", offset_of!(b::RpcGspRmAllocV03_00, flags)),

        ("SIZE:rpc_gsp_rm_control_v03_00", size_of::<b::RpcGspRmControlV03_00>()),
        ("OFF:rpc_gsp_rm_control_v03_00.cmd", offset_of!(b::RpcGspRmControlV03_00, cmd)),
        ("OFF:rpc_gsp_rm_control_v03_00.status", offset_of!(b::RpcGspRmControlV03_00, status)),
        ("OFF:rpc_gsp_rm_control_v03_00.paramsSize", offset_of!(b::RpcGspRmControlV03_00, paramsSize)),
        ("OFF:rpc_gsp_rm_control_v03_00.reserved0", offset_of!(b::RpcGspRmControlV03_00, reserved0)),

        ("SIZE:rpc_free_v03_00", size_of::<b::RpcFreeV03_00>()),
        ("SIZE:NV_MEMORY_DESC_PARAMS_v18_01", size_of::<b::NvMemoryDescParams>()),
        ("OFF:NV_MEMORY_DESC_PARAMS_v18_01.size", offset_of!(b::NvMemoryDescParams, size)),
        ("OFF:NV_MEMORY_DESC_PARAMS_v18_01.addressSpace", offset_of!(b::NvMemoryDescParams, addressSpace)),
        ("OFF:NV_MEMORY_DESC_PARAMS_v18_01.cacheAttrib", offset_of!(b::NvMemoryDescParams, cacheAttrib)),

        ("SIZE:NV_CHANNEL_ALLOC_PARAMS", size_of::<b::NvChannelAllocParams>()),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.gpFifoOffset", offset_of!(b::NvChannelAllocParams, gpFifoOffset)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.hVASpace", offset_of!(b::NvChannelAllocParams, hVASpace)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.hUserdMemory", offset_of!(b::NvChannelAllocParams, hUserdMemory)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.userdOffset", offset_of!(b::NvChannelAllocParams, userdOffset)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.engineType", offset_of!(b::NvChannelAllocParams, engineType)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.cid", offset_of!(b::NvChannelAllocParams, cid)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.instanceMem", offset_of!(b::NvChannelAllocParams, instanceMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.userdMem", offset_of!(b::NvChannelAllocParams, userdMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.ramfcMem", offset_of!(b::NvChannelAllocParams, ramfcMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.mthdbufMem", offset_of!(b::NvChannelAllocParams, mthdbufMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.hPhysChannelGroup", offset_of!(b::NvChannelAllocParams, hPhysChannelGroup)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.internalFlags", offset_of!(b::NvChannelAllocParams, internalFlags)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS.errorNotifierMem", offset_of!(b::NvChannelAllocParams, errorNotifierMem)),

        ("SIZE:NV_CHANNEL_ALLOC_PARAMS_v1F_04", size_of::<b::NvChannelAllocParamsV1F_04>()),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.gpFifoOffset", offset_of!(b::NvChannelAllocParamsV1F_04, gpFifoOffset)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.hVASpace", offset_of!(b::NvChannelAllocParamsV1F_04, hVASpace)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.userdOffset", offset_of!(b::NvChannelAllocParamsV1F_04, userdOffset)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.engineType", offset_of!(b::NvChannelAllocParamsV1F_04, engineType)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.instanceMem", offset_of!(b::NvChannelAllocParamsV1F_04, instanceMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.ramfcMem", offset_of!(b::NvChannelAllocParamsV1F_04, ramfcMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.userdMem", offset_of!(b::NvChannelAllocParamsV1F_04, userdMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.mthdbufMem", offset_of!(b::NvChannelAllocParamsV1F_04, mthdbufMem)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.hPhysChannelGroup", offset_of!(b::NvChannelAllocParamsV1F_04, hPhysChannelGroup)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.internalFlags", offset_of!(b::NvChannelAllocParamsV1F_04, internalFlags)),
        ("OFF:NV_CHANNEL_ALLOC_PARAMS_v1F_04.errorNotifierMem", offset_of!(b::NvChannelAllocParamsV1F_04, errorNotifierMem)),

        ("SIZE:rpc_alloc_channel_dma_v1F_04", size_of::<b::RpcAllocChannelDmaV1F_04>()),
        ("OFF:rpc_alloc_channel_dma_v1F_04.hClass", offset_of!(b::RpcAllocChannelDmaV1F_04, hClass)),
        ("OFF:rpc_alloc_channel_dma_v1F_04.params", offset_of!(b::RpcAllocChannelDmaV1F_04, params)),
        ("OFF:rpc_alloc_channel_dma_v1F_04.chid", offset_of!(b::RpcAllocChannelDmaV1F_04, chid)),

        ("SIZE:NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05", size_of::<b::Nv0080CtrlDmaSetPageDirectoryParams>()),
        ("OFF:NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05.physAddress", offset_of!(b::Nv0080CtrlDmaSetPageDirectoryParams, physAddress)),
        ("OFF:NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05.numEntries", offset_of!(b::Nv0080CtrlDmaSetPageDirectoryParams, numEntries)),
        ("OFF:NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05.flags", offset_of!(b::Nv0080CtrlDmaSetPageDirectoryParams, flags)),
        ("OFF:NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_PARAMS_v1E_05.hVASpace", offset_of!(b::Nv0080CtrlDmaSetPageDirectoryParams, hVASpace)),

        ("SIZE:rpc_set_page_directory_v1E_05", size_of::<b::RpcSetPageDirectoryV1E_05>()),
        ("OFF:rpc_set_page_directory_v1E_05.pasid", offset_of!(b::RpcSetPageDirectoryV1E_05, pasid)),
        ("OFF:rpc_set_page_directory_v1E_05.params", offset_of!(b::RpcSetPageDirectoryV1E_05, params)),

        ("SIZE:rpc_rc_triggered_v17_02", size_of::<b::RpcRcTriggeredV17_02>()),
        ("OFF:rpc_rc_triggered_v17_02.nv2080EngineType", offset_of!(b::RpcRcTriggeredV17_02, nv2080EngineType)),
        ("OFF:rpc_rc_triggered_v17_02.chid", offset_of!(b::RpcRcTriggeredV17_02, chid)),
        ("OFF:rpc_rc_triggered_v17_02.exceptType", offset_of!(b::RpcRcTriggeredV17_02, exceptType)),
        ("OFF:rpc_rc_triggered_v17_02.partitionAttributionId", offset_of!(b::RpcRcTriggeredV17_02, partitionAttributionId)),
        ("OFF:rpc_rc_triggered_v17_02.mmuFaultAddrLo", offset_of!(b::RpcRcTriggeredV17_02, mmuFaultAddrLo)),
        ("OFF:rpc_rc_triggered_v17_02.mmuFaultAddrHi", offset_of!(b::RpcRcTriggeredV17_02, mmuFaultAddrHi)),
        ("OFF:rpc_rc_triggered_v17_02.mmuFaultType", offset_of!(b::RpcRcTriggeredV17_02, mmuFaultType)),
        ("OFF:rpc_rc_triggered_v17_02.rcJournalBufferSize", offset_of!(b::RpcRcTriggeredV17_02, rcJournalBufferSize)),

        ("SIZE:rpc_os_error_log_v17_00", size_of::<b::RpcOsErrorLogV17_00>()),
        ("OFF:rpc_os_error_log_v17_00.exceptType", offset_of!(b::RpcOsErrorLogV17_00, exceptType)),
        ("OFF:rpc_os_error_log_v17_00.runlistId", offset_of!(b::RpcOsErrorLogV17_00, runlistId)),
        ("OFF:rpc_os_error_log_v17_00.chid", offset_of!(b::RpcOsErrorLogV17_00, chid)),
        ("OFF:rpc_os_error_log_v17_00.errString", offset_of!(b::RpcOsErrorLogV17_00, errString)),

        ("SIZE:NV0000_ALLOC_PARAMETERS", size_of::<b::Nv0000AllocParameters>()),
        ("OFF:NV0000_ALLOC_PARAMETERS.processName", offset_of!(b::Nv0000AllocParameters, processName)),
        ("OFF:NV0000_ALLOC_PARAMETERS.pOsPidInfo", offset_of!(b::Nv0000AllocParameters, pOsPidInfo)),

        ("SIZE:NV0080_ALLOC_PARAMETERS", size_of::<b::Nv0080AllocParameters>()),
        ("OFF:NV0080_ALLOC_PARAMETERS.vaSpaceSize", offset_of!(b::Nv0080AllocParameters, vaSpaceSize)),
        ("OFF:NV0080_ALLOC_PARAMETERS.vaMode", offset_of!(b::Nv0080AllocParameters, vaMode)),
        ("SIZE:NV2080_ALLOC_PARAMETERS", size_of::<b::Nv2080AllocParameters>()),
        ("SIZE:NV_VASPACE_ALLOCATION_PARAMETERS", size_of::<b::NvVaspaceAllocationParameters>()),
        ("OFF:NV_VASPACE_ALLOCATION_PARAMETERS.vaSize", offset_of!(b::NvVaspaceAllocationParameters, vaSize)),
        ("OFF:NV_VASPACE_ALLOCATION_PARAMETERS.bigPageSize", offset_of!(b::NvVaspaceAllocationParameters, bigPageSize)),
        ("OFF:NV_VASPACE_ALLOCATION_PARAMETERS.vaBase", offset_of!(b::NvVaspaceAllocationParameters, vaBase)),
        ("OFF:NV_VASPACE_ALLOCATION_PARAMETERS.pasid", offset_of!(b::NvVaspaceAllocationParameters, pasid)),
        ("SIZE:NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS", size_of::<b::NvChannelGroupAllocationParameters>()),
        ("OFF:NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.hVASpace", offset_of!(b::NvChannelGroupAllocationParameters, hVASpace)),
        ("OFF:NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.engineType", offset_of!(b::NvChannelGroupAllocationParameters, engineType)),
        ("SIZE:NV_MEMORY_ALLOCATION_PARAMS", size_of::<b::NvMemoryAllocationParams>()),
        ("OFF:NV_MEMORY_ALLOCATION_PARAMS.rangeLo", offset_of!(b::NvMemoryAllocationParams, rangeLo)),
        ("OFF:NV_MEMORY_ALLOCATION_PARAMS.size", offset_of!(b::NvMemoryAllocationParams, size)),
        ("OFF:NV_MEMORY_ALLOCATION_PARAMS.offset", offset_of!(b::NvMemoryAllocationParams, offset)),
        ("OFF:NV_MEMORY_ALLOCATION_PARAMS.hVASpace", offset_of!(b::NvMemoryAllocationParams, hVASpace)),
        ("OFF:NV_MEMORY_ALLOCATION_PARAMS.numaNode", offset_of!(b::NvMemoryAllocationParams, numaNode)),
        ("SIZE:NVB0B5_ALLOCATION_PARAMETERS", size_of::<b::NvB0B5AllocationParameters>()),
        ("SIZE:NV_GR_ALLOCATION_PARAMETERS", size_of::<b::NvGrAllocationParameters>()),
        ("SIZE:NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS", size_of::<b::NvA06cCtrlGpfifoScheduleParams>()),
        ("SIZE:NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS", size_of::<b::NvC36fCtrlGpfifoGetWorkSubmitTokenParams>()),
        ("SIZE:NV2080_CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE_PARAMS", size_of::<b::Nv2080CtrlCeGetFaultMethodBufferSizeParams>()),
        ("SIZE:NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY", size_of::<b::Nv2080CtrlGpuPromoteCtxBufferEntry>()),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY.physAttr", offset_of!(b::Nv2080CtrlGpuPromoteCtxBufferEntry, physAttr)),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY.bufferId", offset_of!(b::Nv2080CtrlGpuPromoteCtxBufferEntry, bufferId)),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY.bInitialize", offset_of!(b::Nv2080CtrlGpuPromoteCtxBufferEntry, bInitialize)),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY.bNonmapped", offset_of!(b::Nv2080CtrlGpuPromoteCtxBufferEntry, bNonmapped)),
        ("SIZE:NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS", size_of::<b::Nv2080CtrlGpuPromoteCtxParams>()),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS.virtAddress", offset_of!(b::Nv2080CtrlGpuPromoteCtxParams, virtAddress)),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS.entryCount", offset_of!(b::Nv2080CtrlGpuPromoteCtxParams, entryCount)),
        ("OFF:NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS.promoteEntry", offset_of!(b::Nv2080CtrlGpuPromoteCtxParams, promoteEntry)),
        ("SIZE:NV2080_CTRL_INTERNAL_STATIC_GR_GET_CONTEXT_BUFFERS_INFO_PARAMS", size_of::<b::Nv2080CtrlInternalStaticGrGetContextBuffersInfoParams>()),
        ("SIZE:NV2080_CTRL_GR_CTX_BUFFER_INFO", size_of::<b::Nv2080CtrlGrCtxBufferInfo>()),
        ("OFF:NV2080_CTRL_GR_CTX_BUFFER_INFO.physAddr", offset_of!(b::Nv2080CtrlGrCtxBufferInfo, physAddr)),
        ("OFF:NV2080_CTRL_GR_CTX_BUFFER_INFO.bufferType", offset_of!(b::Nv2080CtrlGrCtxBufferInfo, bufferType)),
        ("OFF:NV2080_CTRL_GR_CTX_BUFFER_INFO.aperture", offset_of!(b::Nv2080CtrlGrCtxBufferInfo, aperture)),
        ("OFF:NV2080_CTRL_GR_CTX_BUFFER_INFO.bIsContigous", offset_of!(b::Nv2080CtrlGrCtxBufferInfo, bIsContigous)),
        ("OFF:NV2080_CTRL_GR_CTX_BUFFER_INFO.uuid", offset_of!(b::Nv2080CtrlGrCtxBufferInfo, uuid)),
        ("SIZE:NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS", size_of::<b::Nv2080CtrlGrGetCtxBufferInfoParams>()),
        ("OFF:NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS.bufferCount", offset_of!(b::Nv2080CtrlGrGetCtxBufferInfoParams, bufferCount)),
        ("OFF:NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS.ctxBufferInfo", offset_of!(b::Nv2080CtrlGrGetCtxBufferInfoParams, ctxBufferInfo)),
        ("SIZE:NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS", size_of::<b::Nv906fCtrlGetClassEngineidParams>()),
        ("OFF:NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS.classEngineID", offset_of!(b::Nv906fCtrlGetClassEngineidParams, classEngineID)),
        ("SIZE:NV2080_CTRL_DMA_INVALIDATE_TLB_PARAMS", size_of::<b::Nv2080CtrlDmaInvalidateTlbParams>()),
        ("OFF:NV2080_CTRL_DMA_INVALIDATE_TLB_PARAMS.hVASpace", offset_of!(b::Nv2080CtrlDmaInvalidateTlbParams, hVASpace)),
        ("SIZE:NV2080_CTRL_PERF_BOOST_PARAMS", size_of::<b::Nv2080CtrlPerfBoostParams>()),
        ("OFF:NV2080_CTRL_PERF_BOOST_PARAMS.flags", offset_of!(b::Nv2080CtrlPerfBoostParams, flags)),
        ("OFF:NV2080_CTRL_PERF_BOOST_PARAMS.duration", offset_of!(b::Nv2080CtrlPerfBoostParams, duration)),
        ("SIZE:Nvca6fControl", size_of::<b::Nvca6fControl>()),
        ("OFF:Nvca6fControl.GPPut", offset_of!(b::Nvca6fControl, GPPut)),
    ];

    let mut details = Vec::with_capacity(expected.len());
    for &(key, rust_val) in expected {
        let c_val = c_map
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing C probe key '{key}'"))?;
        if c_val != rust_val {
            return Err(format!(
                "ABI layout mismatch for {key}: C(clang)={c_val} vs Rust={rust_val}"
            ));
        }
        details.push(format!("{key} == {c_val}"));
    }

    Ok(LayoutCheckReport {
        checks_passed: expected.len(),
        clang_version,
        details,
    })
}
