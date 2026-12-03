//! Cold-path GSP-RM RPC client (`595.99.02`) over `GspMsgQueue`.
//!
//! Used exclusively during control-plane setup (RM object allocation, VRAM
//! allocation, `SET_PAGE_DIRECTORY`, channel creation, GR context promotion,
//! and channel teardown) and asynchronous fault-event reception
//! (`NV_VGPU_MSG_EVENT_RC_TRIGGERED = 0x1004`). Hot-path GPU submissions never
//! call into this module.

use crate::bindings_595_99_02::*;
use crate::limb::{LimbError, MmioBus};
use crate::msgq::GspMsgQueue;

/// Captured asynchronous `NV_VGPU_MSG_EVENT_RC_TRIGGERED` (`0x1004`) telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RcFaultEvent {
    pub engine_type: u32,
    pub chid: u32,
    pub except_level: u32,
    pub except_type: u32,
    pub scope: u32,
    pub mmu_fault_addr: u64,
    pub mmu_fault_type: u32,
}

/// Cold-path GSP-RM client wrapping an active `GspMsgQueue`.
pub struct RmClient<'a> {
    pub msgq: &'a mut GspMsgQueue,
    pub last_rc_fault: Option<RcFaultEvent>,
    pub last_xid_msg: [u8; 160],
    pub last_xid_len: usize,
    pub mmu_fault_queued_count: u32,
    pub last_async_fn: u32,
    pub async_event_count: u32,
}

impl<'a> RmClient<'a> {
    pub fn new(msgq: &'a mut GspMsgQueue) -> Self {
        Self {
            msgq,
            last_rc_fault: None,
            last_xid_msg: [0u8; 160],
            last_xid_len: 0,
            mmu_fault_queued_count: 0,
            last_async_fn: 0,
            async_event_count: 0,
        }
    }

    fn record_async_event(&mut self, hdr: RpcMessageHeaderV03_00, payload: &[u8]) {
        self.last_async_fn = hdr.function;
        self.async_event_count = self.async_event_count.saturating_add(1);
        if hdr.function == NV_VGPU_MSG_EVENT_RC_TRIGGERED
            && payload.len() >= core::mem::size_of::<RpcRcTriggeredV17_02>()
        {
            let rc = unsafe {
                core::ptr::read_unaligned(payload.as_ptr() as *const RpcRcTriggeredV17_02)
            };
            self.last_rc_fault = Some(RcFaultEvent {
                engine_type: rc.nv2080EngineType,
                chid: rc.chid,
                except_level: rc.exceptLevel,
                except_type: rc.exceptType,
                scope: rc.scope,
                mmu_fault_addr: ((rc.mmuFaultAddrHi as u64) << 32) | (rc.mmuFaultAddrLo as u64),
                mmu_fault_type: rc.mmuFaultType,
            });
        } else if hdr.function == NV_VGPU_MSG_EVENT_OS_ERROR_LOG
            && payload.len() >= core::mem::size_of::<RpcOsErrorLogV17_00>()
        {
            let log = unsafe {
                core::ptr::read_unaligned(payload.as_ptr() as *const RpcOsErrorLogV17_00)
            };
            let mut n = 0usize;
            for &b in log.errString.iter() {
                if b == 0 || n >= self.last_xid_msg.len() {
                    break;
                }
                // Sanitize for single-line JSON output (no quotes, backslashes, or control chars)
                self.last_xid_msg[n] = match b {
                    b'"' | b'\\' => b'\'',
                    0x20..=0x7E => b,
                    _ => b' ',
                };
                n += 1;
            }
            self.last_xid_len = n;
        } else if hdr.function == NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED {
            self.mmu_fault_queued_count = self.mmu_fault_queued_count.saturating_add(1);
        }
    }

    /// Send an RPC and wait for the synchronous reply matching `function`.
    fn call_rpc<M: MmioBus>(
        &mut self,
        bus: &M,
        function: u32,
        req_payload: &[u8],
        resp_buf: &mut [u8],
        timeout_us: u64,
    ) -> Result<(RpcMessageHeaderV03_00, usize), LimbError> {
        self.msgq.send_rpc(bus, function, req_payload)?;
        let start = bus.now_us();
        loop {
            if let Some((hdr, len)) = self.msgq.try_recv_rpc(resp_buf) {
                if hdr.function == function {
                    return Ok((hdr, len));
                }
                self.record_async_event(hdr, &resp_buf[..len]);
            }
            if bus.now_us().saturating_sub(start) >= timeout_us {
                return Err(LimbError::RmRpcTimeout { function });
            }
            bus.spin_hint();
        }
    }

    /// Poll the GSP status queue for an asynchronous `NV_VGPU_MSG_EVENT_RC_TRIGGERED` (`0x1004`).
    /// If an initial `RC_TRIGGERED` arrives with `mmu_fault_addr == 0`, continues polling briefly
    /// (`150 ms`) to prefer a paired MMU-fault `RC_TRIGGERED` (`except_type == 31`) carrying the
    /// exact faulting GPU virtual address.
    pub fn wait_rc_fault<M: MmioBus>(
        &mut self,
        bus: &M,
        timeout_us: u64,
    ) -> Result<RcFaultEvent, LimbError> {
        let mut best: Option<RcFaultEvent> = self.last_rc_fault.take();
        if let Some(ev) = best {
            if ev.mmu_fault_addr != 0 {
                return Ok(ev);
            }
        }
        let mut first_seen_us: Option<u64> = best.map(|_| bus.now_us());
        let mut rx_buf = [0u8; 4096];
        let start = bus.now_us();
        loop {
            if let Some((hdr, len)) = self.msgq.try_recv_rpc(&mut rx_buf) {
                self.record_async_event(hdr, &rx_buf[..len]);
                if let Some(ev) = self.last_rc_fault.take() {
                    if ev.mmu_fault_addr != 0 {
                        return Ok(ev);
                    }
                    if best.is_none() {
                        best = Some(ev);
                        first_seen_us = Some(bus.now_us());
                    }
                }
            }
            let now = bus.now_us();
            if let Some(t0) = first_seen_us {
                if now.saturating_sub(t0) >= 150_000 {
                    return Ok(best.unwrap());
                }
            }
            if now.saturating_sub(start) >= timeout_us {
                return match best {
                    Some(ev) => Ok(ev),
                    None => Err(LimbError::GmmuFaultNotObserved),
                };
            }
            bus.spin_hint();
        }
    }

    /// Drain any pending async events without blocking.
    pub fn drain_async_events(&mut self) {
        let mut rx_buf = [0u8; 4096];
        while let Some((hdr, len)) = self.msgq.try_recv_rpc(&mut rx_buf) {
            self.record_async_event(hdr, &rx_buf[..len]);
        }
    }

    /// Allocate an RM object via `NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC` (`103`),
    /// copying any output fields returned by GSP-RM back into `params`.
    pub fn rm_alloc<M: MmioBus, T: Copy>(
        &mut self,
        bus: &M,
        h_client: u32,
        h_parent: u32,
        h_object: u32,
        h_class: u32,
        params: Option<&mut T>,
    ) -> Result<(), LimbError> {
        let hdr_sz = core::mem::size_of::<RpcGspRmAllocV03_00>();
        let param_sz = if params.is_some() {
            core::mem::size_of::<T>()
        } else {
            0
        };
        let mut req = [0u8; 2048];
        if hdr_sz + param_sz > req.len() {
            return Err(LimbError::MsgqSendFailed("rm_alloc params too large"));
        }
        let alloc_hdr = RpcGspRmAllocV03_00 {
            hClient: h_client,
            hParent: h_parent,
            hObject: h_object,
            hClass: h_class,
            status: 0,
            paramsSize: param_sz as u32,
            flags: 0,
            reserved: [0; 4],
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&alloc_hdr as *const RpcGspRmAllocV03_00) as *const u8,
                req.as_mut_ptr(),
                hdr_sz,
            );
            if let Some(ref p) = params {
                core::ptr::copy_nonoverlapping(
                    (*p as *const T) as *const u8,
                    req.as_mut_ptr().add(hdr_sz),
                    param_sz,
                );
            }
        }

        let mut resp = [0u8; 2048];
        let (rpc_hdr, resp_len) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC,
            &req[..hdr_sz + param_sz],
            &mut resp,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmAllocFailed {
                hclass: h_class,
                status: rpc_hdr.rpc_result,
            });
        }
        if resp_len < hdr_sz {
            return Err(LimbError::RmAllocFailed {
                hclass: h_class,
                status: 0xFFFF_FFFE,
            });
        }
        let resp_hdr = unsafe { core::ptr::read_unaligned(resp.as_ptr() as *const RpcGspRmAllocV03_00) };
        if resp_hdr.status != 0 {
            return Err(LimbError::RmAllocFailed {
                hclass: h_class,
                status: resp_hdr.status,
            });
        }
        if let Some(p) = params {
            if resp_len >= hdr_sz + param_sz {
                unsafe {
                    *p = core::ptr::read_unaligned(resp.as_ptr().add(hdr_sz) as *const T);
                }
            }
        }
        Ok(())
    }

    /// Invoke an RM control command via `NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL` (`76`).
    pub fn rm_control<M: MmioBus, T: Copy>(
        &mut self,
        bus: &M,
        h_client: u32,
        h_object: u32,
        cmd: u32,
        params: &mut T,
    ) -> Result<(), LimbError> {
        let hdr_sz = core::mem::size_of::<RpcGspRmControlV03_00>();
        let param_sz = core::mem::size_of::<T>();
        let mut req = [0u8; 4096];
        if hdr_sz + param_sz > req.len() {
            return Err(LimbError::MsgqSendFailed("rm_control params too large"));
        }
        let ctrl_hdr = RpcGspRmControlV03_00 {
            hClient: h_client,
            hObject: h_object,
            cmd,
            status: 0,
            paramsSize: param_sz as u32,
            rmapiRpcFlags: 0,
            rmctrlFlags: 0,
            rmctrlAccessRight: 0,
            reserved0: 0,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&ctrl_hdr as *const RpcGspRmControlV03_00) as *const u8,
                req.as_mut_ptr(),
                hdr_sz,
            );
            core::ptr::copy_nonoverlapping(
                (params as *const T) as *const u8,
                req.as_mut_ptr().add(hdr_sz),
                param_sz,
            );
        }

        let mut resp = [0u8; 4096];
        let (rpc_hdr, resp_len) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL,
            &req[..hdr_sz + param_sz],
            &mut resp,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: rpc_hdr.rpc_result,
            });
        }
        if resp_len < hdr_sz {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: 0xFFFF_FFFE,
            });
        }
        let resp_hdr =
            unsafe { core::ptr::read_unaligned(resp.as_ptr() as *const RpcGspRmControlV03_00) };
        if resp_hdr.status != 0 {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: resp_hdr.status,
            });
        }
        if resp_len >= hdr_sz + param_sz {
            unsafe {
                *params = core::ptr::read_unaligned(resp.as_ptr().add(hdr_sz) as *const T);
            }
        }
        Ok(())
    }

    /// Invoke a large RM control command (`> 4 KiB` params, e.g. `NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO`)
    /// using caller-provided scratch buffers to avoid kernel stack bloat.
    pub fn rm_control_with_scratch<M: MmioBus, T: Copy>(
        &mut self,
        bus: &M,
        h_client: u32,
        h_object: u32,
        cmd: u32,
        params: &mut T,
        req_buf: &mut [u8],
        resp_buf: &mut [u8],
    ) -> Result<(), LimbError> {
        let hdr_sz = core::mem::size_of::<RpcGspRmControlV03_00>();
        let param_sz = core::mem::size_of::<T>();
        if hdr_sz + param_sz > req_buf.len() || hdr_sz + param_sz > resp_buf.len() {
            return Err(LimbError::MsgqSendFailed("rm_control_with_scratch buffer too small"));
        }
        let ctrl_hdr = RpcGspRmControlV03_00 {
            hClient: h_client,
            hObject: h_object,
            cmd,
            status: 0,
            paramsSize: param_sz as u32,
            rmapiRpcFlags: 0,
            rmctrlFlags: 0,
            rmctrlAccessRight: 0,
            reserved0: 0,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&ctrl_hdr as *const RpcGspRmControlV03_00) as *const u8,
                req_buf.as_mut_ptr(),
                hdr_sz,
            );
            core::ptr::copy_nonoverlapping(
                (params as *const T) as *const u8,
                req_buf.as_mut_ptr().add(hdr_sz),
                param_sz,
            );
        }

        let (rpc_hdr, resp_len) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL,
            &req_buf[..hdr_sz + param_sz],
            resp_buf,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: rpc_hdr.rpc_result,
            });
        }
        if resp_len < hdr_sz {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: 0xFFFF_FFFE,
            });
        }
        let resp_hdr =
            unsafe { core::ptr::read_unaligned(resp_buf.as_ptr() as *const RpcGspRmControlV03_00) };
        if resp_hdr.status != 0 {
            return Err(LimbError::RmControlFailed {
                cmd,
                status: resp_hdr.status,
            });
        }
        if resp_len >= hdr_sz + param_sz {
            unsafe {
                *params = core::ptr::read_unaligned(resp_buf.as_ptr().add(hdr_sz) as *const T);
            }
        }
        Ok(())
    }

    /// Bind an externally owned GMMU V3 root page directory (`PD4`) via
    /// `NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY` (`54`).
    pub fn set_page_directory<M: MmioBus>(
        &mut self,
        bus: &M,
        h_client: u32,
        h_device: u32,
        h_vaspace: u32,
        pd4_phys: u64,
        num_entries: u32,
    ) -> Result<(), LimbError> {
        let req_struct = RpcSetPageDirectoryV1E_05 {
            hClient: h_client,
            hDevice: h_device,
            pasid: 0,
            _pad0: 0,
            params: Nv0080CtrlDmaSetPageDirectoryParams {
                physAddress: pd4_phys,
                numEntries: num_entries,
                flags: NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_APERTURE_SYSMEM_COH
                    | (NV0080_CTRL_DMA_SET_PAGE_DIRECTORY_FLAGS_ALL_CHANNELS_TRUE << 3),
                hVASpace: h_vaspace,
                chId: 0,
                subDeviceId: 1,
                pasid: 0,
            },
        };
        let req_bytes = unsafe {
            core::slice::from_raw_parts(
                (&req_struct as *const RpcSetPageDirectoryV1E_05) as *const u8,
                core::mem::size_of::<RpcSetPageDirectoryV1E_05>(),
            )
        };
        let mut resp = [0u8; 512];
        let (rpc_hdr, _) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY,
            req_bytes,
            &mut resp,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmRpcFailed {
                function: NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY,
                status: rpc_hdr.rpc_result,
            });
        }
        Ok(())
    }

    /// Allocate a hardware GPFIFO channel via `NV_VGPU_MSG_FUNCTION_ALLOC_CHANNEL_DMA` (`6`),
    /// returning the hardware `chid` assigned/accepted by GSP-RM.
    pub fn alloc_channel_dma<M: MmioBus>(
        &mut self,
        bus: &M,
        req_struct: &RpcAllocChannelDmaV1F_04,
    ) -> Result<u32, LimbError> {
        let req_bytes = unsafe {
            core::slice::from_raw_parts(
                (req_struct as *const RpcAllocChannelDmaV1F_04) as *const u8,
                core::mem::size_of::<RpcAllocChannelDmaV1F_04>(),
            )
        };
        let mut resp = [0u8; 512];
        let (rpc_hdr, resp_len) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_ALLOC_CHANNEL_DMA,
            req_bytes,
            &mut resp,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmAllocFailed {
                hclass: req_struct.hClass,
                status: rpc_hdr.rpc_result,
            });
        }
        if resp_len >= core::mem::size_of::<RpcAllocChannelDmaV1F_04>() {
            let reply = unsafe {
                core::ptr::read_unaligned(resp.as_ptr() as *const RpcAllocChannelDmaV1F_04)
            };
            Ok(reply.chid)
        } else {
            Ok(req_struct.chid)
        }
    }

    /// Free an RM object via `NV_VGPU_MSG_FUNCTION_FREE` (`10`).
    pub fn rm_free<M: MmioBus>(
        &mut self,
        bus: &M,
        h_root: u32,
        h_parent: u32,
        h_object: u32,
    ) -> Result<(), LimbError> {
        let req_struct = RpcFreeV03_00 {
            params: Nvos00ParametersV03_00 {
                hRoot: h_root,
                hObjectParent: h_parent,
                hObjectOld: h_object,
                status: 0,
            },
        };
        let req_bytes = unsafe {
            core::slice::from_raw_parts(
                (&req_struct as *const RpcFreeV03_00) as *const u8,
                core::mem::size_of::<RpcFreeV03_00>(),
            )
        };
        let mut resp = [0u8; 256];
        let (rpc_hdr, _) = self.call_rpc(
            bus,
            NV_VGPU_MSG_FUNCTION_FREE,
            req_bytes,
            &mut resp,
            5_000_000,
        )?;
        if rpc_hdr.rpc_result != 0 {
            return Err(LimbError::RmRpcFailed {
                function: NV_VGPU_MSG_FUNCTION_FREE,
                status: rpc_hdr.rpc_result,
            });
        }
        Ok(())
    }

    /// Encode a GSP-RM `NV2080_CTRL_CMD_PERF_BOOST` (`0x2080200a`) control payload into `out`,
    /// returning the exact byte count written (`sizeof(RpcGspRmControlV03_00) + sizeof(Nv2080CtrlPerfBoostParams)`).
    pub fn encode_perf_boost_ctrl(
        h_client: u32,
        h_subdevice: u32,
        params: Nv2080CtrlPerfBoostParams,
        out: &mut [u8],
    ) -> Result<usize, LimbError> {
        let hdr_sz = core::mem::size_of::<RpcGspRmControlV03_00>();
        let param_sz = core::mem::size_of::<Nv2080CtrlPerfBoostParams>();
        if out.len() < hdr_sz + param_sz {
            return Err(LimbError::MsgqSendFailed("perf_boost buffer too small"));
        }
        let ctrl_hdr = RpcGspRmControlV03_00 {
            hClient: h_client,
            hObject: h_subdevice,
            cmd: NV2080_CTRL_CMD_PERF_BOOST,
            status: 0,
            paramsSize: param_sz as u32,
            rmapiRpcFlags: 0,
            rmctrlFlags: 0,
            rmctrlAccessRight: 0,
            reserved0: 0,
        };
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&ctrl_hdr as *const RpcGspRmControlV03_00) as *const u8,
                out.as_mut_ptr(),
                hdr_sz,
            );
            core::ptr::copy_nonoverlapping(
                (&params as *const Nv2080CtrlPerfBoostParams) as *const u8,
                out.as_mut_ptr().add(hdr_sz),
                param_sz,
            );
        }
        Ok(hdr_sz + param_sz)
    }

    /// Boost bare-metal GSP-RM out of `P8` idle clocks via `NV2080_CTRL_CMD_PERF_BOOST` (`0x2080200a`).
    /// Pass `duration_secs = NV2080_CTRL_PERF_BOOST_DURATION_INFINITE` (`0xffffffff`) or `1..=3600`
    /// and `boost_to_max = true` for `P0` CUDA compute clocks.
    pub fn request_perf_boost<M: MmioBus>(
        &mut self,
        bus: &M,
        h_client: u32,
        h_subdevice: u32,
        boost_to_max: bool,
        cuda_priority_high: bool,
        duration_secs: u32,
    ) -> Result<Nv2080CtrlPerfBoostParams, LimbError> {
        let cmd_bits = if boost_to_max {
            NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX
        } else {
            NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_1LEVEL
        };
        let mut flags = cmd_bits | NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES;
        if cuda_priority_high {
            flags |= NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH;
        }
        let duration = if duration_secs == NV2080_CTRL_PERF_BOOST_DURATION_INFINITE {
            NV2080_CTRL_PERF_BOOST_DURATION_INFINITE
        } else {
            duration_secs.clamp(1, NV2080_CTRL_PERF_BOOST_DURATION_MAX)
        };
        let mut params = Nv2080CtrlPerfBoostParams { flags, duration };
        self.rm_control(
            bus,
            h_client,
            h_subdevice,
            NV2080_CTRL_CMD_PERF_BOOST,
            &mut params,
        )?;
        Ok(params)
    }
}

#[cfg(test)]
mod perf_boost_tests {
    use super::*;

    #[test]
    fn perf_boost_ctrl_encodes_exact_595_99_02_rpc_payload() {
        let flags = NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX
            | NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES
            | NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH;
        let params = Nv2080CtrlPerfBoostParams {
            flags,
            duration: NV2080_CTRL_PERF_BOOST_DURATION_INFINITE,
        };
        let mut buf = [0u8; 128];
        let n = RmClient::encode_perf_boost_ctrl(0xc1d0_0001, 0xc1d0_0003, params, &mut buf)
            .expect("encode perf_boost");
        let hdr_sz = core::mem::size_of::<RpcGspRmControlV03_00>();
        let param_sz = core::mem::size_of::<Nv2080CtrlPerfBoostParams>();
        assert_eq!(param_sz, 8);
        assert_eq!(n, hdr_sz + 8);
        let hdr = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const RpcGspRmControlV03_00) };
        let dec = unsafe {
            core::ptr::read_unaligned(buf.as_ptr().add(hdr_sz) as *const Nv2080CtrlPerfBoostParams)
        };
        assert_eq!(hdr.hClient, 0xc1d0_0001);
        assert_eq!(hdr.hObject, 0xc1d0_0003);
        assert_eq!(hdr.cmd, 0x2080_200a);
        assert_eq!(hdr.paramsSize, 8);
        assert_eq!(dec.flags, 0x52); // BOOST_TO_MAX(0x2) | CUDA_YES(0x10) | CUDA_PRIORITY_HIGH(0x40)
        assert_eq!(dec.duration, 0xffff_ffff);
    }
}
