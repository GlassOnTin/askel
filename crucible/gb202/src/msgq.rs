//! Bidirectional GSP-RM command & status RPC message queues (`595.99.02`).
//!
//! Layout inside a single contiguous page-aligned guest DMA buffer (`SHARED_MEM_SIZE`):
//! - `[0x0000..0x1000)`: Page table (`129` `u64` physical page addresses covering the
//!   page table itself + `256 KiB` command queue + `256 KiB` status queue).
//! - `[0x1000..0x41000)`: Command queue (`256 KiB`: `MsgqTxHeader` @ +0, `MsgqRxHeader` @ +32,
//!   `63` × `4 KiB` elements @ +4096).
//! - `[0x41000..0x81000)`: Status queue (`256 KiB`: written by GSP-RM; CPU links `statq`
//!   after GSP lockdown release).
//!
//! Matches `message_queue_cpu.c` + `msgq.c` with `MSGQ_FLAGS_SWAP_RX = 1`:
//! - CPU writes command elements + `cmdq.tx.writePtr`, rings `NV_PGSP_QUEUE_HEAD(0) = 0`.
//! - GSP writes status elements + `statq.tx.writePtr`, CPU advances `cmdq.rx.readPtr`.

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::*;
use crate::limb::{LimbError, MmioBus};

pub const RM_PAGE_SIZE: usize = 4096;
pub const RM_PAGE_SHIFT: u32 = 12;
pub const CMD_QUEUE_SIZE: usize = 0x4_0000; // 256 KiB
pub const STAT_QUEUE_SIZE: usize = 0x4_0000; // 256 KiB
pub const PAGE_TABLE_SIZE: usize = RM_PAGE_SIZE; // 129 entries * 8 = 1032 B <= 4096 B
pub const SHARED_MEM_SIZE: usize = PAGE_TABLE_SIZE + CMD_QUEUE_SIZE + STAT_QUEUE_SIZE; // 516 KiB
pub const SHARED_MEM_PAGES: u32 = (SHARED_MEM_SIZE / RM_PAGE_SIZE) as u32; // 129
pub const CMD_QUEUE_OFFSET: usize = PAGE_TABLE_SIZE; // 0x1000
pub const STAT_QUEUE_OFFSET: usize = PAGE_TABLE_SIZE + CMD_QUEUE_SIZE; // 0x41000

pub const MSGQ_FLAGS_SWAP_RX: u32 = 1;
pub const QUEUE_HEADER_ALIGN: u32 = 4; // 1 << 4 = 16 B
pub const QUEUE_ELEMENT_ALIGN: u32 = RM_PAGE_SHIFT; // 1 << 12 = 4096 B
pub const QUEUE_ELEMENT_HDR_SIZE: usize = core::mem::offset_of!(GspMsgQueueElement, rpc); // 48
pub const QUEUE_ELEMENT_SIZE_MIN: usize = RM_PAGE_SIZE; // 4096
pub const QUEUE_ELEMENT_SIZE_MAX: usize = RM_PAGE_SIZE * 16; // 65536
pub const CMD_RX_HDR_OFF: u32 = 32;
pub const CMD_ENTRY_OFF: u32 = RM_PAGE_SIZE as u32;
pub const CMD_MSG_COUNT: u32 = ((CMD_QUEUE_SIZE - RM_PAGE_SIZE) / RM_PAGE_SIZE) as u32; // 63

/// 64-bit XOR checksum folded to 32 bits (`_checkSum32` in `message_queue_priv.h`).
/// Assumes `data` is zero-padded up to the next 8-byte boundary.
pub fn checksum32(data: &[u8]) -> u32 {
    let mut acc: u64 = 0;
    let chunks = data.len() / 8;
    for i in 0..chunks {
        let base = i * 8;
        let word = u64::from_le_bytes([
            data[base],
            data[base + 1],
            data[base + 2],
            data[base + 3],
            data[base + 4],
            data[base + 5],
            data[base + 6],
            data[base + 7],
        ]);
        acc ^= word;
    }
    let rem = data.len() % 8;
    if rem != 0 {
        let mut tail = [0u8; 8];
        tail[..rem].copy_from_slice(&data[chunks * 8..]);
        acc ^= u64::from_le_bytes(tail);
    }
    ((acc >> 32) as u32) ^ (acc as u32)
}

/// Active handle over the mapped guest DMA shared message-queue region.
pub struct GspMsgQueue {
    base_ptr: *mut u8,
    base_phys: u64,
    tx_write_ptr: u32,
    tx_seq_num: u32,
    rx_read_ptr: u32,
    stat_msg_count: u32,
    stat_entry_off: u32,
    stat_msg_size: u32,
    stat_linked: bool,
}

impl GspMsgQueue {
    /// Initialize the page table and CPU-owned command queue header in `dma_region`.
    ///
    /// # Safety
    /// `base_ptr` must point to a valid, writable, 4 KiB-aligned DMA buffer of at least
    /// `SHARED_MEM_SIZE` bytes whose physical address is `base_phys` (contiguous).
    pub unsafe fn init(base_ptr: *mut u8, base_phys: u64) -> Self {
        unsafe {
            core::ptr::write_bytes(base_ptr, 0, SHARED_MEM_SIZE);

            // Populate page table with contiguous physical addresses of every 4 KiB page.
            let pt = base_ptr as *mut u64;
            for i in 0..(SHARED_MEM_PAGES as usize) {
                write_volatile(pt.add(i), base_phys + (i as u64) * (RM_PAGE_SIZE as u64));
            }

            // Initialize command queue MsgqTxHeader at CMD_QUEUE_OFFSET.
            let tx_hdr = base_ptr.add(CMD_QUEUE_OFFSET) as *mut MsgqTxHeader;
            write_volatile(
                tx_hdr,
                MsgqTxHeader {
                    version: MSGQ_VERSION,
                    size: CMD_QUEUE_SIZE as u32,
                    msgSize: QUEUE_ELEMENT_SIZE_MIN as u32,
                    msgCount: CMD_MSG_COUNT,
                    writePtr: 0,
                    flags: MSGQ_FLAGS_SWAP_RX,
                    rxHdrOff: CMD_RX_HDR_OFF,
                    entryOff: CMD_ENTRY_OFF,
                },
            );

            // Zero command queue MsgqRxHeader (used for our status-queue readPtr under SWAP_RX).
            let rx_hdr = base_ptr.add(CMD_QUEUE_OFFSET + CMD_RX_HDR_OFF as usize) as *mut MsgqRxHeader;
            write_volatile(rx_hdr, MsgqRxHeader { readPtr: 0 });
        }
        fence(Ordering::SeqCst);

        Self {
            base_ptr,
            base_phys,
            tx_write_ptr: 0,
            tx_seq_num: 0,
            rx_read_ptr: 0,
            stat_msg_count: 0,
            stat_entry_off: 0,
            stat_msg_size: 0,
            stat_linked: false,
        }
    }

    /// Build `MessageQueueInitArguments` for `GspArgumentsCached`.
    pub fn init_arguments(&self) -> MessageQueueInitArguments {
        MessageQueueInitArguments {
            sharedMemPhysAddr: self.base_phys,
            pageTableEntryCount: SHARED_MEM_PAGES,
            _pad0: 0,
            cmdQueueOffset: CMD_QUEUE_OFFSET as u64,
            statQueueOffset: STAT_QUEUE_OFFSET as u64,
            queueElementHdrSize: QUEUE_ELEMENT_HDR_SIZE as u64,
            queueElementSizeMin: QUEUE_ELEMENT_SIZE_MIN as u64,
            queueElementSizeMax: QUEUE_ELEMENT_SIZE_MAX as u64,
            queueHeaderAlign: QUEUE_HEADER_ALIGN,
            queueElementAlign: QUEUE_ELEMENT_ALIGN,
        }
    }

    /// Enqueue an RPC command (`function`, `payload`) into the command queue and ring
    /// `NV_PGSP_QUEUE_HEAD(0) = 0`.
    pub fn send_rpc<M: MmioBus>(
        &mut self,
        bus: &M,
        function: u32,
        payload: &[u8],
    ) -> Result<(), LimbError> {
        let rpc_len = core::mem::size_of::<RpcMessageHeaderV03_00>() + payload.len();
        let total_msg_len = QUEUE_ELEMENT_HDR_SIZE + rpc_len;
        if total_msg_len > QUEUE_ELEMENT_SIZE_MAX {
            return Err(LimbError::MsgqSendFailed("rpc exceeds max element size"));
        }
        let n_elems = total_msg_len.div_ceil(QUEUE_ELEMENT_SIZE_MIN);
        if n_elems as u32 >= CMD_MSG_COUNT {
            return Err(LimbError::MsgqSendFailed("rpc exceeds queue capacity"));
        }

        // Stage into contiguous element slots (for <= 4 KiB RPCs this is 1 slot; for larger, N slots).
        let elem_bytes = n_elems * QUEUE_ELEMENT_SIZE_MIN;
        let mut staging = [0u8; RM_PAGE_SIZE * 2];
        if elem_bytes > staging.len() {
            return Err(LimbError::MsgqSendFailed("rpc exceeds 8 KiB staging buffer"));
        }

        let hdr = GspMsgQueueElement {
            authTagBuffer: [0u8; 16],
            aadBuffer: [0u8; 16],
            checkSum: 0,
            seqNum: self.tx_seq_num,
            elemCount: n_elems as u32,
            _pad_align8: 0,
            rpc: RpcMessageHeaderV03_00 {
                header_version: NV_VGPU_MSG_HEADER_VERSION,
                signature: NV_VGPU_MSG_SIGNATURE_VALID,
                length: rpc_len as u32,
                function,
                rpc_result: 0xFFFF_FFFF,
                rpc_result_private: 0xFFFF_FFFF,
                sequence: 0,
                u_spare_or_gfid: 0,
            },
        };
        let hdr_size = core::mem::size_of::<GspMsgQueueElement>();
        unsafe {
            core::ptr::copy_nonoverlapping(
                (&hdr as *const GspMsgQueueElement) as *const u8,
                staging.as_mut_ptr(),
                hdr_size,
            );
        }
        staging[hdr_size..hdr_size + payload.len()].copy_from_slice(payload);

        // Compute XOR checksum over element bytes (aligned up to 8 B) so total XOR == 0.
        let csum_len = (total_msg_len + 7) & !7;
        let csum = checksum32(&staging[..csum_len]);
        let csum_off = core::mem::offset_of!(GspMsgQueueElement, checkSum);
        staging[csum_off..csum_off + 4].copy_from_slice(&csum.to_le_bytes());

        // Copy each 4 KiB element into the circular ring buffer.
        let entries_base = unsafe { self.base_ptr.add(CMD_QUEUE_OFFSET + CMD_ENTRY_OFF as usize) };
        let mut ptr = self.tx_write_ptr;
        for i in 0..n_elems {
            let slot_off = (ptr as usize) * QUEUE_ELEMENT_SIZE_MIN;
            let src = &staging[i * QUEUE_ELEMENT_SIZE_MIN..(i + 1) * QUEUE_ELEMENT_SIZE_MIN];
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    entries_base.add(slot_off),
                    QUEUE_ELEMENT_SIZE_MIN,
                );
            }
            ptr = (ptr + 1) % CMD_MSG_COUNT;
        }
        self.tx_write_ptr = ptr;
        self.tx_seq_num = self.tx_seq_num.wrapping_add(1);

        fence(Ordering::SeqCst);
        unsafe {
            let tx_hdr = self.base_ptr.add(CMD_QUEUE_OFFSET) as *mut MsgqTxHeader;
            write_volatile(&mut (*tx_hdr).writePtr, self.tx_write_ptr);
        }
        fence(Ordering::SeqCst);

        // Ring GSP command queue doorbell (`NV_PGSP_QUEUE_HEAD(0) = 0`).
        bus.write32(nv_pgsp_queue_head(0), 0);
        Ok(())
    }

    /// Link the GSP-owned status queue (`GspStatusQueueInit`).
    /// Polls until GSP initializes `statq.tx.msgCount != 0` and `statq.tx.entryOff != 0`.
    pub fn link_status_queue<M: MmioBus>(&mut self, bus: &M, timeout_us: u64) -> Result<(), LimbError> {
        let start = bus.now_us();
        let stat_tx_ptr = unsafe { self.base_ptr.add(STAT_QUEUE_OFFSET) as *const MsgqTxHeader };
        loop {
            fence(Ordering::SeqCst);
            let hdr = unsafe { read_volatile(stat_tx_ptr) };
            if hdr.msgCount > 0 && hdr.msgSize >= 16 && hdr.entryOff > 0 && hdr.size <= STAT_QUEUE_SIZE as u32 {
                self.stat_msg_count = hdr.msgCount;
                self.stat_entry_off = hdr.entryOff;
                self.stat_msg_size = hdr.msgSize;
                self.stat_linked = true;
                return Ok(());
            }
            if bus.now_us().saturating_sub(start) >= timeout_us {
                return Err(LimbError::GspInitDoneTimeout {
                    last_event: 0,
                    rx_count: 0,
                });
            }
            bus.spin_hint();
        }
    }

    /// Try to receive one RPC message/event from the GSP status queue.
    /// Copies the RPC payload (after `RpcMessageHeaderV03_00`) into `payload_out` and
    /// returns `(RpcMessageHeaderV03_00, copied_payload_len)`.
    pub fn try_recv_rpc(&mut self, payload_out: &mut [u8]) -> Option<(RpcMessageHeaderV03_00, usize)> {
        if !self.stat_linked || self.stat_msg_count == 0 {
            return None;
        }
        fence(Ordering::SeqCst);
        let stat_tx_ptr = unsafe { self.base_ptr.add(STAT_QUEUE_OFFSET) as *const MsgqTxHeader };
        let write_ptr = unsafe { read_volatile(&(*stat_tx_ptr).writePtr) };
        if write_ptr == self.rx_read_ptr {
            return None;
        }

        let elem_size = self.stat_msg_size as usize;
        let entries_base =
            unsafe { self.base_ptr.add(STAT_QUEUE_OFFSET + self.stat_entry_off as usize) };
        let first_slot = unsafe { entries_base.add((self.rx_read_ptr as usize) * elem_size) };
        let first_elem = unsafe { core::ptr::read_unaligned(first_slot as *const GspMsgQueueElement) };
        let n_elems = first_elem.elemCount.max(1) as usize;

        // Wait until all elements of a multi-element message are published.
        let avail = if write_ptr >= self.rx_read_ptr {
            write_ptr - self.rx_read_ptr
        } else {
            self.stat_msg_count - self.rx_read_ptr + write_ptr
        };
        if (avail as usize) < n_elems {
            return None;
        }

        let rpc_hdr = first_elem.rpc;
        let rpc_hdr_size = core::mem::size_of::<RpcMessageHeaderV03_00>();
        let payload_len = (rpc_hdr.length as usize).saturating_sub(rpc_hdr_size);
        let to_copy = payload_len.min(payload_out.len());

        // Copy payload bytes across wrapped ring elements starting right after GspMsgQueueElement.
        let mut copied = 0usize;
        let elem_hdr_total = core::mem::size_of::<GspMsgQueueElement>(); // 80
        let mut ptr = self.rx_read_ptr;
        for i in 0..n_elems {
            let slot_ptr = unsafe { entries_base.add((ptr as usize) * elem_size) };
            let start_in_slot = if i == 0 { elem_hdr_total } else { 0 };
            let avail_in_slot = elem_size.saturating_sub(start_in_slot);
            if copied < to_copy {
                let take = avail_in_slot.min(to_copy - copied);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        slot_ptr.add(start_in_slot),
                        payload_out.as_mut_ptr().add(copied),
                        take,
                    );
                }
                copied += take;
            }
            ptr = (ptr + 1) % self.stat_msg_count;
        }

        // Advance read pointer in CPU's command-queue RX header (SWAP_RX).
        self.rx_read_ptr = ptr;
        fence(Ordering::SeqCst);
        unsafe {
            let cmd_rx_hdr =
                self.base_ptr.add(CMD_QUEUE_OFFSET + CMD_RX_HDR_OFF as usize) as *mut MsgqRxHeader;
            write_volatile(&mut (*cmd_rx_hdr).readPtr, self.rx_read_ptr);
        }
        fence(Ordering::SeqCst);

        Some((rpc_hdr, copied))
    }

    pub fn diag_statq_ptrs(&self) -> (u32, u32, u32) {
        let stat_tx_ptr = unsafe { self.base_ptr.add(STAT_QUEUE_OFFSET) as *const MsgqTxHeader };
        let wp = unsafe { read_volatile(&(*stat_tx_ptr).writePtr) };
        (self.stat_msg_count, wp, self.rx_read_ptr)
    }
}
