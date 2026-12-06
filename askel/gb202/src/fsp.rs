//! Blackwell GB202 FSP (Falcon Security Processor) EMEM transport and
//! Chain-of-Trust (`NVDM_PAYLOAD_COT`) messaging (`595.99.02`).

use crate::bindings_595_99_02::*;
use crate::limb::{LimbError, MmioBus};

/// Decoded FSP command response (`NVDM_TYPE_FSP_RESPONSE = 0x15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FspCommandResponse {
    pub bytes_read: u32,
    pub mctp_header: u32,
    pub nvdm_header: u32,
    pub nvdm_type: u8,
    pub task_id: u32,
    pub command_nvdm_type: u32,
    pub error_code: u32,
}

/// Build the 32-bit MCTP transport header (`kfspCreateMctpHeader_GH100`).
pub const fn make_mctp_header(som: bool, eom: bool, seid: u8, seq: u8) -> u32 {
    ((som as u32) << 31)
        | ((eom as u32) << 30)
        | (((seq as u32) & 0x3) << 28)
        | ((seid as u32) << 16)
}

/// Build the 32-bit NVDM header (`kfspCreateNvdmHeader_GH100`).
pub const fn make_nvdm_header(nvdm_type: u8) -> u32 {
    (MCTP_MSG_HEADER_TYPE_VENDOR_PCI & 0x7F)
        | ((MCTP_MSG_HEADER_VENDOR_ID_NV & 0xFFFF) << 8)
        | ((nvdm_type as u32) << 24)
}

/// Wait until FSP reports secure boot complete (`NV_THERM_I2CS_SCRATCH == 0xFF`).
pub fn wait_fsp_boot_complete<M: MmioBus>(bus: &M, timeout_us: u64) -> Result<u32, LimbError> {
    let start = bus.now_us();
    loop {
        let val = bus.read32(NV_THERM_I2CS_SCRATCH);
        if val == NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE_STATUS_SUCCESS {
            return Ok(val);
        }
        if bus.now_us().saturating_sub(start) >= timeout_us {
            return Err(LimbError::FspNotReady { scratch: val });
        }
        bus.spin_hint();
    }
}

fn can_send_packet<M: MmioBus>(bus: &M) -> bool {
    let ch = FSP_EMEM_CHANNEL_RM;
    let cmd_head = bus.read32(nv_pfsp_queue_head(ch));
    let cmd_tail = bus.read32(nv_pfsp_queue_tail(ch));
    let msg_head = bus.read32(nv_pfsp_msgq_head(ch));
    let msg_tail = bus.read32(nv_pfsp_msgq_tail(ch));
    cmd_head == cmd_tail && msg_head == msg_tail
}

fn is_response_available<M: MmioBus>(bus: &M) -> bool {
    let ch = FSP_EMEM_CHANNEL_RM;
    let msg_head = bus.read32(nv_pfsp_msgq_head(ch));
    let msg_tail = bus.read32(nv_pfsp_msgq_tail(ch));
    msg_head != msg_tail
}

fn read_ememc_dword_offset<M: MmioBus>(bus: &M) -> u32 {
    let reg = bus.read32(nv_pfsp_ememc(FSP_EMEM_CHANNEL_RM));
    // OFFS is bits 7:2 (6 bits), BLK is bits 15:8 (8 bits).
    let offs = (reg >> 2) & 0x3F;
    let blk = (reg >> 8) & 0xFF;
    offs + blk * DWORDS_PER_EMEM_BLOCK
}

fn config_ememc<M: MmioBus>(bus: &M, offset_dwords: u32, aincw: bool, aincr: bool) {
    let blk = offset_dwords / DWORDS_PER_EMEM_BLOCK;
    let offs = offset_dwords % DWORDS_PER_EMEM_BLOCK;
    let mut reg = ((offs & 0x3F) << 2) | ((blk & 0xFF) << 8);
    if aincw {
        reg |= NV_PFSP_EMEMC_AINCW_BIT;
    }
    if aincr {
        reg |= NV_PFSP_EMEMC_AINCR_BIT;
    }
    bus.write32(nv_pfsp_ememc(FSP_EMEM_CHANNEL_RM), reg);
}

/// Send a single MCTP+NVDM packet (`<= 1024` bytes) to FSP EMEM channel 0
/// (`kfspSendPacket_GH100`).
pub fn send_packet<M: MmioBus>(
    bus: &M,
    packet: &[u8],
    timeout_us: u64,
) -> Result<(), LimbError> {
    if packet.len() > FSP_EMEM_CHANNEL_RM_SIZE as usize {
        return Err(LimbError::FspError { fsp_status: 0xDEAD_0001 });
    }
    let start = bus.now_us();
    while !can_send_packet(bus) {
        if bus.now_us().saturating_sub(start) >= timeout_us {
            return Err(LimbError::FspEmemTimeout);
        }
        bus.spin_hint();
    }

    let ch = FSP_EMEM_CHANNEL_RM;
    config_ememc(bus, 0, true, false);
    let emem_start = read_ememc_dword_offset(bus);

    let full_dwords = packet.len() / 4;
    for i in 0..full_dwords {
        let w = u32::from_le_bytes([
            packet[i * 4],
            packet[i * 4 + 1],
            packet[i * 4 + 2],
            packet[i * 4 + 3],
        ]);
        bus.write32(nv_pfsp_ememd(ch), w);
    }
    let mut words_written = full_dwords as u32;
    let rem = packet.len() % 4;
    if rem != 0 {
        let mut tail = [0u8; 4];
        tail[..rem].copy_from_slice(&packet[full_dwords * 4..]);
        bus.write32(nv_pfsp_ememd(ch), u32::from_le_bytes(tail));
        words_written += 1;
    }

    let emem_end = read_ememc_dword_offset(bus);
    if emem_end.saturating_sub(emem_start) != words_written {
        return Err(LimbError::FspEmemOffsetMismatch {
            expected: words_written,
            actual: emem_end.saturating_sub(emem_start),
        });
    }

    let padded_bytes = ((packet.len() + 3) & !3) as u32;
    // TAIL must be written before HEAD (writing HEAD interrupts FSP).
    bus.write32(nv_pfsp_queue_tail(ch), padded_bytes - 4);
    bus.write32(nv_pfsp_queue_head(ch), 0);
    Ok(())
}

/// Poll for and read an FSP command response packet from EMEM channel 0
/// (`kfspReadPacket_GH100` + `kfspProcessCommandResponse_GH100`).
pub fn read_response<M: MmioBus>(
    bus: &M,
    timeout_us: u64,
) -> Result<FspCommandResponse, LimbError> {
    let start = bus.now_us();
    while !is_response_available(bus) {
        if bus.now_us().saturating_sub(start) >= timeout_us {
            return Err(LimbError::FspResponseTimeout);
        }
        bus.spin_hint();
    }

    let ch = FSP_EMEM_CHANNEL_RM;
    let msg_head = bus.read32(nv_pfsp_msgq_head(ch));
    let msg_tail = bus.read32(nv_pfsp_msgq_tail(ch));
    let packet_size = msg_tail.wrapping_sub(msg_head).wrapping_add(4);
    if packet_size < 4 || packet_size > FSP_EMEM_CHANNEL_RM_SIZE {
        return Err(LimbError::FspError { fsp_status: packet_size });
    }

    let mut buf = [0u8; FSP_EMEM_CHANNEL_RM_SIZE as usize];
    config_ememc(bus, 0, false, true);
    let dwords = (packet_size / 4) as usize;
    for i in 0..dwords {
        let w = bus.read32(nv_pfsp_ememd(ch));
        buf[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    // Acknowledge receipt by setting TAIL = HEAD.
    bus.write32(nv_pfsp_msgq_tail(ch), msg_head);
    bus.write32(nv_pfsp_msgq_head(ch), msg_head);

    let mctp_header = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let nvdm_header = if packet_size >= 8 {
        u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]])
    } else {
        0
    };
    let nvdm_type = (nvdm_header >> 24) as u8;
    let (task_id, command_nvdm_type, error_code) = if packet_size >= 20 {
        (
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
        )
    } else {
        (0, 0, 0xFFFF_FFFF)
    };

    Ok(FspCommandResponse {
        bytes_read: packet_size,
        mctp_header,
        nvdm_header,
        nvdm_type,
        task_id,
        command_nvdm_type,
        error_code,
    })
}

/// Send `NVDM_PAYLOAD_COT` (860 B payload + 8 B MCTP/NVDM headers = 868 B <= 1024 B)
/// in a single FSP EMEM packet and read FSP's command response.
pub fn send_cot_and_read_ack<M: MmioBus>(
    bus: &M,
    cot: &NvdmPayloadCot,
    timeout_us: u64,
) -> Result<FspCommandResponse, LimbError> {
    const PAYLOAD_LEN: usize = core::mem::size_of::<NvdmPayloadCot>();
    const PACKET_LEN: usize = 8 + PAYLOAD_LEN;
    const _: () = assert!(PACKET_LEN <= FSP_EMEM_CHANNEL_RM_SIZE as usize);

    // Clear stale GSP-FMC error scratch before issuing COT (`kfspSendBootCommands_GH100`).
    bus.write32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR, 0);

    let mut pkt = [0u8; PACKET_LEN];
    let mctp = make_mctp_header(true, true, 0, 0);
    let nvdm = make_nvdm_header(NVDM_TYPE_COT as u8);
    pkt[0..4].copy_from_slice(&mctp.to_le_bytes());
    pkt[4..8].copy_from_slice(&nvdm.to_le_bytes());
    let cot_bytes = unsafe {
        core::slice::from_raw_parts((cot as *const NvdmPayloadCot) as *const u8, PAYLOAD_LEN)
    };
    pkt[8..].copy_from_slice(cot_bytes);

    send_packet(bus, &pkt, timeout_us)?;
    let resp = read_response(bus, timeout_us)?;
    if resp.error_code != 0 {
        return Err(LimbError::FspError {
            fsp_status: resp.error_code,
        });
    }
    Ok(resp)
}
