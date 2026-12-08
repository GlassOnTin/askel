//! Direct raw Linux `io_uring` ring driver (`SYS_io_uring_setup` = 425, `SYS_io_uring_enter` = 426)
//! with zero external C libraries (`liburing` not required).
//!
//! Used by `SlabStore` for batched asynchronous NVMe slab writes (`IORING_OP_WRITE` +
//! `IORING_OP_FSYNC`) and cold-restart NVMe slab reads (`IORING_OP_READ`).

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, RawFd};
#[cfg(target_os = "linux")]
use std::ptr;
#[cfg(target_os = "linux")]
use std::sync::atomic::{fence, AtomicU32, Ordering};

#[cfg(not(target_os = "linux"))]
pub struct IoUring {
    pub sqes_submitted: u64,
    pub cqes_completed: u64,
}

#[cfg(not(target_os = "linux"))]
impl IoUring {
    pub fn new(_entries: u32) -> Result<Self, String> {
        Err("io_uring is Linux-only (using std::fs fallback)".into())
    }

    pub fn write_file_and_fsync(&mut self, _file: &std::fs::File, _data: &[u8]) -> Result<(), String> {
        Err("io_uring is Linux-only".into())
    }

    pub fn read_file_exact(&mut self, _file: &std::fs::File, _total_len: usize) -> Result<Vec<u8>, String> {
        Err("io_uring is Linux-only".into())
    }
}

#[cfg(target_os = "linux")]
mod linux_imp {
    use super::*;

const SYS_IO_URING_SETUP: i64 = 425;
const SYS_IO_URING_ENTER: i64 = 426;

const IORING_OP_FSYNC: u8 = 3;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;

const IOSQE_IO_LINK: u8 = 1 << 2;
const IORING_ENTER_GETEVENTS: u32 = 0x1;

const IORING_OFF_SQ_RING: isize = 0x0;
const IORING_OFF_CQ_RING: isize = 0x0800_0000;
const IORING_OFF_SQES: isize = 0x1000_0000;

const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const MAP_SHARED: i32 = 0x01;
const MAP_POPULATE: i32 = 0x8000;
const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;

unsafe extern "C" {
    fn syscall(num: i64, ...) -> i64;
    fn mmap(
        addr: *mut u8,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, length: usize) -> i32;
    fn close(fd: i32) -> i32;
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad2: [u64; 2],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = assert!(core::mem::size_of::<IoSqringOffsets>() == 40);
const _: () = assert!(core::mem::size_of::<IoCqringOffsets>() == 40);
const _: () = assert!(core::mem::size_of::<IoUringParams>() == 120);
const _: () = assert!(core::mem::size_of::<IoUringSqe>() == 64);
const _: () = assert!(core::mem::size_of::<IoUringCqe>() == 16);

/// Minimal, zero-dependency Linux `io_uring` SQ/CQ ring instance.
pub struct IoUring {
    ring_fd: RawFd,
    sq_ring_ptr: *mut u8,
    sq_ring_sz: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_sz: usize,
    sqes_ptr: *mut IoUringSqe,
    sqes_sz: usize,
    sq_head: *mut AtomicU32,
    sq_tail: *mut AtomicU32,
    sq_ring_mask: u32,
    sq_array: *mut u32,
    cq_head: *mut AtomicU32,
    cq_tail: *mut AtomicU32,
    cq_ring_mask: u32,
    cqes: *const IoUringCqe,
    pub sqes_submitted: u64,
    pub cqes_completed: u64,
}

// SAFETY: `IoUring` owns its file descriptor and ring mappings exclusively and is used from one
// synchronized worker/mutex at a time.
unsafe impl Send for IoUring {}

impl IoUring {
    pub fn new(entries: u32) -> Result<Self, String> {
        let mut params = IoUringParams::default();
        let fd = unsafe { syscall(SYS_IO_URING_SETUP, entries as u64, &mut params as *mut IoUringParams) };
        if fd < 0 {
            let errno = std::io::Error::last_os_error();
            return Err(format!("io_uring_setup({entries}) failed: {errno}"));
        }
        let ring_fd = fd as RawFd;

        let sq_ring_sz = (params.sq_off.array as usize) + (params.sq_entries as usize) * 4;
        let cq_ring_sz = (params.cq_off.cqes as usize)
            + (params.cq_entries as usize) * core::mem::size_of::<IoUringCqe>();
        let sqes_sz = (params.sq_entries as usize) * core::mem::size_of::<IoUringSqe>();

        let sq_ring_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                sq_ring_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ring_ptr == MAP_FAILED || sq_ring_ptr.is_null() {
            unsafe {
                close(ring_fd);
            }
            return Err("io_uring mmap(SQ_RING) failed".into());
        }

        let cq_ring_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                cq_ring_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_CQ_RING,
            )
        };
        if cq_ring_ptr == MAP_FAILED || cq_ring_ptr.is_null() {
            unsafe {
                munmap(sq_ring_ptr, sq_ring_sz);
                close(ring_fd);
            }
            return Err("io_uring mmap(CQ_RING) failed".into());
        }

        let sqes_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                sqes_sz,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            )
        } as *mut IoUringSqe;
        if (sqes_ptr as *mut u8) == MAP_FAILED || sqes_ptr.is_null() {
            unsafe {
                munmap(cq_ring_ptr, cq_ring_sz);
                munmap(sq_ring_ptr, sq_ring_sz);
                close(ring_fd);
            }
            return Err("io_uring mmap(SQES) failed".into());
        }

        let sq_head = unsafe { sq_ring_ptr.add(params.sq_off.head as usize) as *mut AtomicU32 };
        let sq_tail = unsafe { sq_ring_ptr.add(params.sq_off.tail as usize) as *mut AtomicU32 };
        let sq_ring_mask = unsafe { *(sq_ring_ptr.add(params.sq_off.ring_mask as usize) as *const u32) };
        let sq_array = unsafe { sq_ring_ptr.add(params.sq_off.array as usize) as *mut u32 };

        let cq_head = unsafe { cq_ring_ptr.add(params.cq_off.head as usize) as *mut AtomicU32 };
        let cq_tail = unsafe { cq_ring_ptr.add(params.cq_off.tail as usize) as *mut AtomicU32 };
        let cq_ring_mask = unsafe { *(cq_ring_ptr.add(params.cq_off.ring_mask as usize) as *const u32) };
        let cqes = unsafe { cq_ring_ptr.add(params.cq_off.cqes as usize) as *const IoUringCqe };

        Ok(Self {
            ring_fd,
            sq_ring_ptr,
            sq_ring_sz,
            cq_ring_ptr,
            cq_ring_sz,
            sqes_ptr,
            sqes_sz,
            sq_head,
            sq_tail,
            sq_ring_mask,
            sq_array,
            cq_head,
            cq_tail,
            cq_ring_mask,
            cqes,
            sqes_submitted: 0,
            cqes_completed: 0,
        })
    }

    fn push_sqe(&mut self, sqe: IoUringSqe) {
        let tail = unsafe { (*self.sq_tail).load(Ordering::Relaxed) };
        let idx = (tail & self.sq_ring_mask) as usize;
        unsafe {
            ptr::write(self.sqes_ptr.add(idx), sqe);
            ptr::write(self.sq_array.add(idx), idx as u32);
            fence(Ordering::Release);
            (*self.sq_tail).store(tail.wrapping_add(1), Ordering::Release);
        }
    }

    fn submit_and_wait(&mut self, to_submit: u32, min_complete: u32) -> Result<Vec<(u64, i32)>, String> {
        let _ = unsafe { (*self.sq_head).load(Ordering::Acquire) };
        let rc = unsafe {
            syscall(
                SYS_IO_URING_ENTER,
                self.ring_fd as u64,
                to_submit as u64,
                min_complete as u64,
                IORING_ENTER_GETEVENTS as u64,
                0u64,
                0u64,
            )
        };
        if rc < 0 {
            let errno = std::io::Error::last_os_error();
            return Err(format!("io_uring_enter(submit={to_submit}, wait={min_complete}) failed: {errno}"));
        }
        self.sqes_submitted += to_submit as u64;

        let mut results = Vec::with_capacity(min_complete as usize);
        while results.len() < min_complete as usize {
            let head = unsafe { (*self.cq_head).load(Ordering::Relaxed) };
            let tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
            if head == tail {
                // Re-enter to wait for remaining CQEs
                let r2 = unsafe {
                    syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd as u64,
                        0u64,
                        (min_complete as usize - results.len()) as u64,
                        IORING_ENTER_GETEVENTS as u64,
                        0u64,
                        0u64,
                    )
                };
                if r2 < 0 {
                    return Err(format!(
                        "io_uring_enter(wait) failed: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                continue;
            }
            let cqe = unsafe { ptr::read(self.cqes.add((head & self.cq_ring_mask) as usize)) };
            unsafe {
                (*self.cq_head).store(head.wrapping_add(1), Ordering::Release);
            }
            self.cqes_completed += 1;
            results.push((cqe.user_data, cqe.res));
        }
        Ok(results)
    }

    /// Write an entire buffer to `fd` at offset `0` and issue a linked `IORING_OP_FSYNC`
    /// inside a single `io_uring_enter` submission.
    pub fn write_all_and_fsync(&mut self, fd: RawFd, data: &[u8]) -> Result<(), String> {
        let mut written = 0usize;
        while written < data.len() {
            let chunk = &data[written..];
            let chunk_len = chunk.len().min(u32::MAX as usize) as u32;
            let is_last = written + (chunk_len as usize) >= data.len();

            let write_sqe = IoUringSqe {
                opcode: IORING_OP_WRITE,
                flags: if is_last { IOSQE_IO_LINK } else { 0 },
                fd,
                off: written as u64,
                addr: chunk.as_ptr() as u64,
                len: chunk_len,
                user_data: 1,
                ..Default::default()
            };
            self.push_sqe(write_sqe);

            let (submit_n, wait_n) = if is_last {
                let fsync_sqe = IoUringSqe {
                    opcode: IORING_OP_FSYNC,
                    fd,
                    user_data: 2,
                    ..Default::default()
                };
                self.push_sqe(fsync_sqe);
                (2u32, 2u32)
            } else {
                (1u32, 1u32)
            };

            let cqes = self.submit_and_wait(submit_n, wait_n)?;
            for (ud, res) in cqes {
                if ud == 1 {
                    if res < 0 {
                        return Err(format!("io_uring IORING_OP_WRITE error: errno {}", -res));
                    }
                    written += res as usize;
                } else if ud == 2 && res < 0 {
                    return Err(format!("io_uring IORING_OP_FSYNC error: errno {}", -res));
                }
            }
        }
        Ok(())
    }

    /// Read an entire file of known `total_len` bytes via `IORING_OP_READ`.
    pub fn read_exact(&mut self, fd: RawFd, total_len: usize) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; total_len];
        let mut pos = 0usize;
        while pos < total_len {
            let rem = (total_len - pos).min(u32::MAX as usize) as u32;
            let read_sqe = IoUringSqe {
                opcode: IORING_OP_READ,
                fd,
                off: pos as u64,
                addr: unsafe { buf.as_mut_ptr().add(pos) } as u64,
                len: rem,
                user_data: 3,
                ..Default::default()
            };
            self.push_sqe(read_sqe);
            let cqes = self.submit_and_wait(1, 1)?;
            let (_, res) = cqes[0];
            if res < 0 {
                return Err(format!("io_uring IORING_OP_READ error: errno {}", -res));
            }
            if res == 0 {
                return Err(format!("io_uring unexpected EOF at {pos}/{total_len}"));
            }
            pos += res as usize;
        }
        Ok(buf)
    }

    pub fn write_file_and_fsync(&mut self, file: &std::fs::File, data: &[u8]) -> Result<(), String> {
        self.write_all_and_fsync(file.as_raw_fd(), data)
    }

    pub fn read_file_exact(&mut self, file: &std::fs::File, total_len: usize) -> Result<Vec<u8>, String> {
        self.read_exact(file.as_raw_fd(), total_len)
    }
}

impl Drop for IoUring {
    fn drop(&mut self) {
        unsafe {
            munmap(self.sqes_ptr as *mut u8, self.sqes_sz);
            munmap(self.cq_ring_ptr, self.cq_ring_sz);
            munmap(self.sq_ring_ptr, self.sq_ring_sz);
            close(self.ring_fd);
        }
    }
}

} // mod linux_imp

#[cfg(target_os = "linux")]
pub use linux_imp::IoUring;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;

    #[test]
    fn raw_linux_io_uring_write_fsync_and_read_roundtrip() {
        let path = std::env::temp_dir().join(format!("crucible-iouring-test-{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..16384u32).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();

        let mut ring = IoUring::new(32).expect("io_uring_setup on Linux 7.0");
        {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&path)
                .expect("create temp file");
            ring.write_all_and_fsync(f.as_raw_fd(), &payload)
                .expect("io_uring write+fsync");
        }
        {
            let f = OpenOptions::new().read(true).open(&path).expect("open read");
            let back = ring.read_exact(f.as_raw_fd(), payload.len()).expect("io_uring read");
            assert_eq!(back, payload);
        }
        assert!(ring.sqes_submitted >= 3);
        assert!(ring.cqes_completed >= 3);
        let _ = std::fs::remove_file(&path);
    }
}
