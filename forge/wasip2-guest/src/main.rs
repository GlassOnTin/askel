use std::env;
use std::fs;
use std::io::{self, Read};
use std::net::TcpStream;
use std::process;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn run_stats() {
    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        eprintln!("stdin read error: {e}");
        process::exit(1);
    }

    let mut samples: Vec<f64> = Vec::new();
    for token in input.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
        let t = token.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = t.parse::<f64>() {
            if v.is_finite() {
                samples.push(v);
            }
        }
    }

    let digest = fnv1a_64(input.as_bytes());
    if samples.is_empty() {
        println!(
            "{{\"tool\":\"kv-stats\",\"count\":0,\"fnv1a64\":\"0x{:016x}\"}}",
            digest
        );
        return;
    }

    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let sum: f64 = samples.iter().sum();
    let mean = sum / (n as f64);
    let min = samples[0];
    let max = samples[n - 1];
    let median = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p95_idx = ((n - 1) * 95) / 100;
    let p95 = samples[p95_idx];

    println!(
        "{{\"tool\":\"kv-stats\",\"count\":{n},\"min\":{min:.3},\"median\":{median:.3},\"p95\":{p95:.3},\"max\":{max:.3},\"mean\":{mean:.3},\"fnv1a64\":\"0x{digest:016x}\"}}"
    );
}

fn run_probe_fs() {
    match fs::read_to_string("/etc/passwd") {
        Ok(content) => {
            println!(
                "{{\"probe\":\"fs\",\"denied\":false,\"bytes_read\":{}}}",
                content.len()
            );
            process::exit(2);
        }
        Err(e) => {
            println!(
                "{{\"probe\":\"fs\",\"denied\":true,\"kind\":\"{:?}\"}}",
                e.kind()
            );
        }
    }
}

fn run_probe_net() {
    match TcpStream::connect("127.0.0.1:80") {
        Ok(_) => {
            println!("{{\"probe\":\"net\",\"denied\":false}}");
            process::exit(2);
        }
        Err(e) => {
            println!(
                "{{\"probe\":\"net\",\"denied\":true,\"kind\":\"{:?}\"}}",
                e.kind()
            );
        }
    }
}

#[inline(never)]
fn run_probe_oob_trap() {
    // Deliberate out-of-bounds linear memory read past the 32-bit Wasm address space limit
    // to exercise Wasmtime hardware guard-page / bounds-check trap capture (`MemoryOutOfBounds`).
    let oob_addr = core::hint::black_box(0xFFFF_FFF0usize) as *const u32;
    let val = unsafe { core::ptr::read_volatile(oob_addr) };
    println!("{{\"probe\":\"oob\",\"unexpected_value\":{val}}}");
}

fn main() {
    let arg = env::args().nth(1);
    match arg.as_deref() {
        Some("--probe-fs") => run_probe_fs(),
        Some("--probe-net") => run_probe_net(),
        Some("--probe-trap") => run_probe_oob_trap(),
        Some("--noop") => {}
        _ => run_stats(),
    }
}
