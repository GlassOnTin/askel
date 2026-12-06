//! Algebraic-Effect `HwBusCapability` Trace Recorder & Deterministic Offline Replayer (`V57`).
//!
//! Treats `crucible:hw/bus@0.1.0` (`info`, `xfer`, `pcm_write`) as a Free-Monad effect algebra:
//! - [`RecordingHwBus`] wraps any live `Arc<dyn HwBusCapability>` and appends every observed
//!   effect step (`op`, inputs, and `Ok`/`Err` result) to a canonical `.hwjsonl` transcript.
//! - [`ReplayHwBus`] interprets a `.hwjsonl` transcript purely in memory (`0` `/dev/*` opens,
//!   `0` subprocesses, `< 10 µs`), turning USB, SCSI, serial, GPIO, HID, and PCM hardware sessions
//!   into deterministic, replayable regression vectors.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crucible_runtime::sandbox::HwBusCapability;
use crucible_runtime::sigil::decode_hex;
use serde_json::{json, Value};

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Live `HwBusCapability` decorator that records every `info`, `xfer`, and `pcm_write` effect
/// step to `trace_path` as canonical JSONL.
pub struct RecordingHwBus {
    inner: Arc<dyn HwBusCapability>,
    trace_path: PathBuf,
    lock: Mutex<()>,
}

impl RecordingHwBus {
    pub fn wrap(inner: Arc<dyn HwBusCapability>, trace_path: PathBuf) -> Result<Arc<Self>, String> {
        if let Some(parent) = trace_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
        }
        fs::write(&trace_path, b"")
            .map_err(|e| format!("init hw trace {}: {e}", trace_path.display()))?;
        Ok(Arc::new(Self {
            inner,
            trace_path,
            lock: Mutex::new(()),
        }))
    }

    fn append_step(&self, row: &Value) {
        if let Ok(_g) = self.lock.lock() {
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.trace_path)
            {
                let _ = writeln!(f, "{row}");
            }
        }
    }
}

impl HwBusCapability for RecordingHwBus {
    fn info(&self) -> Result<String, String> {
        let res = self.inner.info();
        let row = match &res {
            Ok(s) => json!({"op": "info", "ok": s}),
            Err(e) => json!({"op": "info", "err": e}),
        };
        self.append_step(&row);
        res
    }

    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        let res = self.inner.xfer(tx, rx_len);
        let row = match &res {
            Ok(rx) => json!({
                "op": "xfer",
                "tx_hex": hex_encode(tx),
                "rx_len": rx_len,
                "ok_hex": hex_encode(rx),
            }),
            Err(e) => json!({
                "op": "xfer",
                "tx_hex": hex_encode(tx),
                "rx_len": rx_len,
                "err": e,
            }),
        };
        self.append_step(&row);
        res
    }

    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
        let res = self.inner.pcm_write(samples);
        let row = match &res {
            Ok(ms) => json!({
                "op": "pcm_write",
                "byte_len": samples.len(),
                "sha256_head": hex_encode(&samples[..samples.len().min(32)]),
                "ok": ms,
            }),
            Err(e) => json!({
                "op": "pcm_write",
                "byte_len": samples.len(),
                "err": e,
            }),
        };
        self.append_step(&row);
        res
    }
}

#[derive(Debug, Clone)]
enum IoStep {
    Xfer {
        expected_tx: Vec<u8>,
        res: Result<Vec<u8>, String>,
    },
    PcmWrite {
        expected_len: usize,
        res: Result<u32, String>,
    },
}

/// Pure in-memory `HwBusCapability` interpreter over a recorded `.hwjsonl` transcript (`0` `/dev` opens).
///
/// Separates idempotent bus metadata (`info` = `Reader` environment) from sequential packet/audio
/// transactions (`xfer` / `pcm_write` = `State` queue) so calling `crucible_hw::info()` zero or
/// multiple times never desynchronizes packet replay.
pub struct ReplayHwBus {
    source_label: String,
    info_res: Result<String, String>,
    steps: Mutex<VecDeque<IoStep>>,
}

impl ReplayHwBus {
    pub fn from_jsonl_str(label: &str, text: &str) -> Result<Arc<Self>, String> {
        let mut info_res: Option<Result<String, String>> = None;
        let mut steps = VecDeque::new();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let v: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("ReplayTraceParse({label}:{}): {e}", idx + 1))?;
            let op = v.get("op").and_then(Value::as_str).unwrap_or("");
            match op {
                "info" => {
                    let res = if let Some(ok) = v.get("ok").and_then(Value::as_str) {
                        Ok(ok.to_string())
                    } else {
                        Err(v
                            .get("err")
                            .and_then(Value::as_str)
                            .unwrap_or("ReplayRecordedError")
                            .to_string())
                    };
                    if info_res.is_none() {
                        info_res = Some(res);
                    }
                }
                "xfer" => {
                    let tx_hex = v.get("tx_hex").and_then(Value::as_str).unwrap_or("");
                    let expected_tx = decode_hex(tx_hex)
                        .map_err(|e| format!("ReplayTraceParse({label}:{}): {e}", idx + 1))?;
                    let res = if let Some(ok_hex) = v.get("ok_hex").and_then(Value::as_str) {
                        Ok(decode_hex(ok_hex)
                            .map_err(|e| format!("ReplayTraceParse({label}:{}): {e}", idx + 1))?)
                    } else {
                        Err(v
                            .get("err")
                            .and_then(Value::as_str)
                            .unwrap_or("ReplayRecordedError")
                            .to_string())
                    };
                    steps.push_back(IoStep::Xfer { expected_tx, res });
                }
                "pcm_write" => {
                    let expected_len = v.get("byte_len").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let res = if let Some(ms) = v.get("ok").and_then(Value::as_u64) {
                        Ok(ms as u32)
                    } else {
                        Err(v
                            .get("err")
                            .and_then(Value::as_str)
                            .unwrap_or("ReplayRecordedError")
                            .to_string())
                    };
                    steps.push_back(IoStep::PcmWrite { expected_len, res });
                }
                other => {
                    return Err(format!(
                        "ReplayTraceParse({label}:{}): unknown op '{other}'",
                        idx + 1
                    ));
                }
            }
        }
        let default_info = json!({
            "bus": "replay",
            "source": label,
            "queued_steps": steps.len(),
        })
        .to_string();
        Ok(Arc::new(Self {
            source_label: label.to_string(),
            info_res: info_res.unwrap_or(Ok(default_info)),
            steps: Mutex::new(steps),
        }))
    }

    pub fn from_file(path: &Path) -> Result<Arc<Self>, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("ReplayTraceRead({}): {e}", path.display()))?;
        Self::from_jsonl_str(&path.display().to_string(), &text)
    }

    fn error_bus(msg: String) -> Arc<dyn HwBusCapability> {
        let mut q = VecDeque::new();
        q.push_back(IoStep::Xfer {
            expected_tx: Vec::new(),
            res: Err(msg.clone()),
        });
        Arc::new(Self {
            source_label: "error".into(),
            info_res: Err(msg),
            steps: Mutex::new(q),
        })
    }

    pub fn open_or_error_bus(path: &Path) -> Arc<dyn HwBusCapability> {
        match Self::from_file(path) {
            Ok(bus) => bus,
            Err(e) => Self::error_bus(e),
        }
    }
}

impl HwBusCapability for ReplayHwBus {
    fn info(&self) -> Result<String, String> {
        self.info_res.clone()
    }

    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String> {
        let mut g = self
            .steps
            .lock()
            .map_err(|_| "ReplayHwBus poisoned".to_string())?;
        match g.pop_front() {
            Some(IoStep::Xfer { expected_tx, res }) => {
                if !expected_tx.is_empty() && expected_tx != tx {
                    return Err(format!(
                        "ReplayTxMismatch({}): guest sent {} != recorded {}",
                        self.source_label,
                        hex_encode(tx),
                        hex_encode(&expected_tx)
                    ));
                }
                res.map(|mut rx| {
                    if rx.len() > rx_len as usize {
                        rx.truncate(rx_len as usize);
                    }
                    rx
                })
            }
            Some(other) => Err(format!(
                "ReplayMismatch({}): guest called xfer(), trace had {other:?}",
                self.source_label
            )),
            None => Err(format!(
                "ReplayExhausted({}): no remaining steps for xfer()",
                self.source_label
            )),
        }
    }

    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
        let mut g = self
            .steps
            .lock()
            .map_err(|_| "ReplayHwBus poisoned".to_string())?;
        match g.pop_front() {
            Some(IoStep::PcmWrite { expected_len, res }) => {
                if expected_len != samples.len() {
                    return Err(format!(
                        "ReplayPcmMismatch({}): guest wrote {} B != recorded {expected_len} B",
                        self.source_label,
                        samples.len()
                    ));
                }
                res
            }
            Some(other) => Err(format!(
                "ReplayMismatch({}): guest called pcm_write(), trace had {other:?}",
                self.source_label
            )),
            None => Err(format!(
                "ReplayExhausted({}): no remaining steps for pcm_write()",
                self.source_label
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSensorBus;
    impl HwBusCapability for MockSensorBus {
        fn info(&self) -> Result<String, String> {
            Ok("{\"bus\":\"serial\",\"port\":\"mock0\"}".into())
        }
        fn xfer(&self, tx: &[u8], _rx_len: u32) -> Result<Vec<u8>, String> {
            if tx == b"MEAS?\n" {
                Ok(b"TEMP=23.75C\n".to_vec())
            } else {
                Err("UnknownCmd".into())
            }
        }
        fn pcm_write(&self, samples: &[u8]) -> Result<u32, String> {
            Ok((samples.len() / 4) as u32)
        }
    }

    #[test]
    fn record_and_replay_hw_effect_algebra_deterministically() {
        let trace_path = std::env::temp_dir().join(format!(
            "crucible-v57-hwtrace-{}.hwjsonl",
            std::process::id()
        ));
        let rec = RecordingHwBus::wrap(Arc::new(MockSensorBus), trace_path.clone()).unwrap();
        assert_eq!(rec.info().unwrap(), "{\"bus\":\"serial\",\"port\":\"mock0\"}");
        assert_eq!(rec.xfer(b"MEAS?\n", 32).unwrap(), b"TEMP=23.75C\n");
        assert_eq!(rec.pcm_write(&[0u8; 40]).unwrap(), 10);
        drop(rec);

        let rep = ReplayHwBus::from_file(&trace_path).unwrap();
        // `info()` is idempotent Reader metadata and does not consume `xfer` steps!
        assert_eq!(rep.info().unwrap(), "{\"bus\":\"serial\",\"port\":\"mock0\"}");
        assert_eq!(rep.info().unwrap(), "{\"bus\":\"serial\",\"port\":\"mock0\"}");
        assert_eq!(rep.xfer(b"MEAS?\n", 32).unwrap(), b"TEMP=23.75C\n");
        assert_eq!(rep.pcm_write(&[0u8; 40]).unwrap(), 10);
        assert!(rep.xfer(b"MEAS?\n", 32).unwrap_err().contains("ReplayExhausted"));

        let _ = fs::remove_file(&trace_path);
    }
}
