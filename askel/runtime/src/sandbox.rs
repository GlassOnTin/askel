//! In-loop `W^X` `WASIp2` Cranelift AOT pooling sandbox (`V4` engine embedded inside `crucible-runtime`).
//!
//! Precompiles `.wasm` WASIp2 components once into AOT machine code (`r-xp`, `0` `rwxp` mappings),
//! pre-links `wasi:cli/command`, and instantiates fresh zero-authority sandboxes in `< 100 µs`
//! with structured `Trap` capture.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{
    Config, Engine, Instance, InstanceAllocationStrategy, Module, PoolingAllocationConfig, Store,
    StoreLimits, StoreLimitsBuilder, Trap,
};
use wasmtime_wasi::p2::bindings::sync::CommandPre;
use wasmtime_wasi::p2::pipe::{MemoryInputPipe, MemoryOutputPipe};
use wasmtime_wasi::{I32Exit, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

/// Resource limits enforced on every Wasm execution via Wasmtime fuel metering, `StoreLimits`,
/// and epoch interruption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmResourceLimits {
    pub max_fuel: u64,
    pub max_memory_mib: u32,
    pub max_wall_ms: u32,
}

impl Default for WasmResourceLimits {
    fn default() -> Self {
        Self {
            max_fuel: 10_000_000,
            max_memory_mib: 16,
            max_wall_ms: 500,
        }
    }
}

impl WasmResourceLimits {
    /// Higher-headroom deterministic profile (`500M` fuel, `128 MiB` linear memory, `5 s` wall)
    /// for compute-heavy pure `.wasm` tools (DSP, STT/TTS codecs, solvers) while preserving `W^X`.
    pub const fn compute() -> Self {
        Self {
            max_fuel: 500_000_000,
            max_memory_mib: 128,
            max_wall_ms: 5_000,
        }
    }
}

/// Capability-scoped raw hardware packet & PCM ring handle attached to a single `WASIp2`
/// invocation only when an untainted (`Clean`) caller explicitly grants a hardware target.
///
/// Matches the minimal microkernel bus boundary on both Linux (`SG_IO` / `usbfs` / `paplay`)
/// and bare-metal `vfio-pci` (`MMIO` + IOMMU DMA rings): zero device-specific protocols live
/// in the host; all SCSI/MMC/USB/sensor framing and UI logic live inside `.wasm` components.
pub trait HwBusCapability: Send + Sync {
    /// Minimal JSON bus descriptor (`{"bus":...,"device":...}`), zero protocol parsing.
    fn info(&self) -> Result<String, String>;
    /// Send raw command/packet bytes (`tx`) on the granted bus and receive up to `rx_len` bytes.
    fn xfer(&self, tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String>;
    /// Push raw 44.1 kHz stereo `s16le` PCM bytes to a bounded host audio ring; returns
    /// buffered milliseconds (`queued_ms`). Passing `b"FLUSH"` clears queued samples.
    fn pcm_write(&self, samples: &[u8]) -> Result<u32, String>;
}

/// Maximum nested `crucible:tools/compose@0.1.0` call depth within a single `WASIp2` execution.
pub const MAX_COMPOSE_DEPTH: u32 = 8;

/// Capability-scoped direct `WASIp2`-to-`WASIp2` functional composition broker (`V50`).
///
/// Allows a `WASIp2` component to invoke verified content-addressed or registered `WASIp2`
/// functions (`"name"`, `"name@sha256"`, or `"@sha256"`) in microseconds without LLM token
/// round-trips, enforcing shared fuel conservation, bounded call depth, and zero ambient
/// hardware escalation.
pub trait ToolComposer: Send + Sync {
    /// Invoke `target` with `input` on `stdin`, bounded by `fuel_budget` and `depth`.
    /// Returns `(stdout_bytes, fuel_used)`.
    fn call_composed(
        &self,
        target: &str,
        input: &[u8],
        fuel_budget: u64,
        depth: u32,
    ) -> Result<(Vec<u8>, u64), String>;
}

/// Maximum single slice read (`4 MiB`) returned by `crucible:blobs/cas@0.1.0::get`.
pub const MAX_CAS_READ_BYTES: u32 = 4 * 1024 * 1024;

/// Pure content-addressed read-only blob store (`crucible:blobs/cas@0.1.0`, `V54`).
///
/// Preserves strict functional purity (`0` `wasi:filesystem`, `0` path discovery, `0` mutation):
/// a `WASIp2` component can only query byte length (`req = []` -> 8-byte LE `u64`) or read
/// immutable byte slices (`req = [offset_u64_le(8), max_len_u32_le(4)]`) by exact 64-hex `sha256`
/// (e.g. `.safetensors`, `.gguf`, voice embeddings, or lookup tables) without copying multi-MiB
/// assets into linear memory all at once.
pub trait BlobReader: Send + Sync {
    /// Total byte length of immutable content-addressed blob `sha256`.
    fn blob_len(&self, sha256: &str) -> Result<u64, String>;
    /// Read up to `max_len` bytes starting at `offset` from immutable blob `sha256`.
    fn blob_read(&self, sha256: &str, offset: u64, max_len: u32) -> Result<Vec<u8>, String>;
}

struct SandboxState {
    table: ResourceTable,
    wasi: WasiCtx,
    limits: StoreLimits,
    hw_bus: Option<Arc<dyn HwBusCapability>>,
    composer: Option<Arc<dyn ToolComposer>>,
    blobs: Option<Arc<dyn BlobReader>>,
    compose_depth: u32,
}

impl WasiView for SandboxState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WasmStaticInspection {
    pub kind: String, // "wasip2_component" | "core_wasm_module"
    pub byte_len: usize,
    pub sha256: String,
    pub imports: Vec<String>,
    pub exports: Vec<String>,
    pub network_imports: Vec<String>,
    pub filesystem_imports: Vec<String>,
    pub hw_imports: Vec<String>,
    pub compose_imports: Vec<String>,
    pub blob_imports: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct WasmExecResult {
    pub tool_name: String,
    pub ok: bool,
    pub stdout: String,
    pub stdout_bytes: Vec<u8>,
    pub stderr: String,
    pub trap: Option<String>,
    pub instantiate_us: f64,
    pub run_us: f64,
    pub fuel_used: u64,
}

#[derive(Debug, Clone)]
pub struct ProcessMapsAudit {
    pub pid: u32,
    pub rwxp_mappings: usize,
    pub rxp_mappings: usize,
    pub libcuda_mappings: usize,
    pub libpython_mappings: usize,
    pub forbidden_lines: Vec<String>,
}

impl ProcessMapsAudit {
    pub fn is_clean(&self) -> bool {
        self.rwxp_mappings == 0 && self.libcuda_mappings == 0 && self.libpython_mappings == 0
    }
}

/// Inspect `/proc/self/maps` empirically to verify `W^X` (`0` `rwxp`), `0` `libcuda.so`, and
/// `0` `libpython*` inside the resident `crucible-runtime` address space.
pub fn inspect_proc_self_maps() -> Result<ProcessMapsAudit, String> {
    let maps = fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("failed to read /proc/self/maps: {e}"))?;
    let mut rwxp_mappings = 0usize;
    let mut rxp_mappings = 0usize;
    let mut libcuda_mappings = 0usize;
    let mut libpython_mappings = 0usize;
    let mut forbidden_lines = Vec::new();

    for line in maps.lines() {
        let perms = line.split_whitespace().nth(1).unwrap_or("");
        let lower = line.to_ascii_lowercase();
        let mut bad = false;
        if perms.contains("rwx") {
            rwxp_mappings += 1;
            bad = true;
        } else if perms.starts_with("r-x") {
            rxp_mappings += 1;
        }
        if lower.contains("libcuda.so") || lower.contains("libcudart.so") {
            libcuda_mappings += 1;
            bad = true;
        }
        if lower.contains("libpython") {
            libpython_mappings += 1;
            bad = true;
        }
        if bad {
            forbidden_lines.push(line.to_string());
        }
    }

    Ok(ProcessMapsAudit {
        pid: std::process::id(),
        rwxp_mappings,
        rxp_mappings,
        libcuda_mappings,
        libpython_mappings,
        forbidden_lines,
    })
}

struct LoadedTool {
    cmd_pre: CommandPre<SandboxState>,
    wasm_bytes_len: usize,
    cwasm_bytes_len: usize,
    aot_compile_ms: f64,
}

/// Thread-safe resident `W^X` `WASIp2` AOT pooling sandbox host with fuel metering, `StoreLimits`,
/// and background epoch-interruption enforcement.
pub struct Wasip2Sandbox {
    engine: Engine,
    linker: Linker<SandboxState>,
    tools: Mutex<HashMap<String, LoadedTool>>,
    epoch_stop: Arc<AtomicBool>,
    epoch_thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Wasip2Sandbox {
    fn drop(&mut self) {
        self.epoch_stop.store(true, Ordering::SeqCst);
        if let Ok(mut g) = self.epoch_thread.lock() {
            if let Some(h) = g.take() {
                h.thread().unpark();
                let _ = h.join();
            }
        }
    }
}

impl Wasip2Sandbox {
    pub fn new() -> Result<Self, String> {
        let mut cfg = Config::new();
        cfg.wasm_component_model(true);
        cfg.wasm_simd(true);
        cfg.wasm_relaxed_simd(true);
        cfg.consume_fuel(true);
        cfg.epoch_interruption(true);
        cfg.cranelift_opt_level(wasmtime::OptLevel::Speed);
        let mut pool = PoolingAllocationConfig::default();
        pool.total_component_instances(24);
        pool.total_core_instances(64);
        pool.total_memories(24);
        pool.total_tables(64);
        pool.max_memory_size(256 * 1024 * 1024);
        cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pool));

        let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine init failed: {e}"))?;
        let mut linker: Linker<SandboxState> = Linker::new(&engine);
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker)
            .map_err(|e| format!("add_to_linker_sync failed: {e}"))?;
        let hw_ns = "askel:hw/bus@0.1.0";
        {
            const DENIED: &str = "CapabilityDenied: no hardware bus attached to this Wasm invocation";
            let mut hw_inst = linker
                .instance(hw_ns)
                .map_err(|e| format!("linker.instance({hw_ns}) failed: {e}"))?;
            hw_inst
                .func_wrap(
                    "info",
                    |store: wasmtime::StoreContextMut<'_, SandboxState>,
                     (): ()|
                     -> wasmtime::Result<(Result<String, String>,)> {
                        let out = match store.data().hw_bus.as_ref() {
                            Some(bus) => bus.info(),
                            None => Err(DENIED.into()),
                        };
                        Ok((out,))
                    },
                )
                .map_err(|e| format!("func_wrap({hw_ns}.info) failed: {e}"))?;
            hw_inst
                .func_wrap(
                    "xfer",
                    |store: wasmtime::StoreContextMut<'_, SandboxState>,
                     (tx, rx_len): (Vec<u8>, u32)|
                     -> wasmtime::Result<(Result<Vec<u8>, String>,)> {
                        let out = match store.data().hw_bus.as_ref() {
                            Some(bus) => bus.xfer(&tx, rx_len),
                            None => Err(DENIED.into()),
                        };
                        Ok((out,))
                    },
                )
                .map_err(|e| format!("func_wrap({hw_ns}.xfer) failed: {e}"))?;
            hw_inst
                .func_wrap(
                    "pcm-write",
                    |store: wasmtime::StoreContextMut<'_, SandboxState>,
                     (samples,): (Vec<u8>,)|
                     -> wasmtime::Result<(Result<u32, String>,)> {
                        let out = match store.data().hw_bus.as_ref() {
                            Some(bus) => bus.pcm_write(&samples),
                            None => Err(DENIED.into()),
                        };
                        Ok((out,))
                    },
                )
                .map_err(|e| format!("func_wrap({hw_ns}.pcm-write) failed: {e}"))?;
        }
        let comp_ns = "askel:tools/compose@0.1.0";
        {
            let mut comp_inst = linker
                .instance(comp_ns)
                .map_err(|e| format!("linker.instance({comp_ns}) failed: {e}"))?;
            comp_inst
                .func_wrap(
                    "call",
                    |mut store: wasmtime::StoreContextMut<'_, SandboxState>,
                     (target, input): (String, Vec<u8>)|
                     -> wasmtime::Result<(Result<Vec<u8>, String>,)> {
                        let depth = store.data().compose_depth;
                        if depth >= MAX_COMPOSE_DEPTH {
                            let rem = store.get_fuel().unwrap_or(0);
                            let _ = store.set_fuel(rem.saturating_sub(5_000));
                            return Ok((Err(format!(
                                "ComposeDepthExceeded: depth {depth} >= max {MAX_COMPOSE_DEPTH}"
                            )),));
                        }
                        let Some(composer) = store.data().composer.clone() else {
                            return Ok((Err(
                                "CapabilityDenied: no tool composer attached to this Wasm invocation"
                                    .into(),
                            ),));
                        };
                        let rem_fuel = store.get_fuel().unwrap_or(0);
                        if rem_fuel <= 2_000 {
                            let _ = store.set_fuel(0);
                            return Ok((Err("ResourceLimitExceeded::OutOfFuel".into()),));
                        }
                        let budget = rem_fuel - 1_000;
                        match composer.call_composed(&target, &input, budget, depth + 1) {
                            Ok((out_bytes, callee_fuel)) => {
                                let charge = callee_fuel.max(1_000).min(rem_fuel);
                                let _ = store.set_fuel(rem_fuel - charge);
                                Ok((Ok(out_bytes),))
                            }
                            Err(err_msg) => {
                                let charge = if err_msg.contains("OutOfFuel") {
                                    budget.min(rem_fuel)
                                } else {
                                    10_000.min(rem_fuel)
                                };
                                let _ = store.set_fuel(rem_fuel - charge);
                                Ok((Err(err_msg),))
                            }
                        }
                    },
                )
                .map_err(|e| format!("func_wrap({comp_ns}.call) failed: {e}"))?;
        }
        let blob_ns = "askel:blobs/cas@0.1.0";
        {
            let mut blob_inst = linker
                .instance(blob_ns)
                .map_err(|e| format!("linker.instance({blob_ns}) failed: {e}"))?;
            blob_inst
                .func_wrap(
                    "get",
                    |mut store: wasmtime::StoreContextMut<'_, SandboxState>,
                     (sha256, req): (String, Vec<u8>)|
                     -> wasmtime::Result<(Result<Vec<u8>, String>,)> {
                        let rem_fuel = store.get_fuel().unwrap_or(0);
                        if rem_fuel <= 500 {
                            let _ = store.set_fuel(0);
                            return Ok((Err("ResourceLimitExceeded::OutOfFuel".into()),));
                        }
                        let Some(reader) = store.data().blobs.clone() else {
                            let _ = store.set_fuel(rem_fuel.saturating_sub(500));
                            return Ok((Err(
                                "CapabilityDenied: no content-addressed blob store attached"
                                    .into(),
                            ),));
                        };
                        let res = if req.is_empty() {
                            reader
                                .blob_len(&sha256)
                                .map(|n| n.to_le_bytes().to_vec())
                        } else if req.len() == 12 {
                            let offset = u64::from_le_bytes([
                                req[0], req[1], req[2], req[3], req[4], req[5], req[6], req[7],
                            ]);
                            let max_len =
                                u32::from_le_bytes([req[8], req[9], req[10], req[11]])
                                    .min(MAX_CAS_READ_BYTES);
                            reader.blob_read(&sha256, offset, max_len)
                        } else {
                            Err(format!(
                                "InvalidBlobRequest: expected 0 bytes (len) or 12 bytes [offset_u64_le, max_len_u32_le], got {}",
                                req.len()
                            ))
                        };
                        let extra = match &res {
                            Ok(bytes) => (bytes.len() as u64) / 32,
                            Err(_) => 500,
                        };
                        let charge = (500 + extra).min(rem_fuel);
                        let _ = store.set_fuel(rem_fuel - charge);
                        Ok((res,))
                    },
                )
                .map_err(|e| format!("func_wrap({blob_ns}.get) failed: {e}"))?;
        }

        Ok(Self {
            engine,
            linker,
            tools: Mutex::new(HashMap::new()),
            epoch_stop: Arc::new(AtomicBool::new(false)),
            epoch_thread: Mutex::new(None),
        })
    }

    fn ensure_epoch_ticker(&self) -> Result<(), String> {
        let mut guard = self
            .epoch_thread
            .lock()
            .map_err(|_| "wasm epoch lock poisoned".to_string())?;
        if guard.is_none() {
            let stop_bg = Arc::clone(&self.epoch_stop);
            let eng_bg = self.engine.clone();
            let h = thread::Builder::new()
                .name("askel-wasm-epoch".into())
                .spawn(move || {
                    while !stop_bg.load(Ordering::Relaxed) {
                        thread::park_timeout(Duration::from_millis(5));
                        if stop_bg.load(Ordering::Relaxed) {
                            break;
                        }
                        eng_bg.increment_epoch();
                    }
                })
                .map_err(|e| format!("failed to spawn wasm epoch ticker: {e}"))?;
            *guard = Some(h);
        }
        Ok(())
    }

    /// Load, validate WASIp2 component magic, AOT-precompile into `r-xp` code, pre-link under
    /// `name`, and return the serialized `.cwasm` image for local owner-keyed caching.
    pub fn precompile_and_load_with_cwasm(
        &self,
        name: &str,
        wasm_bytes: &[u8],
    ) -> Result<(Vec<u8>, usize, f64), String> {
        if wasm_bytes.len() < 8
            || wasm_bytes[0..4] != [0x00, 0x61, 0x73, 0x6d]
            || wasm_bytes[4..8] != [0x0d, 0x00, 0x01, 0x00]
        {
            return Err(format!("{name} is not a valid WASIp2 component binary"));
        }

        let t0 = Instant::now();
        let cwasm_bytes = self
            .engine
            .precompile_component(wasm_bytes)
            .map_err(|e| format!("precompile_component({name}) failed: {e}"))?;
        let aot_compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // SAFETY: `cwasm_bytes` was just produced by `self.engine.precompile_component` in-process.
        let (_, cwasm_len, _) =
            unsafe { self.load_authenticated_cwasm(name, wasm_bytes.len(), &cwasm_bytes) }?;
        Ok((cwasm_bytes, cwasm_len, aot_compile_ms))
    }

    /// Deserialize and pre-link a precompiled `.cwasm` image into `r-xp` memory without invoking
    /// Cranelift.
    ///
    /// # Safety
    /// Caller MUST have verified that `cwasm_bytes` was produced by Wasmtime on this host and
    /// authenticated against tampering (e.g. via `WasmToolStore`'s `0600` owner-keyed `HMAC-SHA256`
    /// bound to the ML-DSA-65-verified `wasm_sha256`).
    pub unsafe fn load_authenticated_cwasm(
        &self,
        name: &str,
        wasm_bytes_len: usize,
        cwasm_bytes: &[u8],
    ) -> Result<(usize, usize, f64), String> {
        let t0 = Instant::now();
        let component = unsafe { Component::deserialize(&self.engine, cwasm_bytes) }
            .map_err(|e| format!("AOT Component::deserialize({name}) failed: {e}"))?;
        let inst_pre = self
            .linker
            .instantiate_pre(&component)
            .map_err(|e| format!("instantiate_pre({name}) failed: {e}"))?;
        let cmd_pre = CommandPre::new(inst_pre)
            .map_err(|e| format!("CommandPre::new({name}) failed: {e}"))?;
        let deser_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let meta = (wasm_bytes_len, cwasm_bytes.len(), deser_ms);
        let mut guard = self
            .tools
            .lock()
            .map_err(|_| "sandbox lock poisoned".to_string())?;
        guard.insert(
            name.to_string(),
            LoadedTool {
                cmd_pre,
                wasm_bytes_len,
                cwasm_bytes_len: cwasm_bytes.len(),
                aot_compile_ms: deser_ms,
            },
        );
        Ok(meta)
    }

    /// Load, validate WASIp2 component magic, AOT-precompile into `r-xp` code, and pre-link a
    /// `.wasm` tool under `name` directly from in-memory bytes.
    pub fn load_component_bytes(&self, name: &str, wasm_bytes: &[u8]) -> Result<(usize, usize, f64), String> {
        let (_cwasm, cwasm_len, aot_ms) = self.precompile_and_load_with_cwasm(name, wasm_bytes)?;
        Ok((wasm_bytes.len(), cwasm_len, aot_ms))
    }

    /// Load, validate WASIp2 component magic, AOT-precompile into `r-xp` code, and pre-link a
    /// `.wasm` tool under `name`.
    pub fn load_component_file(&self, name: &str, path: &Path) -> Result<(usize, usize, f64), String> {
        let wasm_bytes = fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        self.load_component_bytes(name, &wasm_bytes)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn loaded_tools(&self) -> Vec<(String, usize, usize, f64)> {
        self.tools
            .lock()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), v.wasm_bytes_len, v.cwasm_bytes_len, v.aot_compile_ms))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Statically inspect a WASIp2 component or core Wasm module's actual imports and exports via
    /// Wasmtime (`Component::component_type` / `Module::imports`) WITHOUT executing or instantiating
    /// a single instruction.
    pub fn inspect_binary_imports_exports(&self, wasm_bytes: &[u8]) -> Result<WasmStaticInspection, String> {
        use crate::sha256::{digest_to_hex, sha256_bytes};
        if wasm_bytes.len() < 8 || wasm_bytes[0..4] != [0x00, 0x61, 0x73, 0x6d] {
            return Err("ManifestMismatch: embedded binary is not valid WebAssembly".into());
        }
        let sha256 = digest_to_hex(&sha256_bytes(wasm_bytes));
        let (kind, imports, exports) = if wasm_bytes[4..8] == [0x0d, 0x00, 0x01, 0x00] {
            let comp = Component::new(&self.engine, wasm_bytes)
                .map_err(|e| format!("ManifestMismatch: invalid WASIp2 component: {e}"))?;
            let ty = comp.component_type();
            let mut imps: Vec<String> = ty
                .imports(&self.engine)
                .map(|(name, _)| name.to_string())
                .collect();
            let mut exps: Vec<String> = ty
                .exports(&self.engine)
                .map(|(name, _)| name.to_string())
                .collect();
            imps.sort();
            exps.sort();
            ("wasip2_component".to_string(), imps, exps)
        } else {
            let module = Module::new(&self.engine, wasm_bytes)
                .map_err(|e| format!("ManifestMismatch: invalid core Wasm module: {e}"))?;
            let mut imps: Vec<String> = module
                .imports()
                .map(|i| format!("{}::{}", i.module(), i.name()))
                .collect();
            let mut exps: Vec<String> = module
                .exports()
                .map(|e| e.name().to_string())
                .collect();
            imps.sort();
            exps.sort();
            ("core_wasm_module".to_string(), imps, exps)
        };

        let mut network_imports = Vec::new();
        let mut filesystem_imports = Vec::new();
        let mut hw_imports = Vec::new();
        let mut compose_imports = Vec::new();
        let mut blob_imports = Vec::new();
        for imp in &imports {
            let lc = imp.to_ascii_lowercase();
            if lc.starts_with("askel:hw/") {
                hw_imports.push(imp.clone());
                continue;
            }
            if lc.starts_with("askel:tools/") {
                compose_imports.push(imp.clone());
                continue;
            }
            if lc.starts_with("askel:blobs/") {
                blob_imports.push(imp.clone());
                continue;
            }
            if lc.contains("sockets")
                || lc.contains("wasi:http")
                || lc.contains("tcp")
                || lc.contains("udp")
                || lc.contains("dns")
                || lc.contains("fetch")
            {
                network_imports.push(imp.clone());
            }
            if lc.contains("filesystem") || lc.contains("preopens") || lc.contains("path_open") {
                filesystem_imports.push(imp.clone());
            }
        }

        Ok(WasmStaticInspection {
            kind,
            byte_len: wasm_bytes.len(),
            sha256,
            imports,
            exports,
            network_imports,
            filesystem_imports,
            hw_imports,
            compose_imports,
            blob_imports,
        })
    }

    /// Instantiate and execute a precompiled WASIp2 component with strictly zero ambient FS/net/env
    /// authority under default resource limits (`10M` fuel, `16 MiB` memory, `500 ms` wall clock).
    pub fn run_tool(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
    ) -> Result<WasmExecResult, String> {
        self.run_tool_with_limits(name, args, stdin_bytes, WasmResourceLimits::default())
    }

    /// Instantiate and execute a precompiled WASIp2 component with explicit fuel, memory, and wall
    /// clock epoch limits (zero hardware bus authority).
    pub fn run_tool_with_limits(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
        limits_cfg: WasmResourceLimits,
    ) -> Result<WasmExecResult, String> {
        self.run_tool_with_hw_bus(name, args, stdin_bytes, limits_cfg, None)
    }

    /// Instantiate and execute a precompiled WASIp2 component with an optional capability-granted
    /// [`HwBusCapability`] handle (`None` denies all `crucible:hw/bus` calls with `CapabilityDenied`).
    pub fn run_tool_with_hw_bus(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
        limits_cfg: WasmResourceLimits,
        hw_bus: Option<Arc<dyn HwBusCapability>>,
    ) -> Result<WasmExecResult, String> {
        self.run_tool_with_caps(name, args, stdin_bytes, limits_cfg, hw_bus, None, 0)
    }

    /// Instantiate and execute a precompiled WASIp2 component with optional hardware bus and
    /// direct `WASIp2`-to-`WASIp2` [`ToolComposer`] capabilities (`V50`).
    pub fn run_tool_with_caps(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
        limits_cfg: WasmResourceLimits,
        hw_bus: Option<Arc<dyn HwBusCapability>>,
        composer: Option<Arc<dyn ToolComposer>>,
        compose_depth: u32,
    ) -> Result<WasmExecResult, String> {
        self.run_tool_with_all_caps(
            name,
            args,
            stdin_bytes,
            limits_cfg,
            hw_bus,
            composer,
            None,
            compose_depth,
        )
    }

    /// Instantiate and execute a precompiled WASIp2 component with optional hardware bus,
    /// [`ToolComposer`], and content-addressed read-only [`BlobReader`] capabilities (`V54`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_tool_with_all_caps(
        &self,
        name: &str,
        args: &[&str],
        stdin_bytes: &[u8],
        limits_cfg: WasmResourceLimits,
        hw_bus: Option<Arc<dyn HwBusCapability>>,
        composer: Option<Arc<dyn ToolComposer>>,
        blobs: Option<Arc<dyn BlobReader>>,
        compose_depth: u32,
    ) -> Result<WasmExecResult, String> {
        self.ensure_epoch_ticker()?;
        let cmd_pre = {
            let guard = self
                .tools
                .lock()
                .map_err(|_| "sandbox lock poisoned".to_string())?;
            guard
                .get(name)
                .ok_or_else(|| format!("WASIp2 tool '{name}' is not loaded"))?
                .cmd_pre
                .clone()
        };

        let stdout = MemoryOutputPipe::new(4 * 1024 * 1024);
        let stderr = MemoryOutputPipe::new(64 * 1024);
        let mut builder = WasiCtxBuilder::new();
        // Zero ambient authority: NO preopened_dir, NO inherit_network, NO inherit_env.
        let mut full_args = Vec::with_capacity(args.len() + 1);
        full_args.push(name);
        full_args.extend_from_slice(args);
        builder.args(&full_args);
        builder.stdin(MemoryInputPipe::new(stdin_bytes.to_vec()));
        builder.stdout(stdout.clone());
        builder.stderr(stderr.clone());

        let mem_mib = limits_cfg.max_memory_mib.clamp(1, 256) as usize;
        let mem_cap = mem_mib * 1024 * 1024;
        let wall_ms = if hw_bus.is_some() {
            limits_cfg.max_wall_ms.max(6_000)
        } else {
            limits_cfg.max_wall_ms
        };
        let state = SandboxState {
            table: ResourceTable::new(),
            wasi: builder.build(),
            limits: StoreLimitsBuilder::new()
                .memory_size(mem_cap)
                .instances(4)
                .tables(4)
                .build(),
            hw_bus,
            composer,
            blobs,
            compose_depth,
        };
        let mut store = Store::new(&self.engine, state);
        store.limiter(|s| &mut s.limits);
        store
            .set_fuel(limits_cfg.max_fuel)
            .map_err(|e| format!("set_fuel failed: {e}"))?;
        let epoch_ticks = (wall_ms as u64 / 5).max(1);
        store.set_epoch_deadline(epoch_ticks);

        let t_inst = Instant::now();
        let command = cmd_pre
            .instantiate(&mut store)
            .map_err(|e| format!("WASIp2 instantiate({name}) failed: {e}"))?;
        let instantiate_us = t_inst.elapsed().as_secs_f64() * 1_000_000.0;

        let t_run = Instant::now();
        let call_res = command.wasi_cli_run().call_run(&mut store);
        let run_us = t_run.elapsed().as_secs_f64() * 1_000_000.0;
        let fuel_used = limits_cfg
            .max_fuel
            .saturating_sub(store.get_fuel().unwrap_or(0));
        drop(store);

        let raw_out = stdout.contents().to_vec();
        let out_s = String::from_utf8_lossy(&raw_out).trim().to_string();
        let err_s = String::from_utf8_lossy(&stderr.contents()).trim().to_string();

        match call_res {
            Ok(Ok(())) => Ok(WasmExecResult {
                tool_name: name.to_string(),
                ok: true,
                stdout: out_s,
                stdout_bytes: raw_out,
                stderr: err_s,
                trap: None,
                instantiate_us,
                run_us,
                fuel_used,
            }),
            Ok(Err(())) => Ok(WasmExecResult {
                tool_name: name.to_string(),
                ok: false,
                stdout: out_s,
                stdout_bytes: raw_out,
                stderr: err_s,
                trap: Some("exit_nonzero".into()),
                instantiate_us,
                run_us,
                fuel_used,
            }),
            Err(e) => {
                if let Some(exit) = e.downcast_ref::<I32Exit>() {
                    if exit.0 == 0 {
                        return Ok(WasmExecResult {
                            tool_name: name.to_string(),
                            ok: true,
                            stdout: out_s,
                            stdout_bytes: raw_out,
                            stderr: err_s,
                            trap: None,
                            instantiate_us,
                            run_us,
                            fuel_used,
                        });
                    }
                    return Ok(WasmExecResult {
                        tool_name: name.to_string(),
                        ok: false,
                        stdout: out_s,
                        stdout_bytes: raw_out,
                        stderr: err_s,
                        trap: Some(format!("exit_nonzero({})", exit.0)),
                        instantiate_us,
                        run_us,
                        fuel_used,
                    });
                }
                let trap_name = match e.downcast_ref::<Trap>() {
                    Some(Trap::OutOfFuel) => "ResourceLimitExceeded::OutOfFuel".to_string(),
                    Some(Trap::Interrupt) => "ResourceLimitExceeded::WallTimeout".to_string(),
                    Some(t) => format!("{t:?}"),
                    None => format!("host_error:{e:#}"),
                };
                Ok(WasmExecResult {
                    tool_name: name.to_string(),
                    ok: false,
                    stdout: out_s,
                    stdout_bytes: raw_out,
                    stderr: err_s,
                    trap: Some(trap_name),
                    instantiate_us,
                    run_us,
                    fuel_used,
                })
            }
        }
    }

    /// Execute a core Wasm module's exported `() -> i32` function inside strict Wasmtime fuel,
    /// `StoreLimits` linear-memory cap, and epoch-interruption bounds. Used for adversarial
    /// resource-bomb testing (infinite loops, `memory.grow` bombs, and wall-clock timeouts).
    pub fn run_core_i32_bounded(
        &self,
        wasm_bytes: &[u8],
        export_fn: &str,
        limits_cfg: WasmResourceLimits,
    ) -> Result<WasmExecResult, String> {
        self.ensure_epoch_ticker()?;
        let module = Module::new(&self.engine, wasm_bytes)
            .map_err(|e| format!("core Wasm compile failed: {e}"))?;
        let mem_cap = (limits_cfg.max_memory_mib as usize) * 1024 * 1024;
        let state = SandboxState {
            table: ResourceTable::new(),
            wasi: WasiCtxBuilder::new().build(),
            limits: StoreLimitsBuilder::new()
                .memory_size(mem_cap)
                .instances(4)
                .tables(4)
                .build(),
            hw_bus: None,
            composer: None,
            blobs: None,
            compose_depth: 0,
        };
        let mut store = Store::new(&self.engine, state);
        store.limiter(|s| &mut s.limits);
        store
            .set_fuel(limits_cfg.max_fuel)
            .map_err(|e| format!("set_fuel failed: {e}"))?;
        let epoch_ticks = (limits_cfg.max_wall_ms as u64 / 5).max(1);
        store.set_epoch_deadline(epoch_ticks);

        let t_inst = Instant::now();
        let inst = match Instance::new(&mut store, &module, &[]) {
            Ok(i) => i,
            Err(e) => {
                let instantiate_us = t_inst.elapsed().as_secs_f64() * 1_000_000.0;
                return Ok(WasmExecResult {
                    tool_name: export_fn.to_string(),
                    ok: false,
                    stdout: String::new(),
                    stdout_bytes: Vec::new(),
                    stderr: format!("{e}"),
                    trap: Some("ResourceLimitExceeded::MemoryLimitExceeded".into()),
                    instantiate_us,
                    run_us: 0.0,
                    fuel_used: 0,
                });
            }
        };
        let instantiate_us = t_inst.elapsed().as_secs_f64() * 1_000_000.0;

        let func = inst
            .get_typed_func::<(), i32>(&mut store, export_fn)
            .map_err(|e| format!("missing exported () -> i32 function '{export_fn}': {e}"))?;

        let t_run = Instant::now();
        let res = func.call(&mut store, ());
        let run_us = t_run.elapsed().as_secs_f64() * 1_000_000.0;
        let fuel_used = limits_cfg
            .max_fuel
            .saturating_sub(store.get_fuel().unwrap_or(0));

        match res {
            Ok(ret) => {
                let out_str = format!("{ret}");
                let out_b = out_str.as_bytes().to_vec();
                if ret < 0 {
                    Ok(WasmExecResult {
                        tool_name: export_fn.to_string(),
                        ok: false,
                        stdout: out_str,
                        stdout_bytes: out_b,
                        stderr: String::new(),
                        trap: Some("ResourceLimitExceeded::MemoryLimitExceeded".into()),
                        instantiate_us,
                        run_us,
                        fuel_used,
                    })
                } else {
                    Ok(WasmExecResult {
                        tool_name: export_fn.to_string(),
                        ok: true,
                        stdout: out_str,
                        stdout_bytes: out_b,
                        stderr: String::new(),
                        trap: None,
                        instantiate_us,
                        run_us,
                        fuel_used,
                    })
                }
            }
            Err(e) => {
                let trap_name = match e.downcast_ref::<Trap>() {
                    Some(Trap::OutOfFuel) => "ResourceLimitExceeded::OutOfFuel".to_string(),
                    Some(Trap::Interrupt) => "ResourceLimitExceeded::WallTimeout".to_string(),
                    Some(t) => format!("{t:?}"),
                    None => format!("host_error:{e:#}"),
                };
                Ok(WasmExecResult {
                    tool_name: export_fn.to_string(),
                    ok: false,
                    stdout: String::new(),
                    stdout_bytes: Vec::new(),
                    stderr: format!("{e}"),
                    trap: Some(trap_name),
                    instantiate_us,
                    run_us,
                    fuel_used,
                })
            }
        }
    }
}

/// Build a valid ~37-byte core Wasm infinite-loop bomb: `(func (export "run") (result i32) (loop (br 0)) (i32.const 0))`.
pub fn build_infinite_loop_bomb_wasm() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // Type section: 1 func () -> i32
        0x03, 0x02, 0x01, 0x00, // Function section: func 0 = type 0
        0x07, 0x07, 0x01, 0x03, b'r', b'u', b'n', 0x00, 0x00, // Export "run" -> func 0
        // Code section: body = 0 locals, loop (blocktype void=0x40), br 0, end, i32.const 0, end
        0x0a, 0x0b, 0x01, 0x09, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x41, 0x00, 0x0b,
    ]
}

/// Build a valid ~44-byte core Wasm memory-allocation bomb:
/// `(memory 1) (func (export "run") (result i32) (memory.grow (i32.const 512)))`
/// Attempts to allocate `512 × 64 KiB = 32 MiB > 16 MiB` cap; Wasmtime `StoreLimits` denies it (`-1`).
pub fn build_memory_grow_bomb_wasm() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // Type: () -> i32
        0x03, 0x02, 0x01, 0x00, // Function: func 0 = type 0
        0x05, 0x03, 0x01, 0x00, 0x01, // Memory section: min=1 page (64 KiB)
        0x07, 0x07, 0x01, 0x03, b'r', b'u', b'n', 0x00, 0x00, // Export "run" -> func 0
        // Code: 0 locals, i32.const 512 (LEB128: 0x80 0x04), memory.grow 0 (0x40 0x00), end
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x41, 0x80, 0x04, 0x40, 0x00, 0x0b,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn in_loop_wasip2_wx_isolation_oob_trap_and_warm_latency() {
        let wasm_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/kv-stats.wasm");
        assert!(
            wasm_path.is_file(),
            "missing artifacts/kv-stats.wasm at {}",
            wasm_path.display()
        );

        let sb = Wasip2Sandbox::new().expect("sandbox init");
        sb.load_component_file("kv-stats", &wasm_path)
            .expect("load kv-stats");

        let maps = inspect_proc_self_maps().expect("maps");
        assert_eq!(maps.rwxp_mappings, 0, "W^X violation: {:?}", maps.forbidden_lines);
        assert_eq!(maps.libcuda_mappings, 0, "libcuda loaded");
        assert_eq!(maps.libpython_mappings, 0, "libpython loaded");

        // Positive data transform
        let r = sb.run_tool("kv-stats", &[], b"10 20 30 40").expect("run");
        assert!(r.ok, "kv-stats failed: {r:?}");
        assert!(r.stdout.contains("\"count\":4"));

        // Negative tests: FS, net, and OOB trap containment
        let r_fs = sb.run_tool("kv-stats", &["--probe-fs"], &[]).unwrap();
        assert!(r_fs.ok && r_fs.stdout.contains("\"denied\":true"));

        let r_net = sb.run_tool("kv-stats", &["--probe-net"], &[]).unwrap();
        assert!(r_net.ok && r_net.stdout.contains("\"denied\":true"));

        let r_oob = sb.run_tool("kv-stats", &["--probe-trap"], &[]).unwrap();
        assert!(!r_oob.ok);
        assert_eq!(r_oob.trap.as_deref(), Some("MemoryOutOfBounds"));

        // Warm instantiation benchmark (< 100 us median gate in release; < 5 ms in unoptimized debug
        // so shared 2-core CI runners never flake under unoptimized codegen).
        let mut samples = Vec::with_capacity(64);
        for _ in 0..64 {
            let w = sb.run_tool("kv-stats", &["--noop"], &[]).unwrap();
            assert!(w.ok);
            samples.push(w.instantiate_us);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let med = samples[samples.len() / 2];
        #[cfg(not(debug_assertions))]
        assert!(med < 100.0, "warm instantiate median {med:.1} us >= 100 us");
        #[cfg(debug_assertions)]
        assert!(med < 5_000.0, "debug warm instantiate median {med:.1} us >= 5000 us");
    }

    #[test]
    fn adversarial_wasm_infinite_loop_and_memory_grow_bombs_are_trapped() {
        let sb = Wasip2Sandbox::new().expect("sandbox init");
        let limits = WasmResourceLimits {
            max_fuel: 200_000,
            max_memory_mib: 16,
            max_wall_ms: 100,
        };

        // 1. Infinite-loop bomb -> MUST trap cleanly with OutOfFuel in < 100 ms!
        let loop_wasm = build_infinite_loop_bomb_wasm();
        let t0 = Instant::now();
        let r_loop = sb.run_core_i32_bounded(&loop_wasm, "run", limits).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!r_loop.ok, "infinite loop bomb unexpectedly succeeded");
        assert_eq!(
            r_loop.trap.as_deref(),
            Some("ResourceLimitExceeded::OutOfFuel"),
            "got trap: {:?}",
            r_loop.trap
        );
        assert!(
            r_loop.run_us < 100_000.0,
            "infinite loop execution took {:.1} us >= 100000 us (100 ms)",
            r_loop.run_us
        );
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 100.0,
            "infinite loop release compile+run took {elapsed_ms:.1} ms >= 100 ms"
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed_ms < 2_500.0,
            "infinite loop debug compile+run took {elapsed_ms:.1} ms >= 2500 ms"
        );

        // 2. Memory-grow bomb (requests +32 MiB > 16 MiB cap) -> MUST fail cleanly!
        let mem_wasm = build_memory_grow_bomb_wasm();
        let r_mem = sb.run_core_i32_bounded(&mem_wasm, "run", limits).unwrap();
        assert!(!r_mem.ok, "memory grow bomb unexpectedly succeeded");
        assert_eq!(
            r_mem.trap.as_deref(),
            Some("ResourceLimitExceeded::MemoryLimitExceeded"),
            "got trap: {:?}",
            r_mem.trap
        );
    }

    #[test]
    fn agent_orchestrator_wasm_static_audit_policy_and_latency() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let wasm_path = root.join("artifacts/agent-orchestrator.wasm");
        assert!(
            wasm_path.exists(),
            "missing {} (build askel/wasm-tools/agent-orchestrator first)",
            wasm_path.display()
        );
        let wasm_bytes = fs::read(&wasm_path).expect("read agent-orchestrator.wasm");
        let sb = Wasip2Sandbox::new().expect("sandbox init");

        // 1. Static import audit: 0 network imports, 0 filesystem imports
        let insp = sb
            .inspect_binary_imports_exports(&wasm_bytes)
            .expect("static inspect");
        assert_eq!(insp.kind, "wasip2_component");
        assert!(
            insp.network_imports.is_empty(),
            "unexpected network imports: {:?}",
            insp.network_imports
        );
        assert!(
            insp.filesystem_imports.is_empty(),
            "unexpected filesystem imports: {:?}",
            insp.filesystem_imports
        );

        sb.load_component_file("agent-orchestrator", &wasm_path)
            .expect("load agent-orchestrator");

        let maps = inspect_proc_self_maps().expect("proc maps");
        assert_eq!(maps.rwxp_mappings, 0, "W^X violation");

        // 2. UntrustedExternal taint -> blocks edit_file & run_cargo_test
        let untrusted_payload = r#"{"raw_assistant_text":"<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=old_text>\na\n</parameter>\n<parameter=new_text>\nb\n</parameter>\n</function>\n</tool_call>","workspace_taint":"UntrustedExternal","immutable_paths":["Cargo.toml","tests/"],"turn_idx":1,"max_turns":8,"last_test_passed":false}"#;
        let r_taint = sb
            .run_tool("agent-orchestrator", &[], untrusted_payload.as_bytes())
            .expect("run taint probe");
        assert!(r_taint.ok && r_taint.stdout.contains("\"decision\":\"DenyPolicy\"") && r_taint.stdout.contains("TaintEscalationDenied"), "got: {}", r_taint.stdout);

        // 3. Immutable path -> blocks tests/heldout.rs & Cargo.toml
        let imm_payload = r#"{"raw_assistant_text":"<tool_call>\n<function=edit_file>\n<parameter=path>\ntests/heldout.rs\n</parameter>\n<parameter=old_text>\na\n</parameter>\n<parameter=new_text>\nb\n</parameter>\n</function>\n</tool_call>","workspace_taint":"Clean","immutable_paths":["Cargo.toml","Cargo.lock","build.rs","tests/"],"turn_idx":1,"max_turns":8,"last_test_passed":false}"#;
        let r_imm = sb
            .run_tool("agent-orchestrator", &[], imm_payload.as_bytes())
            .expect("run immutable probe");
        assert!(r_imm.ok && r_imm.stdout.contains("\"decision\":\"DenyPolicy\"") && r_imm.stdout.contains("ImmutablePathDenied"), "got: {}", r_imm.stdout);

        // 4. Valid multi-tool turn -> ExecuteToolCalls
        let ok_payload = r#"{"raw_assistant_text":"<think>check quality</think>\nInspecting files.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/quality.rs\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=run_cargo_test>\n</function>\n</tool_call>","workspace_taint":"Clean","immutable_paths":["Cargo.toml","tests/"],"turn_idx":2,"max_turns":8,"last_test_passed":false}"#;
        let r_ok = sb
            .run_tool("agent-orchestrator", &[], ok_payload.as_bytes())
            .expect("run valid probe");
        assert!(
            r_ok.ok
                && r_ok.stdout.contains("\"decision\":\"ExecuteToolCalls\"")
                && r_ok.stdout.contains("\"name\":\"read_file\"")
                && r_ok.stdout.contains("\"name\":\"run_cargo_test\""),
            "got: {}",
            r_ok.stdout
        );

        // 5. Warm latency across 50 invocations (< 100 us median in release)
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let w = sb
                .run_tool("agent-orchestrator", &[], ok_payload.as_bytes())
                .unwrap();
            assert!(w.ok);
            samples.push(w.instantiate_us + w.run_us);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let med = samples[samples.len() / 2];
        #[cfg(not(debug_assertions))]
        assert!(med < 100.0, "warm orchestrator median {med:.1} us >= 100 us");
        #[cfg(debug_assertions)]
        assert!(med < 1_500.0, "debug warm orchestrator median {med:.1} us >= 1500 us");
    }
}
