use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, InstanceAllocationStrategy, PoolingAllocationConfig, Store, Trap};
use wasmtime_wasi::p2::bindings::sync::Command;
use wasmtime_wasi::p2::pipe::{MemoryInputPipe, MemoryOutputPipe};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

struct SandboxState {
    table: ResourceTable,
    wasi: WasiCtx,
}

impl WasiView for SandboxState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

fn build_engine(pooling: bool) -> wasmtime::Result<Engine> {
    let mut cfg = Config::new();
    cfg.wasm_component_model(true);
    cfg.cranelift_opt_level(wasmtime::OptLevel::Speed);
    if pooling {
        let mut pool = PoolingAllocationConfig::default();
        pool.total_component_instances(4);
        pool.total_core_instances(8);
        pool.total_memories(8);
        pool.total_tables(8);
        pool.max_memory_size(16 * 1024 * 1024);
        cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pool));
    }
    Engine::new(&cfg)
}

fn build_zero_authority_ctx(
    args: &[&str],
    stdin_bytes: &[u8],
) -> (SandboxState, MemoryOutputPipe, MemoryOutputPipe) {
    let stdout = MemoryOutputPipe::new(64 * 1024);
    let stderr = MemoryOutputPipe::new(64 * 1024);
    let mut builder = WasiCtxBuilder::new();
    // Explicitly zero ambient authority: NO preopened_dir, NO inherit_network, NO inherit_env.
    builder.args(args);
    builder.stdin(MemoryInputPipe::new(stdin_bytes.to_vec()));
    builder.stdout(stdout.clone());
    builder.stderr(stderr.clone());
    let state = SandboxState {
        table: ResourceTable::new(),
        wasi: builder.build(),
    };
    (state, stdout, stderr)
}

fn check_proc_self_maps_wx() -> Result<(usize, usize), String> {
    let maps = fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("failed to read /proc/self/maps: {e}"))?;
    let mut rwx_count = 0usize;
    let mut rx_count = 0usize;
    for line in maps.lines() {
        let perms = line.split_whitespace().nth(1).unwrap_or("");
        if perms.contains("rwx") {
            rwx_count += 1;
        } else if perms.starts_with("r-x") {
            rx_count += 1;
        }
    }
    Ok((rwx_count, rx_count))
}

fn run_once(
    engine: &Engine,
    cmd_pre: &wasmtime_wasi::p2::bindings::sync::CommandPre<SandboxState>,
    args: &[&str],
    stdin_bytes: &[u8],
) -> Result<(Result<(), ()>, String, String, f64, f64), wasmtime::Error> {
    let (state, stdout, stderr) = build_zero_authority_ctx(args, stdin_bytes);
    let mut store = Store::new(engine, state);

    let t_inst = Instant::now();
    let command = cmd_pre.instantiate(&mut store)?;
    let inst_us = t_inst.elapsed().as_secs_f64() * 1_000_000.0;

    let t_run = Instant::now();
    let res = command.wasi_cli_run().call_run(&mut store)?;
    let run_us = t_run.elapsed().as_secs_f64() * 1_000_000.0;

    drop(store);
    let out_s = String::from_utf8_lossy(&stdout.contents()).trim().to_string();
    let err_s = String::from_utf8_lossy(&stderr.contents()).trim().to_string();
    Ok((res, out_s, err_s, inst_us, run_us))
}

fn summarize_us(samples: &mut [f64]) -> (f64, f64, f64, f64) {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let max = samples[n - 1];
    let median = if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let p95 = samples[((n - 1) * 95) / 100];
    (min, median, p95, max)
}

fn run_v4_verify(wasm_path: &Path) -> Result<(), String> {
    let wasm_bytes = fs::read(wasm_path)
        .map_err(|e| format!("failed to read {}: {e}", wasm_path.display()))?;

    // Check WASIp2 Component Model magic header: \0asm + version 0x0d 0x00 + layer 0x01 0x00
    let is_component = wasm_bytes.len() >= 8
        && wasm_bytes[0..4] == [0x00, 0x61, 0x73, 0x6d]
        && wasm_bytes[4..8] == [0x0d, 0x00, 0x01, 0x00];
    if !is_component {
        return Err(format!(
            "{} is not a WASIp2 component binary (bad magic/layer header)",
            wasm_path.display()
        ));
    }

    let engine = build_engine(true).map_err(|e| format!("engine init failed: {e}"))?;

    // Step 1: AOT precompile to .cwasm
    let t_aot = Instant::now();
    let cwasm_bytes = engine
        .precompile_component(&wasm_bytes)
        .map_err(|e| format!("AOT precompile_component failed: {e}"))?;
    let aot_compile_ms = t_aot.elapsed().as_secs_f64() * 1000.0;

    let cwasm_path = PathBuf::from("/tmp/crucible-kv-stats.cwasm");
    fs::write(&cwasm_path, &cwasm_bytes)
        .map_err(|e| format!("failed to write {}: {e}", cwasm_path.display()))?;

    // Step 2: Cold AOT deserialize + pre-link + first instantiate
    let t_cold = Instant::now();
    let component = unsafe { Component::deserialize_file(&engine, &cwasm_path) }
        .map_err(|e| format!("AOT deserialize_file failed: {e}"))?;
    let mut linker: Linker<SandboxState> = Linker::new(&engine);
    wasmtime_wasi::p2::add_to_linker_sync(&mut linker)
        .map_err(|e| format!("add_to_linker_sync failed: {e}"))?;
    let inst_pre = linker
        .instantiate_pre(&component)
        .map_err(|e| format!("instantiate_pre failed: {e}"))?;
    let cmd_pre = wasmtime_wasi::p2::bindings::sync::CommandPre::new(inst_pre)
        .map_err(|e| format!("CommandPre::new failed: {e}"))?;
    let (cold_state, _, _) = build_zero_authority_ctx(&["kv-stats", "--noop"], &[]);
    let mut cold_store = Store::new(&engine, cold_state);
    let _cold_cmd = cmd_pre
        .instantiate(&mut cold_store)
        .map_err(|e| format!("cold instantiate failed: {e}"))?;
    let cold_aot_us = t_cold.elapsed().as_secs_f64() * 1_000_000.0;
    drop(cold_store);

    // Step 3: Verify W^X page table invariant while AOT component is loaded
    let (rwx_pages, rx_pages) = check_proc_self_maps_wx()?;
    if rwx_pages != 0 {
        return Err(format!(
            "W^X violation: observed {rwx_pages} rwxp mapping(s) in /proc/self/maps"
        ));
    }

    // Step 4: Real engineering data-transform test (V2 20-cycle FLR latencies)
    let flr_input = "127 126 126 133 131 130 126 128 131 126 130 130 128 133 130 126 127 126 127 130";
    let (stats_res, stats_out, stats_err, _, stats_run_us) =
        run_once(&engine, &cmd_pre, &["kv-stats"], flr_input.as_bytes())
            .map_err(|e| format!("kv-stats execution failed: {e}"))?;
    if stats_res.is_err() {
        return Err(format!("kv-stats exited non-zero: stderr='{stats_err}'"));
    }
    if !stats_out.contains("\"count\":20")
        || !stats_out.contains("\"min\":126.000")
        || !stats_out.contains("\"median\":128.000")
        || !stats_out.contains("\"max\":133.000")
    {
        return Err(format!("unexpected kv-stats output: {stats_out}"));
    }

    // Step 5: Zero ambient authority probes (filesystem & network)
    let (fs_res, fs_out, _, _, _) =
        run_once(&engine, &cmd_pre, &["kv-stats", "--probe-fs"], &[])
            .map_err(|e| format!("--probe-fs failed: {e}"))?;
    let fs_denied = fs_res.is_ok() && fs_out.contains("\"denied\":true");
    if !fs_denied {
        return Err(format!(
            "filesystem isolation FAILED: res={fs_res:?} out='{fs_out}'"
        ));
    }

    let (net_res, net_out, _, _, _) =
        run_once(&engine, &cmd_pre, &["kv-stats", "--probe-net"], &[])
            .map_err(|e| format!("--probe-net failed: {e}"))?;
    let net_denied = net_res.is_ok() && net_out.contains("\"denied\":true");
    if !net_denied {
        return Err(format!(
            "network isolation FAILED: res={net_res:?} out='{net_out}'"
        ));
    }

    // Step 6: Structured out-of-bounds Wasm memory trap capture
    let trap_err = match run_once(&engine, &cmd_pre, &["kv-stats", "--probe-trap"], &[]) {
        Ok((res, out, err, _, _)) => {
            return Err(format!(
                "expected Wasm MemoryOutOfBounds trap, got clean return res={res:?} out='{out}' err='{err}'"
            ));
        }
        Err(e) => e,
    };
    let trap_code = trap_err.downcast_ref::<Trap>().copied();
    if trap_code != Some(Trap::MemoryOutOfBounds) {
        return Err(format!(
            "expected Trap::MemoryOutOfBounds, got {trap_code:?} ({trap_err})"
        ));
    }

    // Step 7: Warm AOT instantiation + noop execution benchmark (100 fresh sandboxes)
    let mut inst_samples = Vec::with_capacity(100);
    let mut total_samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let (r, _, _, inst_us, run_us) =
            run_once(&engine, &cmd_pre, &["kv-stats", "--noop"], &[])
                .map_err(|e| format!("warm bench failed: {e}"))?;
        if r.is_err() {
            return Err("warm --noop exited with error".into());
        }
        inst_samples.push(inst_us);
        total_samples.push(inst_us + run_us);
    }
    let (inst_min, inst_med, inst_p95, inst_max) = summarize_us(&mut inst_samples);
    let (tot_min, tot_med, tot_p95, tot_max) = summarize_us(&mut total_samples);

    // Clean up temporary AOT cache file
    let _ = fs::remove_file(&cwasm_path);

    println!("=== Crucible Horizon 1 WASIp2 W^X Sandbox Verification (V4) ===");
    println!(
        "Component:       {} ({} bytes, WASIp2 component magic verified)",
        wasm_path.display(),
        wasm_bytes.len()
    );
    println!(
        "AOT precompile:  {:.2} ms -> {} bytes (.cwasm)",
        aot_compile_ms,
        cwasm_bytes.len()
    );
    println!(
        "W^X page tables: PASS (rwxp_mappings={}, r-xp_mappings={})",
        rwx_pages, rx_pages
    );
    println!("Data transform:  PASS ({:.1} µs) -> {}", stats_run_us, stats_out);
    println!("FS isolation:    PASS -> {}", fs_out);
    println!("Net isolation:   PASS -> {}", net_out);
    println!(
        "OOB trap catch:  PASS -> trap={:?} (host survived cleanly)",
        trap_code.unwrap()
    );
    println!(
        "Cold AOT load+inst: {:.1} µs ({:.3} ms)",
        cold_aot_us,
        cold_aot_us / 1000.0
    );
    println!(
        "Warm AOT instantiate (100×): min={:.1} µs, median={:.1} µs, p95={:.1} µs, max={:.1} µs (gate < 100 µs: {})",
        inst_min,
        inst_med,
        inst_p95,
        inst_max,
        if inst_med < 100.0 { "PASS" } else { "FAIL" }
    );
    println!(
        "Warm instantiate+run (100×): min={:.1} µs, median={:.1} µs, p95={:.1} µs, max={:.1} µs",
        tot_min, tot_med, tot_p95, tot_max
    );

    if inst_med >= 100.0 {
        return Err(format!(
            "warm AOT instantiation median {:.1} µs exceeded 100 µs gate",
            inst_med
        ));
    }

    // Also prove unmodified execution on default on-demand allocator (non-pooling standard config)
    let std_engine = build_engine(false).map_err(|e| format!("std engine init failed: {e}"))?;
    let std_comp = Component::new(&std_engine, &wasm_bytes)
        .map_err(|e| format!("std Component::new failed: {e}"))?;
    let mut std_linker: Linker<SandboxState> = Linker::new(&std_engine);
    wasmtime_wasi::p2::add_to_linker_sync(&mut std_linker)
        .map_err(|e| format!("std add_to_linker_sync failed: {e}"))?;
    let (std_state, std_out, _) =
        build_zero_authority_ctx(&["kv-stats"], b"10 20 30");
    let mut std_store = Store::new(&std_engine, std_state);
    let std_cmd = Command::instantiate(&mut std_store, &std_comp, &std_linker)
        .map_err(|e| format!("std Command::instantiate failed: {e}"))?;
    let std_res = std_cmd
        .wasi_cli_run()
        .call_run(&mut std_store)
        .map_err(|e| format!("std call_run failed: {e}"))?;
    drop(std_store);
    let std_out_s = String::from_utf8_lossy(&std_out.contents()).trim().to_string();
    if std_res.is_err() || !std_out_s.contains("\"median\":20.000") {
        return Err(format!("standard non-pooling run mismatch: {std_out_s}"));
    }
    println!("Std runtime run: PASS -> {}", std_out_s);
    println!("STATUS: ALL V4 GATES PASSED");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let wasm_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/kv-stats.wasm"));

    if let Err(err) = run_v4_verify(&wasm_path) {
        eprintln!("V4 FAIL: {err}");
        process::exit(1);
    }
}
