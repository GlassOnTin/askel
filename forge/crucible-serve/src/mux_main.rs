//! `crucible-mux` — Resident Multi-Project Context Switcher CLI (`V24` Deliverable 1B).
//!
//! Keeps one resident Dual-RTX-5090 `125B` `Qwen3.8-Flash-Next` process (`0000:01:00.0` +
//! `0000:19:00.0`; `0000:49:00.0` strictly untouched at `0 MiB`) while switching across `N`
//! isolated project workspaces with automatic DDR5 parking (`0` GPU slabs when parked),
//! `O(1)` CoW sub-branching (`ws@branch`), cross-process NVMe snapshots, unprivileged `bwrap`
//! verification, and `W^X` `WASIp2` turn orchestration (`artifacts/agent-orchestrator.wasm`).

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use crucible_engine::moe_pool::default_moe_threads;
use crucible_engine::prefix_cache::{CowPrefixCache, ServerEngine, ServerPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::agent_loop::run_native_agent_task;
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};

const DEFAULT_MODEL_125B: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";

fn print_help() {
    println!(
        "crucible-mux (V24) — Resident Multi-Project Context Switcher\n\
         \n\
         Usage:\n\
           crucible-mux [OPTIONS] [COMMAND ...]\n\
         \n\
         Options:\n\
           --model <PATH>        GGUF model path (default: {DEFAULT_MODEL_125B})\n\
           --cubin <PATH>        Compiled sm_120 cubin (default: {DEFAULT_CUBIN_PATH})\n\
           --state-dir <DIR>     Directory for Canonical Replay Ledgers (default: /tmp/crucible-mux-state)\n\
           --wasm <PATH>         WASIp2 turn orchestrator (default: artifacts/agent-orchestrator.wasm)\n\
           --script <FILE>       Execute newline-separated mux commands from FILE then exit\n\
           -h, --help            Print this help text and exit\n\
         \n\
         Interactive / Scripted Subcommands:\n\
           open <name> <workspace_dir> [--taint clean|untrusted|financial] [--context <text>]\n\
           switch <name>                     Park outgoing workspace to DDR5 (0 GPU slabs) & wake <name>\n\
           fork <parent> <branch_label>      O(1) CoW sub-branch <parent>@<branch_label>\n\
           drop <name>                       Release workspace GPU/DDR5 state cleanly\n\
           list                              List all workspaces, active GPU vs parked DDR5, tokens, taint\n\
           save <name> <snap_dir>            Persist workspace + Canonical Replay Ledger to NVMe\n\
           wake <name> <ws_dir> <snap_dir>   Cold-wake workspace from NVMe (verifies SHA-256 + ledger)\n\
           ask <prompt...>                   Run a greedy K=1 turn on the active workspace\n\
           run-task <prompt...>              Run contained bwrap + WASIp2 coding agent on active workspace\n\
           quit                              Close all workspaces cleanly (0 leaked slabs) and exit"
    );
}

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn build_workspace_context_summary(ws_dir: &Path, extra: &str) -> String {
    let mut out = format!("Workspace root: {}\n", ws_dir.display());
    if !extra.is_empty() {
        out.push_str(extra);
        out.push('\n');
    }
    if let Ok(rd) = fs::read_dir(ws_dir) {
        let mut names: Vec<String> = rd
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        out.push_str("Top-level entries: ");
        out.push_str(&names.join(", "));
        out.push('\n');
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dispatch_line<'c0, 'c1>(
    line: &str,
    mgr: &mut WorkspaceManager,
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    _orch: &WasmTurnOrchestrator,
    model_sha: [u8; 32],
) -> Result<bool, String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.is_empty() || parts[0].starts_with('#') {
        return Ok(true);
    }
    match parts[0] {
        "quit" | "exit" => return Ok(false),
        "help" => {
            print_help();
        }
        "list" => {
            for r in mgr.list_workspaces() {
                println!(
                    "  {:24} | {:28} | {:6} tok | {:17} | {:6.1} MiB DDR5 | {}",
                    r.name,
                    r.location,
                    r.committed_tokens,
                    r.taint,
                    r.ddr5_mib,
                    r.workspace_root.display()
                );
            }
        }
        "open" => {
            if parts.len() < 3 {
                return Err("usage: open <name> <workspace_dir> [--taint clean|untrusted|financial] [--context <text>]".into());
            }
            let name = parts[1];
            let ws_dir = PathBuf::from(parts[2]);
            let mut taint = WorkspaceTaint::Clean;
            let mut extra = String::new();
            let mut i = 3;
            while i < parts.len() {
                match parts[i] {
                    "--taint" if i + 1 < parts.len() => {
                        taint = WorkspaceTaint::from_str(parts[i + 1])?;
                        i += 2;
                    }
                    "--context" => {
                        extra = parts[i + 1..].join(" ");
                        break;
                    }
                    _ => i += 1,
                }
            }
            let ctx_text = build_workspace_context_summary(&ws_dir, &extra);
            let (toks, ms) = mgr.open_workspace(
                name,
                ws_dir,
                default_immutable_rel_paths(),
                taint,
                &ctx_text,
                engine,
                pools,
                tok,
            )?;
            println!(
                "OPEN {name}: prefilled {toks} tok in {ms:.1} ms (live_slabs={:?})",
                pools.live_slabs()
            );
        }
        "switch" => {
            if parts.len() < 2 {
                return Err("usage: switch <name>".into());
            }
            let m = mgr.switch_workspace(parts[1], engine, pools)?;
            println!(
                "SWITCH {:?} -> {}: park={:.1} ms wake={:.1} ms total={:.1} ms released={:?} live_slabs={:?}",
                m.outgoing,
                m.target,
                m.park_ms,
                m.wake_ms,
                m.total_ms,
                m.outgoing_slabs_released,
                m.active_slabs_after
            );
        }
        "fork" => {
            if parts.len() < 3 {
                return Err("usage: fork <parent> <branch_label>".into());
            }
            let m = mgr.fork_sub_branch(parts[1], parts[2], engine, pools)?;
            println!(
                "FORK {} -> {}: cow_fork={:.1} us parent_park={:.1} ms live_slabs={:?}",
                m.parent, m.child, m.cow_fork_us, m.parent_park_ms, m.active_slabs_after
            );
        }
        "drop" => {
            if parts.len() < 2 {
                return Err("usage: drop <name>".into());
            }
            mgr.drop_workspace(parts[1], engine, pools)?;
            println!("DROP {}: live_slabs={:?}", parts[1], pools.live_slabs());
        }
        "save" => {
            if parts.len() < 3 {
                return Err("usage: save <name> <snap_dir>".into());
            }
            let (meta, _) =
                mgr.save_workspace_to_nvme(parts[1], Path::new(parts[2]), model_sha, engine, pools)?;
            println!(
                "SAVE {} -> {}: {:.2} MiB written (live_slabs={:?})",
                parts[1],
                parts[2],
                (meta.bytes_written as f64) / (1024.0 * 1024.0),
                pools.live_slabs()
            );
        }
        "wake" => {
            if parts.len() < 4 {
                return Err("usage: wake <name> <ws_dir> <snap_dir>".into());
            }
            match mgr.wake_workspace_from_nvme(
                parts[1],
                PathBuf::from(parts[2]),
                Path::new(parts[3]),
                default_immutable_rel_paths(),
                WorkspaceTaint::Clean,
                model_sha,
                engine,
                pools,
            ) {
                Ok((toks, ms)) => println!(
                    "WAKE {} from {}: {toks} tok restored in {ms:.1} ms (live_slabs={:?})",
                    parts[1],
                    parts[3],
                    pools.live_slabs()
                ),
                Err(e) => {
                    eprintln!("Snapshot verify failed ({e}); rebuilding from Canonical Replay Ledger...");
                    let (toks, ms) = mgr.rebuild_from_ledger(
                        parts[1],
                        PathBuf::from(parts[2]),
                        Path::new(parts[3]),
                        default_immutable_rel_paths(),
                        WorkspaceTaint::Clean,
                        engine,
                        pools,
                        tok,
                    )?;
                    println!(
                        "REBUILT {} from ledger: {toks} tok in {ms:.1} ms",
                        parts[1]
                    );
                }
            }
        }
        "ask" => {
            if parts.len() < 2 {
                return Err("usage: ask <prompt...>".into());
            }
            let q = parts[1..].join(" ");
            let _ = mgr.append_turn_text("user", &q, engine, pools, tok)?;
            let hdr = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
            let br = mgr.active_branch_mut()?;
            let (st, _) = engine.prefill_tokens_batched(&hdr, true, false, pools, br)?;
            let mut out = vec![st.next_token];
            let mut cur = st.next_token;
            for _ in 1..128 {
                if cur == 151645 || cur == 151643 {
                    break;
                }
                let s = engine.forward_token(cur, true, pools, br)?;
                cur = s.next_token;
                if cur == 151645 || cur == 151643 {
                    break;
                }
                out.push(cur);
            }
            let ans = tok.decode(&out);
            println!("{ans}");
        }
        "run-task" => {
            if parts.len() < 2 {
                return Err("usage: run-task <prompt...>".into());
            }
            let active = mgr
                .active_name()
                .ok_or_else(|| "no active workspace; run `open` first".to_string())?
                .to_string();
            mgr.require_clean_for_tier3_or_4(&active)?;
            let ws_root = mgr.get(&active).unwrap().workspace_root.clone();
            let prompt = parts[1..].join(" ");
            let mut prefix_cache = CowPrefixCache::new(4);
            let oc = run_native_agent_task(
                engine,
                pools,
                &mut prefix_cache,
                tok,
                &ws_root,
                &prompt,
                None,
                12,
                512,
                32_768,
            )?;
            prefix_cache.clear(pools);
            println!(
                "TASK on {active}: solved={} turns={} edited={:?} wall={:.1}s",
                oc.solved,
                oc.turns.len(),
                oc.edited_files,
                oc.total_wall_ms / 1000.0
            );
        }
        other => return Err(format!("unknown command '{other}' (run `help`)")),
    }
    Ok(true)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path = PathBuf::from(DEFAULT_MODEL_125B);
    let mut cubin_path = PathBuf::from(DEFAULT_CUBIN_PATH);
    let mut state_dir = PathBuf::from("/tmp/crucible-mux-state");
    let mut wasm_path = WasmTurnOrchestrator::default_wasm_path();
    let mut script_path: Option<PathBuf> = None;
    let mut inline_cmd: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--model" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cubin" if i + 1 < args.len() => {
                cubin_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--state-dir" if i + 1 < args.len() => {
                state_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--wasm" if i + 1 < args.len() => {
                wasm_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--script" if i + 1 < args.len() => {
                script_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                inline_cmd.push(other.to_string());
                i += 1;
            }
        }
    }

    // Keep 0000:49:00.0 strictly untouched BEFORE loading libcuda.so.1!
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
    }

    let orch = WasmTurnOrchestrator::load(&wasm_path)?;
    let model_sha = sha256_file_head4m(&model_path)?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
    let gguf = Arc::new(GgufFile::open(&model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let ctx0 = CudaContext::init_device(0, "01:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let ctx1 = CudaContext::init_device(1, "19:00.0")?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let dual = DualQwen4V17Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        Arc::clone(&gguf),
        default_moe_threads(),
        DUAL_SLOTS_PER_GPU,
    )?;
    let mut engine = ServerEngine::Dual(dual);
    let mut pools = ServerPools::Dual(DualSlabPools::new());
    let mut mgr = WorkspaceManager::new(state_dir)?;

    if let Some(sp) = script_path {
        let raw = fs::read_to_string(&sp).map_err(|e| format!("read {}: {e}", sp.display()))?;
        for line in raw.lines() {
            if !dispatch_line(line, &mut mgr, &mut engine, &mut pools, &tok, &orch, model_sha)? {
                break;
            }
        }
    } else if !inline_cmd.is_empty() {
        let line = inline_cmd.join(" ");
        let _ = dispatch_line(&line, &mut mgr, &mut engine, &mut pools, &tok, &orch, model_sha)?;
    } else {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        loop {
            print!("crucible-mux> ");
            let _ = stdout.flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            match dispatch_line(&line, &mut mgr, &mut engine, &mut pools, &tok, &orch, model_sha) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => eprintln!("error: {e}"),
            }
        }
    }

    mgr.close_all(&engine, &mut pools);
    Ok(())
}
