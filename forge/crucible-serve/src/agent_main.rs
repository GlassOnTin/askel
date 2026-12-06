//! `crucible-agent` — Crucible's Native In-Process Resident `125B` Engineering Agent (`V21`).
//!
//! Runs directly in-process over `forge/crucible-engine` (`DualQwen4V17Engine` on `01:00.0` + `19:00.0`,
//! leaving `0000:49:00.0` untouched at `0 MiB`) with ZERO external harness (`claude-code`, Node.js, HTTP).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools};
use crucible_engine::engine::{GpuSlabPool, HybridQwen4V17Engine, MAX_SEQ_LEN};
use crucible_engine::prefix_cache::{CowPrefixCache, ServerEngine, ServerPools, MAX_CACHED_PREFIXES};
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_serve::agent_loop::run_native_agent_task;
use crucible_serve::cli_ux::{detect_and_pin_gpu_topology, GpuTopology};

const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const DEFAULT_WASM_PATH: &str = "artifacts/statement-parse.wasm";

struct AgentCli {
    workspace: PathBuf,
    task: String,
    gpus: Option<String>,
    max_turns: usize,
    max_tokens: usize,
    max_ctx: usize,
    model_path: String,
    cubin_path: String,
    wasm_path: PathBuf,
}

fn parse_cli() -> Result<AgentCli, String> {
    let mut workspace: Option<PathBuf> = None;
    let mut task: Option<String> = None;
    let mut gpus: Option<String> = None;
    let mut max_turns = 12usize;
    let mut max_tokens = 512usize;
    let mut max_ctx = MAX_SEQ_LEN;
    let mut model_path = crucible_serve::askel_env("MODEL").unwrap_or_default();
    let mut cubin_path = crucible_serve::askel_env("CUBIN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_CUBIN_PATH.to_string());
    let mut wasm_path = PathBuf::from(DEFAULT_WASM_PATH);

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--workspace" => {
                i += 1;
                workspace = Some(PathBuf::from(args.get(i).ok_or("--workspace requires a dir")?));
            }
            "--task" => {
                i += 1;
                task = Some(args.get(i).ok_or("--task requires a prompt")?.clone());
            }
            "--gpus" => {
                i += 1;
                gpus = Some(args.get(i).ok_or("--gpus requires a list (e.g. 0,1 or 0,1,2)")?.clone());
            }
            "--max-turns" => {
                i += 1;
                max_turns = args
                    .get(i)
                    .ok_or("--max-turns requires an int")?
                    .parse()
                    .map_err(|e| format!("invalid --max-turns: {e}"))?;
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("--max-tokens requires an int")?
                    .parse()
                    .map_err(|e| format!("invalid --max-tokens: {e}"))?;
            }
            "--max-ctx" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or("--max-ctx requires an int")?
                    .parse()
                    .map_err(|e| format!("invalid --max-ctx: {e}"))?;
                max_ctx = n.clamp(512, MAX_SEQ_LEN);
            }
            "--model" => {
                i += 1;
                model_path = args.get(i).ok_or("--model requires a path")?.clone();
            }
            "--cubin" => {
                i += 1;
                cubin_path = args.get(i).ok_or("--cubin requires a path")?.clone();
            }
            "--wasm" => {
                i += 1;
                wasm_path = PathBuf::from(args.get(i).ok_or("--wasm requires a path")?);
            }
            "-h" | "--help" => {
                println!(
                    "crucible-agent — Native in-process resident 125B Qwen3.8-Flash-Next coding agent\n\n\
                     USAGE:\n  crucible-agent --workspace <DIR> --task <PROMPT> [--gpus 0,1] [--max-turns 8] [--max-tokens 512] [--max-ctx 262144] [--model <GGUF>] [--cubin target/qwen4_sm120.cubin]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    if model_path.trim().is_empty() {
        return Err(
            "missing GGUF model path: pass --model <GGUF> or set CRUCIBLE_MODEL=<GGUF>".into(),
        );
    }
    Ok(AgentCli {
        workspace: workspace.ok_or("missing required --workspace <DIR>")?,
        task: task.ok_or("missing required --task <PROMPT>")?,
        gpus,
        max_turns,
        max_tokens,
        max_ctx,
        model_path,
        cubin_path,
        wasm_path,
    })
}

fn main() -> Result<(), String> {
    let cli = parse_cli()?;

    // Enforce GPU topology BEFORE any `dlopen("libcuda.so.1")` / `cuInit(0)`:
    // auto-detects 3×GPU (0,1,2) when /dev/nvidia2 is online, falls back to 2×GPU (0,1) otherwise.
    let topo = detect_and_pin_gpu_topology(cli.gpus.as_deref());

    let cubin = fs::read(&cli.cubin_path).map_err(|e| format!("read {}: {e}", cli.cubin_path))?;
    let gguf = Arc::new(GgufFile::open(Path::new(&cli.model_path))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cpu_threads = crucible_engine::moe_pool::default_moe_threads();

    let wasm_opt = if cli.wasm_path.exists() {
        Some(cli.wasm_path.as_path())
    } else {
        None
    };

    let (ctx0, ctx1_opt, ctx2_opt) = match topo {
        GpuTopology::Tri { .. } => (
            CudaContext::init_device_allow_all(0, "")?,
            Some(CudaContext::init_device_allow_all(1, "")?),
            Some(CudaContext::init_device_allow_all(2, "")?),
        ),
        GpuTopology::Dual { .. } => (
            CudaContext::init_device(0, "01:00.0")?,
            Some(CudaContext::init_device(1, "19:00.0")?),
            None,
        ),
        GpuTopology::Single { .. } => (CudaContext::init_device(0, "01:00.0")?, None, None),
    };
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1_opt = match ctx1_opt.as_ref() {
        Some(c1) => Some(c1.load_cubin(&cubin)?),
        None => None,
    };
    let mod2_opt = match ctx2_opt.as_ref() {
        Some(c2) => Some(c2.load_cubin(&cubin)?),
        None => None,
    };
    let (mut engine, mut pools) = match (
        ctx1_opt.as_ref(),
        mod1_opt.as_ref(),
        ctx2_opt.as_ref(),
        mod2_opt.as_ref(),
    ) {
        (Some(c1), Some(m1), Some(c2), Some(m2)) => {
            let tri = TriQwen4Engine::load(
                &ctx0,
                &mod0,
                c1,
                m1,
                c2,
                m2,
                Arc::clone(&gguf),
                cpu_threads,
                0,
            )?;
            (ServerEngine::Tri(tri), ServerPools::Tri(TriSlabPools::new()))
        }
        (Some(c1), Some(m1), None, None) => {
            let mut dual = DualQwen4V17Engine::load(
                &ctx0,
                &mod0,
                c1,
                m1,
                Arc::clone(&gguf),
                cpu_threads,
                0,
            )?;
            let _ = dual.prewarm_hot_cache()?;
            (
                ServerEngine::Dual(dual),
                ServerPools::Dual(DualSlabPools::new()),
            )
        }
        _ => {
            let mut single =
                HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), cpu_threads, 0)?;
            let _ = single.prewarm_hot_cache()?;
            (
                ServerEngine::Single(single),
                ServerPools::Single(GpuSlabPool::new()),
            )
        }
    };

    let mut prefix_cache = CowPrefixCache::new(MAX_CACHED_PREFIXES);
    let outcome = run_native_agent_task(
        &mut engine,
        &mut pools,
        &mut prefix_cache,
        &tok,
        &cli.workspace,
        &cli.task,
        wasm_opt,
        cli.max_turns,
        cli.max_tokens,
        cli.max_ctx,
    )?;

    prefix_cache.clear(&mut pools);
    let leaked = pools.live_slabs_all();
    println!(
        "crucible-agent finished ({}): solved={} turns={} wall={:.1}ms mtp={}/{} leaked_slabs={:?}",
        topo.label(),
        outcome.solved,
        outcome.turns.len(),
        outcome.total_wall_ms,
        outcome.total_mtp_accepted,
        outcome.total_mtp_drafts,
        leaked
    );
    if !outcome.final_assistant_text.is_empty() {
        println!("{}", outcome.final_assistant_text);
    }
    if leaked.iter().any(|&n| n != 0) {
        return Err(format!("leaked GPU slabs on exit: {leaked:?}"));
    }
    if !outcome.solved {
        return Err("agent did not achieve passing cargo test".into());
    }

    Ok(())
}
