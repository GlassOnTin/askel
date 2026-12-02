//! `crucible-agent` — Crucible's Native In-Process Resident `125B` Engineering Agent (`V21`).
//!
//! Runs directly in-process over `forge/crucible-engine` (`DualQwen4V17Engine` on `01:00.0` + `19:00.0`,
//! leaving `0000:49:00.0` untouched at `0 MiB`) with ZERO external harness (`claude-code`, Node.js, HTTP).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use crucible_engine::engine::{GpuSlabPool, HybridQwen4V17Engine, MAX_SEQ_LEN};
use crucible_engine::prefix_cache::{CowPrefixCache, ServerEngine, ServerPools, MAX_CACHED_PREFIXES};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_serve::agent_loop::run_native_agent_task;

const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const DEFAULT_WASM_PATH: &str = "artifacts/statement-parse.wasm";

struct AgentCli {
    workspace: PathBuf,
    task: String,
    gpus: String,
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
    let mut gpus = "0,1".to_string();
    let mut max_turns = 12usize;
    let mut max_tokens = 512usize;
    let mut max_ctx = MAX_SEQ_LEN;
    let mut model_path = std::env::var("CRUCIBLE_MODEL").unwrap_or_default();
    let mut cubin_path = std::env::var("CRUCIBLE_CUBIN")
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
                gpus = args.get(i).ok_or("--gpus requires a list (e.g. 0,1)")?.clone();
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

    // Enforce GPU isolation BEFORE any `dlopen("libcuda.so.1")` / `cuInit(0)` so `0000:49:00.0`
    // remains untouched at `0 MiB` VRAM even when invoked with bare `env -u CUDA_VISIBLE_DEVICES`.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", &cli.gpus);
        }
    }

    let cubin = fs::read(&cli.cubin_path).map_err(|e| format!("read {}: {e}", cli.cubin_path))?;
    let gguf = Arc::new(GgufFile::open(Path::new(&cli.model_path))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let gpu_ids: Vec<&str> = cli.gpus.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    let use_dual = gpu_ids.len() >= 2;
    let cpu_threads = crucible_engine::moe_pool::default_moe_threads();

    let wasm_opt = if cli.wasm_path.exists() {
        Some(cli.wasm_path.as_path())
    } else {
        None
    };

    if use_dual {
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
            cpu_threads,
            DUAL_SLOTS_PER_GPU,
        )?;
        let mut engine = ServerEngine::Dual(dual);
        let mut pools = ServerPools::Dual(DualSlabPools::new());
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
        let leaked = pools.live_slabs();
        println!(
            "crucible-agent finished: solved={} turns={} wall={:.1}ms mtp={}/{} leaked_slabs={:?}",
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
        if leaked != (0, 0) {
            return Err(format!("leaked GPU slabs on exit: {leaked:?}"));
        }
        if !outcome.solved {
            return Err("agent did not achieve passing cargo test".into());
        }
    } else {
        let ctx0 = CudaContext::init_device(0, "01:00.0")?;
        let mod0 = ctx0.load_cubin(&cubin)?;
        let single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), cpu_threads, 4608)?;
        let mut engine = ServerEngine::Single(single);
        let mut pools = ServerPools::Single(GpuSlabPool::new());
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
        let leaked = pools.live_slabs();
        println!(
            "crucible-agent finished: solved={} turns={} wall={:.1}ms leaked_slabs={:?}",
            outcome.solved,
            outcome.turns.len(),
            outcome.total_wall_ms,
            leaked
        );
        if leaked != (0, 0) {
            return Err(format!("leaked GPU slabs on exit: {leaked:?}"));
        }
        if !outcome.solved {
            return Err("agent did not achieve passing cargo test".into());
        }
    }

    Ok(())
}
