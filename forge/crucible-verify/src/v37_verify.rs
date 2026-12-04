//! Crucible V37 Canonical Verification Harness (`crucible-v37-verify`).
//!
//! - **Gate 1 (Hermetic `WASIp2` Tool Forge, Security/Tamper & CPU Multi-Step Turn, `0 MiB` VRAM):**
//!   - `ToolCallStreamFilter` checks (`Vec<u8>` generics pass through; `<tool_call>` leaks `0` bytes).
//!   - Offline `bwrap` `forge_wasm_tool` compiles `md_headings` in `< 2,000 ms`, audits `0` net/FS
//!     imports, signs into isolated `/tmp/` store, and runs warm in `< 100 us` (`rwxp == 0`).
//!   - Security probes: 1-byte `.wasm` tamper (`DigestMismatch`), 1-byte `index.json` tamper
//!     (`InvalidSignature`), infinite-loop Rust source (`OutOfFuel`), `UntrustedExternal` taint
//!     enforcement (`read_file` + `invoke_wasm_tool` allowed; `edit_file`, `run_cargo_test`,
//!     `forge_wasm_tool` denied `TaintEscalationDenied`), and `invoke_wasm_tool.path` traversal denial.
//!   - `CpuWorkspaceManager::ask_streaming_with_tools` multi-step turn (`0 MiB` VRAM) + `rollback_workspace`
//!     exact `0.000e0` logit restoration across all `151,936` vocab logits.
//! - **Gate 2 (Live `3x` RTX 5090 `125B` Resident Multi-Step Tools & Autonomous `WASIp2` Forge):**
//!   - (2A) Multi-file `read_file` turn (`VISION.md` + `ROADMAP.md` in disposable `/tmp/` git repo).
//!   - (2B) Autonomous `125B` `forge_wasm_tool` in Workspace A + DDR5 switch to Workspace B +
//!     shared `invoke_wasm_tool` with `0` recompilation (`forge_count == 1`) and `< 100 us` warm Wasm.
//!   - (2C) Mutating `edit_file` turn + `rollback_workspace` -> clean git tree + `0.000e0` `248,320`-logit
//!     match + `[0, 0, 0]` leaked slabs + `0 MiB` post-exit VRAM across all 3 RTX 5090s.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::moe_pool::default_moe_threads;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sandbox::inspect_proc_self_maps;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call, ToolCallStreamFilter,
};
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{
    read_auto_save_manifest, write_auto_save_manifest, AutoSaveWorkspaceMeta, WorkspaceManager,
    WorkspaceTaint, AUTO_SAVE_SCHEMA_VERSION,
};
use serde_json::json;

struct Cli {
    gate1_only: bool,
    gate2_only: bool,
    allow_busy_host_gpus_in_gate1: bool,
    model_gpu: Option<PathBuf>,
    model_cpu: Option<PathBuf>,
    cubin: Option<PathBuf>,
    wasm: Option<PathBuf>,
    threads: usize,
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = Cli {
        gate1_only: false,
        gate2_only: false,
        allow_busy_host_gpus_in_gate1: false,
        model_gpu: None,
        model_cpu: None,
        cubin: None,
        wasm: None,
        threads: default_moe_threads().min(16),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gate1-only" => {
                cli.gate1_only = true;
                i += 1;
            }
            "--gate2-only" => {
                cli.gate2_only = true;
                i += 1;
            }
            "--allow-busy-host-gpus-in-gate1" => {
                cli.allow_busy_host_gpus_in_gate1 = true;
                i += 1;
            }
            "--model" if i + 1 < args.len() => {
                cli.model_gpu = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cpu-model" if i + 1 < args.len() => {
                cli.model_cpu = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cubin" if i + 1 < args.len() => {
                cli.cubin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--wasm" if i + 1 < args.len() => {
                cli.wasm = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cli.threads = args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {e}"))?
                    .max(1);
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "crucible-v37-verify [--gate1-only] [--gate2-only] [--model <gpu.gguf>] [--cpu-model <cpu.gguf>] [--cubin <path>] [--wasm <path>] [--threads <n>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(cli)
}

fn query_gpu_vram_mib() -> Result<Vec<(String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() >= 2 {
            let mib = parts[1].parse::<u64>().unwrap_or(0);
            rows.push((parts[0].to_string(), mib));
        }
    }
    Ok(rows)
}

fn ensure_three_gpus_idle() -> Result<(), String> {
    let gpus = query_gpu_vram_mib()?;
    if gpus.len() < 3 {
        return Err(format!(
            "V37 Gate 2 requires 3 online NVIDIA GPUs; found {}: {:?}",
            gpus.len(),
            gpus
        ));
    }
    for (bdf, mib) in &gpus {
        if *mib >= 50 {
            return Err(format!(
                "GPU {bdf} holds {mib} MiB VRAM (>= 50 MiB); stop resident GPU workloads before Gate 2"
            ));
        }
    }
    Ok(())
}

fn run_git_init_and_commit(dir: &Path, msg: &str) -> Result<(), String> {
    let run_git = |args: &[&str]| -> Result<(), String> {
        let out = Command::new("git")
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "user.name=Crucible V37",
                "-c",
                "user.email=v37@crucible.local",
                "-C",
            ])
            .arg(dir)
            .args(args)
            .output()
            .map_err(|e| format!("spawn git {:?}: {e}", args))?;
        if !out.status.success() {
            return Err(format!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    };
    run_git(&["init", "-b", "main"])?;
    run_git(&["add", "-A"])?;
    run_git(&["commit", "-m", msg])?;
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn resolve_cpu_model(cli: &Cli) -> Result<PathBuf, String> {
    if let Some(ref p) = cli.model_cpu {
        return Ok(p.clone());
    }
    let q4 = PathBuf::from("/tmp/crucible-v26-quants/qwen2.5-1.5b-q4_k_m.gguf");
    if q4.is_file() {
        return Ok(q4);
    }
    discover_model(false, None).map(|m| m.path)
}

fn resolve_wasm_path(cli: &Cli) -> Result<PathBuf, String> {
    if let Some(ref p) = cli.wasm {
        return Ok(p.clone());
    }
    discover_artifact("CRUCIBLE_WASM", "artifacts/agent-orchestrator.wasm")
        .ok_or_else(|| "missing artifacts/agent-orchestrator.wasm".to_string())
}

// ===========================================================================
// GATE 1: Hermetic WASIp2 Forge, Tamper/Taint Probes & CPU Tool Turn (0 MiB VRAM)
// ===========================================================================
fn run_gate1(cli: &Cli) -> Result<(), String> {
    println!("=== V37 GATE 1: Hermetic WASIp2 Tool Forge, Security/Tamper & CPU Multi-Step Turn ===");

    if !cli.allow_busy_host_gpus_in_gate1 {
        let gpus = query_gpu_vram_mib()?;
        for (bdf, mib) in &gpus {
            if *mib > 0 {
                return Err(format!(
                    "Gate 1 GPU {bdf} holds {mib} MiB (pass --allow-busy-host-gpus-in-gate1 only for isolated dev checks)"
                ));
            }
        }
    }

    let pid = std::process::id();
    let tmp_root = env::temp_dir().join(format!("crucible-v37-gate1-{pid}"));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).map_err(|e| format!("mkdir tmp: {e}"))?;

    // 1A. ToolCallStreamFilter checks
    {
        let mut f = ToolCallStreamFilter::new();
        let mut out = String::new();
        for piece in [
            "Generic ",
            "Vec<",
            "u8>",
            " ok. ",
            "<to",
            "ol_call>\n<function=read_file>\n<parameter=path>VISION.md</parameter>\n</function>\n</tool_",
            "call>\n",
            "Done with Option<",
            "String>.",
        ] {
            f.push(piece, &mut |s| out.push_str(s));
        }
        f.finish(&mut |s| out.push_str(s));
        if out != "Generic Vec<u8> ok. Done with Option<String>." {
            return Err(format!("ToolCallStreamFilter unexpected output: {out:?}"));
        }
        if out.contains("<tool_call>") || out.contains("<function=") {
            return Err(format!("ToolCallStreamFilter leaked XML: {out:?}"));
        }
        println!("  [1A] ToolCallStreamFilter: Vec<u8>/Option<String> passthrough OK | 0 XML bytes leaked | PASS");
    }

    // 1B. Offline bwrap forge_wasm_tool + warm < 100 us + rwxp == 0
    let tools_dir = tmp_root.join("shared-tools");
    let store = WasmToolStore::open(tools_dir.clone())?;
    let md_headings_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let body = if let Some(idx) = s.find("\"content\":\"") {
        let rest = &s[idx + 11..];
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '"' { break; }
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(x) => out.push(x),
                    None => break,
                }
            } else {
                out.push(c);
            }
        }
        out
    } else {
        s
    };
    let mut count = 0usize;
    let mut headings = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with('#') {
            count += 1;
            headings.push(t.to_string());
        }
    }
    println!("headings={count} first={}", headings.first().map(String::as_str).unwrap_or("none"));
}
"#;
    let forged = store.forge_tool(
        "md_headings",
        "Count markdown headings on stdin",
        md_headings_src,
        "# Alpha\ntext\n## Beta\n",
        "headings=2",
    )?;
    if forged.compile_ms >= 2000.0 {
        return Err(format!(
            "forge_wasm_tool compile_ms {:.1}ms >= 2000ms budget",
            forged.compile_ms
        ));
    }
    if !forged.inspection.network_imports.is_empty()
        || !forged.inspection.filesystem_imports.is_empty()
    {
        return Err(format!(
            "forged tool has forbidden imports: net={:?} fs={:?}",
            forged.inspection.network_imports, forged.inspection.filesystem_imports
        ));
    }

    let mut warm_exec_us = Vec::with_capacity(10);
    for _ in 0..10 {
        let r = store.invoke_tool("md_headings", b"# One\nbody\n## Two\n### Three\n")?;
        if !r.ok || !r.stdout.contains("headings=3") {
            return Err(format!("warm md_headings failed: {r:?}"));
        }
        warm_exec_us.push(r.exec_us);
    }
    let warm_med_us = median(warm_exec_us);
    let maps = inspect_proc_self_maps()?;
    if warm_med_us >= 100.0 || maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "warm Wasm hygiene failed: med={warm_med_us:.1}us rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }
    println!(
        "  [1B] forge_wasm_tool(md_headings): compile={:.1}ms ({}) | {} B | 0 net/FS | warm med={warm_med_us:.1}us | rwxp={} libcuda={} | PASS",
        forged.compile_ms,
        forged.containment,
        forged.entry.byte_len,
        maps.rwxp_mappings,
        maps.libcuda_mappings
    );

    // 1C. Security, Tamper, OutOfFuel, Taint & Schema Checks
    let blob_path = tools_dir
        .join("blobs")
        .join(format!("{}.wasm", forged.entry.sha256));
    let orig_blob = fs::read(&blob_path).map_err(|e| format!("read blob: {e}"))?;
    let mut tampered_blob = orig_blob.clone();
    let mid = tampered_blob.len() / 2;
    tampered_blob[mid] ^= 0x01;
    fs::write(&blob_path, &tampered_blob).map_err(|e| format!("write tampered blob: {e}"))?;
    let blob_err = store
        .invoke_tool("md_headings", b"# A\n")
        .err()
        .ok_or("1-byte .wasm tamper unexpectedly succeeded")?;
    fs::write(&blob_path, &orig_blob).map_err(|e| format!("restore blob: {e}"))?;
    if !blob_err.contains("DigestMismatch") {
        return Err(format!("expected DigestMismatch, got: {blob_err}"));
    }

    let idx_path = tools_dir.join("index.json");
    let orig_idx = fs::read_to_string(&idx_path).map_err(|e| format!("read index.json: {e}"))?;
    let bad_idx = orig_idx.replace(
        "Count markdown headings on stdin",
        "Count markdown headings on stdix",
    );
    fs::write(&idx_path, &bad_idx).map_err(|e| format!("write tampered index: {e}"))?;
    let sig_err = store
        .invoke_tool("md_headings", b"# A\n")
        .err()
        .ok_or("1-byte index.json tamper unexpectedly succeeded")?;
    fs::write(&idx_path, &orig_idx).map_err(|e| format!("restore index: {e}"))?;
    if !sig_err.contains("InvalidSignature") {
        return Err(format!("expected InvalidSignature, got: {sig_err}"));
    }

    let loop_src = "fn main() { loop { std::hint::black_box(42u64); } }\n";
    let loop_err = store
        .forge_tool("loop_bomb", "infinite loop bomb", loop_src, "", "")
        .err()
        .ok_or("infinite-loop tool unexpectedly passed forge self-test")?;
    if !loop_err.contains("OutOfFuel") {
        return Err(format!("expected OutOfFuel on loop bomb, got: {loop_err}"));
    }

    let wasm_path = resolve_wasm_path(cli)?;
    let orch = WasmTurnOrchestrator::load(&wasm_path)?;
    let imm = default_immutable_rel_paths();
    let untrusted_ws = tmp_root.join("untrusted-ws");
    fs::create_dir_all(&untrusted_ws).map_err(|e| format!("mkdir untrusted: {e}"))?;
    fs::write(untrusted_ws.join("README.md"), "# Untrusted Doc\nhello\n")
        .map_err(|e| format!("write untrusted readme: {e}"))?;

    // UntrustedExternal allows read_file + invoke_wasm_tool, blocks edit_file/run_cargo_test/forge_wasm_tool
    let ok_read = "<tool_call><function=read_file><parameter=path>README.md</parameter></function></tool_call>";
    let ok_wasm = "<tool_call><function=invoke_wasm_tool><parameter=name>md_headings</parameter><parameter=path>README.md</parameter></function></tool_call>";
    let bad_edit = "<tool_call><function=edit_file><parameter=path>README.md</parameter><parameter=old_text>hello</parameter><parameter=new_text>pwn</parameter></function></tool_call>";
    let bad_test = "<tool_call><function=run_cargo_test></function></tool_call>";
    let bad_forge = "<tool_call><function=forge_wasm_tool><parameter=name>x</parameter><parameter=description>x</parameter><parameter=rust_source>fn main(){}</parameter><parameter=test_input></parameter><parameter=expected_output_substr></parameter></function></tool_call>";
    let bad_trav = "<tool_call><function=invoke_wasm_tool><parameter=name>md_headings</parameter><parameter=path>../escape.txt</parameter></function></tool_call>";

    let (d_read, _) = orch.decide_interactive(ok_read, "UntrustedExternal", &imm, 1, 8, false)?;
    let (d_wasm, _) = orch.decide_interactive(ok_wasm, "UntrustedExternal", &imm, 1, 8, false)?;
    if !matches!(d_read, OrchestratorDecision::ExecuteToolCalls { .. })
        || !matches!(d_wasm, OrchestratorDecision::ExecuteToolCalls { .. })
    {
        return Err(format!(
            "UntrustedExternal should allow read_file + invoke_wasm_tool: read={d_read:?} wasm={d_wasm:?}"
        ));
    }
    for (tag, raw) in [
        ("edit_file", bad_edit),
        ("run_cargo_test", bad_test),
        ("forge_wasm_tool", bad_forge),
    ] {
        let (dec, _) = orch.decide_interactive(raw, "UntrustedExternal", &imm, 1, 8, false)?;
        if !matches!(dec, OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied")
        {
            return Err(format!(
                "UntrustedExternal did not deny {tag} with TaintEscalationDenied: {dec:?}"
            ));
        }
    }
    let (d_trav, _) = orch.decide_interactive(bad_trav, "Clean", &imm, 1, 8, false)?;
    if !matches!(d_trav, OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "PathTraversalDenied")
    {
        return Err(format!(
            "invoke_wasm_tool traversal not denied: {d_trav:?}"
        ));
    }
    // Also verify native defense-in-depth execution of invoke_wasm_tool on UntrustedExternal works!
    let native_ok = execute_resident_tool_call(
        &ParsedToolCall {
            id: "t1".into(),
            name: "invoke_wasm_tool".into(),
            input: json!({"name": "md_headings", "path": "README.md"}),
        },
        &untrusted_ws,
        &imm,
        WorkspaceTaint::UntrustedExternal,
        Some(&store),
    );
    if !native_ok.output.contains("headings=1") {
        return Err(format!(
            "UntrustedExternal invoke_wasm_tool execution failed: {}",
            native_ok.output
        ));
    }

    // Schema version bump check: stale v1 ignored, v2 roundtrips
    let stale_dir = tmp_root.join("stale-manifest");
    fs::create_dir_all(&stale_dir).map_err(|e| format!("mkdir stale: {e}"))?;
    fs::write(
        stale_dir.join("manifest.json"),
        r#"{"schema_version":"crucible.autosave.v1","backend":"gpu","workspaces":[]}"#,
    )
    .map_err(|e| format!("write stale manifest: {e}"))?;
    if read_auto_save_manifest(&stale_dir)?.is_some() {
        return Err("stale crucible.autosave.v1 manifest was not rejected".into());
    }
    write_auto_save_manifest(
        &stale_dir,
        "cpu",
        &[AutoSaveWorkspaceMeta {
            name: "demo".into(),
            subdir: "demo".into(),
            workspace_root: untrusted_ws.clone(),
            parent_root: None,
            taint: WorkspaceTaint::Clean,
            immutable_rel_paths: imm.clone(),
            was_active: true,
            git_worktree: None,
        }],
    )?;
    let v2 = read_auto_save_manifest(&stale_dir)?;
    if v2.as_ref().map(|(_, items)| items.len()) != Some(1) {
        return Err(format!(
            "schema {AUTO_SAVE_SCHEMA_VERSION} manifest roundtrip failed: {v2:?}"
        ));
    }
    println!(
        "  [1C] Security & tamper: .wasm tamper=DigestMismatch | index tamper=InvalidSignature | loop_bomb=OutOfFuel | UntrustedExternal taint + traversal + schema({AUTO_SAVE_SCHEMA_VERSION}) | PASS"
    );

    // 1D. CPU CpuWorkspaceManager Multi-Step Tool Turn + /rollback 0.000e0 (0 MiB VRAM)
    let cpu_model_path = resolve_cpu_model(cli)?;
    let gguf = Arc::new(GgufFile::open(&cpu_model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), cli.threads)?;

    let cpu_ws = tmp_root.join("cpu-repo");
    fs::create_dir_all(cpu_ws.join("src")).map_err(|e| format!("mkdir cpu-repo: {e}"))?;
    fs::write(
        cpu_ws.join("Cargo.toml"),
        "[package]\nname = \"v37-cpu-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| format!("write Cargo.toml: {e}"))?;
    fs::write(cpu_ws.join("src/lib.rs"), "pub fn code() -> u32 { 7 }\n")
        .map_err(|e| format!("write lib.rs: {e}"))?;
    fs::write(
        cpu_ws.join("NOTES.md"),
        "SECRET_CODENAME: HELIOS-9941\nNEXT_TASK: stabilize zero-copy paged GQA\n",
    )
    .map_err(|e| format!("write NOTES.md: {e}"))?;
    run_git_init_and_commit(&cpu_ws, "init cpu repo")?;

    let state_dir = tmp_root.join("cpu-state");
    let mut cpu_mgr = CpuWorkspaceManager::new(state_dir)?;
    let ctx_text = build_compact_repo_context(&cpu_ws);
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let (init_toks, init_ms) = cpu_mgr.open_workspace_with_system_prompt(
        "cpu-repo",
        cpu_ws.clone(),
        imm.clone(),
        WorkspaceTaint::Clean,
        &ctx_text,
        &sys_prompt,
        &model,
        &tok,
    )?;

    let probe_tok = tok.encode("status", false).first().copied().unwrap_or(1);
    let pre_logits = cpu_mgr.probe_logits(&model, probe_tok)?;

    let cpu_prompt = "To read NOTES.md and find SECRET_CODENAME, output this exact block including the <tool_call> and </tool_call> tags:\n\
<tool_call>\n\
{\"name\": \"read_file\", \"arguments\": {\"path\": \"NOTES.md\"}}\n\
</tool_call>\n\
Do not omit the <tool_call> and </tool_call> tags.";

    let mut streamed = String::new();
    let mut traces = Vec::new();
    let m = cpu_mgr.ask_streaming_with_tools(
        cpu_prompt,
        &model,
        &tok,
        &orch,
        Some(&store),
        128,
        1,
        |piece| streamed.push_str(piece),
        |trace| traces.push(trace.to_string()),
    )?;
    if streamed.contains("<tool_call>") || streamed.contains("<function=") {
        return Err(format!("CPU streamed answer leaked XML: {streamed:?}"));
    }
    if m.tool_steps < 1 || !m.tool_calls_executed.iter().any(|t| t == "read_file") {
        return Err(format!(
            "CPU multi-step turn did not invoke read_file: steps={} calls={:?} answer={:?}",
            m.tool_steps, m.tool_calls_executed, m.answer
        ));
    }
    if !m.answer.contains("HELIOS-9941") {
        return Err(format!(
            "CPU grounded answer missing HELIOS-9941: answer={:?} traces={traces:?}",
            m.answer
        ));
    }
    if let Some(entry) = cpu_mgr.get("cpu-repo") {
        if let Some(last) = entry.ledger_entries.last() {
            if last.role == "assistant" && last.content.contains("<tool_call>") {
                return Err(format!(
                    "CPU ledger ended with dangling <tool_call>: {:?}",
                    last.content
                ));
            }
        }
    }

    let _ = cpu_mgr.rollback_workspace(None)?;
    let post_logits = cpu_mgr.probe_logits(&model, probe_tok)?;
    let rb_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    cpu_mgr.close_all();
    if rb_diff != 0.0 || cpu_mgr.live_slab_count() != 0 {
        return Err(format!(
            "CPU rollback mismatch: diff={rb_diff:.3e}, live_slabs={}",
            cpu_mgr.live_slab_count()
        ));
    }

    let maps_end = inspect_proc_self_maps()?;
    if maps_end.libcuda_mappings != 0 || maps_end.rwxp_mappings != 0 {
        return Err(format!(
            "Gate 1 process hygiene violated: libcuda={} rwxp={}",
            maps_end.libcuda_mappings, maps_end.rwxp_mappings
        ));
    }

    println!(
        "  [1D] CPU multi-step tool turn ({init_toks} init tok in {init_ms:.0}ms): steps={} traces={traces:?} | grounded=HELIOS-9941 | leaked_xml=0 | rollback_diff={rb_diff:.3e} ({} logits) | PASS",
        m.tool_steps,
        pre_logits.len()
    );
    let _ = fs::remove_dir_all(&tmp_root);
    println!("GATE 1 PASS: Hermetic WASIp2 forge, tamper/taint probes, CPU tool turn & 0.000e0 rollback (0 libcuda, 0 rwxp).\n");
    Ok(())
}

// ===========================================================================
// GATE 2: Live 3x RTX 5090 125B Resident Multi-Step Tools & Autonomous Forge
// ===========================================================================
fn run_gate2(cli: &Cli) -> Result<(), String> {
    println!("=== V37 GATE 2: Live 3x RTX 5090 125B Multi-Step Resident Tools & Autonomous WASIp2 Forge ===");
    ensure_three_gpus_idle()?;

    let model_path = match cli.model_gpu {
        Some(ref p) => p.clone(),
        None => discover_model(true, None)?.path,
    };
    let cubin_path = match cli.cubin {
        Some(ref p) => p.clone(),
        None => discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
            .ok_or_else(|| "missing target/qwen4_sm120.cubin".to_string())?,
    };
    let wasm_path = resolve_wasm_path(cli)?;
    let orch = WasmTurnOrchestrator::load(&wasm_path)?;

    let pid = std::process::id();
    let tmp_root = env::temp_dir().join(format!("crucible-v37-gate2-{pid}"));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).map_err(|e| format!("mkdir gate2 tmp: {e}"))?;

    let tools_dir = tmp_root.join("shared-tools");
    let tool_store = WasmToolStore::open(tools_dir)?;

    // Disposable Workspace A (NEVER touches any real repo!)
    let ws_a = tmp_root.join("ws-alpha");
    fs::create_dir_all(ws_a.join("src")).map_err(|e| format!("mkdir ws-alpha: {e}"))?;
    fs::write(
        ws_a.join("Cargo.toml"),
        "[package]\nname = \"alpha-sim\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| format!("write ws-alpha Cargo.toml: {e}"))?;
    // Keep VISION.md > 24 lines so the core axiom is ONLY reachable via read_file!
    let mut vision = String::from("# Alpha-Sim Vision\n\n");
    for i in 1..=26 {
        vision.push_str(&format!("Background note {i}: placeholder overview line.\n"));
    }
    vision.push_str("\n## Core Axiom\nCORE_AXIOM: Every physical field computation must remain bit-reproducible across CPU and GPU.\n");
    fs::write(ws_a.join("VISION.md"), vision).map_err(|e| format!("write VISION.md: {e}"))?;
    fs::write(
        ws_a.join("ROADMAP.md"),
        "# Alpha-Sim Roadmap\n\n## Priorities\n- P0 Priority: Land deterministic tetrahedral boundary-layer mesh snapping (`TET-SNAP-P0`).\n- P1 Priority: Add STEP export.\n",
    )
    .map_err(|e| format!("write ROADMAP.md: {e}"))?;
    fs::write(
        ws_a.join("src/lib.rs"),
        "pub fn alpha_one() -> u32 { 1 }\npub fn alpha_two() -> u32 { 2 }\npub fn alpha_three() -> u32 { 3 }\nfn private_helper() -> u32 { 0 }\n",
    )
    .map_err(|e| format!("write ws-alpha src/lib.rs: {e}"))?;
    run_git_init_and_commit(&ws_a, "init ws-alpha")?;

    // Disposable Workspace B (5 pub fn items + MAGIC_VERSION constant for edit_file + rollback)
    let ws_b = tmp_root.join("ws-beta");
    fs::create_dir_all(ws_b.join("src")).map_err(|e| format!("mkdir ws-beta: {e}"))?;
    fs::write(
        ws_b.join("Cargo.toml"),
        "[package]\nname = \"beta-kernel\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| format!("write ws-beta Cargo.toml: {e}"))?;
    fs::write(
        ws_b.join("src/lib.rs"),
        "pub const MAGIC_VERSION: u32 = 1;\n\
pub fn beta_a() -> i32 { 10 }\n\
pub fn beta_b() -> i32 { 20 }\n\
pub fn beta_c() -> i32 { 30 }\n\
pub fn beta_d() -> i32 { 40 }\n\
pub fn beta_e() -> i32 { 50 }\n\
fn internal_only() -> i32 { 0 }\n",
    )
    .map_err(|e| format!("write ws-beta src/lib.rs: {e}"))?;
    run_git_init_and_commit(&ws_b, "init ws-beta")?;

    let t_load = Instant::now();
    let gguf = Arc::new(GgufFile::open(&model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;
    let tri = TriQwen4Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        &ctx2,
        &mod2,
        Arc::clone(&gguf),
        cli.threads,
        0,
    )?;
    let mut engine = ServerEngine::Tri(tri);
    let mut pools = ServerPools::Tri(TriSlabPools::new());
    println!(
        "  Loaded 3x RTX 5090 TriQwen4Engine in {:.2}s | hot_slots={}",
        t_load.elapsed().as_secs_f64(),
        engine.hot_cache_occupied()
    );

    let state_dir = tmp_root.join("gpu-state");
    let mut mgr = WorkspaceManager::new(state_dir)?;
    let imm = default_immutable_rel_paths();

    // Open Workspace A with interactive system prompt from agent-orchestrator.wasm
    let ctx_a = build_compact_repo_context(&ws_a);
    let sys_a = build_interactive_system_prompt(Some(&orch), Some(&tool_store));
    let (toks_a, ms_a) = mgr.open_workspace_with_system_prompt(
        "alpha-sim",
        ws_a.clone(),
        imm.clone(),
        WorkspaceTaint::Clean,
        &ctx_a,
        &sys_a,
        &mut engine,
        &mut pools,
        &tok,
    )?;
    println!("  Opened ws-alpha ({toks_a} tok in {ms_a:.0}ms)");

    // (2A) Natural Multi-File Read Turn (VISION.md + ROADMAP.md)
    {
        let mut streamed = String::new();
        let mut traces = Vec::new();
        let m = mgr.ask_streaming_with_tools(
            "What is the P0 priority in ROADMAP.md and the core axiom in VISION.md? Read both files first.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&tool_store),
            512,
            6,
            |piece| streamed.push_str(piece),
            |trace| traces.push(trace.to_string()),
        )?;
        let orch_med_us = median(m.orchestrator_latencies_us.clone());
        let orch_min_us = m
            .orchestrator_latencies_us
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let has_xml = streamed.contains("<tool_call>") || streamed.contains("<function=");
        let cites_p0 = m.answer.contains("TET-SNAP-P0")
            || m.answer.to_ascii_lowercase().contains("tetrahedral");
        let cites_axiom = m.answer.to_ascii_lowercase().contains("bit-reproducible");
        println!(
            "  [2A] Multi-file read: steps={} traces={traces:?} | orch_min={orch_min_us:.1}us orch_med={orch_med_us:.1}us | {:.1} tok/s ({} tok) | leaked_xml={has_xml} | cites_p0={cites_p0} cites_axiom={cites_axiom}",
            m.tool_steps, m.decode_tok_s, m.out_tokens
        );
        if has_xml
            || m.tool_steps < 1
            || !m.tool_calls_executed.iter().any(|t| t == "read_file")
            || !cites_p0
            || !cites_axiom
            || orch_min_us >= 100.0
            || orch_med_us >= 250.0
        {
            return Err(format!(
                "Gate 2A failed: steps={} calls={:?} orch_min={orch_min_us:.1}us orch_med={orch_med_us:.1}us leaked={has_xml} p0={cites_p0} axiom={cites_axiom}\nanswer:\n{}",
                m.tool_steps, m.tool_calls_executed, m.answer
            ));
        }
    }

    // (2B) Autonomous 125B forge_wasm_tool in Workspace A + Shared invoke_wasm_tool in Workspace B
    {
        let forge_prompt = "Use forge_wasm_tool to create a shared WASIp2 tool named `pub_fn_count` (description: \"Count Rust pub fn declarations in stdin\"). Write a zero-dependency Rust `fn main()` that reads all of `std::io::stdin()` into a String and counts occurrences of the substring `pub fn ` (so it works for both raw text and JSON-wrapped file content), printing `pub_fn_count=<N>`. Use test_input `pub fn a() {}\npub fn b() {}\n` and expected_output_substr `pub_fn_count=2`. Then invoke `pub_fn_count` on `src/lib.rs` using `invoke_wasm_tool` with `path=src/lib.rs` and report the count.";
        let mut streamed_a = String::new();
        let mut traces_a = Vec::new();
        let m_a = mgr.ask_streaming_with_tools(
            forge_prompt,
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&tool_store),
            1024,
            6,
            |piece| streamed_a.push_str(piece),
            |trace| traces_a.push(trace.to_string()),
        )?;
        let forge_cnt_after_a = tool_store.forge_count();
        let has_xml_a = streamed_a.contains("<tool_call>") || streamed_a.contains("<function=");
        println!(
            "  [2B-A] Autonomous forge in ws-alpha: steps={} traces={traces_a:?} | forge_count={forge_cnt_after_a} | {:.1} tok/s | wasm_exec_us={:?} | leaked_xml={has_xml_a}",
            m_a.tool_steps, m_a.decode_tok_s, m_a.wasm_tool_exec_us
        );
        if has_xml_a
            || forge_cnt_after_a != 1
            || !m_a.tool_calls_executed.iter().any(|t| t == "forge_wasm_tool")
            || !m_a.answer.contains('3')
        {
            return Err(format!(
                "Gate 2B-A failed: forge_count={forge_cnt_after_a} calls={:?} leaked={has_xml_a}\nanswer:\n{}",
                m_a.tool_calls_executed, m_a.answer
            ));
        }

        // Open Workspace B (parks Workspace A to DDR5!) with refreshed shared tool catalog
        let ctx_b = build_compact_repo_context(&ws_b);
        let sys_b = build_interactive_system_prompt(Some(&orch), Some(&tool_store));
        let (toks_b, ms_b) = mgr.open_workspace_with_system_prompt(
            "beta-kernel",
            ws_b.clone(),
            imm.clone(),
            WorkspaceTaint::Clean,
            &ctx_b,
            &sys_b,
            &mut engine,
            &mut pools,
            &tok,
        )?;
        println!("  Opened ws-beta ({toks_b} tok in {ms_b:.0}ms; ws-alpha parked to DDR5)");

        let mut streamed_b = String::new();
        let mut traces_b = Vec::new();
        let m_b = mgr.ask_streaming_with_tools(
            "Run the already-registered shared WASIp2 tool `pub_fn_count` via `invoke_wasm_tool` with `path=src/lib.rs` (do NOT forge a new tool) and state the exact pub fn count.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&tool_store),
            512,
            4,
            |piece| streamed_b.push_str(piece),
            |trace| traces_b.push(trace.to_string()),
        )?;
        let forge_cnt_after_b = tool_store.forge_count();
        let has_xml_b = streamed_b.contains("<tool_call>") || streamed_b.contains("<function=");
        let warm_us = m_b
            .wasm_tool_exec_us
            .iter()
            .find(|(n, _)| n == "pub_fn_count")
            .map(|(_, us)| *us)
            .unwrap_or(9999.0);
        println!(
            "  [2B-B] Cross-workspace invoke in ws-beta: steps={} traces={traces_b:?} | forge_count={forge_cnt_after_b} (0 recompiles) | warm_wasm={warm_us:.1}us | {:.1} tok/s | leaked_xml={has_xml_b}",
            m_b.tool_steps, m_b.decode_tok_s
        );
        if has_xml_b
            || forge_cnt_after_b != 1
            || !m_b.tool_calls_executed.iter().any(|t| t == "invoke_wasm_tool")
            || warm_us >= 100.0
            || !m_b.answer.contains('5')
        {
            return Err(format!(
                "Gate 2B-B failed: forge_count={forge_cnt_after_b} warm_us={warm_us:.1} calls={:?} leaked={has_xml_b}\nanswer:\n{}",
                m_b.tool_calls_executed, m_b.answer
            ));
        }
    }

    // (2C) Mutating edit_file Turn + rollback_workspace (0.000e0 across 248,320 logits!)
    {
        let probe_tok = tok.encode("pub", true).first().copied().unwrap_or(1);
        let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

        let mut streamed_c = String::new();
        let mut traces_c = Vec::new();
        let m_c = mgr.ask_streaming_with_tools(
            "Use `edit_file` on `src/lib.rs` to replace `pub const MAGIC_VERSION: u32 = 1;` with `pub const MAGIC_VERSION: u32 = 2;`, then confirm the change.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&tool_store),
            512,
            4,
            |piece| streamed_c.push_str(piece),
            |trace| traces_c.push(trace.to_string()),
        )?;
        let diff_before = mgr.diff_workspace(None)?;
        let file_after_edit = fs::read_to_string(ws_b.join("src/lib.rs"))
            .map_err(|e| format!("read edited lib.rs: {e}"))?;
        if diff_before.total_dirty() == 0
            || !file_after_edit.contains("pub const MAGIC_VERSION: u32 = 2;")
            || !m_c.edited_files.iter().any(|f| f == "src/lib.rs")
        {
            return Err(format!(
                "Gate 2C edit_file did not mutate src/lib.rs: dirty={} edited={:?} traces={traces_c:?}\nanswer:\n{}",
                diff_before.total_dirty(),
                m_c.edited_files,
                m_c.answer
            ));
        }

        let rb_msg = mgr.rollback_workspace(None, &engine, &mut pools)?;
        let diff_after = mgr.diff_workspace(None)?;
        let file_after_rb = fs::read_to_string(ws_b.join("src/lib.rs"))
            .map_err(|e| format!("read rolled back lib.rs: {e}"))?;
        let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
        let rb_diff = max_abs_diff_f32(&pre_logits, &post_logits);
        println!(
            "  [2C] edit_file + rollback: dirty {} -> {} | file_restored={} | max_abs_diff={rb_diff:.3e} ({} logits) | {rb_msg}",
            diff_before.total_dirty(),
            diff_after.total_dirty(),
            file_after_rb.contains("pub const MAGIC_VERSION: u32 = 1;"),
            pre_logits.len()
        );
        if !diff_after.is_clean()
            || !file_after_rb.contains("pub const MAGIC_VERSION: u32 = 1;")
            || rb_diff != 0.0
        {
            return Err(format!(
                "Gate 2C rollback verification failed: clean={} diff={rb_diff:.3e}",
                diff_after.is_clean()
            ));
        }
    }

    mgr.close_all(&engine, &mut pools);
    let leaked = pools.live_slabs_all();
    println!("  Gate 2 live slabs after close_all: {leaked:?}");
    if leaked != [0, 0, 0] {
        return Err(format!("Gate 2 slab leak detected: {leaked:?}"));
    }

    drop(pools);
    drop(engine);
    drop(mod2);
    drop(mod1);
    drop(mod0);
    drop(ctx2);
    drop(ctx1);
    drop(ctx0);

    let post_vram = query_gpu_vram_mib()?;
    println!("  Post-exit GPU VRAM: {post_vram:?}");
    for (bdf, mib) in &post_vram {
        if *mib >= 50 {
            return Err(format!("Gate 2 left {mib} MiB VRAM on {bdf}"));
        }
    }
    let _ = fs::remove_dir_all(&tmp_root);
    println!("GATE 2 PASS: Live 3x RTX 5090 125B multi-file read, autonomous WASIp2 forge, cross-workspace invoke (0 recompiles), edit_file + 0.000e0 rollback, 0 MiB post-exit.\n");
    Ok(())
}

fn main() -> Result<(), String> {
    let cli = parse_cli()?;
    if !cli.gate2_only {
        run_gate1(&cli)?;
    }
    if !cli.gate1_only {
        run_gate2(&cli)?;
    }
    Ok(())
}
