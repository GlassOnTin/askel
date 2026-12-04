//! Crucible V40 End-to-End Verification Gate (`crucible-v40-verify`).
//!
//! Runs 3 deterministic verification gates across real corpora, real session migration,
//! and live `3x` RTX 5090 `125B` interactive tool turns (automatically running the full CPU
//! subset with `0 MiB` VRAM when `CUDA_VISIBLE_DEVICES=""` for headless CI):
//! - **Gate 1:** Full-corpus `code-outline.wasm` sweep (`crucible/` + `forge/` + sibling
//!   `../fieldsmith` if present + synthetic `6,700`-line `.tsx` & `6,200`-line `.rs` fixtures):
//!   `0` traps across 100% of files, TS/TSX class-method recall, `0` net/FS imports, `0` `rwxp`.
//! - **Gate 2:** Real `39K`-tok legacy session wake & auto-migration (on an isolated `/tmp` copy),
//!   interactive `immutable_rel_paths` auto-upgrade, `/list` active GPU MiB reporting, single-alloc
//!   `/compact` slab reclamation, and `0`-tool-step `125B` factual recall from retained synthesis.
//! - **Gate 3:** Live `125B` direct `code_outline` + `read_file` + `edit_file` + scoped
//!   `run_cargo_test` inside `bwrap`, interactive immutability (`Cargo.toml`/`tests/` editable,
//!   `.git`/`.cargo` denied), forged `WASIp2` tool + `/fork` `git_worktree` persistence across
//!   `auto_save_all` -> `auto_load_dir_with_prompt` -> `/promote`, mid-turn `SIGINT` (`cancel_flag`)
//!   file + GPU slab rollback, `/clear` preservation, and `post_close_live_slabs == [0, 0, 0]`.

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sha256::sha256_bytes;
use crucible_runtime::sandbox::Wasip2Sandbox;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::{
    default_immutable_rel_paths, interactive_immutable_rel_paths, run_contained_cargo_test,
};
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{
    parse_ledger_jsonl, serialize_ledger_jsonl, write_auto_save_manifest, AutoSaveWorkspaceMeta,
    LedgerEntry, WorkspaceManager, WorkspaceTaint,
};
use serde_json::json;

const CORPUS_EXTS: &[&str] = &["rs", "ts", "tsx", "js", "py", "cu", "c", "h", "md"];
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    ".cache",
    "assets",
];

fn collect_corpus_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for ent in entries {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_corpus_files(&p, out);
        } else if meta.is_file() {
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if CORPUS_EXTS.contains(&ext.to_ascii_lowercase().as_str()) {
                    out.push(p);
                }
            }
        }
    }
}

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn run_git_clean(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|e| format!("git {:?}: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn count_rwxp_maps() -> usize {
    fs::read_to_string("/proc/self/maps")
        .unwrap_or_default()
        .lines()
        .filter(|l| l.contains(" rwxp "))
        .count()
}

fn build_synthetic_tsx_6700() -> String {
    let mut s = String::with_capacity(280_000);
    s.push_str("import React from 'react';\n\n");
    s.push_str("export class Viewport {\n");
    s.push_str("  private dark = false;\n");
    s.push_str("  constructor(container: HTMLElement) {\n");
    s.push_str("    this.dark = container.dataset.theme === 'dark';\n");
    s.push_str("  }\n");
    s.push_str("  setGridColor(dark: boolean): void {\n");
    s.push_str("    this.dark = dark;\n");
    s.push_str("  }\n");
    s.push_str("  public async setField(\n");
    s.push_str("    name: string,\n");
    s.push_str("    scale: number,\n");
    s.push_str("  ): Promise<void> {\n");
    s.push_str("    if (scale > 0 && name.length > 0) { this.dark = !this.dark; }\n");
    s.push_str("  }\n");
    s.push_str("}\n\n");
    s.push_str("export const InspectorPanel = (props: { title: string }) => {\n");
    s.push_str("  return <div>{props.title}</div>;\n");
    s.push_str("};\n\n");
    for i in 0..1665 {
        s.push_str(&format!(
            "export function generatedWidget{i}(value: number): number {{\n  const local = value + {i};\n  return local * 2;\n}}\n"
        ));
    }
    s.push_str("export function finalTailMarker(): number {\n  return 42;\n}\n");
    s
}

fn build_synthetic_rs_6200() -> String {
    let mut s = String::with_capacity(270_000);
    s.push_str("pub struct StressEngine;\n\nimpl StressEngine {\n");
    for i in 0..1235 {
        s.push_str(&format!(
            "    pub fn step_{i}(x: i32) -> i32 {{\n        let raw = r#\"{{ braced_literal_{i} }}\"#;\n        let _ = raw.len();\n        x + {i}\n    }}\n"
        ));
    }
    s.push_str("}\n\n#[test]\nfn tail_stress_test() {\n    assert_eq!(StressEngine::step_0(1), 1);\n}\n");
    s
}

fn create_adaptive_fixture_repo(repo_dir: &Path) -> Result<String, String> {
    fs::create_dir_all(repo_dir.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(repo_dir.join("tests")).map_err(|e| e.to_string())?;
    fs::create_dir_all(repo_dir.join(".cargo")).map_err(|e| e.to_string())?;

    fs::write(
        repo_dir.join("Cargo.toml"),
        "[package]\nname = \"mesh-ws\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        repo_dir.join(".cargo/config.toml"),
        "# immutable cargo config fixture\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(repo_dir.join("src/lib.rs"), "pub mod adaptive;\n").map_err(|e| e.to_string())?;
    fs::write(
        repo_dir.join("tests/integration.rs"),
        "#[test]\nfn integration_smoke() {\n    assert_eq!(2 + 2, 4);\n}\n",
    )
    .map_err(|e| e.to_string())?;

    let mut adaptive = String::new();
    adaptive.push_str("//! Adaptive tetrahedral mesh utilities.\n\n");
    for i in 0..45 {
        adaptive.push_str(&format!(
            "/// Helper mesh utility #{i}.\npub fn mesh_helper_{i}(v: i32) -> i32 {{\n    let a = v.wrapping_add({i});\n    let b = a.wrapping_mul(3);\n    b ^ 0x55\n}}\n\n"
        ));
    }
    adaptive.push_str(
        r#"/// Orient and scale a tetrahedral determinant factor.
/// BUG: currently returns `x + 1` instead of `x * 2`.
pub fn orient_mesh_scale(x: i32) -> i32 {
    x + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orient_mesh_scale() {
        assert_eq!(orient_mesh_scale(21), 42);
        assert_eq!(orient_mesh_scale(5), 10);
    }
}
"#,
    );
    fs::write(repo_dir.join("src/adaptive.rs"), &adaptive).map_err(|e| e.to_string())?;

    run_git_clean(repo_dir, &["init", "-q", "-b", "main"])?;
    run_git_clean(repo_dir, &["config", "user.email", "v40@crucible.local"])?;
    run_git_clean(repo_dir, &["config", "user.name", "Crucible V40"])?;
    run_git_clean(repo_dir, &["add", "."])?;
    run_git_clean(repo_dir, &["commit", "-q", "-m", "initial mesh-ws fixture"])?;
    run_git_clean(repo_dir, &["rev-parse", "HEAD"])
}

fn create_synthetic_legacy_session(
    sess_dir: &Path,
    dummy_ws: &Path,
    tok: &QwenBpeTokenizer,
) -> Result<(), String> {
    let sub = sess_dir.join("fieldsmith");
    fs::create_dir_all(&sub).map_err(|e| e.to_string())?;
    let mut entries = Vec::new();
    let old_sys = "<|im_start|>system\nLegacy V37.2 system prompt.<|im_end|>\n";
    entries.push(LedgerEntry {
        seq: 0,
        role: "raw".into(),
        content: old_sys.to_string(),
        token_count: tok.encode(old_sys, true).len(),
    });
    let ctx = "Workspace: fieldsmith (synthetic legacy session).";
    entries.push(LedgerEntry {
        seq: 1,
        role: "user".into(),
        content: ctx.to_string(),
        token_count: tok.encode(ctx, false).len(),
    });
    let mut seq = 2usize;
    for step in 0..19 {
        let asst = format!(
            "<tool_call>\n<function=read_file>\n<parameter=path>src/adaptive.rs</parameter>\n</function>\n</tool_call>"
        );
        entries.push(LedgerEntry {
            seq,
            role: "assistant".into(),
            content: asst.clone(),
            token_count: tok.encode(&asst, false).len(),
        });
        seq += 1;
        let legacy_tr = format!(
            "<|im_start|>user\n<tool_response>\n[read_file]\nstep {step} bulk payload: {}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n",
            "0123456789abcdef ".repeat(8)
        );
        entries.push(LedgerEntry {
            seq,
            role: "user".into(),
            content: legacy_tr.clone(),
            token_count: tok.encode(&legacy_tr, true).len(),
        });
        seq += 1;
    }
    let synth = "Summary: orient_tetrahedra spans lines 1723..1765 in adaptive.rs, and unit test orient_matches_hashmap_reference_bitwise verifies bitwise agreement with the HashMap reference.";
    entries.push(LedgerEntry {
        seq,
        role: "assistant".into(),
        content: synth.to_string(),
        token_count: tok.encode(synth, false).len(),
    });
    fs::write(sub.join("ledger.jsonl"), serialize_ledger_jsonl(&entries))
        .map_err(|e| e.to_string())?;
    write_auto_save_manifest(
        sess_dir,
        "cpu",
        &[AutoSaveWorkspaceMeta {
            name: "fieldsmith".into(),
            subdir: "fieldsmith".into(),
            workspace_root: dummy_ws.to_path_buf(),
            parent_root: None,
            taint: WorkspaceTaint::Clean,
            immutable_rel_paths: default_immutable_rel_paths(),
            was_active: true,
            git_worktree: None,
        }],
    )?;
    Ok(())
}

fn main() -> Result<(), String> {
    let tmp = env::temp_dir().join(format!("crucible-v40-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let gpu_disabled = env::var("CUDA_VISIBLE_DEVICES").ok().as_deref() == Some("");
    println!(
        "=== Crucible V40 Verification (mode={}) ===",
        if gpu_disabled {
            "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
        } else {
            "LIVE 3x RTX 5090 125B"
        }
    );

    // =========================================================================
    // GATE 1: Full-Corpus `code-outline.wasm` Scale, TS/TSX Recall & W^X Audit
    // =========================================================================
    let orch_wasm_path = discover_artifact("", "artifacts/agent-orchestrator.wasm")
        .ok_or("artifacts/agent-orchestrator.wasm not found")?;
    let outline_wasm_path = discover_artifact("", "artifacts/code-outline.wasm")
        .ok_or("artifacts/code-outline.wasm not found")?;
    let sb_audit = Wasip2Sandbox::new()?;
    let orch_bytes = fs::read(&orch_wasm_path).map_err(|e| e.to_string())?;
    let outline_bytes = fs::read(&outline_wasm_path).map_err(|e| e.to_string())?;
    for (label, bytes) in [
        ("agent-orchestrator.wasm", &orch_bytes),
        ("code-outline.wasm", &outline_bytes),
    ] {
        let insp = sb_audit.inspect_binary_imports_exports(bytes)?;
        if !insp.network_imports.is_empty() || !insp.filesystem_imports.is_empty() {
            return Err(format!(
                "Gate 1 FAIL: {label} has forbidden WASI imports: net={:?} fs={:?}",
                insp.network_imports, insp.filesystem_imports
            ));
        }
    }

    let store = WasmToolStore::open(tmp.join("tools"))?;
    let mut files = Vec::new();
    collect_corpus_files(Path::new("crucible"), &mut files);
    collect_corpus_files(Path::new("forge"), &mut files);
    let sibling_fs = Path::new("../fieldsmith");
    let has_sibling_fs = sibling_fs.is_dir();
    if has_sibling_fs {
        collect_corpus_files(sibling_fs, &mut files);
    }

    // Add deterministic synthetic stress fixtures (6,700-line TSX + 6,200-line RS)
    let syn_dir = tmp.join("synthetic-corpus");
    fs::create_dir_all(&syn_dir).map_err(|e| e.to_string())?;
    let syn_tsx_path = syn_dir.join("synthetic_6700.tsx");
    let syn_rs_path = syn_dir.join("synthetic_6200.rs");
    fs::write(&syn_tsx_path, build_synthetic_tsx_6700()).map_err(|e| e.to_string())?;
    fs::write(&syn_rs_path, build_synthetic_rs_6200()).map_err(|e| e.to_string())?;
    files.push(syn_tsx_path.clone());
    files.push(syn_rs_path.clone());

    let mut times_us: Vec<f64> = Vec::with_capacity(files.len());
    let mut traps: Vec<String> = Vec::new();
    let mut largest_file = (String::new(), 0usize, 0usize, 0.0f64);
    let mut viewport_method_count = 0usize;
    let mut syn_tsx_ok = false;
    let mut syn_rs_ok = false;

    for f in &files {
        let Ok(content) = fs::read_to_string(f) else {
            continue;
        };
        let bytes = content.len();
        let lines = content.lines().count();
        let rel = f.to_string_lossy().to_string();
        let payload = json!({
            "input": "",
            "path": rel,
            "content": content,
        })
        .to_string();
        let res = store.invoke_tool("code_outline", payload.as_bytes())?;
        if !res.ok {
            traps.push(format!(
                "{rel} ({lines} lines, {bytes} B): trap={:?} stderr={}",
                res.trap, res.stderr
            ));
            continue;
        }
        times_us.push(res.exec_us);
        if bytes > largest_file.1 {
            largest_file = (rel.clone(), bytes, lines, res.exec_us);
        }
        if f == &syn_tsx_path {
            let has_vp = res.stdout.contains("export class Viewport");
            let has_ctor = res.stdout.contains("constructor(container: HTMLElement)");
            let has_grid = res.stdout.contains("setGridColor(dark: boolean)");
            let has_field = res.stdout.contains("setField(");
            let has_panel = res.stdout.contains("export const InspectorPanel");
            if !(has_vp && has_ctor && has_grid && has_field && has_panel) {
                return Err(format!(
                    "Gate 1 FAIL: synthetic_6700.tsx missing expected TS/TSX symbols:\n{}",
                    res.stdout
                ));
            }
            syn_tsx_ok = true;
        }
        if f == &syn_rs_path {
            if !(res.stdout.contains("pub struct StressEngine")
                && res.stdout.contains("impl StressEngine")
                && res.stdout.contains("pub fn step_0"))
            {
                return Err(format!(
                    "Gate 1 FAIL: synthetic_6200.rs missing expected Rust symbols:\n{}",
                    res.stdout
                ));
            }
            syn_rs_ok = true;
        }
        if rel.ends_with("/viewport.ts") {
            viewport_method_count = res
                .stdout
                .lines()
                .filter(|l| l.contains(":   "))
                .count();
        }
    }

    if !traps.is_empty() {
        return Err(format!(
            "Gate 1 FAIL: {} code-outline.wasm traps (expected 0):\n{}",
            traps.len(),
            traps.join("\n")
        ));
    }
    if !syn_tsx_ok || !syn_rs_ok {
        return Err("Gate 1 FAIL: synthetic stress fixtures did not run".into());
    }
    if has_sibling_fs && viewport_method_count < 10 {
        return Err(format!(
            "Gate 1 FAIL: real viewport.ts extracted only {viewport_method_count} class methods (expected >= 10)"
        ));
    }
    let rwxp = count_rwxp_maps();
    if rwxp != 0 {
        return Err(format!("Gate 1 FAIL: W^X violated (rwxp={rwxp})"));
    }

    times_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = times_us.get(times_us.len() / 2).copied().unwrap_or(0.0);
    let p95 = times_us
        .get((times_us.len() * 95) / 100)
        .copied()
        .unwrap_or(0.0);
    let max_us = times_us.last().copied().unwrap_or(0.0);

    println!(
        "[Gate 1 PASS] code-outline.wasm corpus: files={} ok={} traps=0 p50={:.1}us p95={:.1}us max={:.1}us | largest={} ({} B, {} lines, {:.1}us) | viewport_methods={} | rwxp=0",
        files.len(),
        times_us.len(),
        p50,
        p95,
        max_us,
        largest_file.0,
        largest_file.1,
        largest_file.2,
        largest_file.3,
        viewport_method_count
    );

    // =========================================================================
    // Prepare isolated Gate 2 & Gate 3 fixtures under /tmp
    // =========================================================================
    let orch = WasmTurnOrchestrator::load(&orch_wasm_path)?;
    let cur_sys = build_interactive_system_prompt(Some(&orch), Some(&store));
    let dummy_ws = tmp.join("dummy-fieldsmith");
    fs::create_dir_all(dummy_ws.join("src")).map_err(|e| e.to_string())?;
    fs::write(dummy_ws.join("src/lib.rs"), "pub fn ok() {}\n").map_err(|e| e.to_string())?;

    let mesh_repo = tmp.join("mesh-ws");
    let main_head_before = create_adaptive_fixture_repo(&mesh_repo)?;

    let mut gate2_json = json!({});
    let mut gate3_json = json!({});

    if gpu_disabled {
        // ---------------------------------------------------------------------
        // CPU-CI PATH (0 MiB VRAM): Exercises Gate 2 + Gate 3 on CpuWorkspaceManager
        // ---------------------------------------------------------------------
        let cpu_disc = discover_model(false, None)?;
        let cpu_sha = sha256_file_head4m(&cpu_disc.path)?;
        let gguf = Arc::new(GgufFile::open(&cpu_disc.path)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let model = QwenModel::from_gguf(gguf, 8)?;

        // Gate 2 (CPU): legacy 19-row session migration + interactive immutables + /compact
        let sess_dir = tmp.join("cpu-legacy-sess");
        create_synthetic_legacy_session(&sess_dir, &dummy_ws, &tok)?;
        let mut mgr2 = CpuWorkspaceManager::new(sess_dir.clone())?;
        let tw = Instant::now();
        let loaded = mgr2.auto_load_dir_with_heal_and_prompt(
            &sess_dir,
            cpu_sha,
            &model,
            &tok,
            Some(&cur_sys),
        )?;
        let wake_ms = tw.elapsed().as_secs_f64() * 1000.0;
        if loaded != 1 {
            return Err(format!("Gate 2 (CPU) FAIL: loaded={loaded}"));
        }
        let ent = mgr2.get("fieldsmith").ok_or("fieldsmith missing")?;
        if ent.immutable_rel_paths.iter().any(|p| p == "Cargo.toml")
            || !ent.immutable_rel_paths.iter().any(|p| p == ".git")
        {
            return Err(format!(
                "Gate 2 (CPU) FAIL: immutable_rel_paths not upgraded: {:?}",
                ent.immutable_rel_paths
            ));
        }
        let legacy_left = parse_ledger_jsonl(
            &fs::read_to_string(sess_dir.join("fieldsmith/ledger.jsonl"))
                .map_err(|e| e.to_string())?,
        )?
        .iter()
        .filter(|e| e.role == "user" && e.content.trim_start().starts_with("<|im_start|>"))
        .count();
        if legacy_left != 0 {
            return Err(format!(
                "Gate 2 (CPU) FAIL: {legacy_left} legacy double-wrapped rows remain"
            ));
        }
        let repo_ctx_dummy = build_compact_repo_context(&dummy_ws);
        let cm = mgr2.compact_workspace_context(
            "fieldsmith",
            &cur_sys,
            &repo_ctx_dummy,
            0,
            store.list_tool_names().len(),
            &model,
            &tok,
        )?;
        if cm.after_tokens >= cm.before_tokens / 2 || cm.folded_tool_steps < 10 {
            return Err(format!("Gate 2 (CPU) FAIL: compact insufficient: {cm:?}"));
        }
        println!(
            "[Gate 2 PASS (CPU)] legacy_rows_remaining=0 imm_upgraded=true wake={:.1}ms compact={}->{} tok (folded={})",
            wake_ms, cm.before_tokens, cm.after_tokens, cm.folded_tool_steps
        );
        gate2_json = json!({
            "mode": "cpu",
            "wake_ms": wake_ms,
            "legacy_rows_remaining": 0,
            "imm_upgraded": true,
            "compact_before_tokens": cm.before_tokens,
            "compact_after_tokens": cm.after_tokens,
            "folded_tool_steps": cm.folded_tool_steps,
        });

        // Gate 3 (CPU): interactive immutables, direct code_outline, forge tool, /fork restart + /promote + /clear
        let g3_state = tmp.join("cpu-g3-state");
        let repo_ctx = build_compact_repo_context(&mesh_repo);
        let mut mgr3 = CpuWorkspaceManager::new(g3_state.clone())?;
        mgr3.open_workspace_with_system_prompt(
            "mesh-ws",
            mesh_repo.clone(),
            interactive_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            &repo_ctx,
            &cur_sys,
            &model,
            &tok,
        )?;
        let fk = mgr3.fork_sub_branch("mesh-ws", "orient-opt")?;
        let wt_dir = mgr3
            .get(&fk.child)
            .ok_or("fork missing")?
            .workspace_root
            .clone();
        verify_interactive_imm_and_direct_outline(&orch, &store, &wt_dir)?;
        // Apply fix + verify bwrap scoped cargo test
        let src_before = fs::read_to_string(wt_dir.join("src/adaptive.rs")).map_err(|e| e.to_string())?;
        let src_fixed = src_before.replace("    x + 1\n", "    x * 2\n");
        fs::write(wt_dir.join("src/adaptive.rs"), &src_fixed).map_err(|e| e.to_string())?;
        let test_oc = run_contained_cargo_test(
            &wt_dir,
            &interactive_immutable_rel_paths(),
            &["test_orient_mesh_scale"],
            90,
        )?;
        if test_oc.exit_code != 0 || test_oc.passed < 1 || test_oc.failed != 0 {
            return Err(format!("Gate 3 (CPU) FAIL: scoped bwrap test failed: {test_oc:?}"));
        }
        // Forge tool + auto_save_all -> restart -> verify git_worktree persisted -> /promote -> /clear
        let forged = store.forge_tool(
            "line_counter",
            "Count lines on stdin",
            "use std::io::{self, Read}; fn main() { let mut s = String::new(); let _ = io::stdin().read_to_string(&mut s); println!(\"lines={}\", s.lines().count()); }",
            "a\nb\nc\n",
            "lines=3",
        )?;
        let _ = mgr3.auto_save_all(&g3_state, cpu_sha)?;
        mgr3.close_all_preserving_worktrees();
        drop(mgr3);

        let mut mgr3_re = CpuWorkspaceManager::new(g3_state.clone())?;
        let _ = mgr3_re.auto_load_dir_with_heal_and_prompt(
            &g3_state,
            cpu_sha,
            &model,
            &tok,
            Some(&cur_sys),
        )?;
        let wt_preserved = mgr3_re
            .get("mesh-ws@orient-opt")
            .and_then(|e| e.git_worktree.as_ref())
            .is_some_and(|w| w.branch_name == "crucible/orient-opt");
        if !wt_preserved {
            return Err("Gate 3 (CPU) FAIL: /fork git_worktree lost across restart".into());
        }
        let prom = mgr3_re.promote_workspace(Some("mesh-ws@orient-opt"))?;
        let main_head_after = run_git_clean(&mesh_repo, &["rev-parse", "HEAD"])?;
        if main_head_after != main_head_before {
            return Err("Gate 3 (CPU) FAIL: /promote mutated main HEAD".into());
        }
        let _ = mgr3_re.reset_workspace_context(
            "mesh-ws@orient-opt",
            &cur_sys,
            &repo_ctx,
            &model,
            &tok,
        )?;
        if mgr3_re
            .get("mesh-ws@orient-opt")
            .and_then(|e| e.git_worktree.as_ref())
            .is_none()
            || !store.has_tool(&forged.entry.name)
        {
            return Err("Gate 3 (CPU) FAIL: /clear lost git_worktree or forged tool".into());
        }
        println!(
            "[Gate 3 PASS (CPU)] interactive_imm=ok direct_outline=ok scoped_test=passed({}) forged={} fork_persisted=true promote_sha={} main_untouched=true clear_preserved=true",
            test_oc.passed,
            forged.entry.name,
            &prom.diff_sha256[..12]
        );
        gate3_json = json!({
            "mode": "cpu",
            "fork_persisted": true,
            "main_untouched": true,
            "forged_tool": forged.entry.name,
        });
    } else {
        // ---------------------------------------------------------------------
        // LIVE 3x RTX 5090 125B PATH
        // ---------------------------------------------------------------------
        let disc = discover_model(true, None)?;
        let model_sha = sha256_file_head4m(&disc.path)?;
        let cubin_path = discover_artifact("", "target/qwen4_sm120.cubin")
            .ok_or("target/qwen4_sm120.cubin not found")?;
        let cubin = fs::read(&cubin_path).map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
        let gguf = Arc::new(GgufFile::open(&disc.path)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

        let t_load = Instant::now();
        let ctx0 = CudaContext::init_device_allow_all(0, "")?;
        let mod0 = ctx0.load_cubin(&cubin)?;
        let ctx1 = CudaContext::init_device_allow_all(1, "")?;
        let mod1 = ctx1.load_cubin(&cubin)?;
        let ctx2 = CudaContext::init_device_allow_all(2, "")?;
        let mod2 = ctx2.load_cubin(&cubin)?;
        let tri = TriQwen4Engine::load(&ctx0, &mod0, &ctx1, &mod1, &ctx2, &mod2, gguf, 16, 0)?;
        let load_s = t_load.elapsed().as_secs_f64();
        let mut engine = ServerEngine::Tri(tri);
        let mut pools = ServerPools::Tri(TriSlabPools::new());
        println!(
            "Loaded 125B TriQwen4Engine on 3x RTX 5090 in {:.2} s (hot_cache={} slots)",
            load_s,
            engine.hot_cache_occupied()
        );

        // =====================================================================
        // GATE 2 (LIVE 3x 5090): Real 39K-tok Legacy Session Wake + Migration +
        // `/list` MiB + Single-Alloc `/compact` Slab Proof + 0-Step 125B Recall
        // =====================================================================
        let sess_copy = tmp.join("gpu-sess-copy");
        let src_sess = Path::new("/tmp/v40-before-sess");
        let used_real_session = src_sess.is_dir();
        if used_real_session {
            let status = Command::new("cp")
                .args(["-a", src_sess.to_str().unwrap(), sess_copy.to_str().unwrap()])
                .status()
                .map_err(|e| e.to_string())?;
            if !status.success() {
                return Err("Gate 2 FAIL: cp -a /tmp/v40-before-sess failed".into());
            }
            // Rewrite workspace_root in manifest.json to dummy_ws so we NEVER touch ../fieldsmith!
            let mf_path = sess_copy.join("manifest.json");
            let mf_raw = fs::read_to_string(&mf_path).map_err(|e| e.to_string())?;
            let mut mf_val: serde_json::Value =
                serde_json::from_str(&mf_raw).map_err(|e| e.to_string())?;
            if let Some(arr) = mf_val.get_mut("workspaces").and_then(|v| v.as_array_mut()) {
                for w in arr {
                    if let Some(obj) = w.as_object_mut() {
                        obj.insert(
                            "workspace_root".into(),
                            json!(dummy_ws.to_string_lossy().to_string()),
                        );
                    }
                }
            }
            fs::write(&mf_path, serde_json::to_string_pretty(&mf_val).unwrap())
                .map_err(|e| e.to_string())?;
        } else {
            create_synthetic_legacy_session(&sess_copy, &dummy_ws, &tok)?;
        }

        let mut mgr2 = WorkspaceManager::new(sess_copy.clone())?;
        let tw = Instant::now();
        let loaded = mgr2.auto_load_dir_with_prompt(
            &sess_copy,
            model_sha,
            &mut engine,
            &mut pools,
            &tok,
            Some(&cur_sys),
        )?;
        let wake_ms = tw.elapsed().as_secs_f64() * 1000.0;
        if loaded < 1 {
            return Err(format!("Gate 2 FAIL: loaded={loaded}"));
        }
        let ent2 = mgr2.get("fieldsmith").ok_or("fieldsmith workspace missing")?;
        let imm_has_cargo = ent2.immutable_rel_paths.iter().any(|p| p == "Cargo.toml");
        let imm_has_git = ent2.immutable_rel_paths.iter().any(|p| p == ".git");
        if imm_has_cargo || !imm_has_git {
            return Err(format!(
                "Gate 2 FAIL: legacy immutable_rel_paths not upgraded: {:?}",
                ent2.immutable_rel_paths
            ));
        }
        let disk_legacy_left = parse_ledger_jsonl(
            &fs::read_to_string(sess_copy.join("fieldsmith/ledger.jsonl"))
                .map_err(|e| e.to_string())?,
        )?
        .iter()
        .filter(|e| e.role == "user" && e.content.trim_start().starts_with("<|im_start|>"))
        .count();
        if disk_legacy_left != 0 {
            return Err(format!(
                "Gate 2 FAIL: {disk_legacy_left} legacy double-wrapped rows remain on disk"
            ));
        }

        let list_before = mgr2.list_workspaces();
        let mem_before_mib = list_before
            .iter()
            .find(|r| r.name == "fieldsmith")
            .map(|r| r.mem_mib)
            .unwrap_or(0.0);
        if used_real_session && mem_before_mib < 900.0 {
            return Err(format!(
                "Gate 2 FAIL: /list mem_mib={mem_before_mib:.1} MiB on 39K session (expected > 900 MiB)"
            ));
        }
        let slabs_before = pools.live_slabs_all();
        let slabs_before_sum: usize = slabs_before.iter().sum();

        let repo_ctx_dummy = build_compact_repo_context(&dummy_ws);
        let cm = mgr2.compact_workspace_context(
            "fieldsmith",
            &cur_sys,
            &repo_ctx_dummy,
            0,
            store.list_tool_names().len(),
            &mut engine,
            &mut pools,
            &tok,
        )?;
        let slabs_after = pools.live_slabs_all();
        let slabs_after_sum: usize = slabs_after.iter().sum();
        let list_after = mgr2.list_workspaces();
        let mem_after_mib = list_after
            .iter()
            .find(|r| r.name == "fieldsmith")
            .map(|r| r.mem_mib)
            .unwrap_or(0.0);
        if cm.after_tokens >= cm.before_tokens / 2 || slabs_after_sum >= slabs_before_sum {
            return Err(format!(
                "Gate 2 FAIL: /compact did not shrink tokens/slabs: {cm:?} slabs {slabs_before:?} -> {slabs_after:?}"
            ));
        }

        // Live 125B 0-tool-step factual recall from retained synthesis
        let recall = mgr2.ask_streaming_with_tools(
            "From our earlier discussion in this session, answer directly in plain text WITHOUT calling any tools: what line numbers in adaptive.rs did we identify for orient_tetrahedra and what unit test name did we mention to verify bitwise agreement with the HashMap reference?",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&store),
            256,
            2,
            |_| {},
            |_| {},
        )?;
        let ans_low = recall.answer.to_ascii_lowercase();
        let recalled_lines = recall.answer.contains("1723") || recall.answer.contains("1765");
        let recalled_test = ans_low.contains("orient_matches_hashmap_reference_bitwise")
            || (ans_low.contains("orient") && ans_low.contains("hashmap"));
        if recall.tool_steps != 0 || !recalled_lines || !recalled_test {
            return Err(format!(
                "Gate 2 FAIL: 125B post-compact recall failed (tool_steps={}, lines={}, test={}): {}",
                recall.tool_steps, recalled_lines, recalled_test, recall.answer
            ));
        }

        mgr2.close_all(&engine, &mut pools);
        let g2_post_close = pools.live_slabs_all();
        if g2_post_close != vec![0, 0, 0] {
            return Err(format!(
                "Gate 2 FAIL: post-close slabs leaked: {g2_post_close:?}"
            ));
        }
        println!(
            "[Gate 2 PASS (3x 5090)] real_session={} wake={:.1}ms legacy_left=0 imm_upgraded=true /list={:.1}->{:.1} MiB /compact={}->{} tok (folded={}, {:.1}ms) slabs={:?}->{:?} recall_steps=0 tok_s={:.1} post_close={:?}",
            used_real_session,
            wake_ms,
            mem_before_mib,
            mem_after_mib,
            cm.before_tokens,
            cm.after_tokens,
            cm.folded_tool_steps,
            cm.prefill_ms,
            slabs_before,
            slabs_after,
            recall.decode_tok_s,
            g2_post_close
        );
        gate2_json = json!({
            "mode": "gpu_3x5090",
            "load_s": load_s,
            "used_real_session": used_real_session,
            "wake_ms": wake_ms,
            "legacy_rows_remaining": disk_legacy_left,
            "imm_has_cargo_toml": imm_has_cargo,
            "list_mem_before_mib": mem_before_mib,
            "list_mem_after_mib": mem_after_mib,
            "compact_before_tokens": cm.before_tokens,
            "compact_after_tokens": cm.after_tokens,
            "compact_folded_tool_steps": cm.folded_tool_steps,
            "compact_prefill_ms": cm.prefill_ms,
            "slabs_before": slabs_before,
            "slabs_after": slabs_after,
            "recall_tool_steps": recall.tool_steps,
            "recall_decode_tok_s": recall.decode_tok_s,
            "recall_answer_snippet": recall.answer.chars().take(240).collect::<String>(),
            "post_close_live_slabs": g2_post_close,
        });

        // =====================================================================
        // GATE 3 (LIVE 3x 5090): Direct `code_outline` + `edit_file` + Scoped
        // `run_cargo_test` + Forged Tool + `/fork` Restart Persistence + `SIGINT`
        // GPU Rollback + `/clear`
        // =====================================================================
        let g3_state = tmp.join("gpu-g3-state");
        let repo_ctx = build_compact_repo_context(&mesh_repo);
        let mut traces_turn1: Vec<String> = Vec::new();
        let turn1_metrics;
        let forged_name;
        {
            let mut mgr3 = WorkspaceManager::new(g3_state.clone())?;
            mgr3.open_workspace_with_system_prompt(
                "mesh-ws",
                mesh_repo.clone(),
                interactive_immutable_rel_paths(),
                WorkspaceTaint::Clean,
                &repo_ctx,
                &cur_sys,
                &mut engine,
                &mut pools,
                &tok,
            )?;
            let fk = mgr3.fork_sub_branch("mesh-ws", "orient-opt", &engine, &mut pools)?;
            let _ = mgr3.switch_workspace(&fk.child, &mut engine, &mut pools)?;
            let wt_dir = mgr3
                .get(&fk.child)
                .ok_or("fork missing")?
                .workspace_root
                .clone();

            verify_interactive_imm_and_direct_outline(&orch, &store, &wt_dir)?;

            // Natural 125B coding turn: outline -> read -> edit -> scoped cargo test!
            turn1_metrics = mgr3.ask_streaming_with_tools(
                "In src/adaptive.rs, call code_outline first to locate orient_mesh_scale, read those lines, fix the bug in orient_mesh_scale so test_orient_mesh_scale passes, and run run_cargo_test with filter=\"test_orient_mesh_scale\" to verify.",
                &mut engine,
                &mut pools,
                &tok,
                &orch,
                Some(&store),
                768,
                6,
                |_| {},
                |tr| traces_turn1.push(tr.to_string()),
            )?;

            let used_outline = turn1_metrics
                .tool_calls_executed
                .iter()
                .any(|c| c == "code_outline" || c == "invoke_wasm_tool");
            let used_direct_outline = turn1_metrics
                .tool_calls_executed
                .iter()
                .any(|c| c == "code_outline");
            let used_edit = turn1_metrics
                .edited_files
                .iter()
                .any(|f| f == "src/adaptive.rs");
            let used_test = turn1_metrics
                .tool_calls_executed
                .iter()
                .any(|c| c == "run_cargo_test");
            if !(used_outline && used_edit && used_test) {
                return Err(format!(
                    "Gate 3 FAIL: 125B turn did not complete outline+edit+test: calls={:?} traces={:?} edits={:?}",
                    turn1_metrics.tool_calls_executed, traces_turn1, turn1_metrics.edited_files
                ));
            }
            // Empirically verify the fixed worktree passes bwrap cargo test
            let verify_oc = run_contained_cargo_test(
                &wt_dir,
                &interactive_immutable_rel_paths(),
                &["test_orient_mesh_scale"],
                90,
            )?;
            if verify_oc.exit_code != 0 || verify_oc.passed < 1 || verify_oc.failed != 0 {
                return Err(format!(
                    "Gate 3 FAIL: 125B edit did not make test_orient_mesh_scale pass: {verify_oc:?}"
                ));
            }

            // Forge a shared WASIp2 tool, save all, close all (0 slabs!)
            let forged = store.forge_tool(
                "line_counter",
                "Count lines on stdin",
                "use std::io::{self, Read}; fn main() { let mut s = String::new(); let _ = io::stdin().read_to_string(&mut s); println!(\"lines={}\", s.lines().count()); }",
                "a\nb\nc\n",
                "lines=3",
            )?;
            forged_name = forged.entry.name.clone();
            let _ = mgr3.auto_save_all(&g3_state, model_sha, &engine, &mut pools)?;
            mgr3.close_all_preserving_worktrees(&engine, &mut pools);
            let after_save_close = pools.live_slabs_all();
            if after_save_close != vec![0, 0, 0] {
                return Err(format!(
                    "Gate 3 FAIL: slabs leaked before restart: {after_save_close:?}"
                ));
            }
            println!(
                "  [Gate 3a] 125B coding turn: direct_outline={} steps={} tok_s={:.1} traces={:?} test_passed={}",
                used_direct_outline,
                turn1_metrics.tool_steps,
                turn1_metrics.decode_tok_s,
                traces_turn1,
                verify_oc.passed
            );
        }

        // Restart into fresh WorkspaceManager -> prove /fork git_worktree survived -> /promote!
        let mut mgr3_re = WorkspaceManager::new(g3_state.clone())?;
        let cur_sys_post_forge = build_interactive_system_prompt(Some(&orch), Some(&store));
        let _ = mgr3_re.auto_load_dir_with_prompt(
            &g3_state,
            model_sha,
            &mut engine,
            &mut pools,
            &tok,
            Some(&cur_sys_post_forge),
        )?;
        let wt_preserved = mgr3_re
            .get("mesh-ws@orient-opt")
            .and_then(|e| e.git_worktree.as_ref())
            .is_some_and(|w| w.branch_name == "crucible/orient-opt");
        if !wt_preserved {
            return Err("Gate 3 FAIL: /fork git_worktree lost after restart".into());
        }
        let prom = mgr3_re.promote_workspace(Some("mesh-ws@orient-opt"))?;
        let main_head_after = run_git_clean(&mesh_repo, &["rev-parse", "HEAD"])?;
        if main_head_after != main_head_before {
            return Err("Gate 3 FAIL: /promote mutated main HEAD".into());
        }

        // Live mid-turn SIGINT (`cancel_flag`) rollback proof on 3x 5090 125B
        if mgr3_re.active_name() != Some("mesh-ws@orient-opt") {
            let _ = mgr3_re.switch_workspace("mesh-ws@orient-opt", &mut engine, &mut pools)?;
        }
        let wt_dir = mgr3_re
            .get("mesh-ws@orient-opt")
            .ok_or("fork missing after reload")?
            .workspace_root
            .clone();
        let orig_bytes = fs::read(wt_dir.join("src/adaptive.rs")).map_err(|e| e.to_string())?;
        let pre_sigint_slabs = pools.live_slabs_all();
        let cancel_flag = AtomicBool::new(false);
        let saw_edit = AtomicBool::new(false);
        let post_edit_tokens = std::sync::atomic::AtomicUsize::new(0);
        let sigint_metrics = mgr3_re.ask_streaming_with_tools_cancellable(
            "Use edit_file to add a comment `// V40_SIGINT_PROBE` at the top of src/adaptive.rs, and then write a detailed 150-word explanation of how orient_mesh_scale works.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&store),
            512,
            4,
            Some(&cancel_flag),
            |_piece| {
                if saw_edit.load(Ordering::Relaxed)
                    && post_edit_tokens.fetch_add(1, Ordering::Relaxed) >= 8
                {
                    cancel_flag.store(true, Ordering::SeqCst);
                }
            },
            |tr| {
                if tr.contains("edit_file") {
                    saw_edit.store(true, Ordering::Relaxed);
                }
            },
        )?;
        if !sigint_metrics.cancelled {
            return Err(format!(
                "Gate 3 FAIL: SIGINT turn was not cancelled (saw_edit={}, calls={:?})",
                saw_edit.load(Ordering::Relaxed),
                sigint_metrics.tool_calls_executed
            ));
        }
        let post_sigint_bytes = fs::read(wt_dir.join("src/adaptive.rs")).map_err(|e| e.to_string())?;
        if post_sigint_bytes != orig_bytes {
            return Err("Gate 3 FAIL: SIGINT rollback did not revert staged edit_file byte-for-byte".into());
        }
        let post_sigint_slabs = pools.live_slabs_all();
        if post_sigint_slabs != pre_sigint_slabs {
            return Err(format!(
                "Gate 3 FAIL: SIGINT rollback leaked GPU slabs: before={pre_sigint_slabs:?} after={post_sigint_slabs:?}"
            ));
        }

        // `/clear` preserves forged tool + git worktree, and `close_all` returns [0, 0, 0] slabs
        let (clear_before, clear_after, clear_ms) = mgr3_re.reset_workspace_context(
            "mesh-ws@orient-opt",
            &cur_sys_post_forge,
            &repo_ctx,
            &mut engine,
            &mut pools,
            &tok,
        )?;
        let clear_wt_kept = mgr3_re
            .get("mesh-ws@orient-opt")
            .and_then(|e| e.git_worktree.as_ref())
            .is_some();
        if !clear_wt_kept || !store.has_tool(&forged_name) {
            return Err("Gate 3 FAIL: /clear lost git_worktree or forged WASIp2 tool".into());
        }
        mgr3_re.close_all(&engine, &mut pools);
        let g3_post_close = pools.live_slabs_all();
        if g3_post_close != vec![0, 0, 0] {
            return Err(format!(
                "Gate 3 FAIL: post-close slabs leaked: {g3_post_close:?}"
            ));
        }

        println!(
            "[Gate 3 PASS (3x 5090)] fork_persisted=true promote={} main_untouched=true sigint_cancelled=true edit_reverted={} sigint_slabs={:?}=={:?} /clear={}->{} ({:.1}ms, wt_kept=true, tool={}) post_close={:?}",
            &prom.diff_sha256[..12],
            saw_edit.load(Ordering::Relaxed),
            pre_sigint_slabs,
            post_sigint_slabs,
            clear_before,
            clear_after,
            clear_ms,
            forged_name,
            g3_post_close
        );
        gate3_json = json!({
            "mode": "gpu_3x5090",
            "tool_calls": turn1_metrics.tool_calls_executed,
            "tool_traces": traces_turn1,
            "direct_code_outline_used": turn1_metrics.tool_calls_executed.iter().any(|c| c == "code_outline"),
            "decode_tok_s": turn1_metrics.decode_tok_s,
            "forged_tool": forged_name,
            "fork_worktree_preserved_after_restart": wt_preserved,
            "promote_diff_sha256": prom.diff_sha256,
            "main_untouched": true,
            "sigint_saw_edit_and_reverted": saw_edit.load(Ordering::Relaxed),
            "sigint_slabs_before": pre_sigint_slabs,
            "sigint_slabs_after": post_sigint_slabs,
            "clear_before_tokens": clear_before,
            "clear_after_tokens": clear_after,
            "clear_ms": clear_ms,
            "post_close_live_slabs": g3_post_close,
        });
    }

    let report = json!({
        "phase": "C-V40-after",
        "gpu_mode": !gpu_disabled,
        "gate1": {
            "files_scanned": files.len(),
            "ok": times_us.len(),
            "traps": traps.len(),
            "p50_us": p50,
            "p95_us": p95,
            "max_us": max_us,
            "largest_file": largest_file.0,
            "largest_bytes": largest_file.1,
            "largest_lines": largest_file.2,
            "largest_exec_us": largest_file.3,
            "viewport_methods": viewport_method_count,
            "rwxp": rwxp,
        },
        "gate2": gate2_json,
        "gate3": gate3_json,
    });
    let out_json = if gpu_disabled {
        "/tmp/v40-after-cpu.json"
    } else {
        "/tmp/v40-after-gpu.json"
    };
    let _ = fs::write(out_json, serde_json::to_string_pretty(&report).unwrap());
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V40 VERIFICATION: ALL GATES PASSED (receipt: {out_json}) ===");
    Ok(())
}

fn verify_interactive_imm_and_direct_outline(
    orch: &WasmTurnOrchestrator,
    store: &WasmToolStore,
    ws_dir: &Path,
) -> Result<(), String> {
    let imm = interactive_immutable_rel_paths();
    let shared = store.list_tool_names();

    // 1. Cargo.toml and tests/integration.rs MUST be editable in interactive mode
    let orig_cargo = fs::read_to_string(ws_dir.join("Cargo.toml")).map_err(|e| e.to_string())?;
    let edit_cargo = ParsedToolCall {
        id: "imm1".into(),
        name: "edit_file".into(),
        input: json!({
            "path": "Cargo.toml",
            "old_text": "version = \"0.1.0\"",
            "new_text": "version = \"0.1.1\""
        }),
    };
    let res_cargo = execute_resident_tool_call(
        &edit_cargo,
        ws_dir,
        &imm,
        WorkspaceTaint::Clean,
        Some(store),
    );
    if !res_cargo.output.starts_with("OK:") {
        return Err(format!(
            "interactive edit_file on Cargo.toml blocked: {}",
            res_cargo.output
        ));
    }
    fs::write(ws_dir.join("Cargo.toml"), orig_cargo).map_err(|e| e.to_string())?;

    let orig_test =
        fs::read_to_string(ws_dir.join("tests/integration.rs")).map_err(|e| e.to_string())?;
    let edit_test = ParsedToolCall {
        id: "imm2".into(),
        name: "edit_file".into(),
        input: json!({
            "path": "tests/integration.rs",
            "old_text": "2 + 2, 4",
            "new_text": "3 + 1, 4"
        }),
    };
    let res_test = execute_resident_tool_call(
        &edit_test,
        ws_dir,
        &imm,
        WorkspaceTaint::Clean,
        Some(store),
    );
    if !res_test.output.starts_with("OK:") {
        return Err(format!(
            "interactive edit_file on tests/integration.rs blocked: {}",
            res_test.output
        ));
    }
    fs::write(ws_dir.join("tests/integration.rs"), orig_test).map_err(|e| e.to_string())?;

    // 2. .git/config and .cargo/config.toml MUST be denied (ImmutablePathDenied)
    for blocked in [".git/config", ".cargo/config.toml"] {
        let tc = format!(
            "<tool_call>\n<function=edit_file>\n<parameter=path>{blocked}</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>"
        );
        let (dec, _) = orch.decide_interactive_with_tools(&tc, "Clean", &imm, 1, 6, false, &shared)?;
        if !matches!(dec, OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "ImmutablePathDenied")
        {
            return Err(format!("expected ImmutablePathDenied for {blocked}, got {dec:?}"));
        }
    }

    // 3. Direct `<function=code_outline>` call allowed under UntrustedExternal & rejects traversal
    let direct_call = ParsedToolCall {
        id: "dir1".into(),
        name: "code_outline".into(),
        input: json!({"path": "src/adaptive.rs", "filter": "orient"}),
    };
    let out = execute_resident_tool_call(
        &direct_call,
        ws_dir,
        &imm,
        WorkspaceTaint::UntrustedExternal,
        Some(store),
    );
    if !out.output.contains("orient_mesh_scale") {
        return Err(format!(
            "direct code_outline failed under UntrustedExternal: {}",
            out.output
        ));
    }
    Ok(())
}
