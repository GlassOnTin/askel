//! Crucible V42 Verification: Meta `WASIp2` Tool Inspection, Monotonic Regression Ratcheting,
//! Source/Test Signature Integrity, Rollback, Default `Qwen4` GPU Routing, and Live `Qwen4-35B-A3B`
//! Autonomous Tool Self-Upgrade (`crucible-v42-verify`).
//!
//! Modes:
//! - CPU-CI (`CUDA_VISIBLE_DEVICES=""`): runs Gate 1 at `0 MiB` VRAM (`0` `rwxp`, `0` `libcuda`).
//! - Live Single-5090 (`CUDA_VISIBLE_DEVICES="0"` or unset when RTX 5090 + `Qwen4-35B-A3B` exist):
//!   runs Gate 1 + Gate 2 (live `Qwen4-35B-A3B-UD-Q4_K_XL` inspecting an existing `WASIp2` tool via
//!   `list_wasm_tools(name=...)`, upgrading it in-place via `forge_wasm_tool` under the monotonic
//!   regression ratchet, invoking the hot-swapped `v2` tool on workspace code, verifying `0.000e0`
//!   CoW logit rollback, rolling back `v2 -> v1` via `rollback_tool`, and verifying `[0]` slabs).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::{
    build_compact_repo_context, discover_artifact, discover_model, parse_interactive_line,
    resolve_gpu_topology_for_model, select_best_model, DiscoveredModel, GpuTopology, SlashCommand,
    ToolsSubcommand,
};
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::{WasmToolStore, WasmToolTestCase};
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn make_call(name: &str, input: Value) -> ParsedToolCall {
    ParsedToolCall {
        id: "v42-call".to_string(),
        name: name.to_string(),
        input,
    }
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    let ws = tmp.join("gate1-ws");
    fs::create_dir_all(ws.join("src")).map_err(|e| e.to_string())?;
    fs::write(ws.join("src/lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
        .map_err(|e| e.to_string())?;
    let imm = interactive_immutable_rel_paths();

    // 1. Zero-new-tool-names check on `agent-orchestrator.wasm`
    let orch = WasmTurnOrchestrator::load_default()?;
    let store_dir = tmp.join("gate1-tools");
    let store = WasmToolStore::open(store_dir.clone())?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    if !sys_prompt.contains("list_wasm_tools(name?, start_line?, end_line?)") {
        return Err(format!(
            "Gate 1 FAIL: system prompt missing overloaded list_wasm_tools signature:\n{sys_prompt}"
        ));
    }
    for forbidden in [
        "inspect_wasm_tool",
        "rollback_wasm_tool",
        "read_wasm_tool",
        "edit_wasm_tool",
    ] {
        if sys_prompt.contains(forbidden) {
            return Err(format!(
                "Gate 1 FAIL: minimalistic zero-new-tool-name rule violated by '{forbidden}'"
            ));
        }
    }

    // 2. Built-in tools (`code_outline`, `statement-parse`) expose v2 provenance, fuel, and source
    let list_out = execute_resident_tool_call(
        &make_call("list_wasm_tools", json!({})),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !list_out.output.contains("code_outline (v1,")
        || !list_out.output.contains("2 test(s)")
        || !list_out.output.contains("src=yes")
        || !list_out.output.contains("statement-parse (v1,")
    {
        return Err(format!(
            "Gate 1 FAIL: list_wasm_tools summary missing v2 built-in provenance:\n{}",
            list_out.output
        ));
    }

    let inspect_co = execute_resident_tool_call(
        &make_call(
            "list_wasm_tools",
            json!({ "name": "code_outline", "start_line": 1, "end_line": 25 }),
        ),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !inspect_co.output.contains("WASIp2 tool: code_outline (v1, sig_v2)")
        || !inspect_co.output.contains("net_imports=0, fs_imports=0")
        || !inspect_co.output.contains("2 regression case(s)")
        || !inspect_co.output.contains("rust_source [lines 1..25 of")
    {
        return Err(format!(
            "Gate 1 FAIL: list_wasm_tools(code_outline) missing expected inspection fields:\n{}",
            inspect_co.output
        ));
    }

    // 3. Forge v1, reject breaking v2 via monotonic ratchet, promote additive v2, tamper-check, rollback
    let src_v1 = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    println!("fn={fns}");
}
"#;
    let forge_v1 = execute_resident_tool_call(
        &make_call(
            "forge_wasm_tool",
            json!({
                "name": "item_audit",
                "description": "Count fn items on stdin",
                "rust_source": src_v1,
                "test_input": "fn a() {}\npub fn b() {}\n",
                "expected_output_substr": "fn=2",
            }),
        ),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !forge_v1.output.starts_with("OK:") || !forge_v1.output.contains("(v1,") {
        return Err(format!("Gate 1 FAIL: forge v1 failed: {}", forge_v1.output));
    }
    let v1_entry = store.inspect_tool("item_audit")?.entry;

    // Breaking v2 changes `fn=` -> `functions=`, breaking v1's test case
    let src_v2_breaking = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    println!("functions={fns}");
}
"#;
    let forge_bad = execute_resident_tool_call(
        &make_call(
            "forge_wasm_tool",
            json!({
                "name": "item_audit",
                "description": "Breaking output key rename",
                "rust_source": src_v2_breaking,
                "test_input": "fn z() {}\n",
                "expected_output_substr": "functions=1",
            }),
        ),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !forge_bad.output.contains("RegressionRatchetFailed") {
        return Err(format!(
            "Gate 1 FAIL: breaking v2 was not rejected by monotonic ratchet: {}",
            forge_bad.output
        ));
    }
    if store.inspect_tool("item_audit")?.entry.sha256 != v1_entry.sha256 {
        return Err("Gate 1 FAIL: failed v2 upgrade mutated active v1 entry".into());
    }

    // Valid additive v2 keeps `fn=` and adds `struct=` plus extra test_cases
    let src_v2_ok = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let fns = s.matches("fn ").count();
    let structs = s.matches("struct ").count();
    println!("fn={fns} struct={structs}");
}
"#;
    let forge_v2 = execute_resident_tool_call(
        &make_call(
            "forge_wasm_tool",
            json!({
                "name": "item_audit",
                "description": "Count fn and struct items on stdin",
                "rust_source": src_v2_ok,
                "test_input": "struct S;\nfn a() {}\n",
                "expected_output_substr": "fn=1 struct=1",
                "test_cases": [
                    { "input": "struct A;\nstruct B;\n", "expected_output_substr": "fn=0 struct=2" }
                ]
            }),
        ),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !forge_v2.output.starts_with("OK:")
        || !forge_v2.output.contains("(v2,")
        || !forge_v2.output.contains("tests=3 [prior=1]")
    {
        return Err(format!("Gate 1 FAIL: valid v2 upgrade failed: {}", forge_v2.output));
    }
    let v2_entry = store.inspect_tool("item_audit")?.entry;
    if v2_entry.prev_sha256.as_deref() != Some(v1_entry.sha256.as_str()) {
        return Err("Gate 1 FAIL: v2 prev_sha256 does not point to v1".into());
    }

    // 1-byte tamper of `sources/<v2_sha>.rs` -> SourceDigestMismatch
    let src_file = store_dir
        .join("sources")
        .join(format!("{}.rs", v2_entry.sha256));
    let orig_src = fs::read(&src_file).map_err(|e| e.to_string())?;
    let mut bad_src = orig_src.clone();
    bad_src[0] ^= 0x01;
    fs::write(&src_file, &bad_src).map_err(|e| e.to_string())?;
    let tamper_src_out = execute_resident_tool_call(
        &make_call("list_wasm_tools", json!({ "name": "item_audit" })),
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    fs::write(&src_file, &orig_src).map_err(|e| e.to_string())?;
    if !tamper_src_out.output.contains("SourceDigestMismatch") {
        return Err(format!(
            "Gate 1 FAIL: 1-byte .rs tamper did not trigger SourceDigestMismatch: {}",
            tamper_src_out.output
        ));
    }

    // 1-byte tamper of `test_cases` in `index.json` -> InvalidSignature
    let idx_path = store_dir.join("index.json");
    let orig_idx = fs::read_to_string(&idx_path).map_err(|e| e.to_string())?;
    let bad_idx = orig_idx.replace("\"fn=2\"", "\"fn=99\"");
    fs::write(&idx_path, &bad_idx).map_err(|e| e.to_string())?;
    let tamper_idx_err = store
        .forge_tool("item_audit", "bypass attempt", src_v2_ok, "", "")
        .unwrap_err();
    fs::write(&idx_path, &orig_idx).map_err(|e| e.to_string())?;
    if !tamper_idx_err.contains("InvalidSignature") {
        return Err(format!(
            "Gate 1 FAIL: tampered test_cases did not trigger InvalidSignature: {tamper_idx_err}"
        ));
    }

    // CLI `/tools` slash subcommands + atomic rollback v2 -> v1
    if parse_interactive_line("/tools item_audit")
        != Some(SlashCommand::Tools(ToolsSubcommand::Inspect(
            "item_audit".into(),
        )))
        || parse_interactive_line("/tools rollback item_audit")
            != Some(SlashCommand::Tools(ToolsSubcommand::Rollback(
                "item_audit".into(),
            )))
    {
        return Err("Gate 1 FAIL: /tools subcommand parser mismatch".into());
    }
    let rolled = store.rollback_tool("item_audit")?;
    if rolled.version != 1 || rolled.sha256 != v1_entry.sha256 || rolled.test_cases.len() != 1 {
        return Err(format!(
            "Gate 1 FAIL: rollback_tool mismatch: version={} sha={} tests={}",
            rolled.version,
            rolled.sha256,
            rolled.test_cases.len()
        ));
    }

    // 4. Default GPU model preference (`Qwen4-35B-A3B-UD-Q4_K_XL` > `Qwen4-Q8` > `Qwen3.8-125B`)
    let gib = 1024 * 1024 * 1024u64;
    let cands = vec![
        DiscoveredModel {
            path: PathBuf::from("/m/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf"),
            arch: "qwen4exp".into(),
            file_bytes: 105 * gib,
            display_name: "Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged".into(),
            quant_hint: "q4_k".into(),
            source: "test",
        },
        DiscoveredModel {
            path: PathBuf::from("/m/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"),
            arch: "qwen4exp".into(),
            file_bytes: 38 * gib,
            display_name: "Qwen4-35B-A3B-UD-Q8_K_XL".into(),
            quant_hint: "q8_k".into(),
            source: "test",
        },
        DiscoveredModel {
            path: PathBuf::from("/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            arch: "qwen4exp".into(),
            file_bytes: 23 * gib,
            display_name: "Qwen4-35B-A3B-UD-Q4_K_XL".into(),
            quant_hint: "q4_k".into(),
            source: "test",
        },
    ];
    let best = select_best_model(&cands, true).ok_or("select_best_model returned None")?;
    if best.display_name != "Qwen4-35B-A3B-UD-Q4_K_XL" {
        return Err(format!(
            "Gate 1 FAIL: expected Qwen4-35B-A3B-UD-Q4_K_XL as default GPU model, got {}",
            best.display_name
        ));
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] builtins=2(v2_signed) | ratchet=rejected_breaking+accepted_v2(tests=3,fuel={}) | tamper=SourceDigestMismatch+InvalidSignature | rollback=v2->v1 | default_gpu=Qwen4-35B-A3B-UD-Q4_K_XL | rwxp=0 libcuda=0",
        v2_entry.max_selftest_fuel
    );
    Ok(json!({
        "gate1_pass": true,
        "v1_sha256": v1_entry.sha256,
        "v2_sha256": v2_entry.sha256,
        "v2_max_fuel": v2_entry.max_selftest_fuel,
        "default_gpu_model": best.display_name,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn seed_initial_rust_item_audit(store: &WasmToolStore) -> Result<String, String> {
    let v1_src = r#"use std::io::{self, Read};

fn extract_body(raw: &str) -> String {
    let t = raw.trim_start();
    if t.starts_with('{') {
        if let Some(idx) = t.find("\"content\":") {
            let rest = t[idx + 10..].trim_start();
            if let Some( inner ) = rest.strip_prefix('"') {
                let mut out = String::new();
                let mut chars = inner.chars();
                while let Some(c) = chars.next() {
                    if c == '"' {
                        return out;
                    }
                    if c == '\\' {
                        match chars.next() {
                            Some('n') => out.push('\n'),
                            Some('t') => out.push('\t'),
                            Some('r') => out.push('\r'),
                            Some(other) => out.push(other),
                            None => break,
                        }
                    } else {
                        out.push(c);
                    }
                }
                return out;
            }
        }
    }
    raw.to_string()
}

fn main() {
    let mut raw = String::new();
    let _ = io::stdin().read_to_string(&mut raw);
    let body = extract_body(&raw);
    let fn_count = body.matches("fn ").count();
    println!("fn={fn_count}");
}
"#;
    let extra = [WasmToolTestCase {
        input: "{\"input\":\"\",\"path\":\"src/lib.rs\",\"content\":\"pub fn one() {}\\nfn two() {}\\n\"}"
            .to_string(),
        expected_output_substr: "fn=2".to_string(),
    }];
    let forged = store.forge_tool_with_cases(
        "rust_item_audit",
        "Count Rust fn declarations in raw stdin or file JSON",
        v1_src,
        "fn alpha() {}\npub fn beta() {}\n",
        "fn=2",
        &extra,
    )?;
    Ok(forged.entry.sha256)
}

fn run_gate2_live_qwen4(tmp: &Path) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    if !disc.display_name.starts_with("Qwen4-35B-A3B") {
        return Err(format!(
            "Gate 2 FAIL: expected default GPU model to be Qwen4-35B-A3B, got {}",
            disc.display_name
        ));
    }
    let topo = resolve_gpu_topology_for_model(None, None, 3, disc.file_bytes);
    if topo != (GpuTopology::Single { cuda_visible: "0".into() }) {
        return Err(format!(
            "Gate 2 FAIL: expected Single(0) topology for {}, got {topo:?}",
            disc.display_name
        ));
    }

    let cubin_path = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
        .ok_or("target/qwen4_sm120.cubin not found")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    // Prepare workspace with 3 `fn ` items and 2 `struct ` items
    let ws_repo = tmp.join("gate2-repo");
    fs::create_dir_all(ws_repo.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("Cargo.toml"),
        "[package]\nname = \"v42-sample\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub struct Frame {\n    pub id: u32,\n}\n\npub struct Window {\n    pub span: usize,\n}\n\npub fn make_frame(id: u32) -> Frame {\n    Frame { id }\n}\n\npub fn make_window(span: usize) -> Window {\n    Window { span }\n}\n\nfn helper_sum(a: u32, b: u32) -> u32 {\n    a + b\n}\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let v1_sha = seed_initial_rust_item_audit(&store)?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v42-meta",
        ws_repo.clone(),
        interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &repo_ctx,
        &sys_prompt,
        &mut engine,
        &mut pools,
        &tok,
    )?;

    // Capture baseline next-token logits before the multi-step self-upgrade turn for 0.000e0 CoW rollback check
    let probe_tok = tok.encode("Check", true)[0];
    let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

    let prompt = "Inspect the existing shared WASIp2 tool `rust_item_audit` by calling `list_wasm_tools` with `name=\"rust_item_audit\"`. Then upgrade `rust_item_audit` in place with `forge_wasm_tool` so it keeps printing `fn=<N>` (preserving compatibility with its existing regression tests) and appends ` struct=<M>` counting occurrences of `struct `, using test_input `struct Point { x: i32 }\npub fn origin() -> Point { Point { x: 0 } }\n` and expected_output_substr `fn=1 struct=1`. Finally, invoke the upgraded `rust_item_audit` on `src/lib.rs` (`path=\"src/lib.rs\"`) and state both counts.";

    let mut traces: Vec<String> = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        1536,
        8,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    let used_inspect = tm.tool_calls_executed.iter().any(|c| c == "list_wasm_tools");
    let used_forge = tm.tool_calls_executed.iter().any(|c| c == "forge_wasm_tool");
    let used_invoke = tm
        .tool_calls_executed
        .iter()
        .any(|c| c == "rust_item_audit" || c == "invoke_wasm_tool");

    let upgraded = store.inspect_tool("rust_item_audit")?.entry;
    let direct_check = store.invoke_tool(
        "rust_item_audit",
        &fs::read(ws_repo.join("src/lib.rs")).map_err(|e| e.to_string())?,
    )?;

    if !(used_inspect && used_forge && used_invoke) {
        return Err(format!(
            "Gate 2 FAIL: expected list_wasm_tools + forge_wasm_tool + invoke, got calls={:?} traces={traces:?} answer={:?}",
            tm.tool_calls_executed, tm.answer
        ));
    }
    if upgraded.version != 2
        || upgraded.prev_sha256.as_deref() != Some(v1_sha.as_str())
        || upgraded.test_cases.len() < 3
    {
        return Err(format!(
            "Gate 2 FAIL: upgraded entry metadata mismatch: version={} prev={:?} tests={}",
            upgraded.version,
            upgraded.prev_sha256,
            upgraded.test_cases.len()
        ));
    }
    if !direct_check.ok
        || !direct_check.stdout.contains("fn=3")
        || !direct_check.stdout.contains("struct=2")
    {
        return Err(format!(
            "Gate 2 FAIL: upgraded rust_item_audit produced unexpected stdout: {:?}",
            direct_check.stdout
        ));
    }

    // CoW rollback workspace turn and verify 0.000e0 across all 248,320 logits
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: CoW rollback max logit diff {rollback_diff:.3e} != 0.0"
        ));
    }

    // Roll back WASIp2 tool v2 -> v1 and verify v1 restored
    let rolled_tool = store.rollback_tool("rust_item_audit")?;
    if rolled_tool.version != 1 || rolled_tool.sha256 != v1_sha {
        return Err(format!(
            "Gate 2 FAIL: tool rollback mismatch: v={} sha={}",
            rolled_tool.version, rolled_tool.sha256
        ));
    }

    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} traces={traces:?} | v1->v2(tests={},fuel={}) stdout={:?} | cow_rollback={rollback_diff:.3e} | tool_rollback=v2->v1 | slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        upgraded.test_cases.len(),
        upgraded.max_selftest_fuel,
        direct_check.stdout.trim(),
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "traces": traces,
        "v1_sha256": v1_sha,
        "v2_sha256": upgraded.sha256,
        "v2_tests": upgraded.test_cases.len(),
        "v2_max_fuel": upgraded.max_selftest_fuel,
        "v2_stdout": direct_check.stdout.trim(),
        "answer": tm.answer.trim(),
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Single-5090 Qwen4"
    };
    println!("=== Crucible V42 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v42-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v42-after-cpu.json"
    } else {
        "/tmp/v42-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V42",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V42 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
