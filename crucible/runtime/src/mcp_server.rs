//! Native Streamable HTTP `MCP` server (`Shared Observable Presence` + Four-Tier Consent Ladder).
//!
//! Exposes JSON-RPC 2.0 over HTTP/1.1 (`POST /mcp`, `Mcp-Session-Id`, `202 Accepted` on
//! notifications, `GET /healthz`, `DELETE /mcp`) with zero external HTTP framework dependencies.
//!
//! In Horizon 3 Stage C (`V10`), `crucible-runtime serve --model <path.gguf>` backs named
//! KV-cache apps and branches with real [`QwenModel`] neural KV slabs stored in `SlabStore`
//! (`mmap(MADV_HUGEPAGE)` DDR5 + raw Linux `io_uring` NVMe), supporting live autoregressive
//! `generate` (with optional `AVX-512` JSON grammar masking), real neural canary `compact_ledger`,
//! O(1) CoW neural `fork_branch`/`rollback_branch`, and cold-process restart manifest wake.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{
    validate_jsonl, ForkRole, Message, OracleVerdict, PairKind, ToolCall, TrajectoryRecord,
    SCHEMA_VERSION,
};

use crate::bridge::{BridgeDescriptor, BridgeRegistry};
use crate::consent::ConsentEnforcer;
use crate::gguf::{GgufFile, QwenBpeTokenizer};
use crate::grammar::{CompiledSchema, JsonPda, VocabGrammarIndex};
use crate::qwen_engine::{
    argmax_f32, manifest_path, save_cold_manifest, wake_or_rebuild_app, ColdWakeOutcome,
    NeuralKvBranch, QwenModel,
};
use crate::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crate::sha256::{digest_to_hex, sha256_bytes, Sha256};
use crate::simd_tok::BpeTokenizer;
use crate::studio_ui::StudioEngine;
use crate::state_tree::{DomainCanary, HybridStateTree, LedgerEntry, LedgerEntryKind};

/// Telemetry returned when attaching a real GGUF neural backend to [`CrucibleRuntime`].
#[derive(Debug, Clone)]
pub struct NeuralAttachReport {
    pub model_name: String,
    pub model_sha256: String,
    pub vocab_size: usize,
    pub n_layer: usize,
    pub woke_from_nvme: bool,
    pub cold_wake_ms: f64,
    pub cold_wake_slabs: usize,
    pub cold_wake_io_uring_sqes: u64,
    pub head_tokens_committed: usize,
    pub json_allowed_tokens: usize,
}

/// Live neural GGUF engine backing `CrucibleRuntime` apps and branches.
pub struct NeuralBackend {
    pub model: Arc<QwenModel>,
    pub tokenizer: QwenBpeTokenizer,
    pub grammar_index: VocabGrammarIndex,
    pub slab_dir: Option<PathBuf>,
    /// Maps active `branch_id` -> real content-addressed CoW [`NeuralKvBranch`].
    pub branch_kv: BTreeMap<String, NeuralKvBranch>,
    pub woke_from_nvme: bool,
    pub cold_wake_ms: f64,
    pub cold_wake_slabs: usize,
    pub cold_wake_io_uring_sqes: u64,
    pub cold_wake_prev_logits_sha256: Option<String>,
}

/// Neural canary prompt checked by real greedy decoding before promoting a compacted ledger.
#[derive(Debug, Clone)]
pub struct NeuralCanary {
    pub name: String,
    pub prompt: String,
    pub expected_substring: String,
    pub max_tokens: usize,
}

pub struct RuntimeInner {
    pub tree: HybridStateTree,
    pub consent: ConsentEnforcer,
    pub bridges: BridgeRegistry,
    pub tokenizer: BpeTokenizer,
    pub neural: Option<NeuralBackend>,
    pub sessions: BTreeSet<String>,
    pub next_session_seq: u64,
}

/// Shared resident runtime state served over native Streamable HTTP `MCP` + Studio UI (`GET /`).
pub struct CrucibleRuntime {
    pub inner: Mutex<RuntimeInner>,
    pub sandbox: Arc<Wasip2Sandbox>,
    pub studio: Mutex<StudioEngine>,
}

/// Render an app's active Canonical Replay Ledger deterministically into neural prompt text.
pub fn render_ledger_text(app_name: &str, entries: &[LedgerEntry]) -> String {
    let mut s = format!("[Crucible Canonical Replay Ledger: {app_name}]\n");
    for e in entries {
        s.push_str(&format!("- {}: {}\n", e.key, e.content));
    }
    s
}

fn logits_sha256_hex(logits: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in logits {
        h.update(&v.to_le_bytes());
    }
    digest_to_hex(&h.finalize())
}

impl CrucibleRuntime {
    pub fn new(
        tree: HybridStateTree,
        consent: ConsentEnforcer,
        bridges: BridgeRegistry,
        sandbox: Arc<Wasip2Sandbox>,
    ) -> Self {
        let studio = StudioEngine::new("crucible-runtime (local CPU / W^X WASIp2)", None)
            .expect("StudioEngine init");
        Self {
            inner: Mutex::new(RuntimeInner {
                tree,
                consent,
                bridges,
                tokenizer: BpeTokenizer::default_crucible(),
                neural: None,
                sessions: BTreeSet::new(),
                next_session_seq: 1,
            }),
            sandbox,
            studio: Mutex::new(studio),
        }
    }

    pub fn set_studio_backend_label(&self, label: impl Into<String>) {
        if let Ok(mut s) = self.studio.lock() {
            s.backend_label = label.into();
        }
    }

    /// Attach a real zero-copy `mmap` GGUF model (`Qwen2.5` `Q8_0`) to this resident runtime.
    ///
    /// For each registered app (e.g. `app/fieldsmith`), if a persisted `ColdAppManifest` exists
    /// in `slab_dir`, wakes directly from raw Linux `io_uring` NVMe slabs (`0` re-prefill tokens);
    /// otherwise compiles the app's Canonical Replay Ledger into real neural KV slabs and flushes
    /// them to NVMe.
    pub fn attach_neural_model(
        &self,
        model_path: &Path,
        slab_dir: Option<PathBuf>,
        threads: usize,
    ) -> Result<NeuralAttachReport, String> {
        let gguf = Arc::new(GgufFile::open(model_path)?);
        let tokenizer = QwenBpeTokenizer::from_gguf(&gguf)?;
        let model = Arc::new(QwenModel::from_gguf(gguf, threads)?);
        let grammar_index = VocabGrammarIndex::from_tokenizer(&tokenizer, model.cfg.vocab_size);
        let json_allowed_tokens = grammar_index.vocab_size;

        let mut g = self.inner.lock().expect("runtime lock");
        let slabs = Arc::clone(&g.tree.slabs);
        let app_names: Vec<String> = g.tree.apps.keys().cloned().collect();

        let mut branch_kv = BTreeMap::new();
        let mut woke_from_nvme = false;
        let mut cold_wake_ms = 0.0f64;
        let mut cold_wake_slabs = 0usize;
        let mut cold_wake_io_uring_sqes = 0u64;
        let mut cold_wake_prev_logits_sha256 = None;
        let mut head_tokens_committed = 0usize;

        for app_name in app_names {
            let head_branch_id = g.tree.apps[&app_name].head_branch_id.clone();
            let ledger_text = render_ledger_text(&app_name, &g.tree.apps[&app_name].active_ledger);

            // Check if a cold manifest already exists in slab_dir for this app!
            let has_manifest = slab_dir
                .as_ref()
                .map(|d| manifest_path(d, &app_name).exists())
                .unwrap_or(false);

            let kv = if has_manifest {
                let dir = slab_dir.as_ref().unwrap();
                let (kv_woke, outcome, _logits_opt) = wake_or_rebuild_app(
                    dir,
                    &app_name,
                    &model,
                    &tokenizer,
                    Arc::clone(&slabs),
                )?;
                match outcome {
                    ColdWakeOutcome::WokeFromNvme {
                        wake_ms,
                        slabs_hydrated,
                        io_uring_sqes,
                        prev_logits_sha256,
                        ..
                    } => {
                        woke_from_nvme = true;
                        cold_wake_ms = wake_ms;
                        cold_wake_slabs = slabs_hydrated;
                        cold_wake_io_uring_sqes = io_uring_sqes;
                        cold_wake_prev_logits_sha256 = Some(prev_logits_sha256);
                    }
                    ColdWakeOutcome::RebuiltOnCheckpointSwap {
                        rebuild_ms,
                        new_slabs_committed,
                        ..
                    } => {
                        cold_wake_ms = rebuild_ms;
                        cold_wake_slabs = new_slabs_committed;
                    }
                }
                kv_woke
            } else {
                let tokens = tokenizer.encode(&ledger_text, false);
                let mut kv_new =
                    NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
                let logits = model.prefill(&tokens, &mut kv_new)?;
                kv_new.commit_all_tails()?;
                if let Some(ref dir) = slab_dir {
                    let _ = save_cold_manifest(
                        dir,
                        &model,
                        &app_name,
                        &ledger_text,
                        &mut kv_new,
                        &logits,
                    )?;
                }
                kv_new
            };

            head_tokens_committed = kv.tokens_committed;
            if let Some(app) = g.tree.apps.get_mut(&app_name) {
                app.model_sha256 = model.model_sha256().to_string();
                app.compiled_cache_key.0 = model.model_sha256().to_string();
            }
            if let Some(br) = g.tree.branches.get_mut(&head_branch_id) {
                br.model_sha256 = model.model_sha256().to_string();
                br.tokens_committed = kv.tokens_committed as u32;
            }
            branch_kv.insert(head_branch_id, kv);
        }

        let report = NeuralAttachReport {
            model_name: model.cfg.name.clone(),
            model_sha256: model.model_sha256().to_string(),
            vocab_size: model.cfg.vocab_size,
            n_layer: model.cfg.n_layer,
            woke_from_nvme,
            cold_wake_ms,
            cold_wake_slabs,
            cold_wake_io_uring_sqes,
            head_tokens_committed,
            json_allowed_tokens,
        };

        g.neural = Some(NeuralBackend {
            model,
            tokenizer,
            grammar_index,
            slab_dir,
            branch_kv,
            woke_from_nvme,
            cold_wake_ms,
            cold_wake_slabs,
            cold_wake_io_uring_sqes,
            cold_wake_prev_logits_sha256,
        });

        Ok(report)
    }

    fn new_session_id(&self) -> String {
        let mut g = self.inner.lock().expect("runtime lock");
        let seq = g.next_session_seq;
        g.next_session_seq += 1;
        let hash = digest_to_hex(&sha256_bytes(format!("crucible-mcp-sid-{seq}").as_bytes()));
        let sid = format!("crucible-{seq}-{}", &hash[..12]);
        g.sessions.insert(sid.clone());
        sid
    }

    fn drop_session(&self, sid: &str) {
        if let Ok(mut g) = self.inner.lock() {
            g.sessions.remove(sid);
        }
    }

    fn handle_jsonrpc(&self, req: &Json, session_id: Option<&str>) -> (u16, Option<String>, Option<Json>) {
        let Some(obj) = req.as_obj() else {
            return (
                400,
                None,
                Some(jsonrpc_error(&Json::Null, -32600, "invalid JSON-RPC object")),
            );
        };
        let method = obj.get("method").and_then(Json::as_str).unwrap_or("");
        let id = obj.get("id").cloned();

        // Streamable HTTP MCP: notifications (no `id`) receive `202 Accepted` with empty body.
        if id.is_none() {
            return (202, session_id.map(ToString::to_string), None);
        }
        let req_id = id.unwrap();
        let params = obj
            .get("params")
            .and_then(Json::as_obj)
            .cloned()
            .unwrap_or_default();

        match method {
            "initialize" => {
                let sid = session_id
                    .map(ToString::to_string)
                    .unwrap_or_else(|| self.new_session_id());
                let mut res = BTreeMap::new();
                res.insert("protocolVersion".into(), Json::Str("2025-03-26".into()));
                let mut caps = BTreeMap::new();
                caps.insert("tools".into(), Json::Object(BTreeMap::new()));
                res.insert("capabilities".into(), Json::Object(caps));
                let mut info = BTreeMap::new();
                info.insert("name".into(), Json::Str("crucible-runtime".into()));
                info.insert("version".into(), Json::Str("0.1.0".into()));
                res.insert("serverInfo".into(), Json::Object(info));
                (200, Some(sid), Some(jsonrpc_result(&req_id, Json::Object(res))))
            }
            "tools/list" => {
                let mut res = BTreeMap::new();
                res.insert("tools".into(), Json::Array(tool_definitions()));
                (200, session_id.map(ToString::to_string), Some(jsonrpc_result(&req_id, Json::Object(res))))
            }
            "tools/call" => {
                let tool_name = params
                    .get("name")
                    .and_then(Json::as_str)
                    .unwrap_or("");
                let args = params
                    .get("arguments")
                    .and_then(Json::as_obj)
                    .cloned()
                    .unwrap_or_default();
                let (is_err, payload) = self.dispatch_tool(tool_name, &args);
                let mut text_item = BTreeMap::new();
                text_item.insert("type".into(), Json::Str("text".into()));
                text_item.insert("text".into(), Json::Str(payload.to_compact_string()));

                let mut res = BTreeMap::new();
                res.insert("content".into(), Json::Array(vec![Json::Object(text_item)]));
                res.insert("isError".into(), Json::Bool(is_err));
                (200, session_id.map(ToString::to_string), Some(jsonrpc_result(&req_id, Json::Object(res))))
            }
            other => (
                200,
                session_id.map(ToString::to_string),
                Some(jsonrpc_error(&req_id, -32601, &format!("method not found: {other}"))),
            ),
        }
    }

    fn dispatch_tool(&self, tool: &str, args: &BTreeMap<String, Json>) -> (bool, Json) {
        let s_arg = |k: &str| args.get(k).and_then(Json::as_str).map(ToString::to_string);
        let u_arg = |k: &str| {
            args.get(k).and_then(|v| match v {
                Json::Number(n) => Some(*n as u64),
                _ => None,
            })
        };
        let b_arg = |k: &str| args.get(k).and_then(Json::as_bool);

        match tool {
            // ---------------- Tier 1 (Observe) ----------------
            "list_apps" => {
                let mut g = self.inner.lock().unwrap();
                let _ = g.consent.authorize_tier1("list_apps", "*");
                let neural_enabled = g.neural.is_some();
                let woke_from_nvme = g.neural.as_ref().map(|n| n.woke_from_nvme).unwrap_or(false);
                let items: Vec<Json> = g
                    .tree
                    .apps
                    .values()
                    .map(|a| {
                        let mut m = BTreeMap::new();
                        m.insert("name".into(), Json::Str(a.name.clone()));
                        m.insert("profile".into(), Json::Str(a.profile.name.into()));
                        m.insert("kv_layers".into(), Json::Number(a.profile.kv_layers as f64));
                        m.insert("ssm_layers".into(), Json::Number(a.profile.ssm_layers as f64));
                        m.insert("model_sha256".into(), Json::Str(a.model_sha256.clone()));
                        m.insert("ledger_hash".into(), Json::Str(a.compiled_cache_key.1.clone()));
                        m.insert("head_branch".into(), Json::Str(a.head_branch_id.clone()));
                        m.insert("raw_ledger_entries".into(), Json::Number(a.raw_ledger.len() as f64));
                        m.insert("active_ledger_entries".into(), Json::Number(a.active_ledger.len() as f64));
                        m.insert("compaction_generation".into(), Json::Number(a.compaction_generation as f64));
                        m.insert("checkpoint_rebuilds".into(), Json::Number(a.checkpoint_rebuild_count as f64));
                        m.insert("neural_enabled".into(), Json::Bool(neural_enabled));
                        m.insert("woke_from_nvme".into(), Json::Bool(woke_from_nvme));
                        if let Some(ref nb) = g.neural {
                            if let Some(nkv) = nb.branch_kv.get(&a.head_branch_id) {
                                m.insert(
                                    "neural_tokens_committed".into(),
                                    Json::Number(nkv.tokens_committed as f64),
                                );
                                m.insert(
                                    "neural_kv_slabs".into(),
                                    Json::Number(nkv.total_committed_slabs() as f64),
                                );
                            }
                        }
                        Json::Object(m)
                    })
                    .collect();
                let mut out = BTreeMap::new();
                out.insert("apps".into(), Json::Array(items));
                (false, Json::Object(out))
            }
            "inspect_tree" => {
                let target_app = s_arg("app_name");
                let mut g = self.inner.lock().unwrap();
                let _ = g
                    .consent
                    .authorize_tier1("inspect_tree", target_app.as_deref().unwrap_or("*"));
                let branches: Vec<Json> = g
                    .tree
                    .branches
                    .values()
                    .filter(|b| target_app.as_deref().map(|a| a == b.app_name).unwrap_or(true))
                    .map(|b| {
                        let mut m = BTreeMap::new();
                        m.insert("branch_id".into(), Json::Str(b.branch_id.clone()));
                        m.insert("app_name".into(), Json::Str(b.app_name.clone()));
                        m.insert(
                            "parent_id".into(),
                            b.parent_id.clone().map(Json::Str).unwrap_or(Json::Null),
                        );
                        m.insert("status".into(), Json::Str(b.status.as_str().into()));
                        m.insert("tokens_committed".into(), Json::Number(b.tokens_committed as f64));
                        m.insert("kv_layers".into(), Json::Number(b.kv_layers.len() as f64));
                        m.insert("total_kv_pages".into(), Json::Number(b.total_kv_pages() as f64));
                        m.insert("ssm_layers".into(), Json::Number(b.ssm_layers.len() as f64));
                        m.insert("state_fingerprint".into(), Json::Str(b.state_fingerprint()));
                        if let Some(ref nb) = g.neural {
                            if let Some(nkv) = nb.branch_kv.get(&b.branch_id) {
                                m.insert(
                                    "neural_tokens_committed".into(),
                                    Json::Number(nkv.tokens_committed as f64),
                                );
                                m.insert(
                                    "neural_kv_slabs".into(),
                                    Json::Number(nkv.total_committed_slabs() as f64),
                                );
                            }
                        }
                        Json::Object(m)
                    })
                    .collect();
                let st = g.tree.slabs.stats();
                let mut slab_obj = BTreeMap::new();
                slab_obj.insert("live_slab_count".into(), Json::Number(st.live_slab_count as f64));
                slab_obj.insert("live_unique_bytes".into(), Json::Number(st.live_unique_bytes as f64));
                slab_obj.insert("reclaimed_slabs".into(), Json::Number(st.reclaimed_slabs as f64));
                slab_obj.insert("dedup_hits".into(), Json::Number(st.dedup_hits as f64));
                slab_obj.insert("madv_hugepage_arenas".into(), Json::Number(st.madv_hugepage_arenas as f64));
                slab_obj.insert("nvme_persisted_slabs".into(), Json::Number(st.nvme_persisted_slabs as f64));
                slab_obj.insert("io_uring_sqes".into(), Json::Number(st.io_uring_sqes as f64));
                slab_obj.insert("io_uring_cqes".into(), Json::Number(st.io_uring_cqes as f64));

                let mut out = BTreeMap::new();
                out.insert("branches".into(), Json::Array(branches));
                out.insert("slabs".into(), Json::Object(slab_obj));
                (false, Json::Object(out))
            }
            "inspect_ledger" => {
                let Some(app_name) = s_arg("app_name") else {
                    return err_json("missing required parameter 'app_name'");
                };
                let mut g = self.inner.lock().unwrap();
                let _ = g.consent.authorize_tier1("inspect_ledger", &app_name);
                let Some(app) = g.tree.apps.get(&app_name) else {
                    return err_json(&format!("app '{app_name}' not found"));
                };
                let to_arr = |entries: &[LedgerEntry]| -> Json {
                    Json::Array(
                        entries
                            .iter()
                            .map(|e| {
                                let mut m = BTreeMap::new();
                                m.insert("seq".into(), Json::Number(e.seq as f64));
                                m.insert("kind".into(), Json::Str(e.kind.as_str().into()));
                                m.insert("key".into(), Json::Str(e.key.clone()));
                                m.insert("content".into(), Json::Str(e.content.clone()));
                                m.insert("oracle_passed".into(), Json::Bool(e.oracle_passed));
                                m.insert("entry_hash".into(), Json::Str(e.entry_hash.clone()));
                                Json::Object(m)
                            })
                            .collect(),
                    )
                };
                let mut out = BTreeMap::new();
                out.insert("app_name".into(), Json::Str(app.name.clone()));
                out.insert("model_sha256".into(), Json::Str(app.model_sha256.clone()));
                out.insert("ledger_hash".into(), Json::Str(app.compiled_cache_key.1.clone()));
                out.insert("head_branch".into(), Json::Str(app.head_branch_id.clone()));
                out.insert("active_ledger".into(), to_arr(&app.active_ledger));
                out.insert("raw_ledger_count".into(), Json::Number(app.raw_ledger.len() as f64));
                (false, Json::Object(out))
            }
            "list_bridges" => {
                let live_probe = b_arg("live_probe").unwrap_or(true);
                let mut g = self.inner.lock().unwrap();
                let _ = g.consent.authorize_tier1("list_bridges", "*");
                let items: Vec<Json> = if live_probe {
                    g.bridges
                        .probe_all_live()
                        .into_iter()
                        .map(bridge_to_json)
                        .collect()
                } else {
                    g.bridges.list().into_iter().map(bridge_to_json).collect()
                };
                let mut out = BTreeMap::new();
                out.insert("bridges".into(), Json::Array(items));
                (false, Json::Object(out))
            }

            // ---------------- Tier 2 (Ephemeral & Reversible) ----------------
            "fork_branch" => {
                let Some(parent) = s_arg("parent_or_app") else {
                    return err_json("missing required parameter 'parent_or_app'");
                };
                let label = s_arg("label").unwrap_or_else(|| "fork".into());
                let mut g = self.inner.lock().unwrap();
                if let Err(e) = g.consent.authorize_tier2("fork_branch", &parent, 4 * 1024 * 1024, 1000) {
                    return err_json(&e);
                }
                let resolved_parent_id = if let Some(app) = g.tree.apps.get(&parent) {
                    app.head_branch_id.clone()
                } else {
                    parent.clone()
                };
                match g.tree.fork(&parent, &label) {
                    Ok(branch_id) => {
                        let mut neural_toks = None;
                        let mut neural_slabs = None;
                        let mut neural_fork_us = None;
                        if let Some(ref mut nb) = g.neural {
                            if let Some(parent_nkv) = nb.branch_kv.get_mut(&resolved_parent_id) {
                                let t0 = Instant::now();
                                match parent_nkv.fork() {
                                    Ok(child_nkv) => {
                                        neural_fork_us = Some(t0.elapsed().as_secs_f64() * 1_000_000.0);
                                        neural_toks = Some(child_nkv.tokens_committed);
                                        neural_slabs = Some(child_nkv.total_committed_slabs());
                                        nb.branch_kv.insert(branch_id.clone(), child_nkv);
                                    }
                                    Err(e) => return err_json(&format!("neural fork failed: {e}")),
                                }
                            }
                        }
                        let b = &g.tree.branches[&branch_id];
                        let mut out = BTreeMap::new();
                        out.insert("branch_id".into(), Json::Str(branch_id));
                        out.insert("app_name".into(), Json::Str(b.app_name.clone()));
                        out.insert(
                            "parent_id".into(),
                            b.parent_id.clone().map(Json::Str).unwrap_or(Json::Null),
                        );
                        out.insert("tokens_committed".into(), Json::Number(b.tokens_committed as f64));
                        out.insert("state_fingerprint".into(), Json::Str(b.state_fingerprint()));
                        if let Some(nt) = neural_toks {
                            out.insert("neural_tokens_committed".into(), Json::Number(nt as f64));
                        }
                        if let Some(ns) = neural_slabs {
                            out.insert("neural_kv_slabs".into(), Json::Number(ns as f64));
                        }
                        if let Some(fus) = neural_fork_us {
                            out.insert("neural_fork_us".into(), Json::Number(fus));
                        }
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "rollback_branch" => {
                let Some(branch_id) = s_arg("branch_id") else {
                    return err_json("missing required parameter 'branch_id'");
                };
                let mut g = self.inner.lock().unwrap();
                if let Err(e) = g.consent.authorize_tier2("rollback_branch", &branch_id, 1024 * 1024, 1000) {
                    return err_json(&e);
                }
                match g.tree.rollback(&branch_id) {
                    Ok(reclaimed) => {
                        let mut neural_reclaimed = 0u64;
                        if let Some(ref mut nb) = g.neural {
                            if let Some(mut nkv) = nb.branch_kv.remove(&branch_id) {
                                neural_reclaimed = nkv.release_all().unwrap_or(0);
                            }
                        }
                        let mut out = BTreeMap::new();
                        out.insert("branch_id".into(), Json::Str(branch_id));
                        out.insert("status".into(), Json::Str("rolled_back".into()));
                        out.insert(
                            "reclaimed_slabs".into(),
                            Json::Number((reclaimed + neural_reclaimed) as f64),
                        );
                        out.insert(
                            "neural_slabs_reclaimed".into(),
                            Json::Number(neural_reclaimed as f64),
                        );
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "generate" => {
                let Some(branch_or_app) = s_arg("branch_or_app") else {
                    return err_json("missing required parameter 'branch_or_app'");
                };
                let prompt = s_arg("prompt").unwrap_or_default();
                let grammar = s_arg("grammar");
                let json_schema_arg = args.get("json_schema");
                let use_pda_grammar = grammar.as_deref() == Some("json") || json_schema_arg.is_some();
                let default_max = if use_pda_grammar { 64 } else { 8 };
                let max_tokens = u_arg("max_tokens").unwrap_or(default_max).clamp(1, 256) as usize;
                let commit_to_branch = b_arg("commit_to_branch").unwrap_or(false);

                // Strictly validate any provided json_schema BEFORE acquiring KV slabs or stepping!
                let compiled_schema_opt = if use_pda_grammar {
                    match json_schema_arg {
                        Some(sv) => match CompiledSchema::from_json_str(&sv.to_compact_string()) {
                            Ok(cs) => Some(cs),
                            Err(e) => return err_json(&format!("invalid json_schema: {e}")),
                        },
                        None => Some(CompiledSchema::any_json()),
                    }
                } else {
                    None
                };

                let mut g = self.inner.lock().unwrap();
                if let Err(e) =
                    g.consent
                        .authorize_tier2("generate", &branch_or_app, 32 * 1024 * 1024, 5000)
                {
                    return err_json(&e);
                }
                let resolved_id = if let Some(app) = g.tree.apps.get(&branch_or_app) {
                    app.head_branch_id.clone()
                } else {
                    branch_or_app.clone()
                };

                let Some(ref mut nb) = g.neural else {
                    return err_json(
                        "neural GGUF model not attached; start crucible-runtime serve with --model <path.gguf>",
                    );
                };
                let Some(base_kv) = nb.branch_kv.get_mut(&resolved_id) else {
                    return err_json(&format!(
                        "branch '{resolved_id}' has no attached neural KV cache"
                    ));
                };

                // Non-destructive O(1) CoW temporary fork when commit_to_branch == false
                let mut eval_kv = match base_kv.fork() {
                    Ok(k) => k,
                    Err(e) => return err_json(&format!("CoW fork for generate failed: {e}")),
                };

                let prompt_tokens = nb.tokenizer.encode(&prompt, false);
                if prompt_tokens.is_empty() {
                    let _ = eval_kv.release_all();
                    return err_json("generate requires a non-empty 'prompt' token sequence");
                }

                let t_start = Instant::now();
                let mut cur_logits = match nb.model.prefill(&prompt_tokens, &mut eval_kv) {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = eval_kv.release_all();
                        return err_json(&format!("neural prefill failed: {e}"));
                    }
                };
                let first_logits_sha256 = logits_sha256_hex(&cur_logits);
                let raw_top1_tok = argmax_f32(&cur_logits);
                let raw_top1_logit = cur_logits[raw_top1_tok as usize];

                let mut pda_opt = compiled_schema_opt.as_ref().map(|cs| JsonPda::new(cs.clone()));
                let zero_bias = if use_pda_grammar {
                    vec![0.0f32; cur_logits.len()]
                } else {
                    Vec::new()
                };
                let mut masked_buf = if use_pda_grammar {
                    vec![0.0f32; cur_logits.len()]
                } else {
                    Vec::new()
                };

                let mut generated_tokens = Vec::with_capacity(max_tokens);
                let mut grammar_backend = "none";
                let mut mask_total_us = 0.0f64;

                for step in 0..max_tokens {
                    let next_tok = if let Some(ref mut pda) = pda_opt {
                        let tm = Instant::now();
                        let res = nb.grammar_index.mask_and_select_next(
                            pda,
                            &cur_logits,
                            &zero_bias,
                            &mut masked_buf,
                        );
                        mask_total_us += tm.elapsed().as_secs_f64() * 1_000_000.0;
                        match res {
                            Ok((be, tok, _score, _allowed, _mask)) => {
                                grammar_backend = be;
                                match nb.grammar_index.advance_pda(pda, tok) {
                                    Ok(true) => {
                                        // Clean EOS completion after valid JSON!
                                        break;
                                    }
                                    Ok(false) => tok,
                                    Err(e) => {
                                        let _ = eval_kv.release_all();
                                        return err_json(&format!("PDA advance error: {e}"));
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = eval_kv.release_all();
                                return err_json(&format!("PDA grammar masking error: {e}"));
                            }
                        }
                    } else {
                        argmax_f32(&cur_logits)
                    };
                    generated_tokens.push(next_tok);
                    if next_tok == nb.tokenizer.eos_token_id || step + 1 == max_tokens {
                        break;
                    }
                    if let Some(ref pda) = pda_opt {
                        if pda.is_complete() {
                            break;
                        }
                    }
                    cur_logits = match nb.model.forward_token(next_tok, &mut eval_kv) {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = eval_kv.release_all();
                            return err_json(&format!("neural decode step failed: {e}"));
                        }
                    };
                }
                let decode_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let total_stepped = prompt_tokens.len() + generated_tokens.len().saturating_sub(1);
                let tok_per_sec = (total_stepped as f64) / (decode_ms / 1000.0).max(1e-6);
                let generated_text = nb.tokenizer.decode(&generated_tokens);

                let (pda_complete, schema_valid) = match (&pda_opt, &compiled_schema_opt) {
                    (Some(pda), Some(cs)) => {
                        let complete = pda.can_finish_eos();
                        let valid = serde_json::from_str::<serde_json::Value>(&generated_text)
                            .ok()
                            .and_then(|v| cs.validate_value(&v).ok())
                            .is_some();
                        (complete, valid)
                    }
                    _ => (false, false),
                };

                let final_committed_tokens = if commit_to_branch {
                    let _ = eval_kv.commit_all_tails();
                    let nt = eval_kv.tokens_committed;
                    if let Some(mut old) = nb.branch_kv.insert(resolved_id.clone(), eval_kv) {
                        let _ = old.release_all();
                    }
                    if let Some(br) = g.tree.branches.get_mut(&resolved_id) {
                        br.tokens_committed = nt as u32;
                    }
                    nt
                } else {
                    let nt = eval_kv.tokens_committed;
                    let _ = eval_kv.release_all();
                    nt
                };

                let mut out = BTreeMap::new();
                out.insert("branch_id".into(), Json::Str(resolved_id));
                out.insert("prompt_tokens".into(), Json::Number(prompt_tokens.len() as f64));
                out.insert(
                    "generated_tokens".into(),
                    Json::Array(
                        generated_tokens
                            .iter()
                            .map(|&t| Json::Number(t as f64))
                            .collect(),
                    ),
                );
                out.insert("generated_text".into(), Json::Str(generated_text));
                out.insert("logits_sha256".into(), Json::Str(first_logits_sha256));
                out.insert("top1_token".into(), Json::Number(raw_top1_tok as f64));
                out.insert("top1_logit".into(), Json::Number(raw_top1_logit as f64));
                out.insert(
                    "grammar".into(),
                    grammar
                        .or_else(|| if use_pda_grammar { Some("json".into()) } else { None })
                        .map(Json::Str)
                        .unwrap_or(Json::Null),
                );
                out.insert("grammar_backend".into(), Json::Str(grammar_backend.into()));
                out.insert("pda_complete".into(), Json::Bool(pda_complete));
                out.insert("schema_valid".into(), Json::Bool(schema_valid));
                out.insert("mask_total_us".into(), Json::Number(mask_total_us));
                out.insert("decode_ms".into(), Json::Number(decode_ms));
                out.insert("tokens_per_sec".into(), Json::Number(tok_per_sec));
                out.insert("committed_to_branch".into(), Json::Bool(commit_to_branch));
                out.insert(
                    "neural_tokens_committed".into(),
                    Json::Number(final_committed_tokens as f64),
                );
                (false, Json::Object(out))
            }
            "explore_branches" => self.handle_explore_branches(args),
            "run_wasm_tool" => {
                let tool_name = s_arg("tool").unwrap_or_else(|| "kv-stats".into());
                let stdin_str = s_arg("stdin").unwrap_or_default();
                let wasm_args: Vec<String> = args
                    .get("args")
                    .and_then(Json::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Json::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let branch_opt = s_arg("branch_id");
                {
                    let mut g = self.inner.lock().unwrap();
                    if let Err(e) =
                        g.consent
                            .authorize_tier2("run_wasm_tool", &tool_name, 16 * 1024 * 1024, 2000)
                    {
                        return err_json(&e);
                    }
                }
                let arg_refs: Vec<&str> = wasm_args.iter().map(String::as_str).collect();
                match self.sandbox.run_tool(&tool_name, &arg_refs, stdin_str.as_bytes()) {
                    Ok(r) => {
                        if let Some(ref bid) = branch_opt {
                            let mut g = self.inner.lock().unwrap();
                            let _ = g.tree.step_branch(
                                bid,
                                &format!("wasm:{tool_name}"),
                                if r.ok { &r.stdout } else { r.trap.as_deref().unwrap_or("err") },
                                8,
                            );
                        }
                        let mut out = BTreeMap::new();
                        out.insert("tool".into(), Json::Str(r.tool_name));
                        out.insert("ok".into(), Json::Bool(r.ok));
                        out.insert("stdout".into(), Json::Str(r.stdout));
                        out.insert("stderr".into(), Json::Str(r.stderr));
                        out.insert("trap".into(), r.trap.map(Json::Str).unwrap_or(Json::Null));
                        out.insert("instantiate_us".into(), Json::Number(r.instantiate_us));
                        out.insert("run_us".into(), Json::Number(r.run_us));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }

            // ---------------- Tier 3 (Standing Policy) ----------------
            "append_ledger" => {
                let Some(app_name) = s_arg("app_name") else {
                    return err_json("missing required parameter 'app_name'");
                };
                let Some(key) = s_arg("key") else {
                    return err_json("missing required parameter 'key'");
                };
                let Some(content) = s_arg("content") else {
                    return err_json("missing required parameter 'content'");
                };
                let kind_s = s_arg("kind").unwrap_or_else(|| "measurement".into());
                let kind = match kind_s.as_str() {
                    "constitution" => LedgerEntryKind::Constitution,
                    "measurement" => LedgerEntryKind::Measurement,
                    "promoted_conclusion" => LedgerEntryKind::PromotedConclusion,
                    "compacted_summary" => LedgerEntryKind::CompactedSummary,
                    _ => LedgerEntryKind::SessionLog,
                };
                let policy_id = s_arg("policy_id");
                let mut g = self.inner.lock().unwrap();
                let granted_policy = match g.consent.authorize_tier3(
                    "append_ledger",
                    &app_name,
                    policy_id.as_deref(),
                ) {
                    Ok(pid) => pid,
                    Err(e) => return err_json(&e),
                };
                let entry_hash = match g
                    .tree
                    .append_ledger_entry(&app_name, kind, &key, &content, true)
                {
                    Ok(h) => h,
                    Err(e) => return err_json(&e),
                };

                // Recompile app head neural KV slabs cleanly if neural backend is attached
                let mut neural_toks = None;
                let head_id = g.tree.apps[&app_name].head_branch_id.clone();
                let seq_num = g.tree.apps[&app_name].active_ledger.len();
                let ledger_text = render_ledger_text(&app_name, &g.tree.apps[&app_name].active_ledger);
                let slabs = Arc::clone(&g.tree.slabs);
                if let Some(ref mut nb) = g.neural {
                    let tokens = nb.tokenizer.encode(&ledger_text, false);
                    let mut kv = NeuralKvBranch::new(
                        slabs,
                        nb.model.cfg.n_layer,
                        nb.model.cfg.n_kv_embd,
                    );
                    match nb.model.prefill(&tokens, &mut kv) {
                        Ok(logits) => {
                            let _ = kv.commit_all_tails();
                            if let Some(ref dir) = nb.slab_dir {
                                let _ = save_cold_manifest(
                                    dir,
                                    &nb.model,
                                    &app_name,
                                    &ledger_text,
                                    &mut kv,
                                    &logits,
                                );
                            }
                            neural_toks = Some(kv.tokens_committed);
                            if let Some(mut old) = nb.branch_kv.insert(head_id.clone(), kv) {
                                let _ = old.release_all();
                            }
                        }
                        Err(e) => return err_json(&format!("neural ledger recompile failed: {e}")),
                    }
                }
                if let (Some(nt), Some(br)) = (neural_toks, g.tree.branches.get_mut(&head_id)) {
                    br.tokens_committed = nt as u32;
                }

                let mut out = BTreeMap::new();
                out.insert("app_name".into(), Json::Str(app_name));
                out.insert("policy_id".into(), Json::Str(granted_policy));
                out.insert("seq".into(), Json::Number(seq_num as f64));
                out.insert("ledger_hash".into(), Json::Str(entry_hash));
                if let Some(nt) = neural_toks {
                    out.insert("neural_tokens_committed".into(), Json::Number(nt as f64));
                }
                (false, Json::Object(out))
            }
            "call_bridge" => {
                let Some(bridge_id) = s_arg("bridge_id") else {
                    return err_json("missing required parameter 'bridge_id'");
                };
                let Some(bridge_tool) = s_arg("tool") else {
                    return err_json("missing required parameter 'tool'");
                };
                let policy_id = s_arg("policy_id");
                let branch_opt = s_arg("branch_id");
                let bridge_args = args
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Json::Object(BTreeMap::new()));

                let granted_policy = {
                    let mut g = self.inner.lock().unwrap();
                    let taint_res = if let Some(ref bid) = branch_opt {
                        let tags = match g.tree.branch_taint_tags(bid) {
                            Ok(t) => t,
                            Err(e) => return err_json(&e),
                        };
                        g.consent.authorize_tier3_with_taint(
                            &tags,
                            bid,
                            "call_bridge",
                            &bridge_id,
                            policy_id.as_deref(),
                        )
                    } else {
                        g.consent
                            .authorize_tier3("call_bridge", &bridge_id, policy_id.as_deref())
                    };
                    match taint_res {
                        Ok(pid) => pid,
                        Err(e) => return err_json(&e),
                    }
                };

                let endpoint_opt = {
                    let g = self.inner.lock().unwrap();
                    g.bridges.get(&bridge_id).map(|b| b.endpoint.clone())
                };
                let Some(_ep) = endpoint_opt else {
                    return err_json(&format!("bridge '{bridge_id}' is not registered"));
                };
                let call_res = {
                    let mut g = self.inner.lock().unwrap();
                    g.bridges.call_bridge_tool(&bridge_id, &bridge_tool, &bridge_args)
                };
                match call_res {
                    Ok(r) => {
                        if let Some(ref bid) = branch_opt {
                            let mut g = self.inner.lock().unwrap();
                            let _ = g.tree.step_branch(
                                bid,
                                &format!("bridge:{bridge_id}:{bridge_tool}"),
                                &r.text,
                                16,
                            );
                        }
                        let mut out = BTreeMap::new();
                        out.insert("bridge_id".into(), Json::Str(r.bridge_id));
                        out.insert("tool".into(), Json::Str(r.tool_name));
                        out.insert("policy_id".into(), Json::Str(granted_policy));
                        out.insert("http_status".into(), Json::Number(r.http_status as f64));
                        out.insert(
                            "bridge_session_id".into(),
                            r.session_id.map(Json::Str).unwrap_or(Json::Null),
                        );
                        out.insert("is_error".into(), Json::Bool(r.is_error));
                        out.insert("elapsed_ms".into(), Json::Number(r.elapsed_ms));
                        out.insert("text".into(), Json::Str(r.text));
                        (r.is_error, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "compact_ledger" => {
                let Some(app_name) = s_arg("app_name") else {
                    return err_json("missing required parameter 'app_name'");
                };
                let policy_id = s_arg("policy_id");
                let drop_key = s_arg("inject_corruption_drop_key");
                let canaries: Vec<DomainCanary> = args
                    .get("canaries")
                    .and_then(Json::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| {
                                let o = item.as_obj()?;
                                Some(DomainCanary {
                                    name: o.get("name")?.as_str()?.to_string(),
                                    required_key: o.get("required_key")?.as_str()?.to_string(),
                                    required_substring: o
                                        .get("required_substring")?
                                        .as_str()?
                                        .to_string(),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let neural_canaries: Vec<NeuralCanary> = args
                    .get("neural_canaries")
                    .and_then(Json::as_arr)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| {
                                let o = item.as_obj()?;
                                Some(NeuralCanary {
                                    name: o.get("name")?.as_str()?.to_string(),
                                    prompt: o.get("prompt")?.as_str()?.to_string(),
                                    expected_substring: o
                                        .get("expected_substring")?
                                        .as_str()?
                                        .to_string(),
                                    max_tokens: o
                                        .get("max_tokens")
                                        .and_then(|v| match v {
                                            Json::Number(n) => Some(*n as usize),
                                            _ => None,
                                        })
                                        .unwrap_or(8)
                                        .clamp(1, 24),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let mut g = self.inner.lock().unwrap();
                let granted_policy = match g.consent.authorize_tier3(
                    "compact_ledger",
                    &app_name,
                    policy_id.as_deref(),
                ) {
                    Ok(pid) => pid,
                    Err(e) => return err_json(&e),
                };

                // If neural backend is attached and neural_canaries are requested, run REAL neural
                // canary verification BEFORE promoting any compacted ledger!
                if !neural_canaries.is_empty() && g.neural.is_some() {
                    let Some(app_snap) = g.tree.apps.get(&app_name).cloned() else {
                        return err_json(&format!("app '{app_name}' not found"));
                    };
                    let old_head = app_snap.head_branch_id.clone();
                    let active_before = app_snap.active_ledger.len();

                    // Build candidate compacted entries mirroring HybridStateTree::compact_ledger
                    let mut kept = Vec::new();
                    let mut dropped_notes = Vec::new();
                    for e in &app_snap.active_ledger {
                        if drop_key.as_deref() == Some(e.key.as_str()) {
                            continue;
                        }
                        match e.kind {
                            LedgerEntryKind::SessionLog => {
                                dropped_notes.push(format!("{}={}", e.key, e.content));
                            }
                            _ => kept.push(e.clone()),
                        }
                    }
                    let mut candidate_text = render_ledger_text(&app_name, &kept);
                    if !dropped_notes.is_empty() {
                        candidate_text.push_str(&format!(
                            "- compacted_session_summary: Distilled {} session logs.\n",
                            dropped_notes.len()
                        ));
                    }

                    let slabs = Arc::clone(&g.tree.slabs);
                    let nb = g.neural.as_mut().unwrap();
                    let cand_tokens = nb.tokenizer.encode(&candidate_text, false);
                    let mut cand_kv = NeuralKvBranch::new(
                        slabs,
                        nb.model.cfg.n_layer,
                        nb.model.cfg.n_kv_embd,
                    );
                    let cand_logits = match nb.model.prefill(&cand_tokens, &mut cand_kv) {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = cand_kv.release_all();
                            return err_json(&format!("neural canary prefill failed: {e}"));
                        }
                    };
                    let _ = cand_kv.commit_all_tails();

                    let mut failed_neural = Vec::new();
                    let mut canary_outputs = BTreeMap::new();
                    for nc in &neural_canaries {
                        let mut probe_kv = match cand_kv.fork() {
                            Ok(k) => k,
                            Err(e) => {
                                let _ = cand_kv.release_all();
                                return err_json(&format!("neural canary fork failed: {e}"));
                            }
                        };
                        let p_toks = nb.tokenizer.encode(&nc.prompt, false);
                        let p_logits = match nb.model.prefill(&p_toks, &mut probe_kv) {
                            Ok(l) => l,
                            Err(e) => {
                                let _ = probe_kv.release_all();
                                let _ = cand_kv.release_all();
                                return err_json(&format!("neural canary probe failed: {e}"));
                            }
                        };
                        let (gen_toks, _) = match nb.model.generate_greedy(
                            &p_logits,
                            nc.max_tokens,
                            nb.tokenizer.eos_token_id,
                            &mut probe_kv,
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                let _ = probe_kv.release_all();
                                let _ = cand_kv.release_all();
                                return err_json(&format!("neural canary decode failed: {e}"));
                            }
                        };
                        let _ = probe_kv.release_all();
                        let decoded = nb.tokenizer.decode(&gen_toks);
                        canary_outputs.insert(nc.name.clone(), Json::Str(decoded.clone()));
                        if !decoded.contains(&nc.expected_substring) {
                            failed_neural.push(nc.name.clone());
                        }
                    }

                    let neural_total = neural_canaries.len();
                    let neural_passed = neural_total - failed_neural.len();
                    if !failed_neural.is_empty() {
                        // REJECT corrupted compaction: discard candidate slabs and keep old head intact!
                        let _ = cand_kv.release_all();
                        let mut out = BTreeMap::new();
                        out.insert("app_name".into(), Json::Str(app_name));
                        out.insert("policy_id".into(), Json::Str(granted_policy));
                        out.insert("promoted".into(), Json::Bool(false));
                        out.insert("active_entries_before".into(), Json::Number(active_before as f64));
                        out.insert("active_entries_after".into(), Json::Number(active_before as f64));
                        out.insert("neural_canaries_passed".into(), Json::Number(neural_passed as f64));
                        out.insert("neural_canaries_total".into(), Json::Number(neural_total as f64));
                        out.insert(
                            "failed_neural_canaries".into(),
                            Json::Array(failed_neural.into_iter().map(Json::Str).collect()),
                        );
                        out.insert("canary_outputs".into(), Json::Object(canary_outputs));
                        out.insert("old_head_branch".into(), Json::Str(old_head.clone()));
                        out.insert("new_head_branch".into(), Json::Str(old_head));
                        out.insert(
                            "new_ledger_hash".into(),
                            Json::Str(app_snap.compiled_cache_key.1),
                        );
                        return (false, Json::Object(out));
                    }

                    // All neural canaries PASSED! Now commit structural compaction & swap neural KV head!
                    match g
                        .tree
                        .compact_ledger(&app_name, &canaries, drop_key.as_deref())
                    {
                        Ok(r) => {
                            if r.promoted {
                                let new_head = r.new_head_branch.clone();
                                let new_ledger_text = render_ledger_text(
                                    &app_name,
                                    &g.tree.apps[&app_name].active_ledger,
                                );
                                let nb = g.neural.as_mut().unwrap();
                                if let Some(ref dir) = nb.slab_dir {
                                    let _ = save_cold_manifest(
                                        dir,
                                        &nb.model,
                                        &app_name,
                                        &new_ledger_text,
                                        &mut cand_kv,
                                        &cand_logits,
                                    );
                                }
                                let cand_tok_cnt = cand_kv.tokens_committed;
                                nb.branch_kv.insert(new_head.clone(), cand_kv);
                                if let Some(mut old_kv) = nb.branch_kv.remove(&old_head) {
                                    let _ = old_kv.release_all();
                                }
                                if let Some(br) = g.tree.branches.get_mut(&new_head) {
                                    br.tokens_committed = cand_tok_cnt as u32;
                                }
                            } else {
                                let _ = cand_kv.release_all();
                            }

                            let mut out = BTreeMap::new();
                            out.insert("app_name".into(), Json::Str(r.app_name));
                            out.insert("policy_id".into(), Json::Str(granted_policy));
                            out.insert("promoted".into(), Json::Bool(r.promoted));
                            out.insert("active_entries_before".into(), Json::Number(r.active_entries_before as f64));
                            out.insert("active_entries_after".into(), Json::Number(r.active_entries_after as f64));
                            out.insert("canaries_passed".into(), Json::Number(r.canaries_passed as f64));
                            out.insert("canaries_total".into(), Json::Number(r.canaries_total as f64));
                            out.insert("neural_canaries_passed".into(), Json::Number(neural_passed as f64));
                            out.insert("neural_canaries_total".into(), Json::Number(neural_total as f64));
                            out.insert("failed_neural_canaries".into(), Json::Array(Vec::new()));
                            out.insert("canary_outputs".into(), Json::Object(canary_outputs));
                            out.insert("old_head_branch".into(), Json::Str(r.old_head_branch));
                            out.insert("new_head_branch".into(), Json::Str(r.new_head_branch));
                            out.insert("new_ledger_hash".into(), Json::Str(r.new_ledger_hash));
                            return (false, Json::Object(out));
                        }
                        Err(e) => {
                            let _ = cand_kv.release_all();
                            return err_json(&e);
                        }
                    }
                }

                // Fallback structural-only compaction (V8 compatibility)
                match g
                    .tree
                    .compact_ledger(&app_name, &canaries, drop_key.as_deref())
                {
                    Ok(r) => {
                        let mut out = BTreeMap::new();
                        out.insert("app_name".into(), Json::Str(r.app_name));
                        out.insert("policy_id".into(), Json::Str(granted_policy));
                        out.insert("promoted".into(), Json::Bool(r.promoted));
                        out.insert("active_entries_before".into(), Json::Number(r.active_entries_before as f64));
                        out.insert("active_entries_after".into(), Json::Number(r.active_entries_after as f64));
                        out.insert("canaries_passed".into(), Json::Number(r.canaries_passed as f64));
                        out.insert("canaries_total".into(), Json::Number(r.canaries_total as f64));
                        out.insert(
                            "failed_canaries".into(),
                            Json::Array(r.failed_canaries.into_iter().map(Json::Str).collect()),
                        );
                        out.insert("old_head_branch".into(), Json::Str(r.old_head_branch));
                        out.insert("new_head_branch".into(), Json::Str(r.new_head_branch));
                        out.insert("new_ledger_hash".into(), Json::Str(r.new_ledger_hash));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }

            // ---------------- Tier 4 (Constitutional / Explicit Per-Action Token) ----------------
            "promote_head" => {
                let Some(app_name) = s_arg("app_name") else {
                    return err_json("missing required parameter 'app_name'");
                };
                let Some(branch_id) = s_arg("branch_id") else {
                    return err_json("missing required parameter 'branch_id'");
                };
                let summary_key = s_arg("summary_key").unwrap_or_else(|| "promoted_conclusion".into());
                let summary_content = s_arg("summary_content").unwrap_or_default();
                let approval_token = s_arg("approval_token");

                let mut g = self.inner.lock().unwrap();
                let b_tags = match g.tree.branch_taint_tags(&branch_id) {
                    Ok(t) => t,
                    Err(e) => return err_json(&e),
                };
                if let Err(e) = g.consent.authorize_tier4_with_taint(
                    &b_tags,
                    &branch_id,
                    "promote_head",
                    &app_name,
                    approval_token.as_deref(),
                ) {
                    return err_json(&e);
                }
                let old_head = g
                    .tree
                    .apps
                    .get(&app_name)
                    .map(|a| a.head_branch_id.clone());
                match g
                    .tree
                    .promote_head(&app_name, &branch_id, &summary_key, &summary_content)
                {
                    Ok((new_head, new_ledger_hash)) => {
                        let mut persisted_manifest = false;
                        let mut neural_toks = None;
                        let mut promoted_logits_sha256 = None;
                        let slabs = Arc::clone(&g.tree.slabs);
                        let ledger_text =
                            render_ledger_text(&app_name, &g.tree.apps[&app_name].active_ledger);
                        if let Some(ref mut nb) = g.neural {
                            let tokens = nb.tokenizer.encode(&ledger_text, false);
                            let mut kv = NeuralKvBranch::new(
                                slabs,
                                nb.model.cfg.n_layer,
                                nb.model.cfg.n_kv_embd,
                            );
                            match nb.model.prefill(&tokens, &mut kv) {
                                Ok(logits) => {
                                    let _ = kv.commit_all_tails();
                                    promoted_logits_sha256 = Some(logits_sha256_hex(&logits));
                                    if let Some(ref dir) = nb.slab_dir {
                                        if save_cold_manifest(
                                            dir,
                                            &nb.model,
                                            &app_name,
                                            &ledger_text,
                                            &mut kv,
                                            &logits,
                                        )
                                        .is_ok()
                                        {
                                            persisted_manifest = true;
                                        }
                                    }
                                    neural_toks = Some(kv.tokens_committed);
                                    if let Some(mut old_promoted) =
                                        nb.branch_kv.insert(new_head.clone(), kv)
                                    {
                                        let _ = old_promoted.release_all();
                                    }
                                    if let Some(ref oh) = old_head {
                                        if oh != &new_head {
                                            if let Some(mut old_hkv) = nb.branch_kv.remove(oh) {
                                                let _ = old_hkv.release_all();
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    return err_json(&format!(
                                        "neural promote recompile failed: {e}"
                                    ));
                                }
                            }
                        }
                        if let (Some(nt), Some(br)) =
                            (neural_toks, g.tree.branches.get_mut(&new_head))
                        {
                            br.tokens_committed = nt as u32;
                        }

                        let mut out = BTreeMap::new();
                        out.insert("app_name".into(), Json::Str(app_name));
                        out.insert("promoted_branch".into(), Json::Str(new_head));
                        out.insert("new_ledger_hash".into(), Json::Str(new_ledger_hash));
                        out.insert("nvme_manifest_persisted".into(), Json::Bool(persisted_manifest));
                        if let Some(nt) = neural_toks {
                            out.insert("neural_tokens_committed".into(), Json::Number(nt as f64));
                        }
                        if let Some(lsha) = promoted_logits_sha256 {
                            out.insert("promoted_logits_sha256".into(), Json::Str(lsha));
                        }
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "manage_standing_policy" => {
                let op = s_arg("op").unwrap_or_else(|| "list".into());
                let mut g = self.inner.lock().unwrap();
                match op.as_str() {
                    "list" => {
                        let _ = g.consent.authorize_tier1("manage_standing_policy", "list");
                        let list: Vec<Json> = g
                            .consent
                            .policies
                            .values()
                            .map(|p| {
                                let mut m = BTreeMap::new();
                                m.insert("id".into(), Json::Str(p.id.clone()));
                                m.insert("scope_action".into(), Json::Str(p.scope_action.clone()));
                                m.insert("scope_target".into(), Json::Str(p.scope_target.clone()));
                                m.insert("max_calls".into(), Json::Number(p.max_calls as f64));
                                m.insert("used_calls".into(), Json::Number(p.used_calls as f64));
                                m.insert("killed".into(), Json::Bool(p.killed));
                                Json::Object(m)
                            })
                            .collect();
                        let mut out = BTreeMap::new();
                        out.insert("policies".into(), Json::Array(list));
                        (false, Json::Object(out))
                    }
                    "kill" => {
                        let Some(id) = s_arg("policy_id") else {
                            return err_json("missing 'policy_id' for kill");
                        };
                        match g.consent.kill_standing_policy(&id) {
                            Ok(()) => {
                                let mut out = BTreeMap::new();
                                out.insert("policy_id".into(), Json::Str(id));
                                out.insert("killed".into(), Json::Bool(true));
                                (false, Json::Object(out))
                            }
                            Err(e) => err_json(&e),
                        }
                    }
                    "grant" => {
                        let Some(id) = s_arg("policy_id") else {
                            return err_json("missing 'policy_id' for grant");
                        };
                        let scope_action = s_arg("scope_action").unwrap_or_else(|| "call_bridge".into());
                        let scope_target = s_arg("scope_target").unwrap_or_else(|| "fieldsmith-mcp".into());
                        let max_calls = u_arg("max_calls").unwrap_or(5) as u32;
                        let ttl_secs = u_arg("ttl_secs").unwrap_or(300);
                        let approval_token = s_arg("approval_token");
                        if let Err(e) = g.consent.authorize_tier4(
                            "manage_standing_policy",
                            &id,
                            approval_token.as_deref(),
                        ) {
                            return err_json(&e);
                        }
                        let p = g.consent.grant_standing_policy(
                            &id,
                            &scope_action,
                            &scope_target,
                            max_calls,
                            ttl_secs,
                        );
                        let mut out = BTreeMap::new();
                        out.insert("policy_id".into(), Json::Str(p.id));
                        out.insert("max_calls".into(), Json::Number(p.max_calls as f64));
                        out.insert("killed".into(), Json::Bool(p.killed));
                        (false, Json::Object(out))
                    }
                    other => err_json(&format!("unknown manage_standing_policy op '{other}'")),
                }
            }
            "ingest_external" => {
                let Some(branch_id) = s_arg("branch_id") else {
                    return err_json("missing required parameter 'branch_id'");
                };
                let source = s_arg("source").unwrap_or_else(|| "maildir:inbox".into());
                let (entry_id, content) = if let Some(path_s) = s_arg("maildir_path") {
                    match crate::taint::read_maildir_message(std::path::Path::new(&path_s)) {
                        Ok(m) => (
                            m.entry_id,
                            format!("From: {}\nSubject: {}\n\n{}", m.from, m.subject, m.body),
                        ),
                        Err(e) => return err_json(&e),
                    }
                } else {
                    let eid = s_arg("entry_id").unwrap_or_else(|| "ext-001".into());
                    let body = s_arg("content").unwrap_or_default();
                    (eid, body)
                };
                let mut g = self.inner.lock().unwrap();
                if let Err(e) = g.consent.authorize_tier1("ingest_external", &source) {
                    return err_json(&e);
                }
                match g.tree.ingest_external(&branch_id, &source, &entry_id, &content) {
                    Ok(tag) => {
                        let mut out = BTreeMap::new();
                        out.insert("branch_id".into(), Json::Str(branch_id));
                        out.insert("taint".into(), Json::Str(tag.label.as_str().into()));
                        out.insert("source".into(), Json::Str(tag.source));
                        out.insert("entry_id".into(), Json::Str(tag.entry_id));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "draft_email" => {
                let Some(branch_id) = s_arg("branch_id") else {
                    return err_json("missing required parameter 'branch_id'");
                };
                let Some(recipient) = s_arg("recipient") else {
                    return err_json("missing required parameter 'recipient'");
                };
                let subject = s_arg("subject").unwrap_or_default();
                let body = s_arg("body").unwrap_or_default();
                let mut g = self.inner.lock().unwrap();
                if let Err(e) = g.consent.authorize_tier2("draft_email", &branch_id, 64 * 1024, 500) {
                    return err_json(&e);
                }
                match g.tree.draft_email(&branch_id, &recipient, &subject, &body) {
                    Ok(d) => {
                        let mut out = BTreeMap::new();
                        out.insert("draft_id".into(), Json::Str(d.draft_id));
                        out.insert("branch_id".into(), Json::Str(branch_id));
                        out.insert("recipient".into(), Json::Str(d.recipient));
                        out.insert("subject".into(), Json::Str(d.subject));
                        out.insert("digest_sha256".into(), Json::Str(d.digest_sha256));
                        out.insert("external_side_effect".into(), Json::Bool(false));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "send_email" => {
                let Some(branch_id) = s_arg("branch_id") else {
                    return err_json("missing required parameter 'branch_id'");
                };
                let Some(recipient) = s_arg("recipient") else {
                    return err_json("missing required parameter 'recipient'");
                };
                let subject = s_arg("subject").unwrap_or_default();
                let body = s_arg("body").unwrap_or_default();
                let approval_token = s_arg("approval_token");
                let mut g = self.inner.lock().unwrap();
                let b_tags = match g.tree.branch_taint_tags(&branch_id) {
                    Ok(t) => t,
                    Err(e) => return err_json(&e),
                };
                match g.consent.authorize_tier4_email_send(
                    &b_tags,
                    &branch_id,
                    &recipient,
                    &subject,
                    &body,
                    approval_token.as_deref(),
                ) {
                    Ok(digest) => {
                        let mut out = BTreeMap::new();
                        out.insert("sent".into(), Json::Bool(true));
                        out.insert("mode".into(), Json::Str("local_outbox_dry_run".into()));
                        out.insert("recipient".into(), Json::Str(recipient));
                        out.insert("subject".into(), Json::Str(subject));
                        out.insert("digest_sha256".into(), Json::Str(digest));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            "call_url_bridge" => {
                let Some(url) = s_arg("url") else {
                    return err_json("missing required parameter 'url'");
                };
                let policy_id = s_arg("policy_id");
                let approval_token = s_arg("approval_token");
                let g = self.inner.lock().unwrap();
                match g.bridges.authorize_url_bridge_call(
                    &url,
                    policy_id.as_deref(),
                    approval_token.as_deref(),
                ) {
                    Ok(host) => {
                        let mut out = BTreeMap::new();
                        out.insert("allowed".into(), Json::Bool(true));
                        out.insert("normalized_host".into(), Json::Str(host));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
            }
            other => err_json(&format!("unknown tool '{other}'")),
        }
    }

    /// Autonomous multi-branch exploration: O(1) CoW neural forks -> PDA JSON-Schema AVX-512
    /// constrained decode -> live oracle (`fieldsmith-mcp` or `WASIp2`) -> deterministic ranking ->
    /// automatic losing-branch rollback -> Contract #4 paired preference JSONL emission ->
    /// gated Tier 4 `promote_head`.
    fn handle_explore_branches(&self, args: &BTreeMap<String, Json>) -> (bool, Json) {
        let s_arg = |k: &str| args.get(k).and_then(Json::as_str).map(ToString::to_string);
        let u_arg = |k: &str| {
            args.get(k).and_then(|v| match v {
                Json::Number(n) => Some(*n as u64),
                _ => None,
            })
        };
        let b_arg = |k: &str| args.get(k).and_then(Json::as_bool);

        let base_branch = s_arg("branch")
            .or_else(|| s_arg("app_name"))
            .unwrap_or_else(|| "app/fieldsmith".into());
        let Some(base_prompt) = s_arg("prompt") else {
            return err_json("explore_branches requires 'prompt'");
        };
        let oracle = s_arg("oracle").unwrap_or_else(|| "fieldsmith:evaluate_hertz_contact".into());
        let policy_id = s_arg("policy_id");
        let max_tokens = u_arg("max_tokens").unwrap_or(96).clamp(8, 256) as usize;
        let trajectory_out = s_arg("trajectory_out");
        let auto_promote_tier4 = b_arg("auto_promote_tier4").unwrap_or(false);
        let approval_token = s_arg("approval_token");

        let compiled_schema = match args.get("json_schema") {
            Some(sv) => match CompiledSchema::from_json_str(&sv.to_compact_string()) {
                Ok(cs) => cs,
                Err(e) => return err_json(&format!("invalid json_schema: {e}")),
            },
            None => CompiledSchema::any_json(),
        };

        struct CandSpec {
            label: String,
            prompt_suffix: String,
            seed_bias: f32,
        }
        let mut specs: Vec<CandSpec> = Vec::new();
        if let Some(arr) = args.get("candidates").and_then(Json::as_arr) {
            for (idx, item) in arr.iter().enumerate() {
                if let Some(o) = item.as_obj() {
                    let label = o
                        .get("label")
                        .and_then(Json::as_str)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("cand_{idx}"));
                    let prompt_suffix = o
                        .get("prompt_suffix")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string();
                    let seed_bias = o
                        .get("seed_bias")
                        .and_then(|v| match v {
                            Json::Number(n) => Some(*n as f32),
                            _ => None,
                        })
                        .unwrap_or(0.0);
                    specs.push(CandSpec {
                        label,
                        prompt_suffix,
                        seed_bias,
                    });
                }
            }
        }
        let n_branches = u_arg("n_branches").unwrap_or(specs.len().max(2) as u64) as usize;
        if specs.is_empty() {
            if n_branches < 2 {
                return err_json("explore_branches requires n_branches >= 2");
            }
            for idx in 0..n_branches {
                specs.push(CandSpec {
                    label: format!("cand_{idx}"),
                    prompt_suffix: format!(" (candidate #{idx})"),
                    seed_bias: (idx as f32) * 0.15,
                });
            }
        }
        if specs.len() < 2 {
            return err_json("explore_branches requires at least 2 candidate branches");
        }

        struct CandOutcome {
            label: String,
            branch_id: String,
            state_fingerprint: String,
            fork_us: f64,
            extra_slabs_at_fork: u64,
            generated_text: String,
            parsed_json: serde_json::Value,
            grammar_backend: String,
            mask_total_us: f64,
            oracle_passed: bool,
            rank_score: f64,
            oracle_raw_text: String,
            oracle_metrics: BTreeMap<String, Json>,
            oracle_tool_args: String,
        }

        let mut outcomes: Vec<CandOutcome> = Vec::with_capacity(specs.len());
        let app_name: String;
        let resolved_parent_id: String;

        {
            let mut g = self.inner.lock().unwrap();
            if let Err(e) =
                g.consent
                    .authorize_tier2("explore_branches", &base_branch, 64 * 1024 * 1024, 5000)
            {
                return err_json(&e);
            }
            if g.neural.is_none() {
                return err_json(
                    "explore_branches requires a real neural GGUF model (--model <path.gguf>)",
                );
            }
            if let Some(app) = g.tree.apps.get(&base_branch) {
                app_name = app.name.clone();
                resolved_parent_id = app.head_branch_id.clone();
            } else if let Some(br) = g.tree.branches.get(&base_branch) {
                app_name = br.app_name.clone();
                resolved_parent_id = br.branch_id.clone();
            } else {
                return err_json(&format!("base branch/app '{base_branch}' not found"));
            }
        }

        // Execute each speculative candidate branch live
        for (cand_idx, spec) in specs.iter().enumerate() {
            // 1. O(1) CoW neural fork (0 extra slabs copied at fork time!)
            let (branch_id, fork_us, extra_slabs_at_fork, gen_text, grammar_backend, mask_total_us, state_fp) = {
                let mut g = self.inner.lock().unwrap();
                // Seal parent neural KV tails once so fork is strictly zero-copy
                if let Some(ref mut nb) = g.neural {
                    if let Some(pkv) = nb.branch_kv.get_mut(&resolved_parent_id) {
                        let _ = pkv.commit_all_tails();
                    }
                }
                let slabs_before = g.tree.slabs.stats().live_slab_count;
                let tf0 = Instant::now();
                let bid = match g.tree.fork(&resolved_parent_id, &spec.label) {
                    Ok(id) => id,
                    Err(e) => return err_json(&format!("CoW tree fork failed: {e}")),
                };
                let mut child_kv = {
                    let nb = g.neural.as_mut().unwrap();
                    let Some(pkv) = nb.branch_kv.get_mut(&resolved_parent_id) else {
                        return err_json(&format!(
                            "parent '{resolved_parent_id}' has no neural KV cache"
                        ));
                    };
                    match pkv.fork() {
                        Ok(k) => k,
                        Err(e) => return err_json(&format!("CoW neural fork failed: {e}")),
                    }
                };
                let fork_us = tf0.elapsed().as_secs_f64() * 1_000_000.0;
                let slabs_after = g.tree.slabs.stats().live_slab_count;
                let extra = slabs_after.saturating_sub(slabs_before) as u64;

                // 2. PDA JSON-Schema AVX-512 constrained neural decode
                let full_prompt = format!("{base_prompt}{}", spec.prompt_suffix);
                let nb = g.neural.as_mut().unwrap();
                let ptoks = nb.tokenizer.encode(&full_prompt, false);
                let mut cur_logits = match nb.model.prefill(&ptoks, &mut child_kv) {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = child_kv.release_all();
                        return err_json(&format!("candidate prefill failed: {e}"));
                    }
                };

                let mut pda = JsonPda::new(compiled_schema.clone());
                let mut bias = vec![0.0f32; cur_logits.len()];
                if spec.seed_bias != 0.0 {
                    // Deterministic tiny seed perturbation across vocab buckets if desired
                    for (vi, b) in bias.iter_mut().enumerate() {
                        let h = ((vi as u64).wrapping_mul(6364136223846793005)
                            ^ ((cand_idx as u64 + 1) * 0x9E37_79B9))
                            >> 56;
                        *b = ((h as f32 / 255.0) - 0.5) * spec.seed_bias;
                    }
                }
                let mut masked_buf = vec![0.0f32; cur_logits.len()];
                let mut gen_toks = Vec::with_capacity(max_tokens);
                let mut gbe = "none";
                let mut mask_us = 0.0f64;

                for step in 0..max_tokens {
                    let tm = Instant::now();
                    let sel = nb
                        .grammar_index
                        .mask_and_select_next(&pda, &cur_logits, &bias, &mut masked_buf);
                    mask_us += tm.elapsed().as_secs_f64() * 1_000_000.0;
                    let (be, next_tok, _, _, _) = match sel {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = child_kv.release_all();
                            return err_json(&format!("candidate PDA decode failed: {e}"));
                        }
                    };
                    gbe = be;
                    match nb.grammar_index.advance_pda(&mut pda, next_tok) {
                        Ok(true) => break,
                        Ok(false) => {}
                        Err(e) => {
                            let _ = child_kv.release_all();
                            return err_json(&format!("candidate PDA advance failed: {e}"));
                        }
                    }
                    gen_toks.push(next_tok);
                    if pda.is_complete() || step + 1 == max_tokens {
                        break;
                    }
                    cur_logits = match nb.model.forward_token(next_tok, &mut child_kv) {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = child_kv.release_all();
                            return err_json(&format!("candidate forward_token failed: {e}"));
                        }
                    };
                }

                let gen_text = nb.tokenizer.decode(&gen_toks);
                let _ = child_kv.commit_all_tails();
                let nt = child_kv.tokens_committed;
                nb.branch_kv.insert(bid.clone(), child_kv);
                if let Some(br) = g.tree.branches.get_mut(&bid) {
                    br.tokens_committed = nt as u32;
                }
                let _ = g.tree.step_branch(&bid, "neural_pda_gen", &gen_text, gen_toks.len() as u32);
                let fp = g.tree.branches[&bid].state_fingerprint();
                (bid, fork_us, extra, gen_text, gbe.to_string(), mask_us, fp)
            };

            let parsed_val: serde_json::Value = match serde_json::from_str(&gen_text) {
                Ok(v) => v,
                Err(e) => {
                    return err_json(&format!(
                        "candidate '{}' generated invalid JSON ({e}): {gen_text:?}",
                        spec.label
                    ));
                }
            };
            if let Err(e) = compiled_schema.validate_value(&parsed_val) {
                return err_json(&format!(
                    "candidate '{}' violated json_schema ({e}): {gen_text}",
                    spec.label
                ));
            }

            // 3. Live Oracle Verification
            let (oracle_passed, rank_score, oracle_raw_text, oracle_metrics, oracle_tool_args) =
                if let Some(tool_name) = oracle.strip_prefix("fieldsmith:") {
                    // Extract either flat args or nested `arguments` object
                    let arg_obj = parsed_val
                        .get("arguments")
                        .and_then(|v| v.as_object())
                        .or_else(|| parsed_val.as_object())
                        .cloned()
                        .unwrap_or_default();
                    let r_mm = arg_obj
                        .get("r_mm")
                        .or_else(|| arg_obj.get("radius_mm"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(10.0)
                        .abs()
                        .max(0.1);
                    let force_n = arg_obj
                        .get("force_n")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(50.0)
                        .abs()
                        .max(0.1);
                    let yield_mpa = arg_obj
                        .get("yield_target_mpa")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(276.0);

                    let mut ha = BTreeMap::new();
                    ha.insert("mode".into(), Json::Str("point".into()));
                    ha.insert("r_mm".into(), Json::Number(r_mm));
                    ha.insert("force_n".into(), Json::Number(force_n));
                    ha.insert("e_indenter_mpa".into(), Json::Number(210000.0));
                    ha.insert("nu_indenter".into(), Json::Number(0.30));
                    ha.insert("e_target_mpa".into(), Json::Number(70000.0));
                    ha.insert("nu_target".into(), Json::Number(0.33));
                    ha.insert("yield_target_mpa".into(), Json::Number(yield_mpa));
                    ha.insert("persist_to_doc".into(), Json::Bool(false));
                    let ha_json = Json::Object(ha);
                    let ha_str = ha_json.to_compact_string();

                    let call_res = {
                        let mut g = self.inner.lock().unwrap();
                        if let Err(e) = g.consent.authorize_tier3(
                            "call_bridge",
                            "fieldsmith-mcp",
                            policy_id.as_deref(),
                        ) {
                            return err_json(&e);
                        }
                        g.bridges
                            .call_bridge_tool("fieldsmith-mcp", tool_name, &ha_json)
                    };
                    match call_res {
                        Ok(r) => {
                            let inner_j = parse_json(&r.text).unwrap_or(Json::Null);
                            let p0 = inner_j
                                .as_obj()
                                .and_then(|o| o.get("p0_mpa"))
                                .and_then(|v| match v {
                                    Json::Number(n) => Some(*n),
                                    _ => None,
                                })
                                .unwrap_or(f64::INFINITY);
                            let ysf = inner_j
                                .as_obj()
                                .and_then(|o| o.get("yield_sf"))
                                .and_then(|v| match v {
                                    Json::Number(n) => Some(*n),
                                    _ => None,
                                })
                                .unwrap_or(0.0);
                            let bsf = inner_j
                                .as_obj()
                                .and_then(|o| o.get("brinell_sf"))
                                .and_then(|v| match v {
                                    Json::Number(n) => Some(*n),
                                    _ => None,
                                })
                                .unwrap_or(0.0);
                            let brinells = inner_j
                                .as_obj()
                                .and_then(|o| o.get("brinells"))
                                .and_then(Json::as_bool)
                                .unwrap_or(true);
                            let passed = !r.is_error && !brinells && ysf >= 1.0 && bsf >= 1.0;
                            let score = if passed {
                                ysf + bsf
                            } else {
                                ysf - 10.0
                            };
                            let mut om = BTreeMap::new();
                            om.insert("r_mm".into(), Json::Number(r_mm));
                            om.insert("force_n".into(), Json::Number(force_n));
                            om.insert("p0_mpa".into(), Json::Number(p0));
                            om.insert("yield_sf".into(), Json::Number(ysf));
                            om.insert("brinell_sf".into(), Json::Number(bsf));
                            om.insert("brinells".into(), Json::Bool(brinells));
                            om.insert("rank_score".into(), Json::Number(score));
                            (passed, score, r.text, om, ha_str)
                        }
                        Err(e) => return err_json(&format!("live fieldsmith oracle failed: {e}")),
                    }
                } else if let Some(wasm_spec) = oracle.strip_prefix("wasm:") {
                    let tool_name = if wasm_spec.contains("kv-stats") {
                        "kv-stats"
                    } else {
                        wasm_spec
                    };
                    // Extract numeric values from generated JSON for kv-stats.wasm stdin
                    let mut nums = Vec::new();
                    collect_json_numbers(&parsed_val, &mut nums);
                    if nums.is_empty() {
                        nums.push(1.0);
                    }
                    let stdin_s = nums
                        .iter()
                        .map(|n| format!("{n:.4}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    match self.sandbox.run_tool(tool_name, &[], stdin_s.as_bytes()) {
                        Ok(r) => {
                            let mean_val: f64 = nums.iter().sum::<f64>() / (nums.len() as f64);
                            let mut om = BTreeMap::new();
                            om.insert("wasm_ok".into(), Json::Bool(r.ok));
                            om.insert("instantiate_us".into(), Json::Number(r.instantiate_us));
                            om.insert("mean_input".into(), Json::Number(mean_val));
                            (r.ok, if r.ok { mean_val } else { -1e9 }, r.stdout, om, stdin_s)
                        }
                        Err(e) => return err_json(&format!("WASIp2 oracle failed: {e}")),
                    }
                } else {
                    return err_json(&format!(
                        "unsupported oracle '{oracle}' (expected fieldsmith:<tool> or wasm:<tool>)"
                    ));
                };

            outcomes.push(CandOutcome {
                label: spec.label.clone(),
                branch_id,
                state_fingerprint: state_fp,
                fork_us,
                extra_slabs_at_fork,
                generated_text: gen_text,
                parsed_json: parsed_val,
                grammar_backend,
                mask_total_us,
                oracle_passed,
                rank_score,
                oracle_raw_text,
                oracle_metrics,
                oracle_tool_args,
            });
        }

        // 4. Deterministic ranking: passed DESC, rank_score DESC, branch_id ASC
        outcomes.sort_by(|a, b| {
            b.oracle_passed
                .cmp(&a.oracle_passed)
                .then_with(|| b.rank_score.total_cmp(&a.rank_score))
                .then_with(|| a.branch_id.cmp(&b.branch_id))
        });

        let winner = &outcomes[0];
        let losers = &outcomes[1..];

        // 5. Automatic rollback of all losing branches
        let mut rolled_back_json = Vec::new();
        let mut total_reclaimed = 0u64;
        let mut neural_reclaimed_total = 0u64;
        {
            let mut g = self.inner.lock().unwrap();
            for loser in losers {
                let tree_rec = g.tree.rollback(&loser.branch_id).unwrap_or(0);
                let mut neural_rec = 0u64;
                if let Some(ref mut nb) = g.neural {
                    if let Some(mut nkv) = nb.branch_kv.remove(&loser.branch_id) {
                        neural_rec = nkv.release_all().unwrap_or(0);
                    }
                }
                total_reclaimed += tree_rec + neural_rec;
                neural_reclaimed_total += neural_rec;
                let mut m = BTreeMap::new();
                m.insert("label".into(), Json::Str(loser.label.clone()));
                m.insert("branch_id".into(), Json::Str(loser.branch_id.clone()));
                m.insert("oracle_passed".into(), Json::Bool(loser.oracle_passed));
                m.insert("rank_score".into(), Json::Number(loser.rank_score));
                m.insert("reclaimed_slabs".into(), Json::Number((tree_rec + neural_rec) as f64));
                m.insert("neural_slabs_reclaimed".into(), Json::Number(neural_rec as f64));
                rolled_back_json.push(Json::Object(m));
            }
        }

        // 6. Automatic Contract #4 paired preference JSONL emission (worst loser vs winner)
        let worst = losers.last().unwrap();
        let git_rev = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".into());
        let exe_sha = env::current_exe()
            .ok()
            .and_then(|p| fs::read(p).ok())
            .map(|b| digest_to_hex(&sha256_bytes(&b)))
            .unwrap_or_else(|| digest_to_hex(&sha256_bytes(b"crucible-runtime")));
        let pair_id = format!(
            "pair-explore-{}",
            &digest_to_hex(&sha256_bytes(
                format!("{}:{}", winner.branch_id, worst.branch_id).as_bytes()
            ))[..12]
        );

        let mut rej_metrics = worst.oracle_metrics.clone();
        rej_metrics.insert("fork_us".into(), Json::Number(worst.fork_us));
        rej_metrics.insert("extra_slabs_at_fork".into(), Json::Number(worst.extra_slabs_at_fork as f64));
        rej_metrics.insert("mask_total_us".into(), Json::Number(worst.mask_total_us));
        rej_metrics.insert("branch_fingerprint".into(), Json::Str(worst.state_fingerprint.clone()));
        rej_metrics.insert("reclaimed_slabs".into(), Json::Number(total_reclaimed as f64));

        let mut acc_metrics = winner.oracle_metrics.clone();
        acc_metrics.insert("fork_us".into(), Json::Number(winner.fork_us));
        acc_metrics.insert("extra_slabs_at_fork".into(), Json::Number(winner.extra_slabs_at_fork as f64));
        acc_metrics.insert("mask_total_us".into(), Json::Number(winner.mask_total_us));
        acc_metrics.insert("branch_fingerprint".into(), Json::Str(winner.state_fingerprint.clone()));

        let mut rec_rejected = TrajectoryRecord {
            id: format!("traj-explore-{}-rejected", worst.label),
            schema_version: SCHEMA_VERSION.into(),
            timestamp: "2026-12-02T01:30:00Z".into(),
            pair_kind: PairKind::Preference,
            fork_role: Some(ForkRole::Rejected),
            pair_id: Some(pair_id.clone()),
            messages: vec![
                Message {
                    role: "system".into(),
                    content: format!("Crucible autonomous explore_branches runtime (oracle={oracle}, PDA JSON-Schema AVX-512 constrained decode)."),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message {
                    role: "user".into(),
                    content: base_prompt.clone(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning: Some(format!("Candidate '{}' generated schema-constrained JSON {} on CoW branch '{}' (fork {:.1} us).", worst.label, worst.generated_text, worst.branch_id, worst.fork_us)),
                    tool_calls: vec![ToolCall {
                        id: "tc_explore_rej".into(),
                        name: oracle.clone(),
                        arguments: worst.oracle_tool_args.clone(),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: worst.oracle_raw_text.clone(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("tc_explore_rej".into()),
                },
                Message {
                    role: "assistant".into(),
                    content: format!("Candidate '{}' lost oracle ranking (passed={}, score={:.3}); rolled back branch '{}' reclaiming {} slabs ({} neural KV).", worst.label, worst.oracle_passed, worst.rank_score, worst.branch_id, total_reclaimed, neural_reclaimed_total),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            oracle: OracleVerdict {
                verifier: format!("crucible-runtime explore_branches + {oracle}"),
                passed: worst.oracle_passed,
                metrics: rej_metrics,
                git_rev: git_rev.clone(),
                artifact_sha256: exe_sha.clone(),
            },
        };

        let mut rec_accepted = TrajectoryRecord {
            id: format!("traj-explore-{}-accepted", winner.label),
            schema_version: SCHEMA_VERSION.into(),
            timestamp: "2026-12-02T01:30:01Z".into(),
            pair_kind: PairKind::Preference,
            fork_role: Some(ForkRole::Accepted),
            pair_id: Some(pair_id),
            messages: vec![
                Message {
                    role: "system".into(),
                    content: format!("Crucible autonomous explore_branches runtime (oracle={oracle}, PDA JSON-Schema AVX-512 constrained decode)."),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message {
                    role: "user".into(),
                    content: base_prompt.clone(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning: Some(format!("Candidate '{}' generated schema-constrained JSON {} on CoW branch '{}' (fork {:.1} us).", winner.label, winner.generated_text, winner.branch_id, winner.fork_us)),
                    tool_calls: vec![ToolCall {
                        id: "tc_explore_acc".into(),
                        name: oracle.clone(),
                        arguments: winner.oracle_tool_args.clone(),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: winner.oracle_raw_text.clone(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("tc_explore_acc".into()),
                },
                Message {
                    role: "assistant".into(),
                    content: format!("Candidate '{}' won oracle ranking (passed={}, score={:.3}) with validated JSON {}.", winner.label, winner.oracle_passed, winner.rank_score, winner.generated_text),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
            ],
            oracle: OracleVerdict {
                verifier: format!("crucible-runtime explore_branches + {oracle}"),
                passed: winner.oracle_passed,
                metrics: acc_metrics,
                git_rev,
                artifact_sha256: exe_sha,
            },
        };

        rec_rejected.scrub_and_normalize();
        rec_accepted.scrub_and_normalize();
        let mut traj_body = String::new();
        traj_body.push_str(&rec_rejected.to_json().to_compact_string());
        traj_body.push('\n');
        traj_body.push_str(&rec_accepted.to_json().to_compact_string());
        traj_body.push('\n');
        let traj_valid = validate_jsonl(&traj_body).is_ok();
        let mut traj_written = None;
        if let Some(ref out_p) = trajectory_out {
            let p = Path::new(out_p);
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if fs::write(p, &traj_body).is_ok() {
                traj_written = Some(out_p.clone());
            }
        }

        // 7. Gated Tier 4 promote_head if requested (missing/invalid token MUST fail without mutating HEAD!)
        let mut promoted = false;
        let mut promoted_ledger_hash = None;
        let mut promote_denied_err = None;
        if auto_promote_tier4 {
            let mut g = self.inner.lock().unwrap();
            match g
                .consent
                .authorize_tier4("promote_head", &app_name, approval_token.as_deref())
            {
                Err(e) => {
                    promote_denied_err = Some(e);
                }
                Ok(()) => {
                    let summary_content = format!(
                        "explore_branches winner '{}' ({}): oracle={} passed={} score={:.3}",
                        winner.label,
                        winner.generated_text,
                        oracle,
                        winner.oracle_passed,
                        winner.rank_score,
                    );
                    let old_head = g.tree.apps.get(&app_name).map(|a| a.head_branch_id.clone());
                    match g.tree.promote_head(
                        &app_name,
                        &winner.branch_id,
                        "explore_branches_winner",
                        &summary_content,
                    ) {
                        Ok((new_head, new_lhash)) => {
                            let slabs = Arc::clone(&g.tree.slabs);
                            let ledger_text =
                                render_ledger_text(&app_name, &g.tree.apps[&app_name].active_ledger);
                            if let Some(ref mut nb) = g.neural {
                                let tokens = nb.tokenizer.encode(&ledger_text, false);
                                let mut kv = NeuralKvBranch::new(
                                    slabs,
                                    nb.model.cfg.n_layer,
                                    nb.model.cfg.n_kv_embd,
                                );
                                if let Ok(logits) = nb.model.prefill(&tokens, &mut kv) {
                                    let _ = kv.commit_all_tails();
                                    if let Some(ref dir) = nb.slab_dir {
                                        let _ = save_cold_manifest(
                                            dir,
                                            &nb.model,
                                            &app_name,
                                            &ledger_text,
                                            &mut kv,
                                            &logits,
                                        );
                                    }
                                    if let Some(mut old_p) = nb.branch_kv.insert(new_head.clone(), kv) {
                                        let _ = old_p.release_all();
                                    }
                                    if let Some(ref oh) = old_head {
                                        if oh != &new_head {
                                            if let Some(mut old_h) = nb.branch_kv.remove(oh) {
                                                let _ = old_h.release_all();
                                            }
                                        }
                                    }
                                }
                            }
                            promoted = true;
                            promoted_ledger_hash = Some(new_lhash);
                        }
                        Err(e) => {
                            promote_denied_err = Some(e);
                        }
                    }
                }
            }
        }

        let cand_arr: Vec<Json> = outcomes
            .iter()
            .map(|c| {
                let mut m = BTreeMap::new();
                m.insert("label".into(), Json::Str(c.label.clone()));
                m.insert("branch_id".into(), Json::Str(c.branch_id.clone()));
                m.insert("fork_us".into(), Json::Number(c.fork_us));
                m.insert("extra_slabs_at_fork".into(), Json::Number(c.extra_slabs_at_fork as f64));
                m.insert("generated_text".into(), Json::Str(c.generated_text.clone()));
                m.insert("grammar_backend".into(), Json::Str(c.grammar_backend.clone()));
                m.insert("mask_total_us".into(), Json::Number(c.mask_total_us));
                m.insert("oracle_passed".into(), Json::Bool(c.oracle_passed));
                m.insert("rank_score".into(), Json::Number(c.rank_score));
                m.insert("oracle_metrics".into(), Json::Object(c.oracle_metrics.clone()));
                let _ = &c.parsed_json;
                Json::Object(m)
            })
            .collect();

        let mut out = BTreeMap::new();
        out.insert("app_name".into(), Json::Str(app_name));
        out.insert("oracle".into(), Json::Str(oracle));
        out.insert("winner_label".into(), Json::Str(winner.label.clone()));
        out.insert("winner_branch_id".into(), Json::Str(winner.branch_id.clone()));
        out.insert("winner_passed".into(), Json::Bool(winner.oracle_passed));
        out.insert("winner_rank_score".into(), Json::Number(winner.rank_score));
        out.insert("winner_generated_text".into(), Json::Str(winner.generated_text.clone()));
        out.insert("candidates".into(), Json::Array(cand_arr));
        out.insert("rolled_back".into(), Json::Array(rolled_back_json));
        out.insert("total_reclaimed_slabs".into(), Json::Number(total_reclaimed as f64));
        out.insert(
            "neural_slabs_reclaimed".into(),
            Json::Number(neural_reclaimed_total as f64),
        );
        out.insert("trajectory_valid".into(), Json::Bool(traj_valid));
        out.insert(
            "trajectory_out".into(),
            traj_written.map(Json::Str).unwrap_or(Json::Null),
        );
        out.insert("promoted".into(), Json::Bool(promoted));
        out.insert("head_mutated".into(), Json::Bool(promoted));
        out.insert(
            "new_ledger_hash".into(),
            promoted_ledger_hash.map(Json::Str).unwrap_or(Json::Null),
        );
        if let Some(err_msg) = promote_denied_err {
            out.insert("error".into(), Json::Str(err_msg));
            return (true, Json::Object(out));
        }
        (false, Json::Object(out))
    }
}

fn collect_json_numbers(v: &serde_json::Value, out: &mut Vec<f64>) {
    match v {
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                out.push(f);
            }
        }
        serde_json::Value::Array(a) => {
            for x in a {
                collect_json_numbers(x, out);
            }
        }
        serde_json::Value::Object(m) => {
            for x in m.values() {
                collect_json_numbers(x, out);
            }
        }
        _ => {}
    }
}

/// Handle to a running background Streamable HTTP MCP server.
pub struct McpServerHandle {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    pub requests_served: Arc<AtomicU64>,
}

impl McpServerHandle {
    pub fn endpoint_url(&self) -> String {
        format!("http://{}/mcp", self.addr)
    }

    pub fn healthz_url(&self) -> String {
        format!("http://{}/healthz", self.addr)
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl Drop for McpServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Hard cap on inbound HTTP request body size (`2 MiB`) enforced BEFORE buffer allocation.
pub const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
pub const HTTP_IO_TIMEOUT_SECS: u64 = 30;
pub const MAX_CONCURRENT_HTTP_REQUESTS: usize = 16;

/// Strict HTTP `Content-Security-Policy` applied to every `GET /share/<sha256>` standalone response.
pub const SHARE_CSP_HEADER: &str = "sandbox allow-scripts; default-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:";

/// HTTP surface security policy shared between `crucible-runtime` and `crucible-serve`.
#[derive(Debug, Clone)]
pub struct HttpSecurityPolicy {
    pub allow_non_loopback: bool,
    pub auth_token: Option<String>,
    pub max_body_bytes: usize,
    pub max_header_bytes: usize,
    pub max_concurrent_requests: usize,
    pub io_timeout_secs: u64,
}

impl Default for HttpSecurityPolicy {
    fn default() -> Self {
        Self {
            allow_non_loopback: false,
            auth_token: None,
            max_body_bytes: MAX_HTTP_BODY_BYTES,
            max_header_bytes: MAX_HTTP_HEADER_BYTES,
            max_concurrent_requests: MAX_CONCURRENT_HTTP_REQUESTS,
            io_timeout_secs: HTTP_IO_TIMEOUT_SECS,
        }
    }
}

/// Returns true iff `bind_addr` targets a loopback interface (`127.0.0.1`, `localhost`, `::1`).
pub fn is_loopback_bind(bind_addr: &str) -> bool {
    let s = bind_addr.trim();
    if let Ok(sa) = s.parse::<SocketAddr>() {
        return sa.ip().is_loopback();
    }
    let host = if let Some(rest) = s.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        s.rsplit_once(':').map(|(h, _)| h).unwrap_or(s)
    };
    let h = host.to_ascii_lowercase();
    h == "127.0.0.1" || h == "localhost" || h == "::1"
}

/// Enforce loopback-only bind by default: non-loopback addresses (e.g. `0.0.0.0` or LAN IP) are
/// rejected unless BOTH `allow_non_loopback == true` AND a non-empty `auth_token` are configured.
pub fn validate_bind_policy(bind_addr: &str, policy: &HttpSecurityPolicy) -> Result<(), String> {
    if is_loopback_bind(bind_addr) {
        return Ok(());
    }
    if !policy.allow_non_loopback {
        return Err(format!(
            "BindPolicyDenied: refusing non-loopback bind '{bind_addr}' without --allow-non-loopback AND --auth-token (or CRUCIBLE_AUTH_TOKEN)"
        ));
    }
    let has_tok = policy
        .auth_token
        .as_deref()
        .map(|t| !t.trim().is_empty())
        .unwrap_or(false);
    if !has_tok {
        return Err(format!(
            "BindPolicyDenied: refusing non-loopback bind '{bind_addr}' without non-empty --auth-token (or CRUCIBLE_AUTH_TOKEN)"
        ));
    }
    Ok(())
}

fn extract_host_no_port(raw: &str) -> String {
    let t = raw.trim().to_ascii_lowercase();
    if let Some(rest) = t.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("").to_string();
    }
    match t.rsplit_once(':') {
        Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => h.to_string(),
        _ => t,
    }
}

fn is_allowed_host_for_addr(host: &str, bound_addr: SocketAddr, allow_non_loopback: bool) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h == "127.0.0.1" || h == "localhost" || h == "::1" {
        return true;
    }
    if allow_non_loopback {
        let bound_ip = bound_addr.ip().to_string().to_ascii_lowercase();
        if h == bound_ip || bound_addr.ip().is_unspecified() {
            return true;
        }
    }
    false
}

/// DNS-rebinding defense: validate the HTTP `Host` header against the bound loopback/interface host.
pub fn validate_host_header(
    host_header: Option<&str>,
    bound_addr: SocketAddr,
    allow_non_loopback: bool,
) -> Result<(), String> {
    let Some(raw) = host_header.filter(|s| !s.trim().is_empty()) else {
        return Err("HostHeaderRejected: missing HTTP Host header".into());
    };
    let host = extract_host_no_port(raw);
    if !is_allowed_host_for_addr(&host, bound_addr, allow_non_loopback) {
        return Err(format!(
            "HostHeaderRejected: Host '{raw}' is not allowed for bound address {bound_addr}"
        ));
    }
    Ok(())
}

/// CSRF defense: on mutating requests (`POST`, `PUT`, `DELETE`, `PATCH`), if an `Origin` header is
/// present, validate its host matches loopback / bound host.
pub fn validate_origin_header(
    method: &str,
    origin_header: Option<&str>,
    bound_addr: SocketAddr,
    allow_non_loopback: bool,
) -> Result<(), String> {
    if !matches!(method, "POST" | "PUT" | "DELETE" | "PATCH") {
        return Ok(());
    }
    let Some(raw) = origin_header.filter(|s| !s.trim().is_empty()) else {
        return Ok(());
    };
    let stripped = raw
        .trim()
        .strip_prefix("http://")
        .or_else(|| raw.trim().strip_prefix("https://"))
        .unwrap_or("");
    let authority = stripped.split('/').next().unwrap_or("");
    let host = extract_host_no_port(authority);
    if host.is_empty() || !is_allowed_host_for_addr(&host, bound_addr, allow_non_loopback) {
        return Err(format!(
            "OriginHeaderRejected: cross-origin '{raw}' rejected on {method}"
        ));
    }
    Ok(())
}

/// Require `Authorization: Bearer <token>` on API/MCP requests when `auth_token` is configured.
pub fn check_bearer_auth(
    auth_header: Option<&str>,
    required_token: Option<&str>,
) -> Result<(), String> {
    let Some(req_tok) = required_token.filter(|t| !t.trim().is_empty()) else {
        return Ok(());
    };
    let provided = auth_header
        .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");
    if provided != req_tok {
        return Err("Unauthorized: valid Authorization: Bearer <token> required".into());
    }
    Ok(())
}

/// Spawn the native Streamable HTTP MCP server bound to `bind_addr` (loopback-only default policy).
pub fn spawn_mcp_server(
    runtime: Arc<CrucibleRuntime>,
    bind_addr: &str,
) -> Result<McpServerHandle, String> {
    spawn_mcp_server_with_policy(runtime, bind_addr, HttpSecurityPolicy::default())
}

/// Spawn the native Streamable HTTP MCP server with an explicit [`HttpSecurityPolicy`].
pub fn spawn_mcp_server_with_policy(
    runtime: Arc<CrucibleRuntime>,
    bind_addr: &str,
    policy: HttpSecurityPolicy,
) -> Result<McpServerHandle, String> {
    validate_bind_policy(bind_addr, &policy)?;
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind MCP server at {bind_addr}: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let requests_served = Arc::new(AtomicU64::new(0));
    let req_bg = Arc::clone(&requests_served);
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let policy_arc = Arc::new(policy);

    let join = thread::Builder::new()
        .name("crucible-mcp-http".into())
        .spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = conn else {
                    continue;
                };
                let cur = in_flight.fetch_add(1, Ordering::AcqRel);
                if cur >= policy_arc.max_concurrent_requests.max(1) {
                    in_flight.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(2)));
                    let _ = write_http_response(
                        &mut stream,
                        503,
                        None,
                        Some(r#"{"error":"ServiceUnavailable: concurrent request limit reached"}"#),
                    );
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                let rt = Arc::clone(&runtime);
                let rc = Arc::clone(&req_bg);
                let pol = Arc::clone(&policy_arc);
                let infl = Arc::clone(&in_flight);
                thread::spawn(move || {
                    struct InFlightGuard(Arc<std::sync::atomic::AtomicUsize>);
                    impl Drop for InFlightGuard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    let _guard = InFlightGuard(infl);
                    let _ = handle_http_connection(stream, &rt, &rc, addr, &pol);
                });
            }
        })
        .map_err(|e| format!("failed to spawn MCP server thread: {e}"))?;

    Ok(McpServerHandle {
        addr,
        stop,
        join: Some(join),
        requests_served,
    })
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    out: &mut String,
    remaining: usize,
) -> Result<usize, String> {
    out.clear();
    let mut limited = reader.take((remaining + 1) as u64);
    let n = limited.read_line(out).map_err(|e| e.to_string())?;
    Ok(n)
}

fn handle_http_connection(
    mut stream: TcpStream,
    runtime: &CrucibleRuntime,
    counter: &AtomicU64,
    bound_addr: SocketAddr,
    policy: &HttpSecurityPolicy,
) -> Result<(), String> {
    let io_timeout = std::time::Duration::from_secs(policy.io_timeout_secs.max(1));
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));

    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let max_hdr = policy.max_header_bytes.max(512);
    let mut header_bytes = 0usize;
    let mut req_line = String::new();
    let n0 = read_bounded_line(&mut reader, &mut req_line, max_hdr)?;
    if n0 == 0 {
        return Ok(());
    }
    header_bytes += n0;
    if header_bytes > max_hdr {
        return write_http_response(
            &mut stream,
            431,
            None,
            Some(r#"{"error":"RequestHeaderFieldsTooLarge: header exceeds 16 KiB cap"}"#),
        );
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1];

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let rem = max_hdr.saturating_sub(header_bytes);
        let n = read_bounded_line(&mut reader, &mut line, rem)?;
        header_bytes += n;
        if header_bytes > max_hdr {
            return write_http_response(
                &mut stream,
                431,
                None,
                Some(r#"{"error":"RequestHeaderFieldsTooLarge: header exceeds 16 KiB cap"}"#),
            );
        }
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    // 1. DNS-rebinding & CSRF protection (BEFORE reading request body!)
    if let Err(msg) = validate_host_header(
        headers.get("host").map(String::as_str),
        bound_addr,
        policy.allow_non_loopback,
    ) {
        let body = format!(r#"{{"error":"{}"}}"#, msg.replace('"', "'"));
        return write_http_response(&mut stream, 403, None, Some(&body));
    }
    if let Err(msg) = validate_origin_header(
        method,
        headers.get("origin").map(String::as_str),
        bound_addr,
        policy.allow_non_loopback,
    ) {
        let body = format!(r#"{{"error":"{}"}}"#, msg.replace('"', "'"));
        return write_http_response(&mut stream, 403, None, Some(&body));
    }

    // 2. Bearer auth token check when configured
    let clean_path = path.split('?').next().unwrap_or(path);
    let is_api_or_mcp = clean_path.starts_with("/api/") || clean_path == "/mcp";
    if is_api_or_mcp {
        if let Err(msg) = check_bearer_auth(
            headers.get("authorization").map(String::as_str),
            policy.auth_token.as_deref(),
        ) {
            let body = format!(r#"{{"error":"{}"}}"#, msg.replace('"', "'"));
            return write_http_response(&mut stream, 401, None, Some(&body));
        }
    }

    // 3. Hard request body size cap (reject with 413 Payload Too Large BEFORE allocating!)
    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if content_len > policy.max_body_bytes {
        let body = format!(
            r#"{{"error":"PayloadTooLarge: body {} B exceeds {} B limit"}}"#,
            content_len, policy.max_body_bytes
        );
        return write_http_response(&mut stream, 413, None, Some(&body));
    }

    let mut body_buf = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body_buf)
            .map_err(|e| format!("read body failed: {e}"))?;
    }
    let sid_hdr = headers.get("mcp-session-id").map(String::as_str);
    let host_hdr = headers.get("host").map(String::as_str).unwrap_or("127.0.0.1:18790");

    counter.fetch_add(1, Ordering::Relaxed);

    if let Ok(mut studio) = runtime.studio.lock() {
        if let Some((st, ct, bytes)) = studio.handle_http(method, clean_path, host_hdr, &body_buf) {
            let extra_csp = if clean_path.starts_with("/share/") && st == 200 {
                Some(SHARE_CSP_HEADER)
            } else {
                None
            };
            return write_raw_http_response(&mut stream, st, ct, extra_csp, &bytes);
        }
    }

    if method == "GET" && (clean_path == "/healthz" || clean_path == "/health") {
        let maps = inspect_proc_self_maps().ok();
        let mut out = BTreeMap::new();
        out.insert("status".into(), Json::Str("ok".into()));
        out.insert("pid".into(), Json::Number(std::process::id() as f64));
        if let Some(m) = maps {
            out.insert("rwxp_mappings".into(), Json::Number(m.rwxp_mappings as f64));
            out.insert("libcuda_mappings".into(), Json::Number(m.libcuda_mappings as f64));
            out.insert("libpython_mappings".into(), Json::Number(m.libpython_mappings as f64));
            out.insert("process_hygiene_clean".into(), Json::Bool(m.is_clean()));
        }
        if let Ok(g) = runtime.inner.lock() {
            out.insert("neural_enabled".into(), Json::Bool(g.neural.is_some()));
            if let Some(ref nb) = g.neural {
                out.insert("model_name".into(), Json::Str(nb.model.cfg.name.clone()));
                out.insert(
                    "model_sha256".into(),
                    Json::Str(nb.model.model_sha256().to_string()),
                );
                out.insert("woke_from_nvme".into(), Json::Bool(nb.woke_from_nvme));
                out.insert("cold_wake_ms".into(), Json::Number(nb.cold_wake_ms));
                out.insert("cold_wake_slabs".into(), Json::Number(nb.cold_wake_slabs as f64));
                out.insert(
                    "cold_wake_io_uring_sqes".into(),
                    Json::Number(nb.cold_wake_io_uring_sqes as f64),
                );
            }
        }
        let body = Json::Object(out).to_compact_string();
        return write_http_response(&mut stream, 200, None, Some(&body));
    }

    if method == "DELETE" && path == "/mcp" {
        if let Some(sid) = sid_hdr {
            runtime.drop_session(sid);
        }
        return write_http_response(&mut stream, 204, None, None);
    }

    if method == "POST" && path == "/mcp" {
        let body_str = String::from_utf8_lossy(&body_buf);
        match parse_json(&body_str) {
            Ok(req_json) => {
                let (status, resp_sid, resp_body) = runtime.handle_jsonrpc(&req_json, sid_hdr);
                let body_text = resp_body.map(|j| j.to_compact_string());
                return write_http_response(
                    &mut stream,
                    status,
                    resp_sid.as_deref(),
                    body_text.as_deref(),
                );
            }
            Err(e) => {
                let err_j = jsonrpc_error(&Json::Null, -32700, &format!("parse error: {e}"));
                let txt = err_j.to_compact_string();
                return write_http_response(&mut stream, 400, None, Some(&txt));
            }
        }
    }

    write_http_response(&mut stream, 404, None, Some(r#"{"error":"not found"}"#))
}

fn write_raw_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    csp_header: Option<&str>,
    body: &[u8],
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let mut resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(csp) = csp_header {
        resp.push_str(&format!("Content-Security-Policy: {csp}\r\n"));
    }
    resp.push_str("\r\n");
    stream
        .write_all(resp.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write raw HTTP response failed: {e}"))
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    session_id: Option<&str>,
    body: Option<&str>,
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let payload = body.unwrap_or("");
    let mut resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n",
        payload.len()
    );
    if let Some(sid) = session_id {
        resp.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
    }
    resp.push_str("\r\n");
    stream
        .write_all(resp.as_bytes())
        .and_then(|_| stream.write_all(payload.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| e.to_string())
}

fn jsonrpc_result(id: &Json, result: Json) -> Json {
    let mut m = BTreeMap::new();
    m.insert("jsonrpc".into(), Json::Str("2.0".into()));
    m.insert("id".into(), id.clone());
    m.insert("result".into(), result);
    Json::Object(m)
}

fn jsonrpc_error(id: &Json, code: i64, msg: &str) -> Json {
    let mut err = BTreeMap::new();
    err.insert("code".into(), Json::Number(code as f64));
    err.insert("message".into(), Json::Str(msg.to_string()));
    let mut m = BTreeMap::new();
    m.insert("jsonrpc".into(), Json::Str("2.0".into()));
    m.insert("id".into(), id.clone());
    m.insert("error".into(), Json::Object(err));
    Json::Object(m)
}

fn err_json(msg: &str) -> (bool, Json) {
    let mut m = BTreeMap::new();
    m.insert("error".into(), Json::Str(msg.to_string()));
    (true, Json::Object(m))
}

fn bridge_to_json(b: BridgeDescriptor) -> Json {
    let mut m = BTreeMap::new();
    m.insert("id".into(), Json::Str(b.id));
    m.insert("kind".into(), Json::Str(b.kind));
    m.insert("endpoint".into(), Json::Str(b.endpoint));
    m.insert("transport".into(), Json::Str(b.transport));
    m.insert("description".into(), Json::Str(b.description));
    m.insert("consent_tier".into(), Json::Str(b.consent_tier.as_str().into()));
    m.insert("reachable".into(), Json::Bool(b.reachable));
    m.insert(
        "http_status".into(),
        b.http_status
            .map(|n| Json::Number(n as f64))
            .unwrap_or(Json::Null),
    );
    m.insert(
        "jsonrpc_error_code".into(),
        b.jsonrpc_error_code
            .map(|n| Json::Number(n as f64))
            .unwrap_or(Json::Null),
    );
    m.insert(
        "discovered_tools".into(),
        b.discovered_tools
            .map(|n| Json::Number(n as f64))
            .unwrap_or(Json::Null),
    );
    m.insert(
        "server_name".into(),
        b.server_name.map(Json::Str).unwrap_or(Json::Null),
    );
    m.insert(
        "error".into(),
        b.last_error.map(Json::Str).unwrap_or(Json::Null),
    );
    Json::Object(m)
}

fn tool_def(name: &str, desc: &str) -> Json {
    let mut schema = BTreeMap::new();
    schema.insert("type".into(), Json::Str("object".into()));
    schema.insert("properties".into(), Json::Object(BTreeMap::new()));
    let mut m = BTreeMap::new();
    m.insert("name".into(), Json::Str(name.into()));
    m.insert("description".into(), Json::Str(desc.into()));
    m.insert("inputSchema".into(), Json::Object(schema));
    Json::Object(m)
}

fn tool_definitions() -> Vec<Json> {
    vec![
        tool_def("list_apps", "Tier 1: List registered two-layer KV-cache apps and compiled (model_sha256, ledger_hash) heads."),
        tool_def("inspect_tree", "Tier 1: Inspect Hybrid KV+SSM state tree branches and tiered DDR5/NVMe slab telemetry."),
        tool_def("inspect_ledger", "Tier 1: Inspect an app's Canonical Replay Ledger (human-readable constitution + history)."),
        tool_def("list_bridges", "Tier 1: Live-probe and list registered external Environment Bridges (fieldsmith, haven, etc.)."),
        tool_def("fork_branch", "Tier 2: O(1) copy-on-write fork of an app head or branch across all neural KV and SSM slabs."),
        tool_def("rollback_branch", "Tier 2: Discard an unpromoted speculative branch and reclaim unshared neural KV+SSM slabs."),
        tool_def("generate", "Tier 2: Autoregressive neural decode from an app/branch's compiled KV slabs with PDA JSON + JSON-Schema AVX-512 masking."),
        tool_def("explore_branches", "Tier 2/3/4: Autonomous multi-branch CoW fork, PDA schema-constrained decode, live oracle verify, rank, rollback losers, emit Contract #4 pair, and optional Tier 4 promote."),
        tool_def("run_wasm_tool", "Tier 2: Execute an in-loop W^X WASIp2 tool with zero ambient FS/net authority."),
        tool_def("append_ledger", "Tier 3: Append a verified measurement or session log entry to an app's Canonical Replay Ledger and sync neural KV slabs."),
        tool_def("call_bridge", "Tier 3: Invoke a tool across a registered external Bridge under a rate-limited standing policy."),
        tool_def("compact_ledger", "Tier 3: Run real neural + structural canary-verified ledger compaction under a standing policy."),
        tool_def("promote_head", "Tier 4: Promote a verified branch to an app's Canonical Replay Ledger and persist NVMe slabs (requires explicit Tier 4 approval token)."),
        tool_def("manage_standing_policy", "Tier 1/4: List, kill-switch, or grant (Tier 4 approval) scoped Tier 3 standing policies."),
        tool_def("ingest_external", "Tier 1: Ingest read-only external/Maildir content into a CoW branch, tainting it UntrustedExternal."),
        tool_def("draft_email", "Tier 2: Create a reversible email draft isolated inside a CoW branch with zero external side effects."),
        tool_def("send_email", "Tier 4: Digest-bound outbound email send requiring untainted branch and sha256(recipient||NUL||subject||NUL||body) Tier 4 approval."),
        tool_def("call_url_bridge", "Tier 3/4: Gate a URL/browser bridge call against the non-overridable banking-origin deny-list."),
    ]
}

#[cfg(test)]
mod http_hardening_tests {
    use super::*;
    use crate::sha256::{digest_to_hex, sha256_bytes};
    use crate::slab::SlabStore;
    use crate::state_tree::HybridModelProfile;

    fn test_runtime() -> Arc<CrucibleRuntime> {
        let slabs = Arc::new(SlabStore::new(4 * 1024 * 1024, None).unwrap());
        let mut tree = HybridStateTree::new(Arc::clone(&slabs));
        tree.create_app(
            "app/http-test",
            HybridModelProfile::qwen3_8_flash_next(),
            &digest_to_hex(&sha256_bytes(b"http-test")),
            "HTTP hardening test",
        )
        .unwrap();
        let sb = Arc::new(Wasip2Sandbox::new().unwrap());
        Arc::new(CrucibleRuntime::new(
            tree,
            ConsentEnforcer::new(),
            BridgeRegistry::new(),
            sb,
        ))
    }

    #[test]
    fn rejects_oversized_http_headers_with_431() {
        let rt = test_runtime();
        let srv = spawn_mcp_server_with_policy(rt, "127.0.0.1:0", HttpSecurityPolicy::default())
            .unwrap();
        let mut s = TcpStream::connect(srv.addr).unwrap();
        let big_val = "A".repeat(MAX_HTTP_HEADER_BYTES + 1024);
        let req = format!(
            "GET /healthz HTTP/1.1\r\nHost: {}\r\nX-Pad: {}\r\nConnection: close\r\n\r\n",
            srv.addr, big_val
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        assert!(
            resp.starts_with("HTTP/1.1 431 "),
            "expected 431 Request Header Fields Too Large, got: {resp:?}"
        );
    }

    #[test]
    fn enforces_bounded_concurrent_requests_with_503() {
        let rt = test_runtime();
        let srv = spawn_mcp_server_with_policy(
            rt,
            "127.0.0.1:0",
            HttpSecurityPolicy {
                max_concurrent_requests: 1,
                io_timeout_secs: 2,
                ..HttpSecurityPolicy::default()
            },
        )
        .unwrap();
        // Hold the 1 available slot open with a slow/incomplete client
        let mut slow = TcpStream::connect(srv.addr).unwrap();
        slow.write_all(b"GET /healthz HTTP/1.1\r\n").unwrap();
        slow.flush().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));

        // Second concurrent connection MUST get immediate 503 Service Unavailable
        let mut second = TcpStream::connect(srv.addr).unwrap();
        second
            .write_all(
                format!(
                    "GET /healthz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
                    srv.addr
                )
                .as_bytes(),
            )
            .unwrap();
        let mut resp = String::new();
        let _ = second.read_to_string(&mut resp);
        assert!(
            resp.starts_with("HTTP/1.1 503 "),
            "expected 503 Service Unavailable, got: {resp:?}"
        );
        drop(slow);
    }
}
