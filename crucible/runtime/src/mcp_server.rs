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
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crucible_trajectories::json::{parse_json, Json};

use crate::bridge::{BridgeDescriptor, BridgeRegistry};
use crate::consent::ConsentEnforcer;
use crate::gguf::{GgufFile, QwenBpeTokenizer};
use crate::qwen_engine::{
    argmax_f32, manifest_path, save_cold_manifest, wake_or_rebuild_app, ColdWakeOutcome,
    NeuralKvBranch, QwenModel,
};
use crate::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crate::sha256::{digest_to_hex, sha256_bytes, Sha256};
use crate::simd_tok::{mask_and_score_logits, BpeTokenizer};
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
    pub slab_dir: Option<PathBuf>,
    /// Maps active `branch_id` -> real content-addressed CoW [`NeuralKvBranch`].
    pub branch_kv: BTreeMap<String, NeuralKvBranch>,
    /// Precomputed 151,936-token bitmask of JSON structural/value tokens for AVX-512 decoding.
    pub json_allow_mask: Vec<u64>,
    pub json_allowed_tokens: usize,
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

/// Shared resident runtime state served over native Streamable HTTP `MCP`.
pub struct CrucibleRuntime {
    pub inner: Mutex<RuntimeInner>,
    pub sandbox: Arc<Wasip2Sandbox>,
}

/// Render an app's active Canonical Replay Ledger deterministically into neural prompt text.
pub fn render_ledger_text(app_name: &str, entries: &[LedgerEntry]) -> String {
    let mut s = format!("[Crucible Canonical Replay Ledger: {app_name}]\n");
    for e in entries {
        s.push_str(&format!("- {}: {}\n", e.key, e.content));
    }
    s
}

fn build_qwen_json_grammar_mask(tokenizer: &QwenBpeTokenizer, vocab_size: usize) -> (Vec<u64>, usize) {
    let words = vocab_size.div_ceil(64);
    let mut mask = vec![0u64; words];
    let mut allowed = 0usize;
    for tid in 0..vocab_size {
        if tid as u32 == tokenizer.eos_token_id {
            continue;
        }
        let decoded = tokenizer.decode(&[tid as u32]);
        let bytes = decoded.as_bytes();
        let ok = !bytes.is_empty()
            && bytes.iter().all(|&b| {
                b.is_ascii_alphanumeric()
                    || matches!(
                        b,
                        b'{' | b'}' | b'[' | b']' | b'"' | b':' | b',' | b'.' | b'-' | b'_' | b' '
                    )
            });
        if ok {
            mask[tid / 64] |= 1u64 << (tid % 64);
            allowed += 1;
        }
    }
    (mask, allowed)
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
        let (json_allow_mask, json_allowed_tokens) =
            build_qwen_json_grammar_mask(&tokenizer, model.cfg.vocab_size);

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
            slab_dir,
            branch_kv,
            json_allow_mask,
            json_allowed_tokens,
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
                let mut g = self.inner.lock().unwrap();
                let _ = g.consent.authorize_tier1("list_bridges", "*");
                let items: Vec<Json> = g
                    .bridges
                    .list()
                    .into_iter()
                    .map(bridge_to_json)
                    .collect();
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
                let max_tokens = u_arg("max_tokens").unwrap_or(8).clamp(1, 64) as usize;
                let grammar = s_arg("grammar");
                let commit_to_branch = b_arg("commit_to_branch").unwrap_or(false);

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

                let use_json_grammar = grammar.as_deref() == Some("json");
                let zero_bias = if use_json_grammar {
                    vec![0.0f32; cur_logits.len()]
                } else {
                    Vec::new()
                };
                let mut masked_buf = if use_json_grammar {
                    vec![0.0f32; cur_logits.len()]
                } else {
                    Vec::new()
                };

                let mut generated_tokens = Vec::with_capacity(max_tokens);
                let mut grammar_backend = "none";
                let mut mask_total_us = 0.0f64;

                for step in 0..max_tokens {
                    let next_tok = if use_json_grammar {
                        let tm = Instant::now();
                        let (be, _mx, top) = mask_and_score_logits(
                            &cur_logits,
                            &zero_bias,
                            &nb.json_allow_mask,
                            &mut masked_buf,
                            1,
                        );
                        mask_total_us += tm.elapsed().as_secs_f64() * 1_000_000.0;
                        grammar_backend = be;
                        top.first().map(|(tid, _)| *tid).unwrap_or(nb.tokenizer.eos_token_id)
                    } else {
                        argmax_f32(&cur_logits)
                    };
                    generated_tokens.push(next_tok);
                    if next_tok == nb.tokenizer.eos_token_id || step + 1 == max_tokens {
                        break;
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
                    grammar.map(Json::Str).unwrap_or(Json::Null),
                );
                out.insert("grammar_backend".into(), Json::Str(grammar_backend.into()));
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
                    match g
                        .consent
                        .authorize_tier3("call_bridge", &bridge_id, policy_id.as_deref())
                    {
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
                if let Err(e) =
                    g.consent
                        .authorize_tier4("promote_head", &app_name, approval_token.as_deref())
                {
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
            other => err_json(&format!("unknown tool '{other}'")),
        }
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

/// Spawn the native Streamable HTTP MCP server bound to `bind_addr` (e.g. `127.0.0.1:18790` or
/// `127.0.0.1:0` for an ephemeral port).
pub fn spawn_mcp_server(
    runtime: Arc<CrucibleRuntime>,
    bind_addr: &str,
) -> Result<McpServerHandle, String> {
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("failed to bind MCP server at {bind_addr}: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let requests_served = Arc::new(AtomicU64::new(0));
    let req_bg = Arc::clone(&requests_served);

    let join = thread::Builder::new()
        .name("crucible-mcp-http".into())
        .spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = conn else {
                    continue;
                };
                let rt = Arc::clone(&runtime);
                let rc = Arc::clone(&req_bg);
                thread::spawn(move || {
                    let _ = handle_http_connection(stream, &rt, &rc);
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

fn handle_http_connection(
    mut stream: TcpStream,
    runtime: &CrucibleRuntime,
    counter: &AtomicU64,
) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Ok(());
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
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body_buf = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body_buf)
            .map_err(|e| format!("read body failed: {e}"))?;
    }
    let sid_hdr = headers.get("mcp-session-id").map(String::as_str);

    counter.fetch_add(1, Ordering::Relaxed);

    if method == "GET" && path == "/healthz" {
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
        404 => "Not Found",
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
        tool_def("list_bridges", "Tier 1: List registered external Environment Bridges (MCP organs, sensors, verifiers)."),
        tool_def("fork_branch", "Tier 2: O(1) copy-on-write fork of an app head or branch across all neural KV and SSM slabs."),
        tool_def("rollback_branch", "Tier 2: Discard an unpromoted speculative branch and reclaim unshared neural KV+SSM slabs."),
        tool_def("generate", "Tier 2: Autoregressive neural decode from an app/branch's compiled KV slabs with optional AVX-512 JSON grammar masking."),
        tool_def("run_wasm_tool", "Tier 2: Execute an in-loop W^X WASIp2 tool with zero ambient FS/net authority."),
        tool_def("append_ledger", "Tier 3: Append a verified measurement or session log entry to an app's Canonical Replay Ledger and sync neural KV slabs."),
        tool_def("call_bridge", "Tier 3: Invoke a tool across a registered external Bridge under a rate-limited standing policy."),
        tool_def("compact_ledger", "Tier 3: Run real neural + structural canary-verified ledger compaction under a standing policy."),
        tool_def("promote_head", "Tier 4: Promote a verified branch to an app's Canonical Replay Ledger and persist NVMe slabs (requires explicit Tier 4 approval token)."),
        tool_def("manage_standing_policy", "Tier 1/4: List, kill-switch, or grant (Tier 4 approval) scoped Tier 3 standing policies."),
    ]
}
