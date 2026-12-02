//! Native Streamable HTTP `MCP` server (`Shared Observable Presence` + Four-Tier Consent Ladder).
//!
//! Exposes JSON-RPC 2.0 over HTTP/1.1 (`POST /mcp`, `Mcp-Session-Id`, `202 Accepted` on
//! notifications, `GET /healthz`, `DELETE /mcp`) with zero external HTTP framework dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crucible_trajectories::json::{parse_json, Json};

use crate::bridge::{BridgeDescriptor, BridgeRegistry};
use crate::consent::ConsentEnforcer;
use crate::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::simd_tok::BpeTokenizer;
use crate::state_tree::{DomainCanary, HybridStateTree};

pub struct RuntimeInner {
    pub tree: HybridStateTree,
    pub consent: ConsentEnforcer,
    pub bridges: BridgeRegistry,
    pub tokenizer: BpeTokenizer,
    pub sessions: BTreeSet<String>,
    pub next_session_seq: u64,
}

/// Shared resident runtime state served over native Streamable HTTP `MCP`.
pub struct CrucibleRuntime {
    pub inner: Mutex<RuntimeInner>,
    pub sandbox: Arc<Wasip2Sandbox>,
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
                sessions: BTreeSet::new(),
                next_session_seq: 1,
            }),
            sandbox,
        }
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

        match tool {
            // ---------------- Tier 1 (Observe) ----------------
            "list_apps" => {
                let mut g = self.inner.lock().unwrap();
                let _ = g.consent.authorize_tier1("list_apps", "*");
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
                let to_arr = |entries: &[crate::state_tree::LedgerEntry]| -> Json {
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
                match g.tree.fork(&parent, &label) {
                    Ok(branch_id) => {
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
                        let mut out = BTreeMap::new();
                        out.insert("branch_id".into(), Json::Str(branch_id));
                        out.insert("status".into(), Json::Str("rolled_back".into()));
                        out.insert("reclaimed_slabs".into(), Json::Number(reclaimed as f64));
                        (false, Json::Object(out))
                    }
                    Err(e) => err_json(&e),
                }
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
                        // If attached to an active speculative branch, record CoW step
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

                // Execute real HTTP JSON-RPC call outside runtime mutex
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

                let mut g = self.inner.lock().unwrap();
                let granted_policy = match g.consent.authorize_tier3(
                    "compact_ledger",
                    &app_name,
                    policy_id.as_deref(),
                ) {
                    Ok(pid) => pid,
                    Err(e) => return err_json(&e),
                };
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
                match g
                    .tree
                    .promote_head(&app_name, &branch_id, &summary_key, &summary_content)
                {
                    Ok((new_head, new_ledger_hash)) => {
                        let mut out = BTreeMap::new();
                        out.insert("app_name".into(), Json::Str(app_name));
                        out.insert("promoted_branch".into(), Json::Str(new_head));
                        out.insert("new_ledger_hash".into(), Json::Str(new_ledger_hash));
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
        tool_def("fork_branch", "Tier 2: O(1) copy-on-write fork of an app head or branch across all KV and SSM layers."),
        tool_def("rollback_branch", "Tier 2: Discard an unpromoted speculative branch and reclaim unshared slabs."),
        tool_def("run_wasm_tool", "Tier 2: Execute an in-loop W^X WASIp2 tool with zero ambient FS/net authority."),
        tool_def("call_bridge", "Tier 3: Invoke a tool across a registered external Bridge under a rate-limited standing policy."),
        tool_def("compact_ledger", "Tier 3: Run canary-verified offline ledger compaction under a standing policy."),
        tool_def("promote_head", "Tier 4: Promote a verified branch to an app's Canonical Replay Ledger (requires explicit Tier 4 approval token)."),
        tool_def("manage_standing_policy", "Tier 1/4: List, kill-switch, or grant (Tier 4 approval) scoped Tier 3 standing policies."),
    ]
}
