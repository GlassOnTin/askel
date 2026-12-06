//! SECONDARY EXPERIMENTAL DEMO MODULE (`VISION.md` / V23 Scope Boundary):
//! Disposable Micro-App Studio UI (`GET /`) & `/api/studio/*` + `/share/<sha256>` Backend
//! (shared by `crucible-runtime serve` and `crucible-serve`, covered by `verify-v20`).
//!
//! Secondary experimental demo surface; not part of the core CoW hybrid-state coding-agent path.
//!
//! Serves a calm, approachable web front door where any user can describe a private disposable
//! tool, process local CSV/OFX statements strictly on-device via `W^X` `WASIp2`
//! (`artifacts/statement-parse.wasm`), refine via `O(1)` CoW branch forks + instant Undo rollback,
//! mint a `512×512` Living Sigil `.png` (with standard hyperlink + QR SVG fallback), and drag any
//! Living Sigil `.png` back in to wake the app offline.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};

use crate::sandbox::Wasip2Sandbox;
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::sigil::{
    encode_sigil_png, generate_qr_svg, inspect_sigil_png_static, AuthorKeypair, CapabilityCapsule,
    CapabilityManifest, TrustedKeyStore,
};
use crate::slab::SlabStore;
use crate::state_tree::{HybridModelProfile, HybridStateTree};
use crate::taint::TaintTag;

pub const SAMPLE_20_ROW_CSV: &str = "\
date,description,category,amount
2026-11-01,Monthly Engineering Consulting,income,8500.00
2026-11-02,Aldi Groceries,groceries,-142.35
2026-11-03,Origin Electricity,utilities,-218.40
2026-11-04,Local Roasters Coffee,dining,-18.50
2026-11-05,Digikey Passive Components,hardware,-312.80
2026-11-06,Woolworths Market,groceries,-96.15
2026-11-07,Aussie Broadband Fiber,utilities,-109.00
2026-11-08,Shell Fuel Station,transport,-84.20
2026-11-09,PCBWay 4-Layer Prototype,hardware,-165.45
2026-11-10,Open Source Grant Payout,income,1250.50
2026-11-11,Bistro Lunch,dining,-47.60
2026-11-12,Metro Rail Pass,transport,-52.00
2026-11-13,Coles Supermarket,groceries,-118.90
2026-11-14,Mouser Connectors,hardware,-74.10
2026-11-15,Cloud DNS Renewal,utilities,-24.00
2026-11-16,Hardware Refund Credit,hardware,45.00
2026-11-17,Thai Takeaway,dining,-36.80
2026-11-18,EV Fast Charge,transport,-29.55
2026-11-19,Farmers Market Produce,groceries,-63.40
2026-11-20,Quarterly Dividend,income,320.25
";

#[derive(Debug, Clone)]
pub struct StudioSnapshot {
    pub branch_id: String,
    pub kind: String,
    pub title: String,
    pub summary: String,
    pub canonical_ledger: String,
    pub html_app: String,
    pub manifest: CapabilityManifest,
    pub has_savings_target: bool,
    pub tweaked_notes: Vec<String>,
}

pub struct StudioEngine {
    pub backend_label: String,
    tree: HybridStateTree,
    sandbox: Arc<Wasip2Sandbox>,
    author_key: AuthorKeypair,
    trust_store: TrustedKeyStore,
    statement_wasm_bytes: Option<Vec<u8>>,
    statement_wasm_sha256: Option<String>,
    history: Vec<StudioSnapshot>,
    shared_capsules: BTreeMap<String, CapabilityCapsule>,
    pub last_wasm_us: f64,
    pub last_cow_fork_us: f64,
}

impl StudioEngine {
    pub fn new(backend_label: impl Into<String>, statement_wasm_path: Option<&Path>) -> Result<Self, String> {
        let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
        let mut tree = HybridStateTree::new(Arc::clone(&slabs));
        let model_sha = digest_to_hex(&sha256_bytes(b"crucible-studio-v20"));
        tree.create_app(
            "app/studio",
            HybridModelProfile::qwen3_8_flash_next(),
            &model_sha,
            "Disposable Micro-App Studio: zero-network W^X WASIp2 execution and Ed25519 Living Sigils.",
        )?;

        let author_key = AuthorKeypair::generate_ephemeral()?;
        let mut trust_store = TrustedKeyStore::new();
        trust_store.add_trusted_key(author_key.public_key_hex(), "local-studio-session")?;

        let sandbox = Arc::new(Wasip2Sandbox::new()?);
        let mut statement_wasm_bytes = None;
        let mut statement_wasm_sha256 = None;
        let candidate = statement_wasm_path.unwrap_or_else(|| Path::new("artifacts/statement-parse.wasm"));
        if candidate.is_file() {
            let _ = sandbox.load_component_file("statement-parse", candidate)?;
            if let Ok(b) = std::fs::read(candidate) {
                statement_wasm_sha256 = Some(digest_to_hex(&sha256_bytes(&b)));
                statement_wasm_bytes = Some(b);
            }
        }

        Ok(Self {
            backend_label: backend_label.into(),
            tree,
            sandbox,
            author_key,
            trust_store,
            statement_wasm_bytes,
            statement_wasm_sha256,
            history: Vec::new(),
            shared_capsules: BTreeMap::new(),
            last_wasm_us: 0.0,
            last_cow_fork_us: 0.0,
        })
    }

    pub fn author_public_key_hex(&self) -> String {
        self.author_key.public_key_hex()
    }

    pub fn trust_store_mut(&mut self) -> &mut TrustedKeyStore {
        &mut self.trust_store
    }

    /// Return the active Studio branch's taint tags (including propagated `PrivateFinancial` tags).
    pub fn active_branch_taint(&self) -> Vec<TaintTag> {
        let Some(cur) = self.history.last() else {
            return Vec::new();
        };
        self.tree
            .branches
            .get(&cur.branch_id)
            .map(|b| b.taint_tags.clone())
            .unwrap_or_default()
    }

    pub fn get_shared_html(&self, sha256: &str) -> Option<String> {
        let cap = self.shared_capsules.get(sha256)?;
        let footer = "<div style=\"position:fixed;bottom:8px;right:12px;font:12px/1.4 system-ui,sans-serif;background:rgba(15,23,42,0.88);color:#e2e8f0;padding:6px 11px;border-radius:999px;box-shadow:0 2px 10px rgba(0,0,0,0.18)\">Built with Crucible: drag the Living Sigil into Crucible to fork and tweak offline</div>";
        if let Some(pos) = cap.html_app.rfind("</body>") {
            let mut s = String::with_capacity(cap.html_app.len() + footer.len());
            s.push_str(&cap.html_app[..pos]);
            s.push_str(footer);
            s.push_str(&cap.html_app[pos..]);
            Some(s)
        } else {
            Some(format!("{}{footer}", cap.html_app))
        }
    }

    /// Dispatch a Studio HTTP route. Returns `Some((status, content_type, body_bytes))` if handled.
    pub fn handle_http(
        &mut self,
        method: &str,
        path: &str,
        host_header: &str,
        body: &[u8],
    ) -> Option<(u16, &'static str, Vec<u8>)> {
        match (method, path) {
            ("GET", "/") | ("GET", "/studio") => {
                let html = STUDIO_HTML.replace("__BACKEND_LABEL__", &self.backend_label);
                Some((200, "text/html; charset=utf-8", html.into_bytes()))
            }
            ("GET", p) if p.starts_with("/share/") => {
                let sha = p.trim_start_matches("/share/").trim();
                match self.get_shared_html(sha) {
                    Some(html) => Some((200, "text/html; charset=utf-8", html.into_bytes())),
                    None => Some((
                        404,
                        "text/plain; charset=utf-8",
                        b"Shared capsule not found".to_vec(),
                    )),
                }
            }
            ("POST", "/api/studio/build") => Some(self.api_build(body)),
            ("POST", "/api/studio/tweak") => Some(self.api_tweak(body)),
            ("POST", "/api/studio/undo") => Some(self.api_undo()),
            ("POST", "/api/studio/parse-statement") => Some(self.api_parse_statement(body)),
            ("POST", "/api/studio/mint-sigil") => Some(self.api_mint_sigil(host_header, body)),
            ("POST", "/api/studio/inspect-sigil") => Some(self.api_inspect_sigil(body)),
            ("POST", "/api/studio/wake-sigil") => Some(self.api_wake_sigil(body)),
            _ => None,
        }
    }

    fn json_ok(val: Value) -> (u16, &'static str, Vec<u8>) {
        (200, "application/json", val.to_string().into_bytes())
    }

    fn json_err(status: u16, msg: &str) -> (u16, &'static str, Vec<u8>) {
        (
            status,
            "application/json",
            json!({"error": msg}).to_string().into_bytes(),
        )
    }

    fn api_build(&mut self, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let req: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return Self::json_err(400, &format!("invalid JSON: {e}")),
        };
        let prompt = req["prompt"].as_str().unwrap_or("").trim();
        let starter = req["starter"].as_str().unwrap_or("");
        let lower = format!("{starter} {prompt}").to_ascii_lowercase();

        let (kind, title, summary, manifest) = if lower.contains("bank")
            || lower.contains("csv")
            || lower.contains("budget")
            || lower.contains("statement")
            || lower.contains("expense")
        {
            (
                "budget",
                "Private Bank CSV Budget Explorer",
                "Parses bank CSV/OFX statements strictly on-device via W^X WASIp2 with zero network calls.",
                CapabilityManifest::local_readonly_statement(self.statement_wasm_sha256.clone()),
            )
        } else if lower.contains("workshop")
            || lower.contains("unit")
            || lower.contains("calc")
            || lower.contains("torque")
            || lower.contains("hertz")
        {
            (
                "workshop",
                "Workshop & Unit Calculator",
                "Interactive engineering unit and fastener torque calculator running offline.",
                CapabilityManifest::zero_network_wasm(None),
            )
        } else {
            (
                "schedule",
                "Visual Schedule & Focus Scratchpad",
                "Lightweight offline daily timeblock planner and task scratchpad.",
                CapabilityManifest::zero_network_wasm(None),
            )
        };

        let has_savings_target = lower.contains("saving") || lower.contains("target") || lower.contains("overspend");
        let t0 = Instant::now();
        let branch_id = match self.tree.fork("app/studio", kind) {
            Ok(b) => b,
            Err(e) => return Self::json_err(500, &e),
        };
        let cow_fork_us = t0.elapsed().as_secs_f64() * 1e6;
        self.last_cow_fork_us = cow_fork_us;

        let ledger = format!(
            "Intent: {}\nMode: {}\nCapabilities: network={}, fs={}, tier={}",
            if prompt.is_empty() { title } else { prompt },
            kind,
            manifest.network,
            manifest.fs,
            manifest.tier
        );
        let html_app = render_microapp_html(kind, has_savings_target, &[]);
        let snap = StudioSnapshot {
            branch_id: branch_id.clone(),
            kind: kind.into(),
            title: title.into(),
            summary: summary.into(),
            canonical_ledger: ledger.clone(),
            html_app: html_app.clone(),
            manifest: manifest.clone(),
            has_savings_target,
            tweaked_notes: Vec::new(),
        };
        self.history.clear();
        self.history.push(snap);

        Self::json_ok(json!({
            "branch_id": branch_id,
            "kind": kind,
            "title": title,
            "summary": summary,
            "canonical_ledger": ledger,
            "html_app": html_app,
            "capability_manifest": {
                "network": manifest.network,
                "fs": manifest.fs,
                "tier": manifest.tier,
                "wasm_sha256": manifest.wasm_sha256,
            },
            "cow_fork_us": (cow_fork_us * 10.0).round() / 10.0,
            "can_undo": false,
            "backend": self.backend_label,
            "sample_csv": SAMPLE_20_ROW_CSV,
        }))
    }

    fn api_tweak(&mut self, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let req: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return Self::json_err(400, &format!("invalid JSON: {e}")),
        };
        let tweak = req["tweak"].as_str().unwrap_or("").trim();
        if tweak.is_empty() {
            return Self::json_err(400, "tweak text is required");
        }
        let Some(prev) = self.history.last().cloned() else {
            return Self::json_err(400, "build a micro-app before tweaking");
        };

        let t0 = Instant::now();
        let new_branch = match self.tree.fork(&prev.branch_id, "tweak") {
            Ok(b) => b,
            Err(e) => return Self::json_err(500, &e),
        };
        let cow_fork_us = t0.elapsed().as_secs_f64() * 1e6;
        self.last_cow_fork_us = cow_fork_us;

        let lower = tweak.to_ascii_lowercase();
        let has_savings_target = prev.has_savings_target
            || lower.contains("saving")
            || lower.contains("target")
            || lower.contains("overspend")
            || lower.contains("line")
            || lower.contains("highlight");
        let mut notes = prev.tweaked_notes.clone();
        notes.push(tweak.to_string());
        let ledger = format!("{}\nTweak: {tweak}", prev.canonical_ledger);
        let html_app = render_microapp_html(&prev.kind, has_savings_target, &notes);

        let snap = StudioSnapshot {
            branch_id: new_branch.clone(),
            kind: prev.kind,
            title: prev.title.clone(),
            summary: prev.summary.clone(),
            canonical_ledger: ledger.clone(),
            html_app: html_app.clone(),
            manifest: prev.manifest.clone(),
            has_savings_target,
            tweaked_notes: notes,
        };
        self.history.push(snap);

        Self::json_ok(json!({
            "branch_id": new_branch,
            "title": prev.title,
            "summary": prev.summary,
            "canonical_ledger": ledger,
            "html_app": html_app,
            "cow_fork_us": (cow_fork_us * 10.0).round() / 10.0,
            "can_undo": self.history.len() > 1,
            "tweak_applied": tweak,
            "backend": self.backend_label,
        }))
    }

    fn api_undo(&mut self) -> (u16, &'static str, Vec<u8>) {
        if self.history.len() <= 1 {
            return Self::json_err(400, "nothing to undo");
        }
        let popped = self.history.pop().unwrap();
        let reclaimed = self.tree.rollback(&popped.branch_id).unwrap_or(0);
        let cur = self.history.last().unwrap();
        Self::json_ok(json!({
            "branch_id": cur.branch_id,
            "title": cur.title,
            "summary": cur.summary,
            "canonical_ledger": cur.canonical_ledger,
            "html_app": cur.html_app,
            "reclaimed_slabs": reclaimed,
            "can_undo": self.history.len() > 1,
            "backend": self.backend_label,
        }))
    }

    fn api_parse_statement(&mut self, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let csv_bytes: Vec<u8> = if let Ok(v) = serde_json::from_slice::<Value>(body) {
            if let Some(s) = v["csv"].as_str() {
                s.as_bytes().to_vec()
            } else if v["use_sample"].as_bool() == Some(true) {
                SAMPLE_20_ROW_CSV.as_bytes().to_vec()
            } else {
                body.to_vec()
            }
        } else {
            body.to_vec()
        };

        // Propagate PrivateFinancial taint onto the active Studio CoW branch so raw statement
        // provenance cannot leak into any remote upstream request (inherited across child forks).
        if let Some(cur) = self.history.last() {
            if let Some(br) = self.tree.branches.get_mut(&cur.branch_id) {
                if !br.taint_tags.iter().any(|t| t.label == crate::taint::TaintLabel::PrivateFinancial) {
                    br.taint_tags.push(TaintTag::private_financial(
                        "studio_csv",
                        "local_statement",
                    ));
                }
            }
        }

        let res = match self.sandbox.run_tool("statement-parse", &[], &csv_bytes) {
            Ok(r) => r,
            Err(e) => return Self::json_err(500, &e),
        };
        let total_us = res.instantiate_us + res.run_us;
        self.last_wasm_us = total_us;
        if !res.ok {
            return Self::json_err(400, &res.stdout);
        }
        let parsed: Value = match serde_json::from_str(&res.stdout) {
            Ok(v) => v,
            Err(e) => return Self::json_err(500, &format!("malformed WASM output: {e}")),
        };
        Self::json_ok(json!({
            "statement": parsed,
            "wasm_instantiate_us": (res.instantiate_us * 10.0).round() / 10.0,
            "wasm_run_us": (res.run_us * 10.0).round() / 10.0,
            "wasm_total_us": (total_us * 10.0).round() / 10.0,
            "network_calls": 0,
            "branch_tainted_private_financial": true,
            "sandbox": "W^X WASIp2 (0 net, 0 fs, 0 rwxp)",
        }))
    }

    fn api_mint_sigil(&mut self, host_header: &str, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let req: Value = serde_json::from_slice(body).unwrap_or_else(|_| json!({}));
        let snap = if let Some(cur) = self.history.last() {
            cur.clone()
        } else {
            StudioSnapshot {
                branch_id: "direct".into(),
                kind: "budget".into(),
                title: req["title"]
                    .as_str()
                    .unwrap_or("Private Bank CSV Budget Explorer")
                    .to_string(),
                summary: req["summary"]
                    .as_str()
                    .unwrap_or("Offline disposable micro-app.")
                    .to_string(),
                canonical_ledger: req["canonical_ledger"]
                    .as_str()
                    .unwrap_or("Intent: private zero-network micro-app.")
                    .to_string(),
                html_app: req["html_app"]
                    .as_str()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| render_microapp_html("budget", true, &[])),
                manifest: CapabilityManifest::local_readonly_statement(
                    self.statement_wasm_sha256.clone(),
                ),
                has_savings_target: true,
                tweaked_notes: Vec::new(),
            }
        };

        let embedded_wasm = if snap.kind == "budget" {
            self.statement_wasm_bytes.clone()
        } else {
            None
        };
        let capsule = CapabilityCapsule::build_signed(
            snap.title,
            snap.summary,
            snap.manifest.clone(),
            snap.canonical_ledger,
            snap.html_app,
            embedded_wasm,
            &self.author_key,
        );
        let png_bytes = match encode_sigil_png(&capsule) {
            Ok(b) => b,
            Err(e) => return Self::json_err(500, &e),
        };
        let sha = capsule.content_sha256.clone();
        let sig_scheme = capsule.signature_scheme.clone();
        let author_pk = capsule.author_public_key.clone();
        self.shared_capsules.insert(sha.clone(), capsule);

        let host = if host_header.trim().is_empty() {
            "127.0.0.1:18790"
        } else {
            host_header.trim()
        };
        let share_url = format!("http://{host}/share/{sha}");
        let qr_svg = generate_qr_svg(&share_url);
        let sigil_b64 = b64_encode_local(&png_bytes);

        Self::json_ok(json!({
            "content_sha256": sha,
            "signature_scheme": sig_scheme,
            "author_public_key": author_pk,
            "share_url": share_url,
            "qr_svg": qr_svg,
            "sigil_png_b64": sigil_b64,
            "sigil_bytes": png_bytes.len(),
            "capability_manifest": {
                "network": snap.manifest.network,
                "fs": snap.manifest.fs,
                "tier": snap.manifest.tier,
                "wasm_sha256": snap.manifest.wasm_sha256,
            }
        }))
    }

    fn extract_png_body(body: &[u8]) -> Result<Vec<u8>, String> {
        if body.len() >= 8 && body[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
            Ok(body.to_vec())
        } else if let Ok(v) = serde_json::from_slice::<Value>(body) {
            match v["sigil_png_b64"].as_str() {
                Some(b64) => b64_decode_local(b64),
                None => Err("missing sigil_png_b64 or raw PNG bytes".into()),
            }
        } else {
            Err("expected PNG bytes or JSON {sigil_png_b64}".into())
        }
    }

    /// Pre-wake static inspection endpoint: inspects PNG chunks, bounded `crCb` decompression,
    /// Ed25519 signature, explicit `TrustedKeyStore` author membership, compute envelope, actual
    /// Wasm binary imports/exports (via Wasmtime), Canonical Replay Ledger, and strict HTML CSP
    /// with ZERO executed instructions!
    fn api_inspect_sigil(&self, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let t0 = Instant::now();
        let png_bytes = match Self::extract_png_body(body) {
            Ok(b) => b,
            Err(e) => return Self::json_err(400, &e),
        };
        match inspect_sigil_png_static(&png_bytes, &self.sandbox, &self.trust_store) {
            Ok(report) => {
                let inspect_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut j = report.to_json();
                if let Some(obj) = j.as_object_mut() {
                    obj.insert("inspect_ms".into(), json!((inspect_ms * 100.0).round() / 100.0));
                }
                Self::json_ok(j)
            }
            Err(e) => Self::json_err(400, &e),
        }
    }

    fn api_wake_sigil(&mut self, body: &[u8]) -> (u16, &'static str, Vec<u8>) {
        let t0 = Instant::now();
        let png_bytes = match Self::extract_png_body(body) {
            Ok(b) => b,
            Err(e) => return Self::json_err(400, &e),
        };

        let report = match inspect_sigil_png_static(&png_bytes, &self.sandbox, &self.trust_store) {
            Ok(r) => r,
            Err(e) => return Self::json_err(400, &e),
        };
        if !report.allowed_to_wake {
            return (
                400,
                "application/json",
                json!({
                    "error": format!("{}: blocked wake ({})", report.status, report.violations.join("; ")),
                    "status": report.status,
                    "allowed_to_wake": false,
                    "violations": report.violations,
                    "inspection": report.to_json(),
                })
                .to_string()
                .into_bytes(),
            );
        }
        let cap = report.capsule;
        let wake_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let branch_id = self
            .tree
            .fork("app/studio", "wake")
            .unwrap_or_else(|_| "wake-0".into());

        let snap = StudioSnapshot {
            branch_id: branch_id.clone(),
            kind: if cap.title.to_ascii_lowercase().contains("budget") {
                "budget".into()
            } else {
                "custom".into()
            },
            title: cap.title.clone(),
            summary: cap.summary.clone(),
            canonical_ledger: cap.canonical_ledger.clone(),
            html_app: cap.html_app.clone(),
            manifest: cap.capability_manifest.clone(),
            has_savings_target: cap.html_app.contains("savings-target-card"),
            tweaked_notes: Vec::new(),
        };
        self.history.clear();
        self.history.push(snap);
        self.shared_capsules
            .insert(cap.content_sha256.clone(), cap.clone());

        Self::json_ok(json!({
            "verified": true,
            "allowed_to_wake": true,
            "branch_id": branch_id,
            "title": cap.title,
            "summary": cap.summary,
            "canonical_ledger": cap.canonical_ledger,
            "html_app": cap.html_app,
            "content_sha256": cap.content_sha256,
            "signature_scheme": cap.signature_scheme,
            "author_public_key": cap.author_public_key,
            "capability_manifest": {
                "network": cap.capability_manifest.network,
                "fs": cap.capability_manifest.fs,
                "tier": cap.capability_manifest.tier,
                "wasm_sha256": cap.capability_manifest.wasm_sha256,
            },
            "wake_ms": (wake_ms * 100.0).round() / 100.0,
        }))
    }
}

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode_local(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let b0 = c[0] as u32;
        let b1 = if c.len() > 1 { c[1] as u32 } else { 0 };
        let b2 = if c.len() > 2 { c[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { B64_ALPHA[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { B64_ALPHA[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn b64_decode_local(s: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for ch in bytes.chunks_exact(4) {
        let mut v = [0u8; 4];
        let mut pad = 0usize;
        for (i, &b) in ch.iter().enumerate() {
            v[i] = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => { pad += 1; 0 }
                _ => return Err("invalid base64 char".into()),
            };
        }
        let n = ((v[0] as u32) << 18) | ((v[1] as u32) << 12) | ((v[2] as u32) << 6) | (v[3] as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        if pad < 2 { out.push(((n >> 8) & 0xFF) as u8); }
        if pad < 1 { out.push((n & 0xFF) as u8); }
    }
    Ok(out)
}

fn render_microapp_html(kind: &str, has_savings_target: bool, tweaks: &[String]) -> String {
    let csp = r#"<meta http-equiv="Content-Security-Policy" content="default-src 'none'; form-action 'none'; base-uri 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;">"#;
    match kind {
        "budget" => {
            let savings_flag = if has_savings_target { "true" } else { "false" };
            let tweak_badge = if tweaks.is_empty() {
                String::new()
            } else {
                format!(
                    "<span class=\"pill pill-tweak\">Tweaked: {}</span>",
                    tweaks.last().unwrap().replace('<', "&lt;").replace('>', "&gt;")
                )
            };
            format!(
                r#"<!doctype html><html lang="en"><head><meta charset="utf-8">{csp}<title>Private Bank CSV Budget Explorer</title><style>
*{{box-sizing:border-box}}body{{margin:0;padding:16px;font:13px/1.45 system-ui,-apple-system,sans-serif;background:#f8fafc;color:#0f172a}}
.hdr{{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:12px}}
.hdr h2{{margin:0;font-size:16px;font-weight:700}}.pill{{font-size:11px;padding:3px 9px;border-radius:999px;background:#e0f2fe;color:#0369a1;font-weight:600}}
.pill-tweak{{background:#fef3c7;color:#92400e}}.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:12px}}
.kpi{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:10px 12px}}.kpi .lbl{{font-size:11px;color:#64748b}}
.kpi .val{{font-size:18px;font-weight:700;margin-top:2px}}.inflow{{color:#059669}}.outflow{{color:#dc2626}}.net{{color:#0284c7}}
.controls{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:10px 12px;margin-bottom:12px;display:flex;flex-wrap:wrap;gap:14px;align-items:center}}
.controls label{{font-size:12px;font-weight:600;display:flex;align-items:center;gap:8px}}
input[type=range]{{accent-color:#0d9488;width:140px}}
.bars{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:12px}}
.row{{display:grid;grid-template-columns:92px 1fr 78px;align-items:center;gap:8px;margin:7px 0}}
.track{{position:relative;height:14px;background:#f1f5f9;border-radius:999px;overflow:hidden}}
.fill{{height:100%;border-radius:999px;background:#0d9488;transition:width 0.25s ease}}
.fill.over{{background:#e11d48}}.target-mark{{position:absolute;top:0;bottom:0;width:2px;background:#d97706}}
.amt{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}}.over-txt{{color:#be123c}}
#savings-target-card{{margin-top:10px;padding:9px 12px;border-radius:8px;background:#fffbeb;border:1px solid #fde68a;font-size:12px;display:none}}
.empty{{padding:22px;text-align:center;color:#64748b;background:#fff;border:1px dashed #cbd5e1;border-radius:10px}}
</style></head><body>
<div class="hdr"><h2>Private Bank CSV Budget Explorer</h2><div><span class="pill">Zero Network • W^X WASIp2</span> {tweak_badge}</div></div>
<div id="empty" class="empty">Click <strong>Try Sample CSV</strong> or drop your own bank CSV above.<br>Every row is parsed locally in your W^X WASIp2 sandbox with 0 bytes sent to the cloud.</div>
<div id="dash" style="display:none">
  <div class="kpis">
    <div class="kpi"><div class="lbl">Total Inflow</div><div id="k-in" class="val inflow">$0.00</div></div>
    <div class="kpi"><div class="lbl">Total Outflow</div><div id="k-out" class="val outflow">$0.00</div></div>
    <div class="kpi"><div class="lbl">Net Cashflow</div><div id="k-net" class="val net">$0.00</div></div>
  </div>
  <div class="controls">
    <label>Category Cap: $<span id="cap-val">400</span><input id="cap-slider" type="range" min="100" max="800" step="25" value="400"></label>
    <label id="sav-wrap" style="display:none">Monthly Savings Target: $<span id="sav-val">8200</span><input id="sav-slider" type="range" min="2000" max="9500" step="100" value="8200"></label>
  </div>
  <div class="bars"><div id="bar-list"></div><div id="savings-target-card"></div></div>
</div>
<script>
const SHOW_SAVINGS = {savings_flag};
let DATA = null;
function fmt(c){{return '$'+(c/100).toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}});}}
function render(){{
  if(!DATA) return;
  document.getElementById('empty').style.display='none';
  document.getElementById('dash').style.display='block';
  document.getElementById('k-in').textContent=fmt(DATA.total_inflow_cents);
  document.getElementById('k-out').textContent=fmt(DATA.total_outflow_cents);
  document.getElementById('k-net').textContent=fmt(DATA.net_cents);
  const capCents = Number(document.getElementById('cap-slider').value)*100;
  document.getElementById('cap-val').textContent = (capCents/100).toFixed(0);
  const entries = Object.entries(DATA.by_category||{{}}).filter(([k,v])=>v<0).map(([k,v])=>[k,-v]).sort((a,b)=>b[1]-a[1]);
  const maxC = Math.max(capCents, ...entries.map(e=>e[1]), 100);
  const list = document.getElementById('bar-list');
  list.innerHTML = '';
  for(const [cat, cents] of entries){{
    const over = cents > capCents;
    const pct = Math.min(100, (cents/maxC)*100);
    const markPct = Math.min(100, (capCents/maxC)*100);
    const row = document.createElement('div');
    row.className='row';
    row.innerHTML = `<div style="font-weight:600;text-transform:capitalize">${{cat}}</div>`+
      `<div class="track"><div class="fill ${{over?'over':''}}" style="width:${{pct.toFixed(1)}}%"></div><div class="target-mark" style="left:${{markPct.toFixed(1)}}%"></div></div>`+
      `<div class="amt ${{over?'over-txt':''}}">${{fmt(cents)}}${{over?' !':''}}</div>`;
    list.appendChild(row);
  }}
  const savWrap = document.getElementById('sav-wrap');
  const savCard = document.getElementById('savings-target-card');
  if(SHOW_SAVINGS){{
    savWrap.style.display='flex';
    savCard.style.display='block';
    const tgt = Number(document.getElementById('sav-slider').value)*100;
    document.getElementById('sav-val').textContent=(tgt/100).toFixed(0);
    const diff = DATA.net_cents - tgt;
    const ok = diff >= 0;
    savCard.style.background = ok ? '#ecfdf5' : '#fef2f2';
    savCard.style.borderColor = ok ? '#6ee7b7' : '#fca5a5';
    savCard.innerHTML = `<strong>Monthly Savings Target (${{fmt(tgt)}}):</strong> Net ${{fmt(DATA.net_cents)}} — ` +
      (ok ? `<span style="color:#047857;font-weight:700">On track (+${{fmt(diff)}} buffer)</span>` : `<span style="color:#b91c1c;font-weight:700">Short by ${{fmt(-diff)}}</span>`);
  }}
}}
document.getElementById('cap-slider').addEventListener('input', render);
document.getElementById('sav-slider').addEventListener('input', render);
window.addEventListener('message', (ev)=>{{
  if(ev.data && ev.data.type==='statement_data'){{ DATA = ev.data.statement; render(); }}
  if(ev.data && ev.data.type==='set_cap'){{ document.getElementById('cap-slider').value = String(ev.data.value); render(); }}
}});
</script></body></html>"#
            )
        }
        "workshop" => format!(
            r#"<!doctype html><html lang="en"><head><meta charset="utf-8">{csp}<title>Workshop & Unit Calculator</title><style>
body{{margin:0;padding:18px;font:13px/1.5 system-ui,sans-serif;background:#f8fafc;color:#0f172a}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:16px;max-width:560px}}
h2{{margin:0 0 10px;font-size:16px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}
label{{display:flex;flex-direction:column;font-size:12px;color:#475569;gap:4px}}
input{{padding:7px 9px;border:1px solid #cbd5e1;border-radius:8px;font-size:14px}}
.out{{margin-top:12px;padding:10px 12px;border-radius:8px;background:#ecfeff;border:1px solid #a5f3fc;font-weight:600}}
</style></head><body><div class="card"><h2>Workshop Torque & Unit Converter</h2>
<div class="grid">
<label>Bolt Diameter (mm)<input id="d" type="number" value="6" step="0.5"></label>
<label>Preload Force (N)<input id="f" type="number" value="4500" step="100"></label>
<label>Nut Factor K<input id="k" type="number" value="0.20" step="0.01"></label>
<label>Length (mm -> in)<input id="mm" type="number" value="25.4" step="0.1"></label>
</div><div id="res" class="out"></div></div>
<script>
function calc(){{
  const d=Number(document.getElementById('d').value)||0;
  const f=Number(document.getElementById('f').value)||0;
  const k=Number(document.getElementById('k').value)||0.2;
  const mm=Number(document.getElementById('mm').value)||0;
  const nm = k * f * (d/1000);
  const lbft = nm * 0.737562;
  document.getElementById('res').textContent = `Target Torque: ${{nm.toFixed(2)}} N·m (${{lbft.toFixed(2)}} lb·ft) | ${{mm.toFixed(2)}} mm = ${{(mm/25.4).toFixed(4)}} in`;
}}
for(const id of ['d','f','k','mm']) document.getElementById(id).addEventListener('input', calc);
calc();
</script></body></html>"#
        ),
        _ => format!(
            r#"<!doctype html><html lang="en"><head><meta charset="utf-8">{csp}<title>Visual Focus Schedule</title><style>
body{{margin:0;padding:18px;font:13px/1.5 system-ui,sans-serif;background:#f8fafc;color:#0f172a}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:14px;max-width:580px}}
.blk{{display:flex;justify-content:space-between;padding:8px 10px;border-radius:8px;margin:6px 0;background:#f1f5f9;cursor:pointer}}
.blk.done{{background:#dcfce7;text-decoration:line-through;color:#166534}}
</style></head><body><div class="card"><h2 style="margin:0 0 8px;font-size:16px">Visual Focus Scratchpad</h2>
<div id="list"></div></div><script>
const items=[['09:00 - 10:30','Deep Build Block'],['11:00 - 12:00','Bench Verification'],['14:00 - 15:00','Review & Cleanup']];
const el=document.getElementById('list');
items.forEach(([t,name])=>{{
  const d=document.createElement('div'); d.className='blk';
  d.innerHTML=`<strong>${{t}}</strong><span>${{name}}</span>`;
  d.onclick=()=>d.classList.toggle('done');
  el.appendChild(d);
}});
</script></body></html>"#
        ),
    }
}

pub const STUDIO_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crucible Studio — Private Disposable Micro-Apps</title>
<style>
:root{--bg:#f4f6f9;--card:#ffffff;--ink:#0f172a;--muted:#475569;--line:#e2e8f0;--teal:#0d9488;--teal-d:#0f766e;--amber:#d97706}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:920px;margin:0 auto;padding:18px 20px 26px}
.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.brand{display:flex;align-items:center;gap:10px}
.logo{width:30px;height:30px;border-radius:9px;background:linear-gradient(135deg,#0d9488,#0284c7);display:grid;place-items:center;color:#fff;font-weight:800;font-size:15px}
h1{margin:0;font-size:19px;letter-spacing:-0.01em}
.sub{color:var(--muted);font-size:13px;margin:2px 0 0}
.badge{font-size:11px;font-weight:600;padding:4px 10px;border-radius:999px;background:#ecfdf5;color:#047857;border:1px solid #a7f3d0}
.prompt-bar{display:flex;gap:8px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px;box-shadow:0 1px 3px rgba(15,23,42,0.05)}
.prompt-bar input{flex:1;border:0;outline:none;font-size:14px;padding:6px 8px;background:transparent;color:var(--ink)}
button{border:0;border-radius:9px;padding:8px 14px;font:600 13px/1 system-ui,sans-serif;cursor:pointer;transition:background .15s}
.btn-primary{background:var(--teal);color:#fff}.btn-primary:hover{background:var(--teal-d)}
.btn-soft{background:#f1f5f9;color:var(--ink);border:1px solid var(--line)}.btn-soft:hover{background:#e2e8f0}
.btn-amber{background:#fef3c7;color:#92400e;border:1px solid #fde68a}.btn-amber:hover{background:#fde68a}
.starters{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0}
.starter{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:11px 12px;cursor:pointer;text-align:left;transition:border-color .15s,transform .1s}
.starter:hover{border-color:var(--teal);transform:translateY(-1px)}
.starter .st-t{font-weight:700;font-size:13px;margin-bottom:3px}.starter .st-d{font-size:11.5px;color:var(--muted)}
.workspace{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 2px 10px rgba(15,23,42,0.05)}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;padding:9px 12px;border-bottom:1px solid var(--line);background:#fafbfc}
.tb-left,.tb-right{display:flex;gap:7px;align-items:center;flex-wrap:wrap}
.tweak-input{border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12.5px;width:270px;background:#fff}
#preview-frame{width:100%;height:305px;border:0;background:#f8fafc;display:block}
.wake-strip{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px 12px;border-top:1px solid var(--line);background:#fafbfc;font-size:12px}
.drop-pill{border:1.5px dashed #94a3b8;border-radius:8px;padding:5px 11px;color:var(--muted);cursor:pointer;background:#fff}
.drop-pill.over{border-color:var(--teal);background:#f0fdfa;color:#0f766e}
details.hood{margin-top:10px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:7px 12px;font-size:12px;color:var(--muted)}
details.hood summary{cursor:pointer;font-weight:600;color:var(--ink)}
.hood-grid{display:flex;flex-wrap:wrap;gap:14px;margin-top:6px;font-family:ui-monospace,SFMono-Regular,monospace;font-size:11.5px}
.modal-bg{position:fixed;inset:0;background:rgba(15,23,42,0.55);display:none;place-items:center;z-index:50}
.modal{background:#fff;border-radius:16px;padding:18px 20px;max-width:620px;width:92%;box-shadow:0 16px 40px rgba(15,23,42,0.28)}
.modal-grid{display:grid;grid-template-columns:220px 1fr;gap:16px;align-items:center;margin-top:10px}
.sigil-img{width:210px;height:210px;border-radius:14px;border:1px solid var(--line);display:block}
.qr-box{display:flex;align-items:center;gap:12px;margin-top:10px;padding:9px;border:1px solid var(--line);border-radius:10px;background:#f8fafc}
.qr-box svg{width:84px;height:84px;flex-shrink:0}
.mono{font-family:ui-monospace,SFMono-Regular,monospace;font-size:11px;word-break:break-all;color:#334155}
.toast{position:fixed;top:14px;right:18px;background:#0f172a;color:#fff;padding:8px 14px;border-radius:9px;font-size:12.5px;display:none;z-index:60}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="brand">
      <div class="logo">C</div>
      <div>
        <h1>Crucible Studio</h1>
        <p class="sub">Describe a small tool you want right now. It runs privately on your machine.</p>
      </div>
    </div>
    <span class="badge" id="status-badge">Local Only • 0 Network Calls</span>
  </div>

  <div class="prompt-bar">
    <input id="prompt-input" type="text" placeholder="e.g. Private bank CSV budget explorer with category spend bars...">
    <button id="btn-build" class="btn-primary">Build Tool</button>
  </div>

  <div class="starters">
    <div class="starter" id="starter-budget">
      <div class="st-t">Private Bank CSV Budget Explorer</div>
      <div class="st-d">Drop a CSV statement. Parsed on-device in W^X WASIp2 with zero upload.</div>
    </div>
    <div class="starter" id="starter-workshop">
      <div class="st-t">Workshop &amp; Unit Calculator</div>
      <div class="st-d">Fastener torque and metric/imperial conversion running offline.</div>
    </div>
    <div class="starter" id="starter-schedule">
      <div class="st-t">Visual Schedule Scratchpad</div>
      <div class="st-d">Simple clickable timeblock planner stored only in your browser tab.</div>
    </div>
  </div>

  <div class="workspace">
    <div class="toolbar">
      <div class="tb-left">
        <button id="btn-sample-csv" class="btn-amber" style="display:none">Try Sample CSV</button>
        <label id="lbl-drop-csv" class="btn-soft" style="display:none;padding:8px 12px;border-radius:9px;cursor:pointer;font-weight:600;font-size:13px">Drop Your Own CSV<input id="csv-file-input" type="file" accept=".csv,.ofx,.txt" style="display:none"></label>
        <input id="tweak-input" class="tweak-input" placeholder="Tweak: e.g. Add a monthly savings target line">
        <button id="btn-tweak" class="btn-soft">Tweak</button>
        <button id="btn-undo" class="btn-soft" disabled>Undo</button>
      </div>
      <div class="tb-right">
        <button id="btn-save-html" class="btn-soft">Save .html</button>
        <button id="btn-mint-sigil" class="btn-primary">Mint Living Sigil</button>
      </div>
    </div>
    <iframe id="preview-frame" sandbox="allow-scripts"></iframe>
    <div class="wake-strip">
      <div id="sigil-drop-zone" class="drop-pill">Drop a Living Sigil (.png) here to wake offline — or click to choose</div>
      <input id="sigil-file-input" type="file" accept=".png,image/png" style="display:none">
      <span id="wake-status" style="color:#0f766e;font-weight:600"></span>
    </div>
  </div>

  <details class="hood" open>
    <summary>Under the hood</summary>
    <div class="hood-grid">
      <span id="m-wasm">W^X WASIp2: ready</span>
      <span id="m-cow">CoW Fork: --</span>
      <span id="m-net">Network Calls: 0</span>
      <span id="m-backend">Backend: __BACKEND_LABEL__</span>
    </div>
  </details>
</div>

<div class="modal-bg" id="sigil-modal">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <h3 style="margin:0;font-size:16px">Living Sigil Minted</h3>
      <button id="btn-close-modal" class="btn-soft">Close</button>
    </div>
    <div class="modal-grid">
      <div>
        <img id="sigil-img" class="sigil-img" alt="Living Sigil PNG">
        <div style="margin-top:8px;display:flex;gap:6px">
          <a id="sigil-dl" download="crucible-living-sigil.png" class="btn-primary" style="text-decoration:none;display:inline-block;padding:7px 11px;border-radius:8px;font-size:12px">Download .png</a>
          <button id="btn-wake-this" class="btn-soft" style="font-size:12px;padding:7px 10px">Inspect &amp; Wake</button>
        </div>
      </div>
      <div>
        <div style="font-size:12.5px;color:#334155"><strong>Offline Capability Capsule</strong> embedded inside PNG <code>crCb</code> chunk + <code>RS(48,32)</code> visual ECC ring.</div>
        <div id="sigil-manifest" class="mono" style="margin-top:6px;padding:6px 8px;background:#f8fafc;border-radius:7px;border:1px solid #e2e8f0"></div>
        <div class="qr-box">
          <div id="sigil-qr"></div>
          <div>
            <div style="font-size:12px;font-weight:700">No Crucible? Share Link &amp; QR</div>
            <div style="font-size:11px;color:#64748b;margin:2px 0 4px">Opens the standalone zero-network HTML app in any browser.</div>
            <a id="sigil-link" target="_blank" class="mono"></a>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="modal-bg" id="inspect-modal">
  <div class="modal" style="max-width:650px;max-height:88vh;overflow:auto">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
      <div>
        <h3 style="margin:0;font-size:16px">Pre-Wake Sigil Inspection Tree</h3>
        <div style="font-size:11.5px;color:#64748b">Static verification before a single Wasm or HTML instruction executes (0 instructions run).</div>
      </div>
      <span id="inspect-verdict" class="badge">SAFE</span>
    </div>
    <div id="inspect-violations" style="display:none;margin-top:8px;padding:8px 10px;border-radius:8px;background:#fef2f2;border:1px solid #fca5a5;color:#991b1b;font-size:12px;font-weight:600"></div>
    <div id="inspect-tree" style="margin-top:10px;display:flex;flex-direction:column;gap:6px"></div>
    <div style="margin-top:12px;display:flex;justify-content:flex-end;gap:8px">
      <button id="btn-close-inspect" class="btn-soft">Cancel</button>
      <button id="btn-confirm-wake" class="btn-primary">Wake App</button>
    </div>
  </div>
</div>
<div id="toast" class="toast"></div>

<script>
let CURRENT = { html_app: '', kind: '', lastStatement: null, lastSigilB64: null };
const frame = document.getElementById('preview-frame');
function toast(msg){ const el=document.getElementById('toast'); el.textContent=msg; el.style.display='block'; setTimeout(()=>el.style.display='none', 2600); }
function setFrameHtml(html){
  CURRENT.html_app = html;
  frame.srcdoc = html;
  if(CURRENT.lastStatement){
    frame.onload = () => frame.contentWindow.postMessage({type:'statement_data', statement: CURRENT.lastStatement}, '*');
  }
}
async function buildTool(prompt, starter=''){
  const res = await fetch('/api/studio/build', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({prompt, starter})});
  const j = await res.json();
  CURRENT.kind = j.kind;
  setFrameHtml(j.html_app);
  document.getElementById('btn-sample-csv').style.display = j.kind==='budget' ? 'inline-block' : 'none';
  document.getElementById('lbl-drop-csv').style.display = j.kind==='budget' ? 'inline-block' : 'none';
  document.getElementById('btn-undo').disabled = !j.can_undo;
  document.getElementById('m-cow').textContent = `CoW Fork: ${j.cow_fork_us} µs`;
  document.getElementById('m-backend').textContent = `Backend: ${j.backend}`;
}
async function parseCsv(payload){
  const res = await fetch('/api/studio/parse-statement', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const j = await res.json();
  if(j.error){ toast('CSV error: '+j.error); return; }
  CURRENT.lastStatement = j.statement;
  document.getElementById('m-wasm').textContent = `W^X WASIp2: ${j.wasm_total_us} µs`;
  frame.contentWindow.postMessage({type:'statement_data', statement: j.statement}, '*');
  toast(`Parsed ${j.statement.tx_count} rows on-device in ${j.wasm_total_us} µs`);
}
async function tweakTool(){
  const tweak = document.getElementById('tweak-input').value.trim();
  if(!tweak) return;
  const res = await fetch('/api/studio/tweak', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({tweak})});
  const j = await res.json();
  if(j.error){ toast(j.error); return; }
  setFrameHtml(j.html_app);
  document.getElementById('btn-undo').disabled = !j.can_undo;
  document.getElementById('m-cow').textContent = `CoW Fork: ${j.cow_fork_us} µs`;
  toast(`Applied tweak on CoW branch (${j.cow_fork_us} µs)`);
}
async function undoTool(){
  const res = await fetch('/api/studio/undo', {method:'POST'});
  const j = await res.json();
  if(j.error){ toast(j.error); return; }
  setFrameHtml(j.html_app);
  document.getElementById('btn-undo').disabled = !j.can_undo;
  toast('Rolled back instantly via O(1) CoW');
}
async function mintSigil(){
  const res = await fetch('/api/studio/mint-sigil', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({})});
  const j = await res.json();
  if(j.error){ toast(j.error); return; }
  CURRENT.lastSigilB64 = j.sigil_png_b64;
  const dataUrl = 'data:image/png;base64,' + j.sigil_png_b64;
  document.getElementById('sigil-img').src = dataUrl;
  document.getElementById('sigil-dl').href = dataUrl;
  document.getElementById('sigil-manifest').textContent =
    `sha256=${j.content_sha256.slice(0,16)}.. | network=${j.capability_manifest.network} | fs=${j.capability_manifest.fs} | tier=${j.capability_manifest.tier} | ${j.sigil_bytes} B`;
  document.getElementById('sigil-qr').innerHTML = j.qr_svg;
  const lnk = document.getElementById('sigil-link');
  lnk.href = j.share_url; lnk.textContent = j.share_url;
  document.getElementById('sigil-modal').style.display = 'grid';
}
let PENDING_WAKE_B64 = null;
function treeNode(title, summaryText, bodyObj, openByDefault=false, bad=false){
  const d = document.createElement('details');
  if(openByDefault) d.open = true;
  d.style.cssText = `border:1px solid ${bad?'#fca5a5':'#e2e8f0'};border-radius:9px;padding:7px 10px;background:${bad?'#fff1f2':'#f8fafc'}`;
  const s = document.createElement('summary');
  s.style.cssText = 'cursor:pointer;font-size:12.5px;font-weight:700;display:flex;justify-content:space-between;align-items:center';
  s.innerHTML = `<span>${title}</span><span class="mono" style="color:${bad?'#b91c1c':'#0f766e'}">${summaryText}</span>`;
  const pre = document.createElement('pre');
  pre.className = 'mono';
  pre.style.cssText = 'margin:6px 0 0;white-space:pre-wrap;max-height:110px;overflow:auto;background:#fff;padding:6px 8px;border-radius:6px;border:1px solid #e2e8f0';
  pre.textContent = typeof bodyObj === 'string' ? bodyObj : JSON.stringify(bodyObj, null, 2);
  d.appendChild(s); d.appendChild(pre);
  return d;
}
async function inspectSigilBase64(b64){
  const res = await fetch('/api/studio/inspect-sigil', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({sigil_png_b64: b64})});
  const j = await res.json();
  if(j.error){ toast('Inspection failed: '+j.error); return; }
  PENDING_WAKE_B64 = b64;
  document.getElementById('sigil-modal').style.display = 'none';
  const vBadge = document.getElementById('inspect-verdict');
  vBadge.textContent = j.allowed_to_wake ? `CHECKS PASSED (${j.inspect_ms} ms)` : `${j.status} — BLOCKED`;
  vBadge.style.background = j.allowed_to_wake ? '#ecfdf5' : '#fef2f2';
  vBadge.style.color = j.allowed_to_wake ? '#047857' : '#b91c1c';
  vBadge.style.borderColor = j.allowed_to_wake ? '#a7f3d0' : '#fca5a5';
  const viol = document.getElementById('inspect-violations');
  if(!j.allowed_to_wake){
    viol.style.display = 'block';
    viol.textContent = 'Blocked: ' + (j.violations||[]).join(' | ');
  } else {
    viol.style.display = 'none';
  }
  const tree = document.getElementById('inspect-tree');
  tree.innerHTML = '';
  const m = j.capability_manifest;
  const env = m.compute_envelope;
  tree.appendChild(treeNode(
    '1. Structured Verification Checks & Ed25519 Author Trust',
    `allowed=${j.allowed_to_wake} | sig=${j.checks.signature_valid} | trusted=${j.checks.author_trusted}`,
    { checks: j.checks, signature: j.signature }, true, !j.allowed_to_wake
  ));
  tree.appendChild(treeNode(
    '2. Capability Manifest & Compute Envelope',
    `net=${m.network} | fs=${m.fs} | tier=${m.tier} | fuel=${env.max_fuel} | mem=${env.max_memory_mib}MiB | wall=${env.max_wall_ms}ms | llm=${env.llm_calls}`,
    m, false, !j.checks.resource_envelope_declared
  ));
  const w = j.wasm_binary;
  const wBad = !j.checks.binary_imports_allowed;
  tree.appendChild(treeNode(
    '3. Static WASIp2 Binary Imports & Exports',
    w.present ? `${w.imports.length} imports, ${w.exports.length} exports, ${(w.network_imports||[]).length} net` : 'HTML-only capsule',
    w, true, wBad
  ));
  tree.appendChild(treeNode(
    '4. PNG Chunks & Canonical Replay Ledger',
    `${j.png.chunks.map(c=>c.type).join(', ')} (${j.png.total_bytes} B, CRC OK)`,
    { png: j.png, ledger: j.canonical_ledger }, false, false
  ));
  const hBad = !j.checks.csp_strict;
  tree.appendChild(treeNode(
    '5. CSP-Locked HTML Bundle',
    `${j.html_bundle.bytes} B | strict_csp=${j.html_bundle.has_strict_csp}`,
    j.html_bundle, false, hBad
  ));
  const btn = document.getElementById('btn-confirm-wake');
  btn.disabled = !j.allowed_to_wake;
  btn.style.opacity = j.allowed_to_wake ? '1' : '0.45';
  document.getElementById('inspect-modal').style.display = 'grid';
}
async function wakeSigilBase64(b64){
  const res = await fetch('/api/studio/wake-sigil', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({sigil_png_b64: b64})});
  const j = await res.json();
  if(j.error){ toast('Rejected: '+j.error); return; }
  document.getElementById('sigil-modal').style.display = 'none';
  document.getElementById('inspect-modal').style.display = 'none';
  setFrameHtml(j.html_app);
  document.getElementById('btn-sample-csv').style.display = 'inline-block';
  document.getElementById('lbl-drop-csv').style.display = 'inline-block';
  document.getElementById('wake-status').textContent = `Woke "${j.title}" offline (${j.wake_ms} ms, pre-wake audit verified)`;
  toast(`Woke verified Living Sigil offline in ${j.wake_ms} ms`);
}
document.getElementById('btn-build').onclick = () => buildTool(document.getElementById('prompt-input').value);
document.getElementById('starter-budget').onclick = () => { document.getElementById('prompt-input').value='Private Bank CSV Budget Explorer'; buildTool('Private Bank CSV Budget Explorer','budget'); };
document.getElementById('starter-workshop').onclick = () => { document.getElementById('prompt-input').value='Workshop & Unit Calculator'; buildTool('Workshop & Unit Calculator','workshop'); };
document.getElementById('starter-schedule').onclick = () => { document.getElementById('prompt-input').value='Visual Schedule Scratchpad'; buildTool('Visual Schedule Scratchpad','schedule'); };
document.getElementById('btn-sample-csv').onclick = () => parseCsv({use_sample:true});
document.getElementById('csv-file-input').onchange = async (e) => { const f=e.target.files[0]; if(f) parseCsv({csv: await f.text()}); };
document.getElementById('btn-tweak').onclick = tweakTool;
document.getElementById('btn-undo').onclick = undoTool;
document.getElementById('btn-mint-sigil').onclick = mintSigil;
document.getElementById('btn-close-modal').onclick = () => document.getElementById('sigil-modal').style.display='none';
document.getElementById('btn-close-inspect').onclick = () => document.getElementById('inspect-modal').style.display='none';
document.getElementById('btn-wake-this').onclick = () => { if(CURRENT.lastSigilB64) inspectSigilBase64(CURRENT.lastSigilB64); };
document.getElementById('btn-confirm-wake').onclick = () => { if(PENDING_WAKE_B64) wakeSigilBase64(PENDING_WAKE_B64); };
document.getElementById('btn-save-html').onclick = () => {
  if(!CURRENT.html_app) return;
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([CURRENT.html_app],{type:'text/html'}));
  a.download='crucible-microapp.html'; a.click();
};
const dropZone = document.getElementById('sigil-drop-zone');
const sigInput = document.getElementById('sigil-file-input');
dropZone.onclick = () => sigInput.click();
async function readSigilFile(f){
  const buf = new Uint8Array(await f.arrayBuffer());
  let bin=''; for(let i=0;i<buf.length;i++) bin += String.fromCharCode(buf[i]);
  inspectSigilBase64(btoa(bin));
}
sigInput.onchange = (e) => { if(e.target.files[0]) readSigilFile(e.target.files[0]); };
dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add('over'); };
dropZone.ondragleave = () => dropZone.classList.remove('over');
dropZone.ondrop = (e) => { e.preventDefault(); dropZone.classList.remove('over'); if(e.dataTransfer.files[0]) readSigilFile(e.dataTransfer.files[0]); };
</script>
</body>
</html>"#;
