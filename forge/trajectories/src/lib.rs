// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

pub mod json;
pub mod scrub;

use std::collections::{BTreeMap, BTreeSet};

use json::{parse_json, Json};
use scrub::{contains_secret, scrub_secrets, symbolize_tool_output, MAX_TOOL_OUTPUT_BYTES};

pub const SCHEMA_VERSION: &str = "askel.trajectory.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairKind {
    Recovery,
    Preference,
    Verified,
}

impl PairKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            PairKind::Recovery => "recovery",
            PairKind::Preference => "preference",
            PairKind::Verified => "verified",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "recovery" => Ok(PairKind::Recovery),
            "preference" => Ok(PairKind::Preference),
            "verified" => Ok(PairKind::Verified),
            other => Err(format!("invalid pair_kind '{other}'")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForkRole {
    Accepted,
    Rejected,
}

impl ForkRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ForkRole::Accepted => "accepted",
            ForkRole::Rejected => "rejected",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "accepted" => Ok(ForkRole::Accepted),
            "rejected" => Ok(ForkRole::Rejected),
            other => Err(format!("invalid fork_role '{other}'")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OracleVerdict {
    pub verifier: String,
    pub passed: bool,
    pub metrics: BTreeMap<String, Json>,
    pub git_rev: String,
    pub artifact_sha256: String,
}

#[derive(Debug, Clone)]
pub struct TrajectoryRecord {
    pub id: String,
    pub schema_version: String,
    pub timestamp: String,
    pub pair_kind: PairKind,
    pub fork_role: Option<ForkRole>,
    pub pair_id: Option<String>,
    pub messages: Vec<Message>,
    pub oracle: OracleVerdict,
}

impl TrajectoryRecord {
    /// Scrub credentials across all fields and truncate `tool` messages strictly to `<= 8 KiB`.
    pub fn scrub_and_normalize(&mut self) -> usize {
        let mut total_redactions = 0usize;
        for msg in &mut self.messages {
            if msg.role == "tool" {
                let (_, r) = scrub_secrets(&msg.content);
                total_redactions += r;
                msg.content = symbolize_tool_output(&msg.content, MAX_TOOL_OUTPUT_BYTES);
            } else {
                let (c, r) = scrub_secrets(&msg.content);
                msg.content = c;
                total_redactions += r;
            }
            if let Some(ref reasoning) = msg.reasoning {
                let (c, r) = scrub_secrets(reasoning);
                msg.reasoning = Some(c);
                total_redactions += r;
            }
            for tc in &mut msg.tool_calls {
                let (c, r) = scrub_secrets(&tc.arguments);
                tc.arguments = c;
                total_redactions += r;
            }
        }
        total_redactions
    }

    pub fn to_json(&self) -> Json {
        let mut root = BTreeMap::new();
        root.insert("id".into(), Json::Str(self.id.clone()));
        root.insert(
            "schema_version".into(),
            Json::Str(self.schema_version.clone()),
        );
        root.insert("timestamp".into(), Json::Str(self.timestamp.clone()));
        root.insert(
            "pair_kind".into(),
            Json::Str(self.pair_kind.as_str().into()),
        );
        if let Some(ref role) = self.fork_role {
            root.insert("fork_role".into(), Json::Str(role.as_str().into()));
        }
        if let Some(ref pid) = self.pair_id {
            root.insert("pair_id".into(), Json::Str(pid.clone()));
        }

        let msgs: Vec<Json> = self
            .messages
            .iter()
            .map(|m| {
                let mut o = BTreeMap::new();
                o.insert("role".into(), Json::Str(m.role.clone()));
                o.insert("content".into(), Json::Str(m.content.clone()));
                if let Some(ref r) = m.reasoning {
                    o.insert("reasoning".into(), Json::Str(r.clone()));
                }
                if !m.tool_calls.is_empty() {
                    let tcs: Vec<Json> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            let mut t = BTreeMap::new();
                            t.insert("id".into(), Json::Str(tc.id.clone()));
                            t.insert("name".into(), Json::Str(tc.name.clone()));
                            t.insert("arguments".into(), Json::Str(tc.arguments.clone()));
                            Json::Object(t)
                        })
                        .collect();
                    o.insert("tool_calls".into(), Json::Array(tcs));
                }
                if let Some(ref id) = m.tool_call_id {
                    o.insert("tool_call_id".into(), Json::Str(id.clone()));
                }
                Json::Object(o)
            })
            .collect();
        root.insert("messages".into(), Json::Array(msgs));

        let mut oracle = BTreeMap::new();
        oracle.insert("verifier".into(), Json::Str(self.oracle.verifier.clone()));
        oracle.insert("passed".into(), Json::Bool(self.oracle.passed));
        oracle.insert(
            "metrics".into(),
            Json::Object(self.oracle.metrics.clone()),
        );
        oracle.insert("git_rev".into(), Json::Str(self.oracle.git_rev.clone()));
        oracle.insert(
            "artifact_sha256".into(),
            Json::Str(self.oracle.artifact_sha256.clone()),
        );
        root.insert("oracle".into(), Json::Object(oracle));

        Json::Object(root)
    }

    pub fn from_json_line(line: &str) -> Result<Self, String> {
        let val = parse_json(line)?;
        let obj = val
            .as_obj()
            .ok_or_else(|| "trajectory line must be a JSON object".to_string())?;

        let req_str = |k: &str| -> Result<String, String> {
            obj.get(k)
                .and_then(Json::as_str)
                .map(ToString::to_string)
                .ok_or_else(|| format!("missing string field '{k}'"))
        };

        let id = req_str("id")?;
        let schema_version = req_str("schema_version")?;
        let timestamp = req_str("timestamp")?;
        let pair_kind = PairKind::from_str(&req_str("pair_kind")?)?;
        let fork_role = match obj.get("fork_role") {
            Some(Json::Null) | None => None,
            Some(v) => Some(ForkRole::from_str(
                v.as_str()
                    .ok_or_else(|| "fork_role must be a string".to_string())?,
            )?),
        };
        let pair_id = match obj.get("pair_id") {
            Some(Json::Null) | None => None,
            Some(v) => Some(
                v.as_str()
                    .ok_or_else(|| "pair_id must be a string".to_string())?
                    .to_string(),
            ),
        };

        let msg_arr = obj
            .get("messages")
            .and_then(Json::as_arr)
            .ok_or_else(|| "missing array field 'messages'".to_string())?;

        let mut messages = Vec::with_capacity(msg_arr.len());
        for (idx, item) in msg_arr.iter().enumerate() {
            let mo = item
                .as_obj()
                .ok_or_else(|| format!("messages[{idx}] must be an object"))?;
            let role = mo
                .get("role")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("messages[{idx}] missing 'role'"))?
                .to_string();
            let content = mo
                .get("content")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let reasoning = mo
                .get("reasoning")
                .and_then(Json::as_str)
                .map(ToString::to_string);
            let tool_call_id = mo
                .get("tool_call_id")
                .and_then(Json::as_str)
                .map(ToString::to_string);
            let mut tool_calls = Vec::new();
            if let Some(tcs) = mo.get("tool_calls").and_then(Json::as_arr) {
                for (ti, tc) in tcs.iter().enumerate() {
                    let to = tc.as_obj().ok_or_else(|| {
                        format!("messages[{idx}].tool_calls[{ti}] must be an object")
                    })?;
                    tool_calls.push(ToolCall {
                        id: to
                            .get("id")
                            .and_then(Json::as_str)
                            .ok_or_else(|| format!("tool_calls[{ti}] missing 'id'"))?
                            .to_string(),
                        name: to
                            .get("name")
                            .and_then(Json::as_str)
                            .ok_or_else(|| format!("tool_calls[{ti}] missing 'name'"))?
                            .to_string(),
                        arguments: to
                            .get("arguments")
                            .and_then(Json::as_str)
                            .ok_or_else(|| format!("tool_calls[{ti}] missing 'arguments'"))?
                            .to_string(),
                    });
                }
            }
            messages.push(Message {
                role,
                content,
                reasoning,
                tool_calls,
                tool_call_id,
            });
        }

        let oracle_obj = obj
            .get("oracle")
            .and_then(Json::as_obj)
            .ok_or_else(|| "missing object field 'oracle'".to_string())?;
        let verifier = oracle_obj
            .get("verifier")
            .and_then(Json::as_str)
            .ok_or_else(|| "oracle missing 'verifier'".to_string())?
            .to_string();
        let passed = oracle_obj
            .get("passed")
            .and_then(Json::as_bool)
            .ok_or_else(|| "oracle missing bool 'passed'".to_string())?;
        let metrics = oracle_obj
            .get("metrics")
            .and_then(Json::as_obj)
            .ok_or_else(|| "oracle missing object 'metrics'".to_string())?
            .clone();
        let git_rev = oracle_obj
            .get("git_rev")
            .and_then(Json::as_str)
            .ok_or_else(|| "oracle missing 'git_rev'".to_string())?
            .to_string();
        let artifact_sha256 = oracle_obj
            .get("artifact_sha256")
            .and_then(Json::as_str)
            .ok_or_else(|| "oracle missing 'artifact_sha256'".to_string())?
            .to_string();

        Ok(TrajectoryRecord {
            id,
            schema_version,
            timestamp,
            pair_kind,
            fork_role,
            pair_id,
            messages,
            oracle: OracleVerdict {
                verifier,
                passed,
                metrics,
                git_rev,
                artifact_sha256,
            },
        })
    }
}

/// Contract #4 promotion gate validator for a single trajectory record.
pub fn validate_record(rec: &TrajectoryRecord) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();

    if rec.schema_version != SCHEMA_VERSION {
        errs.push(format!(
            "unsupported schema_version '{}' (expected '{SCHEMA_VERSION}')",
            rec.schema_version
        ));
    }
    if rec.id.trim().is_empty() {
        errs.push("id must be non-empty".into());
    }
    if rec.timestamp.trim().is_empty() {
        errs.push("timestamp must be non-empty".into());
    }

    // 1. Canonical multi-turn structure: system -> user -> assistant(reasoning + tool_calls) -> tool -> assistant
    if rec.messages.len() < 5 {
        errs.push(format!(
            "canonical multi-turn trajectory requires >= 5 messages (got {}); flattened single-turn Q&A is rejected",
            rec.messages.len()
        ));
    } else {
        if rec.messages[0].role != "system" {
            errs.push("messages[0] must have role 'system'".into());
        }
        if rec.messages[1].role != "user" {
            errs.push("messages[1] must have role 'user'".into());
        }
        if rec.messages.last().map(|m| m.role.as_str()) != Some("assistant") {
            errs.push("final message must have role 'assistant'".into());
        } else if rec
            .messages
            .last()
            .map(|m| m.content.trim().is_empty())
            .unwrap_or(true)
        {
            errs.push("final assistant message must have non-empty content".into());
        }
    }

    let mut assistant_tool_turns = 0usize;
    let mut tool_turns = 0usize;
    for (idx, m) in rec.messages.iter().enumerate() {
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            errs.push(format!("messages[{idx}] has invalid role '{}'", m.role));
        }
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            assistant_tool_turns += 1;
            if m.reasoning
                .as_deref()
                .map(|r| r.trim().is_empty())
                .unwrap_or(true)
            {
                errs.push(format!(
                    "messages[{idx}] assistant tool_call turn must include non-empty reasoning"
                ));
            }
        }
        if m.role == "tool" {
            tool_turns += 1;
            if m.content.len() > MAX_TOOL_OUTPUT_BYTES {
                errs.push(format!(
                    "messages[{idx}] tool output is {} bytes (exceeds {MAX_TOOL_OUTPUT_BYTES} byte limit)",
                    m.content.len()
                ));
            }
            if m.tool_call_id
                .as_deref()
                .map(|s| s.trim().is_empty())
                .unwrap_or(true)
            {
                errs.push(format!("messages[{idx}] tool turn missing tool_call_id"));
            }
        }

        // Secret hygiene check across every text field
        if contains_secret(&m.content) {
            errs.push(format!(
                "messages[{idx}] content contains unscrubbed secret pattern"
            ));
        }
        if let Some(ref r) = m.reasoning {
            if contains_secret(r) {
                errs.push(format!(
                    "messages[{idx}] reasoning contains unscrubbed secret pattern"
                ));
            }
        }
        for tc in &m.tool_calls {
            if contains_secret(&tc.arguments) {
                errs.push(format!(
                    "messages[{idx}] tool_call '{}' arguments contain unscrubbed secret pattern",
                    tc.name
                ));
            }
        }
    }

    if assistant_tool_turns == 0 || tool_turns == 0 {
        errs.push(
            "trajectory has zero tool turns; flattened Q&A without tool calls is rejected".into(),
        );
    }

    // Recovery trajectories must show at least 2 tool turns (observed failure -> fix/verification).
    if rec.pair_kind == PairKind::Recovery && tool_turns < 2 {
        errs.push(format!(
            "recovery trajectory '{}' must have >= 2 tool turns (error observation -> verified fix), got {tool_turns}",
            rec.id
        ));
    }

    // 2. Mandatory machine-written oracle block
    if rec.oracle.verifier.trim().is_empty() {
        errs.push("oracle.verifier must be non-empty".into());
    }
    if rec.oracle.git_rev.trim().is_empty() {
        errs.push("oracle.git_rev must be non-empty".into());
    }
    if rec.oracle.artifact_sha256.len() != 64
        || !rec
            .oracle
            .artifact_sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit())
    {
        errs.push(format!(
            "oracle.artifact_sha256 '{}' must be a 64-character hex SHA-256 digest",
            rec.oracle.artifact_sha256
        ));
    }
    if rec.oracle.metrics.is_empty() {
        errs.push("oracle.metrics must be non-empty".into());
    }

    // 3. Promotion gate: unverified records rejected unless tagged as rejected half of preference pair
    if !rec.oracle.passed {
        let is_rejected_half = rec.pair_kind == PairKind::Preference
            && rec.fork_role == Some(ForkRole::Rejected)
            && rec
                .pair_id
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
        if !is_rejected_half {
            errs.push(
                "unverified record (oracle.passed=false) rejected unless pair_kind=preference, fork_role=rejected, and pair_id is set".into(),
            );
        }
    }

    if rec.pair_kind == PairKind::Preference {
        if rec.fork_role.is_none() || rec.pair_id.as_deref().unwrap_or("").trim().is_empty() {
            errs.push("preference record must specify both fork_role and pair_id".into());
        }
        if rec.fork_role == Some(ForkRole::Accepted) && !rec.oracle.passed {
            errs.push("preference accepted fork must have oracle.passed=true".into());
        }
    }

    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

#[derive(Debug, Clone)]
pub struct ValidationSummary {
    pub total_records: usize,
    pub recovery_records: usize,
    pub preference_pairs: usize,
    pub verified_records: usize,
}

/// Validate an entire JSONL corpus against Contract #4, including cross-record preference pairing.
pub fn validate_jsonl(content: &str) -> Result<ValidationSummary, Vec<String>> {
    let mut errors = Vec::new();
    let mut records = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (line_no, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        match TrajectoryRecord::from_json_line(line) {
            Ok(rec) => {
                if !seen_ids.insert(rec.id.clone()) {
                    errors.push(format!("line {}: duplicate record id '{}'", line_no + 1, rec.id));
                }
                if let Err(rec_errs) = validate_record(&rec) {
                    for e in rec_errs {
                        errors.push(format!("line {} ({}): {e}", line_no + 1, rec.id));
                    }
                }
                records.push(rec);
            }
            Err(e) => {
                errors.push(format!("line {}: parse error: {e}", line_no + 1));
            }
        }
    }

    if records.is_empty() {
        errors.push("JSONL corpus contains zero trajectory records".into());
    }

    // Cross-record check: every preference rejected fork must pair with a verified accepted fork.
    let mut accepted_pairs = BTreeSet::new();
    let mut rejected_pairs = BTreeSet::new();
    let mut recovery_records = 0usize;
    let mut verified_records = 0usize;

    for rec in &records {
        match rec.pair_kind {
            PairKind::Recovery => recovery_records += 1,
            PairKind::Verified => verified_records += 1,
            PairKind::Preference => {
                if let Some(ref pid) = rec.pair_id {
                    match rec.fork_role {
                        Some(ForkRole::Accepted) if rec.oracle.passed => {
                            accepted_pairs.insert(pid.clone());
                        }
                        Some(ForkRole::Rejected) => {
                            rejected_pairs.insert(pid.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    for rej in &rejected_pairs {
        if !accepted_pairs.contains(rej) {
            errors.push(format!(
                "orphaned rejected preference fork pair_id='{rej}' has no matching verified accepted fork"
            ));
        }
    }

    if errors.is_empty() {
        Ok(ValidationSummary {
            total_records: records.len(),
            recovery_records,
            preference_pairs: accepted_pairs.intersection(&rejected_pairs).count(),
            verified_records,
        })
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_recovery(passed: bool) -> TrajectoryRecord {
        let mut metrics = BTreeMap::new();
        metrics.insert("tests_passed".into(), Json::Number(20.0));
        TrajectoryRecord {
            id: "traj-test-01".into(),
            schema_version: SCHEMA_VERSION.into(),
            timestamp: "2026-12-01T17:00:00Z".into(),
            pair_kind: PairKind::Recovery,
            fork_role: None,
            pair_id: None,
            messages: vec![
                Message {
                    role: "system".into(),
                    content: "Askel systems engineering agent.".into(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                Message {
                    role: "user".into(),
                    content: "Fix EBUSY on resource1_resize.".into(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                Message {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning: Some("Inspect live error from resource1_resize.".into()),
                    tool_calls: vec![ToolCall {
                        id: "call_1".into(),
                        name: "run_command".into(),
                        arguments: "{\"cmd\":\"askel-host askel-bind --rebar-gib 32\"}".into(),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: "error: failed to write '15' to resource1_resize: Device or resource busy (os error 16)".into(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: Some("call_1".into()),
                },
                Message {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning: Some("Unbind all functions before writing resource1_resize, then bind vfio-pci.".into()),
                    tool_calls: vec![ToolCall {
                        id: "call_2".into(),
                        name: "run_command".into(),
                        arguments: "{\"cmd\":\"cargo test --workspace\"}".into(),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: "test result: ok. 20 passed; 0 failed".into(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: Some("call_2".into()),
                },
                Message {
                    role: "assistant".into(),
                    content: "Reordered unbind -> resource1_resize -> vfio-pci bind; 20/20 tests pass.".into(),
                    reasoning: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
            ],
            oracle: OracleVerdict {
                verifier: "cargo test --workspace".into(),
                passed,
                metrics,
                git_rev: "79eb8b7".into(),
                artifact_sha256: "a".repeat(64),
            },
        }
    }

    #[test]
    fn rejects_unverified_standalone_record() {
        let bad = sample_recovery(false);
        let errs = validate_record(&bad).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("unverified record")));
    }

    #[test]
    fn rejects_flattened_single_turn_qa() {
        let mut flat = sample_recovery(true);
        flat.pair_kind = PairKind::Verified;
        flat.messages = vec![
            flat.messages[0].clone(),
            flat.messages[1].clone(),
            flat.messages[6].clone(),
        ];
        let errs = validate_record(&flat).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("flattened")));
    }

    #[test]
    fn accepts_paired_preference_forks_and_rejects_orphan_rejected() {
        let mut rej = sample_recovery(false);
        rej.id = "pref-rej".into();
        rej.pair_kind = PairKind::Preference;
        rej.fork_role = Some(ForkRole::Rejected);
        rej.pair_id = Some("pair-1".into());

        let mut acc = sample_recovery(true);
        acc.id = "pref-acc".into();
        acc.pair_kind = PairKind::Preference;
        acc.fork_role = Some(ForkRole::Accepted);
        acc.pair_id = Some("pair-1".into());

        // Orphan rejected must fail
        let orphan_jsonl = rej.to_json().to_compact_string();
        assert!(validate_jsonl(&orphan_jsonl).is_err());

        // Paired rejected + accepted must pass
        let paired = format!(
            "{}\n{}\n",
            rej.to_json().to_compact_string(),
            acc.to_json().to_compact_string()
        );
        let summary = validate_jsonl(&paired).unwrap();
        assert_eq!(summary.total_records, 2);
        assert_eq!(summary.preference_pairs, 1);
    }

    #[test]
    fn scrub_and_normalize_cleans_secrets_and_oversize_tool_outputs() {
        let mut rec = sample_recovery(true);
        rec.messages[3].content = format!(
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n{}",
            "x".repeat(12000)
        );
        assert!(validate_record(&rec).is_err());
        let n = rec.scrub_and_normalize();
        assert!(n >= 1);
        assert!(rec.messages[3].content.len() <= MAX_TOOL_OUTPUT_BYTES);
        assert!(validate_record(&rec).is_ok());
    }

    #[test]
    fn validates_bootstrap_v1_v4_corpus() {
        let corpus = include_str!("../bootstrap-v1-v4.jsonl");
        let summary = validate_jsonl(corpus).expect("bootstrap-v1-v4.jsonl must pass Contract #4");
        assert_eq!(summary.total_records, 4);
        assert_eq!(summary.recovery_records, 3);
        assert_eq!(summary.verified_records, 1);
    }
}
