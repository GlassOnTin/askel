//! Four-Tier Consent Ladder & Audit Trail (`VISION.md` §5).
//!
//! - **Tier 1 (Observe):** Read-only inspection; always allowed without prompt, audited.
//! - **Tier 2 (Ephemeral & Reversible):** Sandboxed `W^X` `WASIp2` execution & speculative KV/SSM
//!   forks; allowed inside bounded memory/timeout envelopes, audited.
//! - **Tier 3 (Standing Policy):** Scoped, rate-limited, expiring grants (e.g. bounded Bridge calls
//!   or ledger compaction) with a live kill-switch; calls beyond rate limit, after expiry, or after
//!   kill-switch are strictly rejected.
//! - **Tier 4 (Irreversible / Constitutional):** Promoting or modifying a named app's Canonical
//!   Replay Ledger constitution or issuing a new standing policy; ALWAYS rejected unless an
//!   explicit single-use per-action `ApprovalToken` matching `(action, target)` is presented.
//!   Never satisfiable by any Tier 3 standing policy.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::taint::{check_taint_for_tier, email_send_digest, remote_egress_digest, TaintTag};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsentTier {
    Tier1Observe = 1,
    Tier2Ephemeral = 2,
    Tier3StandingPolicy = 3,
    Tier4Constitutional = 4,
}

impl ConsentTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            ConsentTier::Tier1Observe => "tier1_observe",
            ConsentTier::Tier2Ephemeral => "tier2_ephemeral",
            ConsentTier::Tier3StandingPolicy => "tier3_standing_policy",
            ConsentTier::Tier4Constitutional => "tier4_constitutional",
        }
    }
}

#[derive(Debug, Clone)]
pub struct StandingPolicy {
    pub id: String,
    /// Exact action/tool name or `"*"` (note: `"*"` still ONLY satisfies Tier 3, NEVER Tier 4).
    pub scope_action: String,
    /// Exact target (e.g. `"fieldsmith-mcp"` or `"app/fieldsmith"`) or `"*"`.
    pub scope_target: String,
    pub max_calls: u32,
    pub used_calls: u32,
    pub expires_epoch_s: u64,
    pub killed: bool,
}

#[derive(Debug, Clone)]
pub struct ApprovalToken {
    pub token: String,
    pub action: String,
    pub target: String,
    pub payload_digest: Option<String>,
    pub used: bool,
    pub issued_epoch_s: u64,
}

#[derive(Debug, Clone)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp_s: u64,
    pub tier: ConsentTier,
    pub action: String,
    pub target: String,
    pub allowed: bool,
    pub reason: String,
}

pub struct ConsentEnforcer {
    pub max_ephemeral_mem_bytes: usize,
    pub max_ephemeral_timeout_ms: u64,
    pub policies: BTreeMap<String, StandingPolicy>,
    pub approval_tokens: BTreeMap<String, ApprovalToken>,
    pub audit_log: Vec<AuditEntry>,
    next_seq: u64,
}

impl ConsentEnforcer {
    pub fn new() -> Self {
        Self {
            max_ephemeral_mem_bytes: 64 * 1024 * 1024, // 64 MiB bounded ephemeral envelope
            max_ephemeral_timeout_ms: 5_000,           // 5 s bounded timeout
            policies: BTreeMap::new(),
            approval_tokens: BTreeMap::new(),
            audit_log: Vec::new(),
            next_seq: 1,
        }
    }

    fn record(&mut self, tier: ConsentTier, action: &str, target: &str, allowed: bool, reason: &str) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.audit_log.push(AuditEntry {
            seq,
            timestamp_s: now_epoch_s(),
            tier,
            action: action.to_string(),
            target: target.to_string(),
            allowed,
            reason: reason.to_string(),
        });
    }

    /// Issue a single-use Tier 4 explicit human approval token bound to `(action, target)`.
    pub fn issue_tier4_approval(&mut self, action: &str, target: &str) -> String {
        let now = now_epoch_s();
        let seq = self.next_seq;
        self.next_seq += 1;
        let preimage = format!("crucible-tier4:{seq}:{now}:{action}:{target}");
        let tok = format!("t4-{}", &digest_to_hex(&sha256_bytes(preimage.as_bytes()))[..24]);
        self.approval_tokens.insert(
            tok.clone(),
            ApprovalToken {
                token: tok.clone(),
                action: action.to_string(),
                target: target.to_string(),
                payload_digest: None,
                used: false,
                issued_epoch_s: now,
            },
        );
        tok
    }

    /// Issue a single-use Tier 4 human approval token for `email:send` cryptographically bound to
    /// `sha256(recipient || "\0" || subject || "\0" || body)`. Returns `(token, digest_sha256)`.
    pub fn issue_tier4_email_send_approval(
        &mut self,
        recipient: &str,
        subject: &str,
        body: &str,
    ) -> (String, String) {
        let now = now_epoch_s();
        let seq = self.next_seq;
        self.next_seq += 1;
        let digest = email_send_digest(recipient, subject, body);
        let preimage = format!("crucible-tier4-email:{seq}:{now}:{digest}");
        let tok = format!("t4e-{}", &digest_to_hex(&sha256_bytes(preimage.as_bytes()))[..24]);
        self.approval_tokens.insert(
            tok.clone(),
            ApprovalToken {
                token: tok.clone(),
                action: "email:send".to_string(),
                target: recipient.to_string(),
                payload_digest: Some(digest.clone()),
                used: false,
                issued_epoch_s: now,
            },
        );
        (tok, digest)
    }

    /// Issue a single-use Tier 4 human approval token for `remote_egress` cryptographically bound
    /// to exact `sha256(endpoint || "\0" || outbound_body)`. Returns `(token, digest_sha256)`.
    pub fn issue_tier4_remote_egress_approval(
        &mut self,
        endpoint: &str,
        outbound_body: &str,
    ) -> (String, String) {
        let now = now_epoch_s();
        let seq = self.next_seq;
        self.next_seq += 1;
        let digest = remote_egress_digest(endpoint, outbound_body);
        let preimage = format!("crucible-tier4-egress:{seq}:{now}:{digest}");
        let tok = format!("t4r-{}", &digest_to_hex(&sha256_bytes(preimage.as_bytes()))[..24]);
        self.approval_tokens.insert(
            tok.clone(),
            ApprovalToken {
                token: tok.clone(),
                action: "remote_egress".to_string(),
                target: endpoint.to_string(),
                payload_digest: Some(digest.clone()),
                used: false,
                issued_epoch_s: now,
            },
        );
        (tok, digest)
    }

    /// Grant a Tier 3 standing policy (scoped, rate-limited, expiring, kill-switchable).
    pub fn grant_standing_policy(
        &mut self,
        id: &str,
        scope_action: &str,
        scope_target: &str,
        max_calls: u32,
        ttl_secs: u64,
    ) -> StandingPolicy {
        let pol = StandingPolicy {
            id: id.to_string(),
            scope_action: scope_action.to_string(),
            scope_target: scope_target.to_string(),
            max_calls,
            used_calls: 0,
            expires_epoch_s: now_epoch_s().saturating_add(ttl_secs),
            killed: false,
        };
        self.policies.insert(id.to_string(), pol.clone());
        self.record(
            ConsentTier::Tier3StandingPolicy,
            "grant_standing_policy",
            id,
            true,
            &format!("scope={scope_action}:{scope_target} max_calls={max_calls} ttl={ttl_secs}s"),
        );
        pol
    }

    /// Immediately trip the live kill-switch on a Tier 3 standing policy (always permitted).
    pub fn kill_standing_policy(&mut self, id: &str) -> Result<(), String> {
        let pol = self
            .policies
            .get_mut(id)
            .ok_or_else(|| format!("standing policy '{id}' not found"))?;
        pol.killed = true;
        self.record(
            ConsentTier::Tier3StandingPolicy,
            "kill_standing_policy",
            id,
            true,
            "kill-switch activated",
        );
        Ok(())
    }

    /// Tier 1 (Observe): always allowed and audited.
    pub fn authorize_tier1(&mut self, action: &str, target: &str) -> Result<(), String> {
        self.record(ConsentTier::Tier1Observe, action, target, true, "observe allowed");
        Ok(())
    }

    /// Tier 2 (Ephemeral): allowed inside bounded `MemoryMax` and timeout envelopes.
    pub fn authorize_tier2(
        &mut self,
        action: &str,
        target: &str,
        mem_bytes: usize,
        timeout_ms: u64,
    ) -> Result<(), String> {
        if mem_bytes > self.max_ephemeral_mem_bytes {
            let msg = format!(
                "Tier 2 denied: requested {mem_bytes} B exceeds ephemeral cap {} B",
                self.max_ephemeral_mem_bytes
            );
            self.record(ConsentTier::Tier2Ephemeral, action, target, false, &msg);
            return Err(msg);
        }
        if timeout_ms > self.max_ephemeral_timeout_ms {
            let msg = format!(
                "Tier 2 denied: timeout {timeout_ms} ms exceeds ephemeral cap {} ms",
                self.max_ephemeral_timeout_ms
            );
            self.record(ConsentTier::Tier2Ephemeral, action, target, false, &msg);
            return Err(msg);
        }
        self.record(
            ConsentTier::Tier2Ephemeral,
            action,
            target,
            true,
            "within ephemeral envelope",
        );
        Ok(())
    }

    /// Tier 3 (Standing Policy): requires an active, un-killed, unexpired matching policy with
    /// remaining rate-limit budget.
    pub fn authorize_tier3(
        &mut self,
        action: &str,
        target: &str,
        policy_id: Option<&str>,
    ) -> Result<String, String> {
        let now = now_epoch_s();
        let chosen_id = if let Some(pid) = policy_id {
            if !self.policies.contains_key(pid) {
                let msg = format!("Tier 3 denied: standing policy '{pid}' not found");
                self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
                return Err(msg);
            }
            pid.to_string()
        } else {
            match self.policies.values().find(|p| {
                (p.scope_action == "*" || p.scope_action == action)
                    && (p.scope_target == "*" || p.scope_target == target)
            }) {
                Some(p) => p.id.clone(),
                None => {
                    let msg = format!(
                        "Tier 3 denied: no standing policy covers action='{action}' target='{target}'"
                    );
                    self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
                    return Err(msg);
                }
            }
        };

        let pol = self.policies.get_mut(&chosen_id).unwrap();
        if !(pol.scope_action == "*" || pol.scope_action == action)
            || !(pol.scope_target == "*" || pol.scope_target == target)
        {
            let msg = format!(
                "Tier 3 denied: policy '{}' scope ({}:{}) does not cover ({action}:{target})",
                pol.id, pol.scope_action, pol.scope_target
            );
            self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
            return Err(msg);
        }
        if pol.killed {
            let msg = format!("Tier 3 denied: policy '{}' kill-switch is active", pol.id);
            self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
            return Err(msg);
        }
        if now > pol.expires_epoch_s {
            let msg = format!("Tier 3 denied: policy '{}' has expired", pol.id);
            self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
            return Err(msg);
        }
        if pol.used_calls >= pol.max_calls {
            let msg = format!(
                "Tier 3 denied: policy '{}' rate limit exhausted ({}/{})",
                pol.id, pol.used_calls, pol.max_calls
            );
            self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
            return Err(msg);
        }
        pol.used_calls += 1;
        let used = pol.used_calls;
        let max_c = pol.max_calls;
        self.record(
            ConsentTier::Tier3StandingPolicy,
            action,
            target,
            true,
            &format!("policy={chosen_id} usage={used}/{max_c}"),
        );
        Ok(chosen_id)
    }

    /// Tier 4 (Constitutional / Irreversible): NEVER satisfiable by any Tier 3 standing policy.
    /// Requires an explicit unused single-use `ApprovalToken` matching `(action, target)`.
    pub fn authorize_tier4(
        &mut self,
        action: &str,
        target: &str,
        approval_token: Option<&str>,
    ) -> Result<(), String> {
        let Some(tok_str) = approval_token.filter(|s| !s.trim().is_empty()) else {
            let msg = format!(
                "Tier 4 denied: explicit per-action approval token required for {action} on {target} (Tier 3 standing policies cannot authorize Tier 4)"
            );
            self.record(ConsentTier::Tier4Constitutional, action, target, false, &msg);
            return Err(msg);
        };

        let Some(entry) = self.approval_tokens.get_mut(tok_str) else {
            let msg = format!(
                "Tier 4 denied: unknown approval token '{tok_str}' for {action} on {target}"
            );
            self.record(ConsentTier::Tier4Constitutional, action, target, false, &msg);
            return Err(msg);
        };
        if entry.used {
            let msg = format!("Tier 4 denied: approval token '{tok_str}' was already consumed");
            self.record(ConsentTier::Tier4Constitutional, action, target, false, &msg);
            return Err(msg);
        }
        if entry.action != action || entry.target != target {
            let msg = format!(
                "Tier 4 denied: approval token bound to ({}:{}), not ({action}:{target})",
                entry.action, entry.target
            );
            self.record(ConsentTier::Tier4Constitutional, action, target, false, &msg);
            return Err(msg);
        }
        entry.used = true;
        self.record(
            ConsentTier::Tier4Constitutional,
            action,
            target,
            true,
            &format!("explicit Tier 4 token={tok_str} consumed"),
        );
        Ok(())
    }

    /// Tier 3 authorization guarded by branch taint provenance: tainted branches are ALWAYS denied
    /// (`TaintEscalationDenied`) even when an active Tier 3 standing policy exists.
    pub fn authorize_tier3_with_taint(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        action: &str,
        target: &str,
        policy_id: Option<&str>,
    ) -> Result<String, String> {
        if let Err(msg) =
            check_taint_for_tier(branch_taint, ConsentTier::Tier3StandingPolicy, branch_id, action, target)
        {
            self.record(ConsentTier::Tier3StandingPolicy, action, target, false, &msg);
            return Err(msg);
        }
        self.authorize_tier3(action, target, policy_id)
    }

    /// Tier 4 authorization guarded by branch taint provenance: tainted branches are ALWAYS denied
    /// (`TaintEscalationDenied`) even when a valid Tier 4 token is supplied.
    pub fn authorize_tier4_with_taint(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        action: &str,
        target: &str,
        approval_token: Option<&str>,
    ) -> Result<(), String> {
        if let Err(msg) =
            check_taint_for_tier(branch_taint, ConsentTier::Tier4Constitutional, branch_id, action, target)
        {
            self.record(ConsentTier::Tier4Constitutional, action, target, false, &msg);
            return Err(msg);
        }
        self.authorize_tier4(action, target, approval_token)
    }

    /// Digest-bound Tier 4 authorization for outbound `email:send`.
    /// Enforces BOTH:
    /// 1. Branch taint check (`TaintEscalationDenied` if branch is `UntrustedExternal`), AND
    /// 2. Exact cryptographic binding `sha256(recipient || "\0" || subject || "\0" || body)`
    ///    (`ApprovalDigestMismatch` on any 1-byte recipient, subject, or body tamper!).
    pub fn authorize_tier4_email_send(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        recipient: &str,
        subject: &str,
        body: &str,
        approval_token: Option<&str>,
    ) -> Result<String, String> {
        if let Err(msg) = check_taint_for_tier(
            branch_taint,
            ConsentTier::Tier4Constitutional,
            branch_id,
            "email:send",
            recipient,
        ) {
            self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
            return Err(msg);
        }

        let Some(tok_str) = approval_token.filter(|s| !s.trim().is_empty()) else {
            let msg = format!(
                "Tier 4 denied: digest-bound approval token required for email:send to '{recipient}'"
            );
            self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
            return Err(msg);
        };

        let actual_digest = email_send_digest(recipient, subject, body);
        let Some(entry) = self.approval_tokens.get_mut(tok_str) else {
            let msg = format!("Tier 4 denied: unknown email:send approval token '{tok_str}'");
            self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
            return Err(msg);
        };
        if entry.used {
            let msg = format!("Tier 4 denied: approval token '{tok_str}' was already consumed");
            self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
            return Err(msg);
        }
        if entry.action != "email:send" {
            let msg = format!(
                "Tier 4 denied: token '{tok_str}' is for '{}', not 'email:send'",
                entry.action
            );
            self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
            return Err(msg);
        }
        match entry.payload_digest.as_deref() {
            Some(expected) if expected == actual_digest && entry.target == recipient => {
                entry.used = true;
                self.record(
                    ConsentTier::Tier4Constitutional,
                    "email:send",
                    recipient,
                    true,
                    &format!("digest-bound Tier 4 token={tok_str} verified sha256={actual_digest}"),
                );
                Ok(actual_digest)
            }
            expected => {
                let msg = format!(
                    "ApprovalDigestMismatch: email:send token '{tok_str}' expected digest {:?} (recipient='{}'), got '{}' (recipient='{}')",
                    expected, entry.target, actual_digest, recipient
                );
                self.record(ConsentTier::Tier4Constitutional, "email:send", recipient, false, &msg);
                Err(msg)
            }
        }
    }

    /// Digest-bound Tier 4 authorization for `remote_egress` override.
    /// Enforces BOTH:
    /// 1. `UntrustedExternal` prompt-injection branches are ALWAYS denied (`TaintEscalationDenied`),
    /// 2. Exact cryptographic binding `sha256(endpoint || "\0" || outbound_body)` (`ApprovalDigestMismatch`
    ///    on ANY 1-byte endpoint or outbound body tamper after token issuance!).
    pub fn authorize_tier4_remote_egress(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        endpoint: &str,
        outbound_body: &str,
        approval_token: Option<&str>,
    ) -> Result<String, String> {
        if let Err(msg) = check_taint_for_tier(
            branch_taint,
            ConsentTier::Tier4Constitutional,
            branch_id,
            "remote_egress",
            endpoint,
        ) {
            self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
            return Err(msg);
        }

        let Some(tok_str) = approval_token.filter(|s| !s.trim().is_empty()) else {
            let msg = format!(
                "Tier 4 denied: exact-body approval token required for remote_egress to '{endpoint}'"
            );
            self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
            return Err(msg);
        };

        let actual_digest = remote_egress_digest(endpoint, outbound_body);
        let Some(entry) = self.approval_tokens.get_mut(tok_str) else {
            let msg = format!("Tier 4 denied: unknown remote_egress approval token '{tok_str}'");
            self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
            return Err(msg);
        };
        if entry.used {
            let msg = format!("Tier 4 denied: approval token '{tok_str}' was already consumed");
            self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
            return Err(msg);
        }
        if entry.action != "remote_egress" {
            let msg = format!(
                "Tier 4 denied: token '{tok_str}' is for '{}', not 'remote_egress'",
                entry.action
            );
            self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
            return Err(msg);
        }
        match entry.payload_digest.as_deref() {
            Some(expected) if expected == actual_digest && entry.target == endpoint => {
                entry.used = true;
                self.record(
                    ConsentTier::Tier4Constitutional,
                    "remote_egress",
                    endpoint,
                    true,
                    &format!("exact-body Tier 4 remote_egress token={tok_str} verified sha256={actual_digest}"),
                );
                Ok(actual_digest)
            }
            expected => {
                let msg = format!(
                    "ApprovalDigestMismatch: remote_egress token '{tok_str}' expected digest {:?} (endpoint='{}'), got '{}' (endpoint='{}')",
                    expected, entry.target, actual_digest, endpoint
                );
                self.record(ConsentTier::Tier4Constitutional, "remote_egress", endpoint, false, &msg);
                Err(msg)
            }
        }
    }
}

impl Default for ConsentEnforcer {
    fn default() -> Self {
        Self::new()
    }
}

fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consent_ladder_enforces_tier3_limits_kill_switch_and_tier4_isolation() {
        let mut c = ConsentEnforcer::new();

        // Tier 1 & Tier 2
        c.authorize_tier1("inspect_tree", "app/fieldsmith").unwrap();
        c.authorize_tier2("fork_branch", "app/fieldsmith", 16 * 1024 * 1024, 1000).unwrap();
        assert!(c.authorize_tier2("fork_branch", "app/fieldsmith", 512 * 1024 * 1024, 1000).is_err());

        // Tier 3 rate limit
        c.grant_standing_policy("pol-hertz", "call_bridge", "fieldsmith-mcp", 2, 300);
        c.authorize_tier3("call_bridge", "fieldsmith-mcp", Some("pol-hertz")).unwrap();
        c.authorize_tier3("call_bridge", "fieldsmith-mcp", Some("pol-hertz")).unwrap();
        let err_rate = c.authorize_tier3("call_bridge", "fieldsmith-mcp", Some("pol-hertz")).unwrap_err();
        assert!(err_rate.contains("rate limit exhausted"));

        // Tier 3 kill-switch
        c.grant_standing_policy("pol-compact", "compact_ledger", "app/fieldsmith", 10, 300);
        c.kill_standing_policy("pol-compact").unwrap();
        let err_kill = c.authorize_tier3("compact_ledger", "app/fieldsmith", Some("pol-compact")).unwrap_err();
        assert!(err_kill.contains("kill-switch"));

        // Tier 4 negative test: wildcard Tier 3 policy MUST NOT satisfy Tier 4!
        c.grant_standing_policy("pol-wildcard", "*", "*", 999, 3600);
        let err_t4_none = c.authorize_tier4("promote_head", "app/fieldsmith", None).unwrap_err();
        assert!(err_t4_none.contains("Tier 4 denied"));
        let err_t4_pol = c
            .authorize_tier4("promote_head", "app/fieldsmith", Some("pol-wildcard"))
            .unwrap_err();
        assert!(err_t4_pol.contains("Tier 4 denied"));

        // Tier 4 positive test: single-use explicit token succeeds once, replay fails
        let tok = c.issue_tier4_approval("promote_head", "app/fieldsmith");
        c.authorize_tier4("promote_head", "app/fieldsmith", Some(&tok)).unwrap();
        let err_replay = c.authorize_tier4("promote_head", "app/fieldsmith", Some(&tok)).unwrap_err();
        assert!(err_replay.contains("already consumed"));
    }
}
