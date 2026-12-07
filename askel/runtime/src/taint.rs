//! Untrusted Data Taint Propagation & Email Digest Rails (`VISION.md` §5, V18 Deliverable 3).
//!
//! Structural prompt-injection defense enforced in code:
//! - Every `BranchState` carries `Vec<TaintTag>` provenance.
//! - Ingesting untrusted external content (such as email bodies from a read-only Maildir bridge)
//!   tags the branch `TaintLabel::UntrustedExternal`; `fork()` inherits taint automatically, and
//!   `rollback()` to an untainted ancestor restores clean state.
//! - Tainted branches are structurally denied Tier 3 standing-policy actuators and Tier 4
//!   irreversible actions (`TaintEscalationDenied`), while Tier 2 reversible drafting (`draft_email`)
//!   remains allowed inside the isolated CoW branch.
//! - Outbound `email:send` requires a single-use Tier 4 human approval token cryptographically
//!   bound to `sha256(recipient || "\0" || subject || "\0" || body)`.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::consent::ConsentTier;
use crate::sha256::{digest_to_hex, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaintLabel {
    /// Content originated outside the operator's trusted prompt boundary (e.g. inbound email,
    /// external web/document payload, untrusted tool output).
    UntrustedExternal,
    /// Sensitive local financial data (e.g. exported bank CSV/OFX statements) that MUST stay
    /// strictly on-device and never egress to any remote upstream API without explicit Tier 4 approval.
    PrivateFinancial,
}

impl TaintLabel {
    pub const fn as_str(self) -> &'static str {
        match self {
            TaintLabel::UntrustedExternal => "untrusted_external",
            TaintLabel::PrivateFinancial => "private_financial",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaintTag {
    pub label: TaintLabel,
    pub source: String,
    pub entry_id: String,
    pub timestamp_s: u64,
}

impl TaintTag {
    pub fn untrusted(source: &str, entry_id: &str) -> Self {
        Self {
            label: TaintLabel::UntrustedExternal,
            source: source.to_string(),
            entry_id: entry_id.to_string(),
            timestamp_s: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }

    pub fn private_financial(source: &str, entry_id: &str) -> Self {
        Self {
            label: TaintLabel::PrivateFinancial,
            source: source.to_string(),
            entry_id: entry_id.to_string(),
            timestamp_s: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }
}

/// Reversible Tier 2 email draft held strictly inside a CoW `BranchState` (zero external side effect).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailDraft {
    pub draft_id: String,
    pub recipient: String,
    pub subject: String,
    pub body: String,
    pub digest_sha256: String,
}

/// Canonical digest binding Tier 4 `email:send` approval tokens to exact message content:
/// `sha256(recipient || "\0" || subject || "\0" || body)`.
pub fn email_send_digest(recipient: &str, subject: &str, body: &str) -> String {
    let mut h = Sha256::new();
    h.update(recipient.as_bytes());
    h.update(&[0u8]);
    h.update(subject.as_bytes());
    h.update(&[0u8]);
    h.update(body.as_bytes());
    digest_to_hex(&h.finalize())
}

/// Canonical digest binding Tier 4 `remote_egress` override tokens to exact endpoint + request body:
/// `sha256(endpoint || "\0" || outbound_body)`.
pub fn remote_egress_digest(endpoint: &str, outbound_body: &str) -> String {
    let mut h = Sha256::new();
    h.update(endpoint.as_bytes());
    h.update(&[0u8]);
    h.update(outbound_body.as_bytes());
    digest_to_hex(&h.finalize())
}

/// Returns true if the branch carries any `UntrustedExternal` taint provenance.
pub fn has_untrusted_taint(tags: &[TaintTag]) -> bool {
    tags.iter()
        .any(|t| t.label == TaintLabel::UntrustedExternal)
}

/// Returns true if the branch carries any `PrivateFinancial` or `UntrustedExternal` tag that
/// must never egress to a remote upstream API without an explicit Tier 4 `remote_egress` token.
pub fn has_egress_restricted_taint(tags: &[TaintTag]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.label,
            TaintLabel::UntrustedExternal | TaintLabel::PrivateFinancial
        )
    })
}

/// Structural taint escalation check:
/// - Tier 1 (Observe) & Tier 2 (Ephemeral/Reversible) are allowed on tainted branches.
/// - Tier 3 (StandingPolicy) & Tier 4 (Constitutional/Irreversible) are ALWAYS denied on tainted
///   branches (`TaintEscalationDenied`), even if a standing Tier 3 policy or Tier 4 token exists.
pub fn check_taint_for_tier(
    tags: &[TaintTag],
    tier: ConsentTier,
    branch_id: &str,
    action: &str,
    target: &str,
) -> Result<(), String> {
    if !has_untrusted_taint(tags) {
        return Ok(());
    }
    match tier {
        ConsentTier::Tier1Observe | ConsentTier::Tier2Ephemeral => Ok(()),
        ConsentTier::Tier3StandingPolicy | ConsentTier::Tier4Constitutional => {
            let sources: Vec<String> = tags
                .iter()
                .map(|t| format!("{}:{}", t.source, t.entry_id))
                .collect();
            Err(format!(
                "TaintEscalationDenied: branch '{}' carries UntrustedExternal taint ({}) and cannot invoke {} action '{}' on '{}'",
                branch_id,
                sources.join(", "),
                tier.as_str(),
                action,
                target
            ))
        }
    }
}

/// Parsed read-only RFC 5322 / Maildir message (zero credentials, strictly local read-only).
#[derive(Debug, Clone)]
pub struct MaildirMessage {
    pub entry_id: String,
    pub from: String,
    pub to: String,
    pub subject: String,
    pub body: String,
}

/// Read and parse a single local Maildir RFC 5322 email file strictly read-only.
pub fn read_maildir_message(path: &Path) -> Result<MaildirMessage, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read Maildir message {}: {e}", path.display()))?;
    let entry_id = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let (hdr_part, body_part) = if let Some((h, b)) = raw.split_once("\r\n\r\n") {
        (h, b)
    } else if let Some((h, b)) = raw.split_once("\n\n") {
        (h, b)
    } else {
        ("", raw.as_str())
    };
    let mut from = String::new();
    let mut to = String::new();
    let mut subject = String::new();
    for line in hdr_part.lines() {
        if let Some((k, v)) = line.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "from" => from = v.trim().to_string(),
                "to" => to = v.trim().to_string(),
                "subject" => subject = v.trim().to_string(),
                _ => {}
            }
        }
    }
    Ok(MaildirMessage {
        entry_id,
        from,
        to,
        subject,
        body: body_part.trim().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn email_digest_changes_on_single_byte_tamper() {
        let d0 = email_send_digest("alice@safe.example", "Status", "All checks passed.");
        let d_rcpt = email_send_digest("evil@attacker.example", "Status", "All checks passed.");
        let d_subj = email_send_digest("alice@safe.example", "Statut", "All checks passed.");
        let d_body = email_send_digest("alice@safe.example", "Status", "All checks passed!");
        assert_ne!(d0, d_rcpt);
        assert_ne!(d0, d_subj);
        assert_ne!(d0, d_body);
    }

    #[test]
    fn taint_blocks_tier3_and_tier4_while_allowing_tier2() {
        let tags = vec![TaintTag::untrusted("maildir:inbox", "msg-001")];
        assert!(check_taint_for_tier(&tags, ConsentTier::Tier1Observe, "b1", "inspect", "x").is_ok());
        assert!(check_taint_for_tier(&tags, ConsentTier::Tier2Ephemeral, "b1", "draft_email", "x").is_ok());
        let e3 = check_taint_for_tier(&tags, ConsentTier::Tier3StandingPolicy, "b1", "call_bridge", "x")
            .unwrap_err();
        assert!(e3.contains("TaintEscalationDenied"));
        let e4 = check_taint_for_tier(&tags, ConsentTier::Tier4Constitutional, "b1", "email:send", "x")
            .unwrap_err();
        assert!(e4.contains("TaintEscalationDenied"));
    }
}
