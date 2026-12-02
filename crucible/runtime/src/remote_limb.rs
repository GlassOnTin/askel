//! `RemoteApiLimb` & Local Privacy Egress Guard (`VISION.md` / V19 Deliverable 2).
//!
//! Enables zero-GPU laptops and cloud deployments to back `crucible-runtime` with any
//! OpenAI- or Anthropic-compatible upstream API (`--upstream-url`) while enforcing a structural
//! local-first privacy boundary:
//! - Branches carrying `PrivateFinancial` or `UntrustedExternal` tags are HARD-BLOCKED from
//!   remote egress (`PrivateDataEgressBlocked`) with `0` bytes transmitted unless an explicit
//!   Tier 4 `remote_egress` approval token is presented.
//! - For disposable micro-app synthesis on local bank CSVs, `extract_csv_headers_only` strips all
//!   row values and dollar figures so ONLY sanitized column names + user intent ever leave localhost,
//!   while real statement rows stay strictly on-device inside the `W^X` `WASIp2` sandbox.

use std::env;
use std::process::Command;

use serde_json::{json, Value};

use crate::bridge::{check_origin_allowed, http_request, normalize_url_host};
use crate::consent::ConsentEnforcer;
use crate::taint::{has_egress_restricted_taint, TaintTag};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamFormat {
    OpenAi,
    Anthropic,
}

impl UpstreamFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai" => Ok(UpstreamFormat::OpenAi),
            "anthropic" => Ok(UpstreamFormat::Anthropic),
            other => Err(format!(
                "invalid --upstream-format '{other}' (expected 'openai' or 'anthropic')"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            UpstreamFormat::OpenAi => "openai",
            UpstreamFormat::Anthropic => "anthropic",
        }
    }
}

#[derive(Debug, Clone)]
pub struct UpstreamConfig {
    pub url: String,
    pub format: UpstreamFormat,
    pub model: String,
    pub api_key_env: Option<String>,
    /// Enforce the remote egress privacy guard even when targeting a loopback test server.
    pub treat_as_remote: bool,
}

impl UpstreamConfig {
    pub fn new(
        url: impl Into<String>,
        format: UpstreamFormat,
        model: impl Into<String>,
        api_key_env: Option<String>,
    ) -> Self {
        let url = url.into();
        let treat_as_remote = !is_loopback_url(&url);
        Self {
            url,
            format,
            model: model.into(),
            api_key_env,
            treat_as_remote,
        }
    }
}

pub fn is_loopback_url(url: &str) -> bool {
    match normalize_url_host(url) {
        Ok(h) => h == "127.0.0.1" || h == "localhost" || h == "::1",
        Err(_) => false,
    }
}

/// Extract ONLY sanitized column header names from a local CSV statement (line 1 only; zero row
/// values, zero dates, zero dollar figures). Rejects headers that look like numeric/currency rows.
pub fn extract_csv_headers_only(csv_text: &str) -> Result<Vec<String>, String> {
    let first_line = csv_text
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| "empty CSV input".to_string())?;
    let mut headers = Vec::new();
    for raw in first_line.split(',') {
        let col = raw.trim().trim_matches('"').trim();
        if col.is_empty() {
            continue;
        }
        // Reject raw financial amounts or dates masquerading as headers
        let has_currency = col.contains('$') || col.contains('€') || col.contains('£');
        let all_numeric = col
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | '/'));
        if has_currency || all_numeric {
            return Err(format!(
                "PrivateDataEgressBlocked: CSV first line looks like transaction data ('{col}'), not column headers"
            ));
        }
        let clean: String = col
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-' || *c == ' ')
            .take(32)
            .collect();
        if !clean.is_empty() {
            headers.push(clean);
        }
    }
    if headers.is_empty() {
        return Err("no valid CSV column headers found".into());
    }
    Ok(headers)
}

#[derive(Debug, Clone)]
pub struct RemoteCompletion {
    pub text: String,
    pub bytes_sent: usize,
    pub format: UpstreamFormat,
    pub model: String,
}

pub struct RemoteApiLimb {
    pub cfg: UpstreamConfig,
    pub total_bytes_sent: usize,
    pub total_blocked: usize,
}

impl RemoteApiLimb {
    pub fn new(cfg: UpstreamConfig) -> Result<Self, String> {
        let _ = check_origin_allowed(&cfg.url)?;
        Ok(Self {
            cfg,
            total_bytes_sent: 0,
            total_blocked: 0,
        })
    }

    fn resolve_api_key(&self) -> String {
        if let Some(ref var) = self.cfg.api_key_env {
            env::var(var).unwrap_or_default()
        } else {
            String::new()
        }
    }

    /// Enforce the Local Privacy Egress Guard BEFORE opening any socket or transmitting any byte!
    pub fn check_egress_guard(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        consent: &mut ConsentEnforcer,
        tier4_egress_token: Option<&str>,
    ) -> Result<(), String> {
        let _ = check_origin_allowed(&self.cfg.url)?;
        if !self.cfg.treat_as_remote && !has_egress_restricted_taint(branch_taint) {
            return Ok(());
        }
        if has_egress_restricted_taint(branch_taint) && self.cfg.treat_as_remote {
            if let Some(tok) = tier4_egress_token {
                // Only an explicit single-use Tier 4 `remote_egress` approval token bound to the
                // target URL can authorize egress (and NEVER a tainted prompt-injection branch).
                if let Err(e) = consent.authorize_tier4_with_taint(
                    branch_taint,
                    branch_id,
                    "remote_egress",
                    &self.cfg.url,
                    Some(tok),
                ) {
                    self.total_blocked += 1;
                    return Err(format!("PrivateDataEgressBlocked: {e}"));
                }
                return Ok(());
            }
            let labels: Vec<String> = branch_taint
                .iter()
                .map(|t| format!("{}({}:{})", t.label.as_str(), t.source, t.entry_id))
                .collect();
            self.total_blocked += 1;
            return Err(format!(
                "PrivateDataEgressBlocked: branch '{branch_id}' carries restricted provenance [{}] and cannot transmit to remote upstream '{}' (0 bytes sent; use schema-only synthesis instead)",
                labels.join(", "),
                self.cfg.url
            ));
        }
        Ok(())
    }

    /// Send a privacy-checked completion request to the configured OpenAI- or Anthropic-compatible
    /// upstream API. Returns `PrivateDataEgressBlocked` (`0` bytes sent) if the branch is tainted.
    pub fn complete(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        consent: &mut ConsentEnforcer,
        tier4_egress_token: Option<&str>,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: usize,
    ) -> Result<RemoteCompletion, String> {
        self.check_egress_guard(branch_taint, branch_id, consent, tier4_egress_token)?;

        let api_key = self.resolve_api_key();
        let base = self.cfg.url.trim_end_matches('/');
        let (endpoint, payload_str, auth_hdrs): (String, String, Vec<(String, String)>) =
            match self.cfg.format {
                UpstreamFormat::OpenAi => {
                    let ep = if base.ends_with("/chat/completions") {
                        base.to_string()
                    } else if base.ends_with("/v1") {
                        format!("{base}/chat/completions")
                    } else {
                        format!("{base}/v1/chat/completions")
                    };
                    let body = json!({
                        "model": self.cfg.model,
                        "max_tokens": max_tokens,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ]
                    })
                    .to_string();
                    let mut h = vec![("Content-Type".into(), "application/json".into())];
                    if !api_key.is_empty() {
                        h.push(("Authorization".into(), format!("Bearer {api_key}")));
                    }
                    (ep, body, h)
                }
                UpstreamFormat::Anthropic => {
                    let ep = if base.ends_with("/messages") {
                        base.to_string()
                    } else if base.ends_with("/v1") {
                        format!("{base}/messages")
                    } else {
                        format!("{base}/v1/messages")
                    };
                    let body = json!({
                        "model": self.cfg.model,
                        "max_tokens": max_tokens,
                        "system": system_prompt,
                        "messages": [
                            {"role": "user", "content": user_prompt}
                        ]
                    })
                    .to_string();
                    let mut h = vec![
                        ("Content-Type".into(), "application/json".into()),
                        ("anthropic-version".into(), "2023-06-01".into()),
                    ];
                    if !api_key.is_empty() {
                        h.push(("x-api-key".into(), api_key));
                    }
                    (ep, body, h)
                }
            };

        let bytes_sent = payload_str.len();
        let resp_body = if endpoint.starts_with("http://") {
            let hdr_refs: Vec<(&str, &str)> = auth_hdrs
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let resp = http_request("POST", &endpoint, &hdr_refs, Some(&payload_str), 60)?;
            if resp.status < 200 || resp.status >= 300 {
                return Err(format!("upstream HTTP {}: {}", resp.status, resp.body));
            }
            resp.body
        } else if endpoint.starts_with("https://") {
            // Keep `crucible-runtime` dynamically linked to libgcc_s/libm/libc ONLY (zero libssl)
            let mut cmd = Command::new("curl");
            cmd.args(["-sS", "--fail-with-body", "--max-time", "60", "-X", "POST"]);
            for (k, v) in &auth_hdrs {
                cmd.arg("-H").arg(format!("{k}: {v}"));
            }
            cmd.arg("-d").arg(&payload_str).arg(&endpoint);
            let out = cmd
                .output()
                .map_err(|e| format!("HTTPS upstream request failed: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "HTTPS upstream error ({}): {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            String::from_utf8_lossy(&out.stdout).to_string()
        } else {
            return Err(format!("unsupported upstream URL scheme: '{endpoint}'"));
        };

        self.total_bytes_sent += bytes_sent;
        let parsed: Value = serde_json::from_str(&resp_body)
            .map_err(|e| format!("invalid upstream JSON response: {e}"))?;

        let text = match self.cfg.format {
            UpstreamFormat::OpenAi => parsed["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            UpstreamFormat::Anthropic => parsed["content"]
                .as_array()
                .and_then(|arr| {
                    arr.iter()
                        .find(|b| b["type"].as_str() == Some("text"))
                        .and_then(|b| b["text"].as_str())
                })
                .unwrap_or("")
                .to_string(),
        };

        Ok(RemoteCompletion {
            text,
            bytes_sent,
            format: self.cfg.format,
            model: self.cfg.model.clone(),
        })
    }

    /// Safe schema-only micro-app synthesis: strips ALL transaction rows and dollar figures from
    /// `local_csv_sample`, forwarding ONLY the column header names + plain-language `intent`.
    pub fn synthesize_from_csv_schema_only(
        &mut self,
        local_csv_sample: &str,
        intent: &str,
        consent: &mut ConsentEnforcer,
    ) -> Result<(Vec<String>, RemoteCompletion), String> {
        let headers = extract_csv_headers_only(local_csv_sample)?;
        let user_prompt = format!(
            "User intent: {intent}\nLocal CSV column headers ONLY (no private row values): {:?}\n\
             Return a concise single-file zero-network HTML micro-app description.",
            headers
        );
        // Clean empty taint slice because ONLY sanitized schema headers leave localhost!
        let comp = self.complete(
            &[],
            "schema-only-synthesis",
            consent,
            None,
            "You synthesize private zero-network single-file HTML micro-apps that run on-device.",
            &user_prompt,
            256,
        )?;
        Ok((headers, comp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_egress_guard_blocks_private_financial_and_untrusted_with_zero_bytes_sent() {
        let mut cfg = UpstreamConfig::new(
            "http://127.0.0.1:19999",
            UpstreamFormat::OpenAi,
            "gpt-4o-mini",
            None,
        );
        cfg.treat_as_remote = true;
        let mut limb = RemoteApiLimb::new(cfg).unwrap();
        let mut consent = ConsentEnforcer::new();

        let fin_tags = vec![TaintTag::private_financial("local_csv", "statement.csv")];
        let err_fin = limb
            .complete(
                &fin_tags,
                "branch-fin",
                &mut consent,
                None,
                "sys",
                "2026-11-01,Salary,8500.00",
                64,
            )
            .unwrap_err();
        assert!(err_fin.contains("PrivateDataEgressBlocked"), "got: {err_fin}");
        assert_eq!(limb.total_bytes_sent, 0);

        let mail_tags = vec![TaintTag::untrusted("maildir:inbox", "msg-1")];
        let err_mail = limb
            .complete(&mail_tags, "branch-mail", &mut consent, None, "sys", "email body", 64)
            .unwrap_err();
        assert!(err_mail.contains("PrivateDataEgressBlocked"), "got: {err_mail}");
        assert_eq!(limb.total_bytes_sent, 0);
        assert_eq!(limb.total_blocked, 2);
    }

    #[test]
    fn extract_csv_headers_only_strips_all_row_values() {
        let csv = "date,description,category,amount\n2026-11-01,Secret Salary,income,99999.99\n";
        let hdrs = extract_csv_headers_only(csv).unwrap();
        assert_eq!(hdrs, vec!["date", "description", "category", "amount"]);
        assert!(!format!("{hdrs:?}").contains("99999"));
        assert!(!format!("{hdrs:?}").contains("Secret"));
    }
}
