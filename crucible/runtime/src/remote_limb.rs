//! `RemoteApiLimb` & Local Privacy Egress Guard (`VISION.md` / V20 Hardened).
//!
//! Pure-Rust HTTP client for local or LAN OpenAI- or Anthropic-compatible upstream servers
//! (`ollama`, `llama-server`, `crucible-serve`, or a user's own local TLS reverse proxy) with
//! zero `/usr/bin/curl` shell-out and zero OpenSSL runtime dependency (`ldd`: `libgcc_s`/`libm`/`libc` ONLY):
//! - Rejects `https://` URLs cleanly (`UnsupportedScheme`) rather than spawning external binaries.
//! - Branches carrying `PrivateFinancial` or `UntrustedExternal` tags are HARD-BLOCKED from
//!   remote egress (`PrivateDataEgressBlocked`) with `0` bytes transmitted unless an explicit
//!   single-use Tier 4 `remote_egress` approval token bound to **`sha256(endpoint || "\0" || outbound_body)`**
//!   is supplied (and `UntrustedExternal` prompt-injection branches can NEVER be overridden).
//! - For disposable micro-app synthesis on local CSVs, `extract_csv_headers_only` strips all
//!   row values and dollar figures so ONLY sanitized column names + user intent ever cross the wire.

use std::env;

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
        if cfg.url.starts_with("https://") {
            return Err(format!(
                "UnsupportedScheme: '{}' uses https://, which pure-Rust crucible-runtime does not speak natively (0 libssl, 0 curl shell-out); use an http:// loopback/WireGuard endpoint or a local TLS reverse proxy",
                cfg.url
            ));
        }
        if !cfg.url.starts_with("http://") {
            return Err(format!(
                "UnsupportedScheme: upstream URL '{}' must start with http://",
                cfg.url
            ));
        }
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

    /// Construct the exact outbound `(endpoint, json_body, headers)` BEFORE egress authorization
    /// so Tier 4 tokens bind cryptographically to `sha256(endpoint || "\0" || outbound_body)`.
    pub fn build_request_payload(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: usize,
    ) -> (String, String, Vec<(String, String)>) {
        let api_key = self.resolve_api_key();
        let base = self.cfg.url.trim_end_matches('/');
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
        }
    }

    /// Enforce the Local Privacy Egress Guard bound to exact `(endpoint, outbound_body)` BEFORE
    /// opening any socket or transmitting any byte!
    pub fn check_egress_guard(
        &mut self,
        branch_taint: &[TaintTag],
        branch_id: &str,
        endpoint: &str,
        outbound_body: &str,
        consent: &mut ConsentEnforcer,
        tier4_egress_token: Option<&str>,
    ) -> Result<(), String> {
        let _ = check_origin_allowed(endpoint)?;
        if !self.cfg.treat_as_remote && !has_egress_restricted_taint(branch_taint) {
            return Ok(());
        }
        if has_egress_restricted_taint(branch_taint) && self.cfg.treat_as_remote {
            if let Some(tok) = tier4_egress_token {
                // Require exact-body `sha256(endpoint || "\0" || outbound_body)` Tier 4 approval!
                if let Err(e) = consent.authorize_tier4_remote_egress(
                    branch_taint,
                    branch_id,
                    endpoint,
                    outbound_body,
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
                "PrivateDataEgressBlocked: branch '{branch_id}' carries restricted provenance [{}] and cannot transmit to remote upstream '{}' (0 bytes sent; use schema-only synthesis or an exact-body Tier 4 remote_egress token)",
                labels.join(", "),
                endpoint
            ));
        }
        Ok(())
    }

    /// Send a privacy-checked pure-HTTP completion request to the configured OpenAI- or
    /// Anthropic-compatible upstream server.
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
        let (endpoint, payload_str, auth_hdrs) =
            self.build_request_payload(system_prompt, user_prompt, max_tokens);

        if endpoint.starts_with("https://") {
            return Err(format!(
                "UnsupportedScheme: '{}' uses https:// (0 libssl, 0 curl shell-out); use an http:// loopback/WireGuard endpoint or local TLS reverse proxy",
                endpoint
            ));
        }
        if !endpoint.starts_with("http://") {
            return Err(format!("UnsupportedScheme: '{endpoint}' must start with http://"));
        }

        // Enforce exact-body egress guard BEFORE any socket connect or byte transmission!
        self.check_egress_guard(
            branch_taint,
            branch_id,
            &endpoint,
            &payload_str,
            consent,
            tier4_egress_token,
        )?;

        let bytes_sent = payload_str.len();
        let hdr_refs: Vec<(&str, &str)> = auth_hdrs
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let resp = http_request("POST", &endpoint, &hdr_refs, Some(&payload_str), 60)?;
        if resp.status < 200 || resp.status >= 300 {
            return Err(format!("upstream HTTP {}: {}", resp.status, resp.body));
        }

        self.total_bytes_sent += bytes_sent;
        let parsed: Value = serde_json::from_str(&resp.body)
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
    fn https_scheme_is_rejected_cleanly_without_curl_shellout() {
        let cfg = UpstreamConfig::new(
            "https://api.openai.com",
            UpstreamFormat::OpenAi,
            "gpt-4o-mini",
            None,
        );
        let err = RemoteApiLimb::new(cfg).err().expect("https must be rejected");
        assert!(err.contains("UnsupportedScheme"), "got: {err}");
        assert!(err.contains("TLS reverse proxy"), "got: {err}");
    }

    #[test]
    fn privacy_egress_guard_blocks_and_binds_tier4_token_to_exact_body() {
        let mut cfg = UpstreamConfig::new(
            "http://127.0.0.1:19999",
            UpstreamFormat::OpenAi,
            "local-model",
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

        // Issue exact-body Tier 4 token, then mutate 1 byte of the user prompt -> MUST reject with ApprovalDigestMismatch!
        let (ep, exact_body, _) = limb.build_request_payload("sys", "Approved summary: 42", 64);
        let (tok, _digest) = consent.issue_tier4_remote_egress_approval(&ep, &exact_body);
        let err_tamper = limb
            .complete(
                &fin_tags,
                "branch-fin",
                &mut consent,
                Some(&tok),
                "sys",
                "Approved summary: 43", // 1-byte tamper!
                64,
            )
            .unwrap_err();
        assert!(
            err_tamper.contains("ApprovalDigestMismatch"),
            "expected ApprovalDigestMismatch on 1-byte body tamper, got: {err_tamper}"
        );
        assert_eq!(limb.total_bytes_sent, 0);

        let mail_tags = vec![TaintTag::untrusted("maildir:inbox", "msg-1")];
        let err_mail = limb
            .complete(&mail_tags, "branch-mail", &mut consent, None, "sys", "email body", 64)
            .unwrap_err();
        assert!(err_mail.contains("PrivateDataEgressBlocked"), "got: {err_mail}");
        assert_eq!(limb.total_bytes_sent, 0);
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
