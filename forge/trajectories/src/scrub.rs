pub const MAX_TOOL_OUTPUT_BYTES: usize = 8192;

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b'+' | b'=')
}

/// Scrub PEM private keys, bearer tokens, common API key prefixes, and credential assignments.
pub fn scrub_secrets(input: &str) -> (String, usize) {
    let mut text = input.to_string();
    let mut redactions = 0usize;

    // 1. PEM private key blocks
    loop {
        if let Some(start) = text.find("-----BEGIN ") {
            if let Some(hdr_end) = text[start..].find("PRIVATE KEY-----") {
                let search_after = start + hdr_end + "PRIVATE KEY-----".len();
                let end = text[search_after..]
                    .find("-----END ")
                    .and_then(|e| {
                        let tail = &text[search_after + e..];
                        tail.find("PRIVATE KEY-----")
                            .map(|k| search_after + e + k + "PRIVATE KEY-----".len())
                    })
                    .unwrap_or(text.len());
                text.replace_range(start..end, "[REDACTED:PEM_PRIVATE_KEY]");
                redactions += 1;
                continue;
            }
        }
        break;
    }

    // 2. Authorization: Bearer <token> (case-insensitive "bearer ")
    text = redact_after_keyword_ci(&text, "bearer ", "[REDACTED:BEARER_TOKEN]", 12, &mut redactions);

    // 3. Known high-entropy token prefixes
    for (prefix, min_len, tag) in [
        ("sk-", 20usize, "[REDACTED:API_KEY]"),
        ("ghp_", 20, "[REDACTED:GITHUB_TOKEN]"),
        ("gho_", 20, "[REDACTED:GITHUB_TOKEN]"),
        ("github_pat_", 20, "[REDACTED:GITHUB_TOKEN]"),
        ("AKIA", 16, "[REDACTED:AWS_ACCESS_KEY]"),
        ("xoxb-", 20, "[REDACTED:SLACK_TOKEN]"),
        ("xoxp-", 20, "[REDACTED:SLACK_TOKEN]"),
        ("AIza", 24, "[REDACTED:API_KEY]"),
        ("glpat-", 16, "[REDACTED:GITLAB_TOKEN]"),
    ] {
        text = redact_prefix_tokens(&text, prefix, min_len, tag, &mut redactions);
    }

    // 4. Key-value credential assignments (password=..., api_key=..., secret=..., token=...)
    for key in [
        "password=",
        "passwd=",
        "api_key=",
        "apikey=",
        "secret_key=",
        "access_token=",
        "auth_token=",
        "password:",
        "api_key:",
    ] {
        text = redact_kv_ci(&text, key, "[REDACTED:CREDENTIAL]", 6, &mut redactions);
    }

    (text, redactions)
}

fn redact_prefix_tokens(
    input: &str,
    prefix: &str,
    min_len: usize,
    tag: &str,
    count: &mut usize,
) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    let bytes = input.as_bytes();
    while let Some(rel) = input[pos..].find(prefix) {
        let start = pos + rel;
        let preceded_by_ident = start > 0 && bytes[start - 1].is_ascii_alphanumeric();
        let mut end = start + prefix.len();
        while end < bytes.len() && is_token_char(bytes[end]) {
            end += 1;
        }
        if !preceded_by_ident && (end - start) >= min_len {
            out.push_str(&input[pos..start]);
            out.push_str(tag);
            *count += 1;
            pos = end;
        } else {
            out.push_str(&input[pos..start + prefix.len()]);
            pos = start + prefix.len();
        }
    }
    out.push_str(&input[pos..]);
    out
}

fn redact_after_keyword_ci(
    input: &str,
    kw_lower: &str,
    tag: &str,
    min_tok_len: usize,
    count: &mut usize,
) -> String {
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(kw_lower) {
        let start = pos + rel;
        let tok_start = start + kw_lower.len();
        let mut tok_end = tok_start;
        while tok_end < bytes.len() && is_token_char(bytes[tok_end]) {
            tok_end += 1;
        }
        if tok_end - tok_start >= min_tok_len && !input[tok_start..tok_end].starts_with("[REDACTED:")
        {
            out.push_str(&input[pos..tok_start]);
            out.push_str(tag);
            *count += 1;
            pos = tok_end;
        } else {
            out.push_str(&input[pos..tok_start]);
            pos = tok_start;
        }
    }
    out.push_str(&input[pos..]);
    out
}

fn redact_kv_ci(
    input: &str,
    kw_lower: &str,
    tag: &str,
    min_val_len: usize,
    count: &mut usize,
) -> String {
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(kw_lower) {
        let start = pos + rel;
        let mut val_start = start + kw_lower.len();
        while val_start < bytes.len() && (bytes[val_start] == b' ' || bytes[val_start] == b'"' || bytes[val_start] == b'\'') {
            val_start += 1;
        }
        let mut val_end = val_start;
        while val_end < bytes.len()
            && !bytes[val_end].is_ascii_whitespace()
            && !matches!(bytes[val_end], b'"' | b'\'' | b',' | b'}' | b';')
        {
            val_end += 1;
        }
        let slice = &input[val_start..val_end];
        if slice.len() >= min_val_len
            && !slice.starts_with("[REDACTED:")
            && !slice.eq_ignore_ascii_case("true")
            && !slice.eq_ignore_ascii_case("false")
        {
            out.push_str(&input[pos..val_start]);
            out.push_str(tag);
            *count += 1;
            pos = val_end;
        } else {
            out.push_str(&input[pos..start + kw_lower.len()]);
            pos = start + kw_lower.len();
        }
    }
    out.push_str(&input[pos..]);
    out
}

pub fn contains_secret(input: &str) -> bool {
    let (_, count) = scrub_secrets(input);
    count > 0
}

/// Scrub secrets and symbolize/truncate tool output strictly to `<= max_bytes` bytes (UTF-8 safe).
pub fn symbolize_tool_output(raw: &str, max_bytes: usize) -> String {
    let (clean, _) = scrub_secrets(raw);
    if clean.len() <= max_bytes {
        return clean;
    }
    let total = clean.len();
    let marker_budget = 96usize;
    if max_bytes <= marker_budget + 16 {
        let mut cut = max_bytes;
        while cut > 0 && !clean.is_char_boundary(cut) {
            cut -= 1;
        }
        return clean[..cut].to_string();
    }

    let keep_total = max_bytes - marker_budget;
    let mut head_len = (keep_total * 2) / 3;
    while head_len > 0 && !clean.is_char_boundary(head_len) {
        head_len -= 1;
    }
    let mut tail_start = total - (keep_total - head_len);
    while tail_start < total && !clean.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let tail_len = total - tail_start;
    let out = format!(
        "{}\n... [TRUNCATED: kept {}+{} of {} bytes] ...\n{}",
        &clean[..head_len],
        head_len,
        tail_len,
        total,
        &clean[tail_start..]
    );
    debug_assert!(out.len() <= max_bytes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubs_pem_bearer_api_keys_and_passwords() {
        let sample = concat!(
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\n",
            "key=sk-1234567890abcdefghijklmno\n",
            "gh=ghp_abcdefghijklmnopqrstuvwxyz1234\n",
            "aws=AKIAIOSFODNN7EXAMPLE\n",
            "password=supersecretpass\n",
            "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAb3BlbnNzaC1rZXk=\n-----END OPENSSH PRIVATE KEY-----\n"
        );
        let (clean, count) = scrub_secrets(sample);
        assert!(count >= 6);
        assert!(!contains_secret(&clean));
        assert!(clean.contains("[REDACTED:BEARER_TOKEN]"));
        assert!(clean.contains("[REDACTED:API_KEY]"));
        assert!(clean.contains("[REDACTED:GITHUB_TOKEN]"));
        assert!(clean.contains("[REDACTED:AWS_ACCESS_KEY]"));
        assert!(clean.contains("[REDACTED:CREDENTIAL]"));
        assert!(clean.contains("[REDACTED:PEM_PRIVATE_KEY]"));
    }

    #[test]
    fn truncates_over_8kib_tool_output_utf8_safely() {
        let big = "✓ line µs 0123456789\n".repeat(1000);
        assert!(big.len() > MAX_TOOL_OUTPUT_BYTES);
        let sym = symbolize_tool_output(&big, MAX_TOOL_OUTPUT_BYTES);
        assert!(sym.len() <= MAX_TOOL_OUTPUT_BYTES);
        assert!(sym.contains("[TRUNCATED:"));
    }
}
