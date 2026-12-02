//! Read-only `W^X` `WASIp2` financial statement parser (`artifacts/statement-parse.wasm`).
//!
//! Zero network imports, zero filesystem imports: reads synthetic or exported CSV/OFX bank
//! statement text strictly from `stdin` and writes exact integer-cent JSON totals to `stdout`.

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::process;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fail(msg: &str) -> ! {
    println!("{{\"error\":{}}}", json_escape(msg));
    process::exit(1);
}

/// Parse a signed decimal dollar string (e.g. `"-123.45"`, `"2500"`, `"+42.5"`, `"$1,234.56"`)
/// into exact integer cents with zero floating-point rounding.
fn parse_cents(raw: &str) -> Result<i64, String> {
    let s = raw.trim().replace(',', "");
    let s = s.strip_prefix('$').unwrap_or(&s).trim();
    if s.is_empty() {
        return Err("empty amount".into());
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest.trim())
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest.trim())
    } else {
        (false, s)
    };
    let body = body.strip_prefix('$').unwrap_or(body).trim();
    if body.is_empty() {
        return Err(format!("invalid amount '{raw}'"));
    }

    let (whole_s, frac_s) = match body.split_once('.') {
        Some((w, f)) => {
            if f.contains('.') {
                return Err(format!("multiple decimals in amount '{raw}'"));
            }
            (w, f)
        }
        None => (body, ""),
    };
    if whole_s.is_empty() && frac_s.is_empty() {
        return Err(format!("invalid amount '{raw}'"));
    }
    if !whole_s.bytes().all(|b| b.is_ascii_digit()) || !frac_s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("non-numeric amount '{raw}'"));
    }
    if frac_s.len() > 2 {
        return Err(format!("sub-cent precision not supported in '{raw}'"));
    }

    let whole: i64 = if whole_s.is_empty() {
        0
    } else {
        whole_s
            .parse::<i64>()
            .map_err(|_| format!("amount overflow '{raw}'"))?
    };
    let frac: i64 = match frac_s.len() {
        0 => 0,
        1 => frac_s.parse::<i64>().unwrap() * 10,
        2 => frac_s.parse::<i64>().unwrap(),
        _ => unreachable!(),
    };
    let total = whole
        .checked_mul(100)
        .and_then(|v| v.checked_add(frac))
        .ok_or_else(|| format!("amount overflow '{raw}'"))?;
    Ok(if neg { -total } else { total })
}

fn split_csv_row(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else {
            match c {
                '"' => {
                    if !cur.is_empty() {
                        return Err(format!("unexpected quote inside unquoted field: '{line}'"));
                    }
                    in_quotes = true;
                }
                ',' => {
                    fields.push(cur.trim().to_string());
                    cur.clear();
                }
                _ => cur.push(c),
            }
        }
    }
    if in_quotes {
        return Err(format!("unterminated quoted CSV field in row: '{line}'"));
    }
    fields.push(cur.trim().to_string());
    Ok(fields)
}

#[derive(Default)]
struct Summary {
    tx_count: usize,
    total_inflow_cents: i64,
    total_outflow_cents: i64,
    by_category: BTreeMap<String, i64>,
}

impl Summary {
    fn add(&mut self, category: &str, cents: i64) {
        self.tx_count += 1;
        if cents >= 0 {
            self.total_inflow_cents += cents;
        } else {
            self.total_outflow_cents += -cents;
        }
        let cat = if category.trim().is_empty() {
            "uncategorized"
        } else {
            category.trim()
        };
        *self.by_category.entry(cat.to_string()).or_insert(0) += cents;
    }

    fn emit_json(&self, fmt: &str) {
        let net = self.total_inflow_cents - self.total_outflow_cents;
        let mut cats = String::new();
        for (i, (k, v)) in self.by_category.iter().enumerate() {
            if i > 0 {
                cats.push(',');
            }
            cats.push_str(&format!("{}:{}", json_escape(k), v));
        }
        println!(
            "{{\"format\":{},\"tx_count\":{},\"total_inflow_cents\":{},\"total_outflow_cents\":{},\"net_cents\":{},\"by_category\":{{{}}}}}",
            json_escape(fmt),
            self.tx_count,
            self.total_inflow_cents,
            self.total_outflow_cents,
            net,
            cats
        );
    }
}

fn parse_csv(input: &str) -> Result<Summary, String> {
    let mut lines = input.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or_else(|| "empty CSV statement".to_string())?;
    let header = split_csv_row(header_line)?;
    if header.len() < 3 {
        return Err(format!(
            "malformed CSV header: expected at least 3 columns (date,description,amount[,category]), got {}",
            header.len()
        ));
    }

    let mut amount_idx: Option<usize> = None;
    let mut category_idx: Option<usize> = None;
    for (i, col) in header.iter().enumerate() {
        let lc = col.to_ascii_lowercase();
        if lc == "amount" || lc == "amount_usd" || lc == "amount_aud" {
            amount_idx = Some(i);
        } else if lc == "category" || lc == "cat" {
            category_idx = Some(i);
        }
    }
    let amt_i = amount_idx.ok_or_else(|| {
        format!("malformed CSV header: missing 'amount' column in {:?}", header)
    })?;
    let expected_cols = header.len();

    let mut sum = Summary::default();
    for (row_num, line) in lines.enumerate() {
        let cols = split_csv_row(line)?;
        if cols.len() != expected_cols {
            return Err(format!(
                "malformed CSV row {}: expected {} columns, got {}",
                row_num + 2,
                expected_cols,
                cols.len()
            ));
        }
        let cents = parse_cents(&cols[amt_i]).map_err(|e| format!("row {}: {e}", row_num + 2))?;
        let cat = category_idx
            .and_then(|ci| cols.get(ci))
            .map(String::as_str)
            .unwrap_or("uncategorized");
        sum.add(cat, cents);
    }
    if sum.tx_count == 0 {
        return Err("CSV statement contains header only and 0 transactions".into());
    }
    Ok(sum)
}

fn extract_ofx_tag(block: &str, tag: &str) -> Option<String> {
    let needle = format!("<{tag}>");
    let upper = block.to_ascii_uppercase();
    let start = upper.find(&needle)? + needle.len();
    let rest = &block[start..];
    let end = rest.find('<').or_else(|| rest.find('\n')).unwrap_or(rest.len());
    let val = rest[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn parse_ofx(input: &str) -> Result<Summary, String> {
    let upper = input.to_ascii_uppercase();
    let mut sum = Summary::default();
    let mut pos = 0usize;
    while let Some(rel_start) = upper[pos..].find("<STMTTRN>") {
        let blk_start = pos + rel_start + "<STMTTRN>".len();
        let blk_end = upper[blk_start..]
            .find("</STMTTRN>")
            .map(|r| blk_start + r)
            .ok_or_else(|| "malformed OFX: unterminated <STMTTRN> block".to_string())?;
        let block = &input[blk_start..blk_end];
        let raw_amt = extract_ofx_tag(block, "TRNAMT")
            .ok_or_else(|| "malformed OFX: <STMTTRN> missing <TRNAMT>".to_string())?;
        let cents = parse_cents(&raw_amt)?;
        let cat = extract_ofx_tag(block, "MEMO")
            .or_else(|| extract_ofx_tag(block, "TRNTYPE"))
            .unwrap_or_else(|| "uncategorized".into());
        sum.add(&cat, cents);
        pos = blk_end + "</STMTTRN>".len();
    }
    if sum.tx_count == 0 {
        return Err("OFX statement contains 0 <STMTTRN> entries".into());
    }
    Ok(sum)
}

fn main() {
    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        fail(&format!("failed to read stdin: {e}"));
    }
    let trimmed = input.trim();
    if trimmed.is_empty() {
        fail("empty statement input");
    }
    let is_ofx = trimmed.contains("<OFX>") || trimmed.contains("<STMTTRN>") || trimmed.contains("OFXHEADER:");
    let res = if is_ofx {
        parse_ofx(trimmed).map(|s| ("ofx", s))
    } else {
        parse_csv(trimmed).map(|s| ("csv", s))
    };
    match res {
        Ok((fmt, sum)) => sum.emit_json(fmt),
        Err(msg) => fail(&msg),
    }
}
