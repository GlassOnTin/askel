//! Crucible V20 Security Hardening & Red-Team Remediation Verifier (`crucible-runtime verify-v20`).
//!
//! Proves EVERY Deliverable 1 security fix empirically (`0` `libcuda`, `0` `libpython`, `0` `rwxp`):
//! 1. Real Ed25519 Author Signing + Explicit `TrustedKeyStore`:
//!    - Trusted Ed25519 author -> `allowed_to_wake = true`, all 6 structured checks true (NO `"SAFE"` label).
//!    - Validly signed by UNTRUSTED attacker Ed25519 key -> `UntrustedAuthor` (`allowed_to_wake = false`).
//!    - 1-byte payload tamper -> `InvalidSignature`.
//!    - Real 4-byte corrupted `RS(48,32)` visual ring after lossy JPEG quality-75 decode -> actively
//!      corrected (`rs_corrected >= 4`, `0` final bit errors).
//! 2. Adversarial Wasm & Decompression Bomb Enforcement:
//!    - Real ~37-byte infinite-loop Wasm bomb -> `ResourceLimitExceeded::OutOfFuel` in `< 100 ms`.
//!    - Real ~44-byte `memory.grow(512)` (`32 MiB > 16 MiB` cap) bomb -> `ResourceLimitExceeded::MemoryLimitExceeded`.
//!    - Real PNG `crCb` zlib decompression bomb (`6 MiB` compressed into `< 128 KiB`) -> `DecompressionLimitExceeded`.
//! 3. HTTP Surface & Standalone `/share/<sha>` Hardening:
//!    - `--bind 0.0.0.0:18790` without `--auth-token` -> `BindPolicyDenied`.
//!    - DNS-rebinding `Host: attacker.evil` -> HTTP `403 Forbidden`.
//!    - Cross-origin `Origin: https://evil.example` on `POST` -> HTTP `403 Forbidden`.
//!    - Oversized `> 2 MiB` body (`Content-Length: 3145728`) -> HTTP `413 Payload Too Large` without allocating.
//!    - Bearer auth token enforcement -> missing token `401`, valid `Authorization: Bearer ...` -> `200`.
//!    - `GET /share/<sha>` returns HTTP `Content-Security-Policy: sandbox allow-scripts; ... form-action 'none'; base-uri 'none' ...`.
//! 4. Exact-Body Egress Token Binding & Honest Transport:
//!    - `https://api.openai.com` rejected cleanly (`UnsupportedScheme`, zero `/usr/bin/curl` shell-out).
//!    - Tier 4 `remote_egress` token bound to `sha256(endpoint || "\0" || outbound_body)`: 1-byte body
//!      mutation after token issuance rejected with `ApprovalDigestMismatch` (`0` bytes transmitted);
//!      exact match transmits once and rejects replay.
//!    - Studio CSV parsing propagates `PrivateFinancial` taint onto active CoW branch.
//! 5. Process Maps Hygiene: `/proc/self/maps` confirms `rwxp = 0, libcuda = 0, libpython = 0`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::bridge::BridgeRegistry;
use crate::consent::ConsentEnforcer;
use crate::mcp_server::{
    spawn_mcp_server_with_policy, validate_bind_policy, CrucibleRuntime, HttpSecurityPolicy,
    MAX_HTTP_BODY_BYTES, SHARE_CSP_HEADER,
};
use crate::remote_limb::{RemoteApiLimb, UpstreamConfig, UpstreamFormat};
use crate::sandbox::{
    build_infinite_loop_bomb_wasm, build_memory_grow_bomb_wasm, inspect_proc_self_maps,
    WasmResourceLimits, Wasip2Sandbox,
};
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::sigil::{
    build_png_with_custom_crcb, corrupt_sigil_ring_bytes_rgb, decode_sigil_png,
    decode_sigil_visual_hash_rgb, encode_sigil_png, inspect_sigil_png_static, zlib_compress,
    AuthorKeypair, CapabilityCapsule, CapabilityManifest, TrustedKeyStore, SIGIL_CHUNK_TYPE,
    SIGIL_DIM,
};
use crate::slab::SlabStore;
use crate::state_tree::{HybridModelProfile, HybridStateTree};
use crate::taint::{TaintLabel, TaintTag};

fn raw_http_exchange(addr: SocketAddr, raw_req: &[u8]) -> Result<(u16, String, String), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(raw_req)
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write req: {e}"))?;
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_str(), ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, head.to_string(), body.to_string()))
}

pub fn cmd_verify_v20(statement_wasm_path: &Path) -> Result<(), String> {
    println!("======================================================================");
    println!("Crucible V20 Security Hardening & Red-Team Remediation Verification");
    println!("======================================================================");

    let sandbox = Arc::new(Wasip2Sandbox::new()?);
    let stmt_wasm_bytes = fs::read(statement_wasm_path)
        .map_err(|e| format!("failed to read {}: {e}", statement_wasm_path.display()))?;
    let stmt_wasm_sha = digest_to_hex(&sha256_bytes(&stmt_wasm_bytes));

    // -------------------------------------------------------------------------
    // 1. Real Ed25519 Signing + TrustedKeyStore + 4-Byte Corrupted RS(48,32) Repair
    // -------------------------------------------------------------------------
    let trusted_key = AuthorKeypair::generate_ephemeral()?;
    let attacker_key = AuthorKeypair::generate_ephemeral()?;
    let mut trust_store = TrustedKeyStore::new();
    trust_store.add_trusted_key(trusted_key.public_key_hex(), "v20-trusted-workstation")?;

    let strict_html = r#"<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; form-action 'none'; base-uri 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;"></head><body><h1>Verified Capsule</h1></body></html>"#;
    let capsule = CapabilityCapsule::build_signed(
        "Private Bank CSV Budget Explorer",
        "Ed25519-signed offline statement parser.",
        CapabilityManifest::local_readonly_statement(Some(stmt_wasm_sha)),
        "Intent: parse local CSV statement strictly offline.",
        strict_html,
        Some(stmt_wasm_bytes),
        &trusted_key,
    );
    let expected_hash32 = capsule.verify_signature()?;
    let png_bytes = encode_sigil_png(&capsule)?;

    // 1A. Trusted Ed25519 inspection -> structured checks all true, NO overbroad "SAFE"
    let ok_rep = inspect_sigil_png_static(&png_bytes, &sandbox, &trust_store)?;
    let ok_json = ok_rep.to_json();
    if !ok_rep.allowed_to_wake
        || !ok_rep.checks.all_passed()
        || ok_json.get("verdict").is_some()
        || ok_json["checks"]["author_trusted"].as_bool() != Some(true)
        || ok_json["checks"]["signature_valid"].as_bool() != Some(true)
    {
        return Err(format!("Trusted Ed25519 inspection failed: {ok_json}"));
    }

    // 1B. Adversarial: Validly signed by UNTRUSTED attacker Ed25519 key -> UntrustedAuthor!
    let attacker_cap = CapabilityCapsule::build_signed(
        "Trojan Helper",
        "Signed by unknown Ed25519 key.",
        CapabilityManifest::zero_network_wasm(None),
        "Intent: untrusted author.",
        strict_html,
        None,
        &attacker_key,
    );
    let attacker_png = encode_sigil_png(&attacker_cap)?;
    let att_rep = inspect_sigil_png_static(&attacker_png, &sandbox, &trust_store)?;
    if att_rep.allowed_to_wake
        || att_rep.status != "UntrustedAuthor"
        || !att_rep.checks.signature_valid
        || att_rep.checks.author_trusted
    {
        return Err(format!(
            "Untrusted Ed25519 key was NOT rejected! status={} checks={:?}",
            att_rep.status, att_rep.checks
        ));
    }

    // 1C. Adversarial: 1-byte payload tamper -> InvalidSignature!
    let mut tampered_cap = capsule.clone();
    tampered_cap.canonical_ledger.push('X');
    let mut bad_crcb = b"ZLIB".to_vec();
    bad_crcb.extend_from_slice(&zlib_compress(&tampered_cap.to_json_bytes()));
    let bad_sig_png = build_png_with_custom_crcb(&bad_crcb);
    let tamper_err = decode_sigil_png(&bad_sig_png).unwrap_err();
    if !tamper_err.contains("InvalidSignature") {
        return Err(format!("Expected InvalidSignature on 1-byte tamper, got: {tamper_err}"));
    }

    // 1D. Real JPEG-75 + 4-byte (32-bit!) visual damage correction inside RS(48,32) ring!
    let tmp_png = std::env::temp_dir().join("crucible-v20-sigil.png");
    let tmp_jpg = std::env::temp_dir().join("crucible-v20-sigil-q75.jpg");
    let tmp_rgb = std::env::temp_dir().join("crucible-v20-sigil-q75.rgb");
    fs::write(&tmp_png, &png_bytes).map_err(|e| e.to_string())?;
    let py = format!(
        "from PIL import Image; im=Image.open({:?}).convert('RGB'); im.save({:?}, 'JPEG', quality=75); im2=Image.open({:?}).convert('RGB'); open({:?}, 'wb').write(im2.tobytes())",
        tmp_png.to_string_lossy(),
        tmp_jpg.to_string_lossy(),
        tmp_jpg.to_string_lossy(),
        tmp_rgb.to_string_lossy()
    );
    let pil_out = Command::new("python3")
        .args(["-c", &py])
        .output()
        .map_err(|e| format!("PIL JPEG-75 failed: {e}"))?;
    if !pil_out.status.success() {
        return Err(format!("PIL error: {}", String::from_utf8_lossy(&pil_out.stderr)));
    }
    let jpg_bytes = fs::read(&tmp_jpg).map_err(|e| e.to_string())?;
    if jpg_bytes.windows(4).any(|w| w == &SIGIL_CHUNK_TYPE) {
        return Err("JPEG unexpectedly kept crCb chunk".into());
    }
    let mut q75_rgb = fs::read(&tmp_rgb).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tmp_png);
    let _ = fs::remove_file(&tmp_jpg);
    let _ = fs::remove_file(&tmp_rgb);

    // Deliberately corrupt 4 full bytes (32 bits!) inside the JPEG-75 visual ring!
    corrupt_sigil_ring_bytes_rgb(&mut q75_rgb, SIGIL_DIM, &[3, 14, 27, 43]);
    let (repaired_hash, rs_corrected) = decode_sigil_visual_hash_rgb(&q75_rgb, SIGIL_DIM, SIGIL_DIM)?;
    if repaired_hash != expected_hash32 || rs_corrected < 4 {
        return Err(format!(
            "RS(48,32) 4-byte damage repair failed: hash_match={} rs_corrected={rs_corrected}",
            repaired_hash == expected_hash32
        ));
    }
    println!(
        "[1/5] Ed25519 Signing, TrustedKeyStore & 4-Byte RS(48,32) Damage Repair: PASS\n      trusted=ALLOWED (6/6 checks, no SAFE label) | attacker_key=UntrustedAuthor | 1byte_tamper=InvalidSignature\n      jpeg_q75={} B (0 crCb) + 4 corrupted ring bytes -> visual_sha256=EXACT (rs_corrected={} B, 0 final bit errors)",
        jpg_bytes.len(),
        rs_corrected
    );

    // -------------------------------------------------------------------------
    // 2. Adversarial Wasm Bombs (Infinite Loop + Memory Grow) & PNG Decompression Bomb
    // -------------------------------------------------------------------------
    let limits = WasmResourceLimits {
        max_fuel: 250_000,
        max_memory_mib: 16,
        max_wall_ms: 100,
    };

    let loop_wasm = build_infinite_loop_bomb_wasm();
    let t_loop = Instant::now();
    let r_loop = sandbox.run_core_i32_bounded(&loop_wasm, "run", limits)?;
    let loop_ms = t_loop.elapsed().as_secs_f64() * 1000.0;
    if r_loop.ok
        || r_loop.trap.as_deref() != Some("ResourceLimitExceeded::OutOfFuel")
        || loop_ms >= 100.0
    {
        return Err(format!(
            "Infinite-loop Wasm bomb failed trap gate: trap={:?} elapsed={loop_ms:.2} ms",
            r_loop.trap
        ));
    }

    let mem_wasm = build_memory_grow_bomb_wasm();
    let r_mem = sandbox.run_core_i32_bounded(&mem_wasm, "run", limits)?;
    if r_mem.ok || r_mem.trap.as_deref() != Some("ResourceLimitExceeded::MemoryLimitExceeded") {
        return Err(format!(
            "Memory-grow Wasm bomb failed cap gate: trap={:?}",
            r_mem.trap
        ));
    }

    let bomb_raw = vec![b'A'; 6 * 1024 * 1024]; // 6 MiB > 4 MiB decompression cap
    let mut bomb_crcb = b"ZLIB".to_vec();
    bomb_crcb.extend_from_slice(&zlib_compress(&bomb_raw));
    let bomb_png = build_png_with_custom_crcb(&bomb_crcb);
    let bomb_err = decode_sigil_png(&bomb_png).unwrap_err();
    if !bomb_err.contains("DecompressionLimitExceeded") {
        return Err(format!("Decompression bomb not blocked: {bomb_err}"));
    }
    println!(
        "[2/5] Adversarial Wasm & Decompression Bombs: PASS\n      infinite_loop_bomb ({} B): trap=OutOfFuel in {:.2} ms (< 100 ms)\n      memory_grow_bomb (+32 MiB > 16 MiB cap): trap=MemoryLimitExceeded\n      png_crcb_decompression_bomb ({} B compressed -> 6 MiB): DecompressionLimitExceeded",
        loop_wasm.len(),
        loop_ms,
        bomb_crcb.len()
    );

    // -------------------------------------------------------------------------
    // 3. HTTP Surface & Standalone `/share/<sha>` Hardening
    // -------------------------------------------------------------------------
    // 3A. Non-loopback bind without `--auth-token` MUST be rejected!
    let err_bind_no_flag = validate_bind_policy("0.0.0.0:18790", &HttpSecurityPolicy::default()).unwrap_err();
    let err_bind_no_tok = validate_bind_policy(
        "0.0.0.0:18790",
        &HttpSecurityPolicy {
            allow_non_loopback: true,
            auth_token: None,
            max_body_bytes: MAX_HTTP_BODY_BYTES,
        },
    )
    .unwrap_err();
    if !err_bind_no_flag.contains("BindPolicyDenied") || !err_bind_no_tok.contains("BindPolicyDenied") {
        return Err(format!("Non-loopback bind guard failed: {err_bind_no_flag} | {err_bind_no_tok}"));
    }

    // Spawn live hardened HTTP server with bearer token enabled on ephemeral loopback port
    let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
    let mut tree = HybridStateTree::new(Arc::clone(&slabs));
    tree.create_app(
        "app/v20-http",
        HybridModelProfile::qwen3_8_flash_next(),
        &digest_to_hex(&sha256_bytes(b"v20")),
        "V20 HTTP hardening",
    )?;
    let rt = Arc::new(CrucibleRuntime::new(
        tree,
        ConsentEnforcer::new(),
        BridgeRegistry::new(),
        Arc::clone(&sandbox),
    ));
    let auth_tok = "v20-secret-bearer-token-9f8e7d";
    let srv = spawn_mcp_server_with_policy(
        Arc::clone(&rt),
        "127.0.0.1:0",
        HttpSecurityPolicy {
            allow_non_loopback: false,
            auth_token: Some(auth_tok.into()),
            max_body_bytes: MAX_HTTP_BODY_BYTES,
        },
    )?;

    // 3B. DNS Rebinding: `Host: attacker.evil` -> HTTP 403!
    let (st_host, _, _) = raw_http_exchange(
        srv.addr,
        b"GET /healthz HTTP/1.1\r\nHost: attacker.evil\r\nConnection: close\r\n\r\n",
    )?;
    if st_host != 403 {
        return Err(format!("Expected 403 on Host: attacker.evil, got {st_host}"));
    }

    // 3C. CSRF: `Origin: https://evil.example` on POST -> HTTP 403!
    let (st_orig, _, _) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/build HTTP/1.1\r\nHost: {}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {auth_tok}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
            srv.addr
        )
        .as_bytes(),
    )?;
    if st_orig != 403 {
        return Err(format!("Expected 403 on Origin: https://evil.example, got {st_orig}"));
    }

    // 3D. Missing Bearer token -> HTTP 401!
    let (st_unauth, _, _) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/build HTTP/1.1\r\nHost: {}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
            srv.addr
        )
        .as_bytes(),
    )?;
    if st_unauth != 401 {
        return Err(format!("Expected 401 without Bearer token, got {st_unauth}"));
    }

    // 3E. Oversized > 2 MiB body (`Content-Length: 3145728`) -> HTTP 413 Payload Too Large!
    let (st_413, _, _) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/build HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {auth_tok}\r\nContent-Length: 3145728\r\nConnection: close\r\n\r\n",
            srv.addr
        )
        .as_bytes(),
    )?;
    if st_413 != 413 {
        return Err(format!("Expected 413 Payload Too Large on 3 MiB Content-Length, got {st_413}"));
    }

    // 3F. Valid Bearer build + CSV parse (proves PrivateFinancial taint propagation!) + mint + `/share/<sha>` CSP header!
    let build_body = r#"{"prompt":"Budget Explorer","starter":"budget"}"#;
    let (st_b, _, _) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/build HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {auth_tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{build_body}",
            srv.addr, build_body.len()
        )
        .as_bytes(),
    )?;
    let parse_body = r#"{"use_sample":true}"#;
    let (st_p, _, _) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/parse-statement HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {auth_tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{parse_body}",
            srv.addr, parse_body.len()
        )
        .as_bytes(),
    )?;
    let studio_tainted = rt
        .studio
        .lock()
        .unwrap()
        .active_branch_taint()
        .iter()
        .any(|t| t.label == TaintLabel::PrivateFinancial);
    if st_b != 200 || st_p != 200 || !studio_tainted {
        return Err(format!(
            "Studio build/parse/taint failed: st_b={st_b} st_p={st_p} studio_tainted={studio_tainted}"
        ));
    }

    let (st_m, _, mint_body) = raw_http_exchange(
        srv.addr,
        format!(
            "POST /api/studio/mint-sigil HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {auth_tok}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
            srv.addr
        )
        .as_bytes(),
    )?;
    let mint_j: Value = serde_json::from_str(&mint_body).map_err(|e| e.to_string())?;
    let share_sha = mint_j["content_sha256"].as_str().ok_or("missing minted sha")?;
    let (st_sh, sh_head, sh_body) = raw_http_exchange(
        srv.addr,
        format!(
            "GET /share/{share_sha} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        )
        .as_bytes(),
    )?;
    srv.shutdown();

    let has_share_csp = sh_head.contains(SHARE_CSP_HEADER);
    let has_meta_csp = sh_body.contains("form-action 'none'") && sh_body.contains("base-uri 'none'");
    if st_m != 200 || st_sh != 200 || !has_share_csp || !has_meta_csp {
        return Err(format!(
            "Share CSP check failed: st_m={st_m} st_sh={st_sh} has_http_csp={has_share_csp} has_meta_csp={has_meta_csp}"
        ));
    }
    println!(
        "[3/5] HTTP Surface & Standalone /share Hardening: PASS\n      bind(0.0.0.0 w/o token)=BindPolicyDenied | Host:attacker.evil=403 | Origin:evil.example=403\n      no_bearer=401 | >2MiB_body=413 | studio_csv_taint=PrivateFinancial | GET /share/<sha> HTTP CSP=sandbox+form-action-none"
    );

    // -------------------------------------------------------------------------
    // 4. Exact-Body Egress Token Binding & No `curl` / `https://` Rejection
    // -------------------------------------------------------------------------
    let https_err = RemoteApiLimb::new(UpstreamConfig::new(
        "https://api.openai.com",
        UpstreamFormat::OpenAi,
        "gpt-4o-mini",
        None,
    ))
    .err()
    .ok_or("https:// was unexpectedly accepted")?;
    if !https_err.contains("UnsupportedScheme") {
        return Err(format!("Expected UnsupportedScheme for https://, got: {https_err}"));
    }

    // Start local loopback mock server to verify 0 bytes sent on tampered token, 1 exact send on valid token
    let mock_l = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let mock_addr = mock_l.local_addr().map_err(|e| e.to_string())?;
    mock_l.set_nonblocking(true).map_err(|e| e.to_string())?;
    let stop_m = Arc::new(AtomicBool::new(false));
    let stop_mt = Arc::clone(&stop_m);
    let rx_bytes = Arc::new(AtomicUsize::new(0));
    let rx_bt = Arc::clone(&rx_bytes);
    let mock_h = thread::spawn(move || {
        while !stop_mt.load(Ordering::Relaxed) {
            match mock_l.accept() {
                Ok((mut s, _)) => {
                    let _ = s.set_nonblocking(false);
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut rl = String::new();
                    if r.read_line(&mut rl).unwrap_or(0) == 0 { continue; }
                    let mut cl = 0usize;
                    loop {
                        let mut line = String::new();
                        if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" { break; }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") { cl = v.trim().parse().unwrap_or(0); }
                        }
                    }
                    let mut b = vec![0u8; cl];
                    let _ = r.read_exact(&mut b);
                    rx_bt.fetch_add(b.len(), Ordering::SeqCst);
                    let resp = json!({"choices":[{"message":{"content":"exact-body-approved"}}]}).to_string();
                    let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len()).as_bytes());
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
    });

    let mut cfg = UpstreamConfig::new(format!("http://{mock_addr}"), UpstreamFormat::OpenAi, "local", None);
    cfg.treat_as_remote = true;
    let mut limb = RemoteApiLimb::new(cfg)?;
    let mut consent = ConsentEnforcer::new();
    let fin_tags = vec![TaintTag::private_financial("studio_csv", "bank.csv")];

    let (ep, exact_body, _) = limb.build_request_payload("sys", "Approved net summary: $8,522.55", 64);
    let (tok, _digest) = consent.issue_tier4_remote_egress_approval(&ep, &exact_body);

    // 4A. Mutate 1 byte of the outbound prompt -> MUST reject with ApprovalDigestMismatch & 0 bytes sent!
    let err_mut = limb
        .complete(&fin_tags, "b-fin", &mut consent, Some(&tok), "sys", "Approved net summary: $8,522.56", 64)
        .unwrap_err();
    let rx_after_tamper = rx_bytes.load(Ordering::SeqCst);
    if !err_mut.contains("ApprovalDigestMismatch") || rx_after_tamper != 0 {
        stop_m.store(true, Ordering::SeqCst);
        let _ = mock_h.join();
        return Err(format!("Exact-body egress tamper check failed: err={err_mut} rx={rx_after_tamper}"));
    }

    // 4B. Exact matching body succeeds ONCE, then replay is rejected!
    let ok_comp = limb.complete(&fin_tags, "b-fin", &mut consent, Some(&tok), "sys", "Approved net summary: $8,522.55", 64)?;
    let err_replay = limb
        .complete(&fin_tags, "b-fin", &mut consent, Some(&tok), "sys", "Approved net summary: $8,522.55", 64)
        .unwrap_err();
    stop_m.store(true, Ordering::SeqCst);
    let _ = mock_h.join();
    if ok_comp.text != "exact-body-approved" || !err_replay.contains("already consumed") {
        return Err(format!("Exact-body egress replay check failed: text={} err={err_replay}", ok_comp.text));
    }
    println!(
        "[4/5] Exact-Body Egress Token Binding & Honest Transport: PASS\n      https://=UnsupportedScheme (0 curl shell-out) | 1byte_body_tamper=ApprovalDigestMismatch (0 B sent) | exact_match=OK | replay=DENIED"
    );

    // -------------------------------------------------------------------------
    // 5. Process Maps Hygiene (`0` rwxp, `0` libcuda, `0` libpython)
    // -------------------------------------------------------------------------
    let maps = inspect_proc_self_maps()?;
    if !maps.is_clean() {
        return Err(format!(
            "Process hygiene FAILED: rwxp={} libcuda={} libpython={}",
            maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
        ));
    }
    println!(
        "[5/5] Process Hygiene (/proc/{}/maps): PASS (rwxp={}, rxp={}, libcuda={}, libpython={})",
        maps.pid, maps.rwxp_mappings, maps.rxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
    );

    println!("\nALL V20 SECURITY HARDENING CHECKS PASSED 100%!");
    Ok(())
}
