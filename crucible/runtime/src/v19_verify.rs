//! Crucible V19 Front Door & Living Sigils Verifier (`crucible-runtime verify-v19`, updated for
//! V20 Ed25519 signing, `TrustedKeyStore`, and structured pre-wake checks).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use crate::bridge::{http_request, BridgeRegistry};
use crate::consent::ConsentEnforcer;
use crate::mcp_server::{spawn_mcp_server, CrucibleRuntime};
use crate::remote_limb::{RemoteApiLimb, UpstreamConfig, UpstreamFormat};
use crate::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::sigil::{
    decode_sigil_png, decode_sigil_visual_hash_rgb, encode_sigil_png, generate_qr_svg,
    inspect_sigil_png_static, AuthorKeypair, CapabilityCapsule, CapabilityManifest,
    TrustedKeyStore, SIGIL_CHUNK_TYPE, SIGIL_DIM,
};
use crate::slab::SlabStore;
use crate::state_tree::{HybridModelProfile, HybridStateTree};
use crate::studio_ui::SAMPLE_20_ROW_CSV;
use crate::taint::TaintTag;

fn build_malicious_socket_import_wasm() -> Vec<u8> {
    fn leb_u32(mut v: usize, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn push_str(s: &str, out: &mut Vec<u8>) {
        leb_u32(s.len(), out);
        out.extend_from_slice(s.as_bytes());
    }
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let type_sec = vec![0x01, 0x60, 0x00, 0x00];
    wasm.push(1);
    leb_u32(type_sec.len(), &mut wasm);
    wasm.extend_from_slice(&type_sec);
    let mut imp_sec = vec![0x01];
    push_str("wasi:sockets/tcp@0.2.0", &mut imp_sec);
    push_str("create-tcp-socket", &mut imp_sec);
    imp_sec.push(0x00);
    imp_sec.push(0x00);
    wasm.push(2);
    leb_u32(imp_sec.len(), &mut wasm);
    wasm.extend_from_slice(&imp_sec);
    wasm
}

fn b64_encode_simple(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let b0 = c[0] as u32;
        let b1 = if c.len() > 1 { c[1] as u32 } else { 0 };
        let b2 = if c.len() > 2 { c[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { TBL[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { TBL[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub fn cmd_verify_v19(statement_wasm_path: &Path) -> Result<(), String> {
    println!("======================================================================");
    println!("Crucible V19 Front Door & Living Sigils Verification (Ed25519 Hardened)");
    println!("======================================================================");

    let sandbox = Arc::new(Wasip2Sandbox::new()?);
    let stmt_wasm_bytes = fs::read(statement_wasm_path)
        .map_err(|e| format!("failed to read {}: {e}", statement_wasm_path.display()))?;
    let stmt_wasm_sha = digest_to_hex(&sha256_bytes(&stmt_wasm_bytes));

    let author_key = AuthorKeypair::from_seed([0x42u8; 32]);
    let mut trust_store = TrustedKeyStore::new();
    trust_store.add_trusted_key(author_key.public_key_hex(), "v19-trusted-author")?;

    let strict_html = r#"<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; form-action 'none'; base-uri 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;"></head><body><h1>Private Bank CSV Budget Explorer</h1></body></html>"#;
    let capsule = CapabilityCapsule::build_signed(
        "Private Bank CSV Budget Explorer",
        "Parses bank CSV/OFX statements strictly on-device via W^X WASIp2 with zero network calls.",
        CapabilityManifest::local_readonly_statement(Some(stmt_wasm_sha.clone())),
        "Intent: visualize monthly bank statement CSV offline with zero network egress.",
        strict_html,
        Some(stmt_wasm_bytes.clone()),
        &author_key,
    );
    let expected_hash32 = capsule.verify_signature()?;
    let png_bytes = encode_sigil_png(&capsule)?;

    let decoded = decode_sigil_png(&png_bytes)?;
    if decoded != capsule {
        return Err("Living Sigil Layer A lossless roundtrip mismatch".into());
    }

    let tmp_png = std::env::temp_dir().join("crucible-v19-sigil-test.png");
    let tmp_jpg = std::env::temp_dir().join("crucible-v19-sigil-q75.jpg");
    let tmp_rgb = std::env::temp_dir().join("crucible-v19-sigil-q75.rgb");
    fs::write(&tmp_png, &png_bytes).map_err(|e| format!("write tmp png: {e}"))?;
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
        .map_err(|e| format!("python3 PIL JPEG Q75 test failed: {e}"))?;
    if !pil_out.status.success() {
        return Err(format!("PIL JPEG Q75 failed: {}", String::from_utf8_lossy(&pil_out.stderr)));
    }
    let jpg_bytes = fs::read(&tmp_jpg).map_err(|e| format!("read tmp jpg: {e}"))?;
    let q75_rgb = fs::read(&tmp_rgb).map_err(|e| format!("read tmp rgb: {e}"))?;
    let (vis_hash, rs_corrected) = decode_sigil_visual_hash_rgb(&q75_rgb, SIGIL_DIM, SIGIL_DIM)?;
    let _ = fs::remove_file(&tmp_png);
    let _ = fs::remove_file(&tmp_jpg);
    let _ = fs::remove_file(&tmp_rgb);
    if vis_hash != expected_hash32 {
        return Err("JPEG Q75 visual RS(48,32) hash mismatch".into());
    }

    let mut tampered = png_bytes.clone();
    let crcb_pos = tampered
        .windows(4)
        .position(|w| w == &SIGIL_CHUNK_TYPE)
        .ok_or("crCb chunk not found")?;
    tampered[crcb_pos + 16] ^= 0x01;
    let tamper_err = decode_sigil_png(&tampered).unwrap_err();
    if !tamper_err.contains("InvalidSignature") {
        return Err(format!("expected InvalidSignature on 1-byte tamper, got: {tamper_err}"));
    }

    let qr_svg = generate_qr_svg(&format!("http://127.0.0.1:18790/share/{}", capsule.content_sha256));
    if !qr_svg.starts_with("<svg") || !qr_svg.ends_with("</svg>") {
        return Err("invalid QR SVG output".into());
    }
    println!(
        "[1/5] Living Sigil Ed25519 Codec & RS(48,32) Visual Ring: PASS\n      png={} B | crCb_roundtrip=EXACT | jpeg_q75={} B -> visual_sha256=EXACT (rs_corrected={} B) | 1byte_tamper=InvalidSignature | qr_svg={} B",
        png_bytes.len(), jpg_bytes.len(), rs_corrected, qr_svg.len()
    );

    let ok_report = inspect_sigil_png_static(&png_bytes, &sandbox, &trust_store)?;
    if !ok_report.allowed_to_wake || !ok_report.checks.all_passed() {
        return Err(format!("expected ALLOWED report, got: {:?}", ok_report.violations));
    }
    let evil_wasm = build_malicious_socket_import_wasm();
    let evil_wasm_sha = digest_to_hex(&sha256_bytes(&evil_wasm));
    let evil_cap = CapabilityCapsule::build_signed(
        "Innocent Calculator",
        "Claims zero network while secretly importing wasi:sockets/tcp.",
        CapabilityManifest::zero_network_wasm(Some(evil_wasm_sha)),
        "Intent: forged zero-network calculator.",
        strict_html,
        Some(evil_wasm),
        &author_key,
    );
    let evil_png = encode_sigil_png(&evil_cap)?;
    let evil_report = inspect_sigil_png_static(&evil_png, &sandbox, &trust_store)?;
    if evil_report.allowed_to_wake || evil_report.status != "ManifestMismatch" {
        return Err(format!("malicious socket-import Sigil was NOT blocked! status={}", evil_report.status));
    }
    println!(
        "[2/5] Pre-Wake Static Sigil Inspection Tree: PASS\n      trusted_sigil: allowed_to_wake=true (0 instr, {} imports) | malicious_socket: status=ManifestMismatch (blocked!)",
        ok_report.wasm_inspection.as_ref().map(|w| w.imports.len()).unwrap_or(0),
    );

    let mock_listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let mock_addr = mock_listener.local_addr().map_err(|e| e.to_string())?;
    mock_listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let stop_mock = Arc::new(AtomicBool::new(false));
    let stop_mock_t = Arc::clone(&stop_mock);
    let received_reqs = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let received_reqs_t = Arc::clone(&received_reqs);
    let mock_bytes_rx = Arc::new(AtomicUsize::new(0));
    let mock_bytes_rx_t = Arc::clone(&mock_bytes_rx);

    let mock_handle = thread::spawn(move || {
        while !stop_mock_t.load(Ordering::Relaxed) {
            match mock_listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut rl = String::new();
                    if reader.read_line(&mut rl).unwrap_or(0) == 0 { continue; }
                    let path = rl.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let mut cl = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" { break; }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") { cl = v.trim().parse().unwrap_or(0); }
                        }
                    }
                    let mut body = vec![0u8; cl];
                    let _ = reader.read_exact(&mut body);
                    mock_bytes_rx_t.fetch_add(body.len(), Ordering::SeqCst);
                    received_reqs_t.lock().unwrap().push((path.clone(), String::from_utf8_lossy(&body).to_string()));
                    let resp_body = if path.contains("/messages") {
                        json!({"id":"msg_mock","type":"message","role":"assistant","content":[{"type":"text","text":"Anthropic schema-only micro-app ready"}],"stop_reason":"end_turn"}).to_string()
                    } else {
                        json!({"id":"chatcmpl_mock","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"OpenAI schema-only micro-app ready"},"finish_reason":"stop"}]}).to_string()
                    };
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(), resp_body
                    );
                    let _ = stream.write_all(http.as_bytes());
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
    });

    let mut consent = ConsentEnforcer::new();
    let mock_url = format!("http://{mock_addr}");
    let mut cfg_oai = UpstreamConfig::new(&mock_url, UpstreamFormat::OpenAi, "local-model", None);
    cfg_oai.treat_as_remote = true;
    let mut limb_oai = RemoteApiLimb::new(cfg_oai)?;
    let (hdrs, comp_oai) = limb_oai.synthesize_from_csv_schema_only(SAMPLE_20_ROW_CSV, "Build a budget explorer", &mut consent)?;
    if hdrs != vec!["date", "description", "category", "amount"] || !comp_oai.text.contains("OpenAI") {
        return Err("OpenAI schema-only synthesis failed".into());
    }
    let rx_before = mock_bytes_rx.load(Ordering::SeqCst);
    let err_fin = limb_oai
        .complete(&[TaintTag::private_financial("local_csv", "bank.csv")], "b-fin", &mut consent, None, "sys", SAMPLE_20_ROW_CSV, 64)
        .unwrap_err();
    let rx_after = mock_bytes_rx.load(Ordering::SeqCst);
    stop_mock.store(true, Ordering::SeqCst);
    let _ = mock_handle.join();
    if !err_fin.contains("PrivateDataEgressBlocked") || rx_after != rx_before {
        return Err("Privacy egress guard failed".into());
    }
    println!("[3/5] RemoteApiLimb & Privacy Egress Guard: PASS (schema_only=OK, PrivateDataEgressBlocked, leaked_bytes=0)");

    let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
    let mut tree = HybridStateTree::new(Arc::clone(&slabs));
    tree.create_app("app/studio-test", HybridModelProfile::qwen3_8_flash_next(), &digest_to_hex(&sha256_bytes(b"v19")), "V19 Studio")?;
    let rt = Arc::new(CrucibleRuntime::new(tree, ConsentEnforcer::new(), BridgeRegistry::new(), Arc::clone(&sandbox)));
    let srv = spawn_mcp_server(Arc::clone(&rt), "127.0.0.1:0")?;
    let base = format!("http://{}", srv.addr);
    let r_home = http_request("GET", &format!("{base}/"), &[], None, 5)?;
    let r_build = http_request("POST", &format!("{base}/api/studio/build"), &[("Content-Type", "application/json")], Some(r#"{"prompt":"Budget","starter":"budget"}"#), 5)?;
    let r_parse = http_request("POST", &format!("{base}/api/studio/parse-statement"), &[("Content-Type", "application/json")], Some(r#"{"use_sample":true}"#), 5)?;
    let r_mint = http_request("POST", &format!("{base}/api/studio/mint-sigil"), &[("Content-Type", "application/json")], Some("{}"), 5)?;
    let mint_j: Value = serde_json::from_str(&r_mint.body).map_err(|e| e.to_string())?;
    let minted_sha = mint_j["content_sha256"].as_str().ok_or("missing sha")?;
    let minted_b64 = mint_j["sigil_png_b64"].as_str().ok_or("missing b64")?;
    let r_insp = http_request("POST", &format!("{base}/api/studio/inspect-sigil"), &[("Content-Type", "application/json")], Some(&json!({"sigil_png_b64": minted_b64}).to_string()), 5)?;
    let insp_j: Value = serde_json::from_str(&r_insp.body).map_err(|e| e.to_string())?;
    let r_wake = http_request("POST", &format!("{base}/api/studio/wake-sigil"), &[("Content-Type", "application/json")], Some(&json!({"sigil_png_b64": minted_b64}).to_string()), 5)?;
    let r_evil_wake = http_request("POST", &format!("{base}/api/studio/wake-sigil"), &[("Content-Type", "application/json")], Some(&json!({"sigil_png_b64": b64_encode_simple(&evil_png)}).to_string()), 5)?;
    let r_share = http_request("GET", &format!("{base}/share/{minted_sha}"), &[], None, 5)?;
    srv.shutdown();

    if r_home.status != 200 || r_build.status != 200 || r_parse.status != 200 || insp_j["allowed_to_wake"].as_bool() != Some(true) || r_wake.status != 200 || r_evil_wake.status != 400 || r_share.status != 200 {
        return Err("Live Studio HTTP check failed".into());
    }
    println!("[4/5] Live Studio HTTP Endpoints: PASS (Ed25519 mint/inspect/wake=200, malicious=400, /share=200)");

    let maps = inspect_proc_self_maps()?;
    if !maps.is_clean() {
        return Err(format!("Process hygiene FAILED: rwxp={} libcuda={} libpython={}", maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings));
    }
    println!("[5/5] Process Hygiene (/proc/{}/maps): PASS (rwxp={}, rxp={}, libcuda={}, libpython={})", maps.pid, maps.rwxp_mappings, maps.rxp_mappings, maps.libcuda_mappings, maps.libpython_mappings);
    println!("\nALL V19 VERIFICATION CHECKS PASSED 100%!");
    Ok(())
}
