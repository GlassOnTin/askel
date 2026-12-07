//! Askel V62 Verification (`askel-v62-verify`):
//! Authenticated Local `.cwasm` AOT Cache (`ASKLAOT1` + RFC 2104 `HMAC-SHA256`), Fast-Path
//! `WasmToolStore::open`, and Exact Binary / Hex / Empty / Stderr Regression Ratchets:
//! 1. Host module LOC ceiling audit (`wasm_tool_store.rs`, `wasm_cartridge.rs`, `wasm_laws.rs`,
//!    `wasm_io_pipe.rs`, `workspace_mux.rs`, `cpu_mux.rs`, `agent_loop.rs`, `engine.rs`).
//! 2. Rich deterministic regression assertions (`--test-in @file`, `--test-in-hex`,
//!    `--test-expect-exact`, `--test-expect-hex`, `--test-expect-empty`, `--test-expect-stderr`)
//!    enforcing exact 0-byte rejection, trailing-newline leak denial, stderr diagnostic presence,
//!    and `.ask` (`ASKELCB1`) cartridge proof portability under `ASKEL_WASM_RUSTC=/nonexistent/rustc`.
//! 3. Owner-keyed `HMAC-SHA256` `.cwasm` AOT cache (`<tools_dir>/aot/<sha256>.cwasm`):
//!    - Warm subprocess `askel tool list` median `< 25 ms` and `askel tool run` median `< 35 ms`.
//!    - 1-byte `.cwasm` tamper and symlink replacement fail authentication (`read_authenticated_aot_cwasm == None`),
//!      self-heal from the ML-DSA-65-verified `.wasm`, and preserve `0` `rwxp` / `0` `libcuda` mappings.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use askel_serve::wasm_guest_shims::read_authenticated_aot_cwasm;
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::json;

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn locate_askel_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("askel");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/askel", "target/debug/askel"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `askel` CLI binary alongside askel-v62-verify".into())
}

fn median_ms(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn run_askel(
    bin: &Path,
    tools_dir: &Path,
    no_rustc: bool,
    args: &[&str],
) -> Result<(i32, Vec<u8>, String, f64), String> {
    let mut cmd = Command::new(bin);
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_TOOLS_DIR", tools_dir);
    if no_rustc {
        cmd.env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
            .env("RUSTUP_HOME", "/nonexistent/rustup")
            .env("PATH", "/usr/bin:/bin");
    }
    cmd.args(args);
    let t0 = Instant::now();
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {} {:?}: {e}", bin.display(), args))?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
        ms,
    ))
}

fn main() -> Result<(), String> {
    println!("=== Askel V62 Verification (Authenticated .cwasm AOT Cache + Exact Binary/Stderr Ratchets) ===");

    let caps: &[(&str, usize)] = &[
        ("forge/askel-serve/src/workspace_mux.rs", 2650),
        ("forge/askel-serve/src/cpu_mux.rs", 2450),
        ("forge/askel-serve/src/wasm_tool_store.rs", 1950),
        ("forge/askel-serve/src/wasm_cartridge.rs", 1200),
        ("forge/askel-serve/src/wasm_laws.rs", 1050),
        ("forge/askel-serve/src/wasm_io_pipe.rs", 900),
        ("forge/askel-serve/src/agent_loop.rs", 1100),
        ("forge/askel-engine/src/engine.rs", 2250),
    ];
    let mut loc_map = serde_json::Map::new();
    for &(rel, cap) in caps {
        if Path::new(rel).is_file() {
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc_map.insert(rel.to_string(), json!(n));
        }
    }

    let askel_bin = locate_askel_bin()?;
    let tmp = env::temp_dir().join(format!("askel-v62-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let tools_a = tmp.join("tools-a");
    let tools_b = tmp.join("tools-b");

    // Binary fixture files (`@file` input + `@file` exact expected output)
    let raw_in_bin = tmp.join("in_frame.bin");
    let raw_exp_bin = tmp.join("exp_payload.bin");
    fs::write(&raw_in_bin, [0xA5u8, 0x00, 0xFF, 0x80]).map_err(|e| e.to_string())?;
    fs::write(&raw_exp_bin, [0x00u8, 0xFF, 0x80]).map_err(|e| e.to_string())?;

    // Guest codec: expects leading 0xA5 sync byte, emits payload bytes verbatim (`0` trailing newline);
    // on missing 0xA5 sync byte, writes diagnostic to stderr, 0 bytes to stdout, and exits 0.
    let dec_src_v1 = tmp.join("sync_dec_v1.rs");
    fs::write(
        &dec_src_v1,
        r#"
use std::io::{self, Read, Write};
fn main() {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).unwrap();
    if buf.first().copied() != Some(0xA5) {
        eprintln!("sync_dec: missing 0xa5 header");
        std::process::exit(0);
    }
    io::stdout().write_all(&buf[1..]).unwrap();
}
"#,
    )
    .map_err(|e| e.to_string())?;

    let enc_src = tmp.join("sync_enc.rs");
    fs::write(
        &enc_src,
        r#"
use std::io::{self, Read, Write};
fn main() {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).unwrap();
    let mut out = Vec::with_capacity(1 + buf.len());
    out.push(0xA5);
    out.extend_from_slice(&buf);
    io::stdout().write_all(&out).unwrap();
}
"#,
    )
    .map_err(|e| e.to_string())?;

    let in_arg = format!("@{}", raw_in_bin.display());
    let exp_arg = format!("@{}", raw_exp_bin.display());
    let dec_src_arg = format!("@{}", dec_src_v1.display());
    let enc_src_arg = format!("@{}", enc_src.display());

    // 1. Forge `sync_dec` with `@file` binary input/exact output, `--test-in-hex`/`--test-expect-hex`,
    //    and `--test-expect-empty` + `--test-expect-stderr` combined on malformed input!
    let (rc, _out, err, _) = run_askel(
        &askel_bin,
        &tools_a,
        false,
        &[
            "tool",
            "forge",
            "sync_dec",
            &dec_src_arg,
            "--sig",
            "bytes -> bytes",
            "--test-in",
            &in_arg,
            "--test-expect-exact",
            &exp_arg,
            "--test-in-hex",
            "a549443f",
            "--test-expect-exact",
            "ID?",
            "--test-in-hex",
            "001122",
            "--test-expect-empty",
            "--test-expect-stderr",
            "missing 0xa5 header",
            "--quickcheck",
            "no_trap",
        ],
    )?;
    if rc != 0 {
        return Err(format!("forge sync_dec v1 failed (rc={rc}): {err}"));
    }

    // 2. Attempt a broken v2 upgrade that adds a trailing `\n` on malformed input (caught by `--test-expect-empty`!)
    let dec_bad_newline = tmp.join("sync_dec_bad_nl.rs");
    fs::write(
        &dec_bad_newline,
        r#"
use std::io::{self, Read, Write};
fn main() {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).unwrap();
    if buf.first().copied() != Some(0xA5) {
        eprintln!("sync_dec: missing 0xa5 header");
        println!();
        return;
    }
    io::stdout().write_all(&buf[1..]).unwrap();
}
"#,
    )
    .map_err(|e| e.to_string())?;
    let bad_nl_arg = format!("@{}", dec_bad_newline.display());
    let (rc_nl, _, err_nl, _) = run_askel(
        &askel_bin,
        &tools_a,
        false,
        &["tool", "forge", "sync_dec", &bad_nl_arg],
    )?;
    if rc_nl == 0 || !err_nl.contains("RegressionRatchetFailed") || !err_nl.contains("expected empty 0-byte stdout") {
        return Err(format!(
            "expected RegressionRatchetFailed on 1-byte newline leak, got rc={rc_nl} err={err_nl}"
        ));
    }

    // 3. Attempt a broken v2 upgrade that omits the stderr diagnostic (caught by `--test-expect-stderr`!)
    let dec_bad_stderr = tmp.join("sync_dec_bad_err.rs");
    fs::write(
        &dec_bad_stderr,
        r#"
use std::io::{self, Read, Write};
fn main() {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).unwrap();
    if buf.first().copied() != Some(0xA5) {
        return;
    }
    io::stdout().write_all(&buf[1..]).unwrap();
}
"#,
    )
    .map_err(|e| e.to_string())?;
    let bad_err_arg = format!("@{}", dec_bad_stderr.display());
    let (rc_se, _, err_se, _) = run_askel(
        &askel_bin,
        &tools_a,
        false,
        &["tool", "forge", "sync_dec", &bad_err_arg],
    )?;
    if rc_se == 0 || !err_se.contains("RegressionRatchetFailed") || !err_se.contains("missing expected diagnostic") {
        return Err(format!(
            "expected RegressionRatchetFailed on missing stderr diagnostic, got rc={rc_se} err={err_se}"
        ));
    }

    // 4. Forge `sync_enc` locked with `--test-expect-hex` and `--quickcheck bytes_roundtrip:sync_dec`
    let (rc_enc, _, err_enc, _) = run_askel(
        &askel_bin,
        &tools_a,
        false,
        &[
            "tool",
            "forge",
            "sync_enc",
            &enc_src_arg,
            "--sig",
            "bytes -> bytes",
            "--test-in",
            "ID?",
            "--test-expect-hex",
            "a549443f",
            "--quickcheck",
            "bytes_roundtrip:sync_dec",
        ],
    )?;
    if rc_enc != 0 {
        return Err(format!("forge sync_enc failed (rc={rc_enc}): {err_enc}"));
    }

    // 5. Pack ONLY `sync_enc` (verifying `sync_dec` is pulled in via QuickCheck inverse closure!)
    //    and unpack into compiler-free `tools_b`, replaying all exact/hex/empty/stderr + roundtrip proofs!
    let ask_file = tmp.join("sync_codec.ask");
    let ask_s = ask_file.to_string_lossy().to_string();
    let (rc_pk, _, err_pk, _) = run_askel(&askel_bin, &tools_a, false, &["pack", "sync_enc", "-o", &ask_s])?;
    if rc_pk != 0 {
        return Err(format!("pack sync_enc failed: {err_pk}"));
    }
    let (rc_up, _, err_up, _) = run_askel(&askel_bin, &tools_b, true, &["unpack", &ask_s, "--trust-author"])?;
    if rc_up != 0 {
        return Err(format!("compiler-free unpack failed: {err_up}"));
    }
    let (rc_vf, _, err_vf, _) = run_askel(&askel_bin, &tools_b, true, &["verify", "--all"])?;
    if rc_vf != 0 {
        return Err(format!("compiler-free verify --all failed: {err_vf}"));
    }

    // 6. Benchmark warm subprocess CLI latency (`N=5` median) with `.cwasm` AOT cache
    let _ = run_askel(&askel_bin, &tools_b, true, &["tool", "pipe", "sync_enc", "sync_dec", "--input", "ID?"])?;
    let mut list_times = Vec::with_capacity(5);
    let mut run_times = Vec::with_capacity(5);
    let mut pipe_times = Vec::with_capacity(5);
    for _ in 0..5 {
        let (rc1, _, e1, ms1) = run_askel(&askel_bin, &tools_b, true, &["tool", "list"])?;
        if rc1 != 0 {
            return Err(format!("tool list failed: {e1}"));
        }
        list_times.push(ms1);

        let (rc2, out2, e2, ms2) =
            run_askel(&askel_bin, &tools_b, true, &["tool", "run", "sync_enc", "--input", "ID?"])?;
        if rc2 != 0 || out2 != b"\xa5ID?" {
            return Err(format!("tool run sync_enc failed: rc={rc2} out={out2:?} err={e2}"));
        }
        run_times.push(ms2);

        let (rc3, out3, e3, ms3) = run_askel(
            &askel_bin,
            &tools_b,
            true,
            &["tool", "pipe", "sync_enc", "sync_dec", "--input", "ID?"],
        )?;
        if rc3 != 0 || out3 != b"ID?" {
            return Err(format!("tool pipe failed: rc={rc3} out={out3:?} err={e3}"));
        }
        pipe_times.push(ms3);
    }
    let list_med = median_ms(list_times);
    let run_med = median_ms(run_times);
    let pipe_med = median_ms(pipe_times);
    if list_med > 25.0 || run_med > 35.0 || pipe_med > 45.0 {
        return Err(format!(
            "CLI warm AOT latency regression: list={list_med:.2}ms (cap 25ms), run={run_med:.2}ms (cap 35ms), pipe={pipe_med:.2}ms (cap 45ms)"
        ));
    }

    // 7. Cryptographic `.cwasm` tamper + symlink rejection & automatic self-healing
    let store_b = WasmToolStore::open(tools_b.clone())?;
    let (enc_entry, _) = store_b.read_verified_entry_and_blob("sync_enc")?;
    let cwasm_path = tools_b.join("aot").join(format!("{}.cwasm", enc_entry.sha256));
    if !cwasm_path.is_file() {
        return Err(format!("missing cached cwasm {}", cwasm_path.display()));
    }
    let mut tampered = fs::read(&cwasm_path).map_err(|e| e.to_string())?;
    let last_idx = tampered.len() - 1;
    tampered[last_idx] ^= 0x55;
    fs::write(&cwasm_path, &tampered).map_err(|e| e.to_string())?;
    // Any dummy or real MAC key must reject tampered bytes; verify with real owner seed derived key:
    let owner_seed_hex = fs::read_to_string(tools_b.join("owner.key")).map_err(|e| e.to_string())?;
    let seed_vec = askel_runtime::sigil::decode_hex(owner_seed_hex.trim())?;
    let seed_arr: [u8; 32] = seed_vec.try_into().map_err(|_| "bad owner.key len".to_string())?;
    let mac_key = askel_serve::wasm_guest_shims::derive_aot_mac_key(&seed_arr);
    if read_authenticated_aot_cwasm(&tools_b.join("aot"), &mac_key, &enc_entry.sha256).is_some() {
        return Err("SECURITY FAIL: 1-byte tampered .cwasm passed HMAC-SHA256 authentication!".into());
    }
    // Running `sync_enc` must reject the tampered `.cwasm`, self-heal from signed `.wasm`, and succeed!
    let (rc_heal, out_heal, err_heal, _) =
        run_askel(&askel_bin, &tools_b, true, &["tool", "run", "sync_enc", "--input", "ID?"])?;
    if rc_heal != 0 || out_heal != b"\xa5ID?" {
        return Err(format!("self-heal after .cwasm tamper failed: rc={rc_heal} err={err_heal}"));
    }
    if read_authenticated_aot_cwasm(&tools_b.join("aot"), &mac_key, &enc_entry.sha256).is_none() {
        return Err("self-healed .cwasm failed authentication check".into());
    }

    // Symlink replacement must also be rejected via symlink_metadata + O_NOFOLLOW!
    let decoy = tmp.join("decoy.cwasm");
    fs::copy(&cwasm_path, &decoy).map_err(|e| e.to_string())?;
    fs::remove_file(&cwasm_path).map_err(|e| e.to_string())?;
    std::os::unix::fs::symlink(&decoy, &cwasm_path).map_err(|e| e.to_string())?;
    if read_authenticated_aot_cwasm(&tools_b.join("aot"), &mac_key, &enc_entry.sha256).is_some() {
        return Err("SECURITY FAIL: symlinked .cwasm was accepted instead of denied by O_NOFOLLOW!".into());
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "process maps hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1 PASS] list={list_med:.2}ms | run={run_med:.2}ms | pipe={pipe_med:.2}ms | exact/hex/empty/stderr_ratchet=OK | cwasm_hmac_tamper=REJECTED+HEALED | symlink_nofollow=REJECTED | rwxp=0 libcuda=0"
    );

    let receipt = json!({
        "milestone": "V62",
        "loc_audit": loc_map,
        "warm_cli_median_ms": {
            "tool_list": list_med,
            "tool_run_single": run_med,
            "tool_pipe_2stage": pipe_med,
        },
        "cwasm_tamper_rejected_and_healed": true,
        "cwasm_symlink_rejected": true,
        "rich_ratchet_assertions": ["exact_file", "hex", "empty_0b", "stderr_substr", "bytes_roundtrip_closure"],
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    });
    let receipt_path = "/tmp/v62-after.json";
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V62 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
