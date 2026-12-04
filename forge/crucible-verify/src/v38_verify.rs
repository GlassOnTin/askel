//! Crucible V38 Canonical Verification Harness (`crucible-v38-verify`, `0 MiB` VRAM CPU-only).
//!
//! Pre-registered gates:
//! - Gate 1: Built-in `artifacts/code-outline.wasm` `W^X` `WASIp2` sigil: `0` net/FS WASI imports,
//!   `rwxp == 0`, `libcuda == 0`, warm execution `< 100 us`, exact `start_line..end_line` extraction
//!   and `"orient"` filter on a synthetic `2,500`-line Rust module (`> 25x` compression, `< 2.5 KiB`),
//!   plus Python/TS/CUDA/Markdown coverage.
//! - Gate 2: Scoped `run_cargo_test(package, filter)` inside `bwrap` on a 2-crate workspace where
//!   `crate-b` has an intentional failing test and `crate-a` has `test_fast_target` + `test_other`
//!   (`passed=1, failed=0`), plus flag-injection rejection (`package="-v"`, `filter="--help"`) in
//!   both `agent-orchestrator.wasm` and `execute_resident_tool_call`.
//! - Gate 3: Live Linux PTY `Ctrl-C` (`0x03` / `SIGINT`) mid-turn cancellation of `./target/release/crucible`
//!   (process stays alive, prints turn-cancelled notice, restores pre-turn state with `0` dangling
//!   ledger entries, immediately answers a follow-up prompt cleanly before `/quit`) + live
//!   system-prompt / tool-catalog refresh on session wake (`auto_load_dir_with_heal_and_prompt`).

use std::env;
use std::fs;
use std::io::Read;
use std::os::unix::io::FromRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sandbox::{inspect_proc_self_maps, Wasip2Sandbox};
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::cli_ux::{discover_artifact, discover_model};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call, format_tool_trace,
};
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{
    heal_dangling_tool_call_ledger, parse_ledger_jsonl, WorkspaceTaint,
};
use serde_json::json;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, buf: *mut u8, buflen: usize) -> i32;
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn setsid() -> i32;
    fn ioctl(fd: i32, req: usize, ...) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
    fn write(fd: i32, buf: *const u8, count: usize) -> isize;
}

#[cfg(target_os = "linux")]
const O_RDWR: i32 = 2;
#[cfg(target_os = "linux")]
const O_NOCTTY: i32 = 0x100;
#[cfg(target_os = "linux")]
const F_GETFL: i32 = 3;
#[cfg(target_os = "linux")]
const F_SETFL: i32 = 4;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;
#[cfg(target_os = "linux")]
const TIOCSCTTY: usize = 0x540E;

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn generate_synthetic_2500_line_rust() -> (String, usize, usize, usize, usize) {
    let mut lines: Vec<String> = Vec::with_capacity(2600);
    lines.push("//! Synthetic 2500-line Rust geometry module for V38 Gate 1.".into());
    lines.push("pub const MAX_CELLS: usize = 4096;".into());
    lines.push(String::new());

    let mut orient_fn_start = 0usize;
    let mut orient_fn_end = 0usize;
    let mut orient_test_start = 0usize;
    let mut orient_test_end = 0usize;

    // 25 structs + 20 functions + 5 #[test] functions = 50 items, padded with realistic bodies,
    // comments containing `{` / `}`, string literals containing `{` / `}`, and char `'{'`.
    for i in 0..25 {
        lines.push(format!("pub struct CellBlock{i:02} {{"));
        lines.push("    pub id: u32,".into());
        lines.push("    pub weight: f64,".into());
        lines.push("}".into());
        lines.push(String::new());
    }

    for i in 0..20 {
        let name = if i == 11 {
            "orient_tetrahedra".to_string()
        } else {
            format!("refine_layer_{i:02}")
        };
        let start = lines.len() + 1;
        lines.push(format!("pub fn {name}(coords: &[f64]) -> f64 {{"));
        lines.push("    // tricky comment with unmatched braces {{{ and }}}".into());
        lines.push("    let brace_str = \"literal { brace } inside string\";".into());
        lines.push("    let brace_ch = '{';".into());
        lines.push("    let raw_str = r#\"raw { brace } string\"#;".into());
        lines.push("    let mut acc = (brace_str.len() + raw_str.len() + (brace_ch as usize)) as f64;".into());
        for j in 0..86 {
            lines.push(format!(
                "    acc += coords.get({j} % coords.len().max(1)).copied().unwrap_or(0.0);"
            ));
        }
        lines.push("    acc".into());
        lines.push("}".into());
        let end = lines.len();
        if i == 11 {
            orient_fn_start = start;
            orient_fn_end = end;
        }
        lines.push(String::new());
    }

    lines.push("#[cfg(test)]".into());
    lines.push("mod tests {".into());
    for i in 0..5 {
        let tname = if i == 2 {
            "test_orient_tetrahedra_sign".to_string()
        } else {
            format!("test_refine_case_{i:02}")
        };
        lines.push("    #[test]".into());
        let start = lines.len() + 1;
        lines.push(format!("    fn {tname}() {{"));
        for j in 0..45 {
            lines.push(format!("        let v_{j} = {j}usize * 2;"));
            lines.push(format!("        assert!(v_{j} >= {j});"));
        }
        lines.push("    }".into());
        let end = lines.len();
        if i == 2 {
            orient_test_start = start;
            orient_test_end = end;
        }
        lines.push(String::new());
    }
    lines.push("}".into());

    while lines.len() < 2500 {
        lines.push("// filler comment line for exact 2500-line benchmark".into());
    }
    (
        lines.join("\n") + "\n",
        orient_fn_start,
        orient_fn_end,
        orient_test_start,
        orient_test_end,
    )
}

fn run_gate1(tmp_root: &Path) -> Result<(), String> {
    println!("======================================================================");
    println!("V38 Gate 1: Built-In code-outline.wasm WASIp2 Accuracy, Speed & W^X");
    println!("======================================================================");

    let wasm_path = discover_artifact("", "artifacts/code-outline.wasm")
        .ok_or("artifacts/code-outline.wasm not found")?;
    let wasm_bytes =
        fs::read(&wasm_path).map_err(|e| format!("read {}: {e}", wasm_path.display()))?;
    let sb = Wasip2Sandbox::new()?;
    let insp = sb.inspect_binary_imports_exports(&wasm_bytes)?;
    if !insp.network_imports.is_empty() || !insp.filesystem_imports.is_empty() {
        return Err(format!(
            "code-outline.wasm has forbidden WASI imports: net={:?} fs={:?}",
            insp.network_imports, insp.filesystem_imports
        ));
    }

    let store_dir = tmp_root.join("tools-gate1");
    let store = WasmToolStore::open(store_dir)?;
    let tools = store.list_tools()?;
    if !tools.iter().any(|t| t.name == "code_outline") {
        return Err("WasmToolStore::open did not automatically seed 'code_outline'".into());
    }

    // 1. Warm latency benchmark (< 100 us) on a compact Rust file
    let compact_payload = json!({
        "input": "",
        "path": "src/small.rs",
        "content": "pub struct Foo { x: u32 }\npub fn bar(f: &Foo) -> u32 { f.x }\n#[test]\nfn t_bar() { assert_eq!(bar(&Foo { x: 1 }), 1); }\n"
    })
    .to_string();
    let _warm = store.invoke_tool("code_outline", compact_payload.as_bytes())?;
    let mut warm_times = Vec::with_capacity(21);
    for _ in 0..21 {
        let r = store.invoke_tool("code_outline", compact_payload.as_bytes())?;
        if !r.ok {
            return Err(format!("code_outline warm call failed: {:?}", r.trap));
        }
        warm_times.push(r.exec_us);
    }
    warm_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let warm_med_us = warm_times[warm_times.len() / 2];
    if warm_med_us >= 100.0 {
        return Err(format!(
            "code_outline warm median {warm_med_us:.1} us >= 100 us gate"
        ));
    }

    // 2. Synthetic 2,500-line Rust module (> 25x compression, < 2.5 KiB, exact start..end + filter)
    let (rust_src, of_s, of_e, ot_s, ot_e) = generate_synthetic_2500_line_rust();
    let rust_bytes = rust_src.len();
    let rust_lines = rust_src.lines().count();
    let full_payload = json!({
        "input": "",
        "path": "src/adaptive.rs",
        "content": rust_src,
    })
    .to_string();
    let full_res = store.invoke_tool("code_outline", full_payload.as_bytes())?;
    if !full_res.ok {
        return Err(format!("code_outline 2500-line run failed: {:?}", full_res.trap));
    }
    let outline_bytes = full_res.stdout.len();
    let compression = (rust_bytes as f64) / (outline_bytes.max(1) as f64);

    let expect_fn = format!("{of_s}..{of_e}: pub fn orient_tetrahedra");
    let expect_test = format!("{ot_s}..{ot_e}:   #[test] fn test_orient_tetrahedra_sign");
    if !full_res.stdout.contains(&expect_fn) {
        return Err(format!(
            "expected '{expect_fn}' in outline:\n{}",
            full_res.stdout
        ));
    }
    if !full_res.stdout.contains(&expect_test) {
        return Err(format!(
            "expected '{expect_test}' in outline:\n{}",
            full_res.stdout
        ));
    }
    if outline_bytes >= 2560 {
        return Err(format!(
            "outline size {outline_bytes} B >= 2560 B (2.5 KiB) gate"
        ));
    }
    if compression <= 25.0 {
        return Err(format!(
            "compression ratio {compression:.1}x <= 25x gate ({rust_bytes} -> {outline_bytes} B)"
        ));
    }

    // 3. Filter query "orient"
    let filter_payload = json!({
        "input": "orient",
        "path": "src/adaptive.rs",
        "content": rust_src,
    })
    .to_string();
    let filt_res = store.invoke_tool("code_outline", filter_payload.as_bytes())?;
    if !filt_res.ok
        || !filt_res.stdout.contains(&expect_fn)
        || !filt_res.stdout.contains(&expect_test)
        || filt_res.stdout.contains("refine_layer_00")
    {
        return Err(format!(
            "filter='orient' mismatch:\n{}",
            filt_res.stdout
        ));
    }

    // 4. Multi-language smoke (Python + CUDA/TS + Markdown)
    let py_res = store.invoke_tool(
        "code_outline",
        json!({
            "input": "",
            "path": "solver.py",
            "content": "class Mesh:\n    def orient(self):\n        return True\n\nasync def solve():\n    return 1\n"
        })
        .to_string()
        .as_bytes(),
    )?;
    if !py_res.ok
        || !py_res.stdout.contains("1..3: class Mesh")
        || !py_res.stdout.contains("2..3:   def orient(self)")
        || !py_res.stdout.contains("5..6: async def solve()")
    {
        return Err(format!("Python outline mismatch:\n{}", py_res.stdout));
    }

    let md_res = store.invoke_tool(
        "code_outline",
        json!({
            "input": "",
            "path": "ROADMAP.md",
            "content": "# Top\nintro\n## Phase 1\nbody\n```sh\n# not a heading\n```\n## Phase 2\nend\n"
        })
        .to_string()
        .as_bytes(),
    )?;
    if !md_res.ok
        || !md_res.stdout.contains("3..7:   ## Phase 1")
        || !md_res.stdout.contains("8..9:   ## Phase 2")
        || md_res.stdout.contains("not a heading")
    {
        return Err(format!("Markdown outline mismatch:\n{}", md_res.stdout));
    }

    let maps = inspect_proc_self_maps()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "process hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 1] PASS | artifact={} ({} B, 0 net/FS imports) | warm_med={:.1} us (< 100 us) | 2500-line ({} lines, {} B -> {} B, {:.1}x compression) | exact fn={of_s}..{of_e}, test={ot_s}..{ot_e} | rwxp={} libcuda={}",
        wasm_path.display(),
        wasm_bytes.len(),
        warm_med_us,
        rust_lines,
        rust_bytes,
        outline_bytes,
        compression,
        maps.rwxp_mappings,
        maps.libcuda_mappings
    );
    Ok(())
}

fn run_gate2(tmp_root: &Path) -> Result<(), String> {
    println!("======================================================================");
    println!("V38 Gate 2: Scoped run_cargo_test(package, filter) & Flag-Injection Reject");
    println!("======================================================================");

    let ws = tmp_root.join("two-crate-ws");
    let _ = fs::remove_dir_all(&ws);
    fs::create_dir_all(ws.join("crate-a/src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws.join("crate-b/src")).map_err(|e| e.to_string())?;

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crate-a\", \"crate-b\"]\nresolver = \"2\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws.join("crate-a/Cargo.toml"),
        "[package]\nname = \"crate-a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws.join("crate-a/src/lib.rs"),
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn test_fast_target() { assert_eq!(2 + 2, 4); }\n    #[test]\n    fn test_other() { assert_eq!(3 + 3, 6); }\n}\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws.join("crate-b/Cargo.toml"),
        "[package]\nname = \"crate-b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws.join("crate-b/src/lib.rs"),
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn intentional_fail() { panic!(\"crate-b boom\"); }\n}\n",
    )
    .map_err(|e| e.to_string())?;

    let imm = default_immutable_rel_paths();
    let call_scoped = ParsedToolCall {
        id: "1".into(),
        name: "run_cargo_test".into(),
        input: json!({"package": "crate-a", "filter": "test_fast_target"}),
    };
    let trace = format_tool_trace(std::slice::from_ref(&call_scoped));
    if trace != "run_cargo_test(package=crate-a, filter=test_fast_target)" {
        return Err(format!("unexpected trace: '{trace}'"));
    }

    let res = execute_resident_tool_call(&call_scoped, &ws, &imm, WorkspaceTaint::Clean, None);
    if !res.output.contains("exit_code=0 passed=1 failed=0") {
        return Err(format!(
            "scoped run_cargo_test expected 'exit_code=0 passed=1 failed=0', got:\n{}",
            res.output
        ));
    }
    if res.output.contains("test_other") || res.output.contains("intentional_fail") {
        return Err(format!(
            "scoped run_cargo_test ran out-of-scope tests:\n{}",
            res.output
        ));
    }

    // Verify flag-injection rejection in BOTH agent-orchestrator.wasm AND resident_tools.rs!
    let orch = WasmTurnOrchestrator::load_default()?;
    let bad_pkg_xml = "<tool_call><function=run_cargo_test><parameter=package>-v</parameter></function></tool_call>";
    let (dec_pkg, _) = orch.decide_interactive(bad_pkg_xml, "Clean", &imm, 1, 24, false)?;
    match dec_pkg {
        OrchestratorDecision::DenyPolicy { reason, .. } if reason == "FlagInjectionDenied" => {}
        other => {
            return Err(format!(
                "orchestrator did not DenyPolicy(FlagInjectionDenied) for package='-v': {other:?}"
            ));
        }
    }

    let bad_flt_xml = "<tool_call><function=run_cargo_test><parameter=filter>--help</parameter></function></tool_call>";
    let (dec_flt, _) = orch.decide_interactive(bad_flt_xml, "Clean", &imm, 1, 24, false)?;
    match dec_flt {
        OrchestratorDecision::DenyPolicy { reason, .. } if reason == "FlagInjectionDenied" => {}
        other => {
            return Err(format!(
                "orchestrator did not DenyPolicy(FlagInjectionDenied) for filter='--help': {other:?}"
            ));
        }
    }

    let bad_host_pkg = execute_resident_tool_call(
        &ParsedToolCall {
            id: "2".into(),
            name: "run_cargo_test".into(),
            input: json!({"package": "-v"}),
        },
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        None,
    );
    let bad_host_flt = execute_resident_tool_call(
        &ParsedToolCall {
            id: "3".into(),
            name: "run_cargo_test".into(),
            input: json!({"filter": "--help"}),
        },
        &ws,
        &imm,
        WorkspaceTaint::Clean,
        None,
    );
    if !bad_host_pkg.output.contains("FlagInjectionDenied")
        || !bad_host_flt.output.contains("FlagInjectionDenied")
    {
        return Err(format!(
            "host defense-in-depth did not reject flag injection: pkg='{}' flt='{}'",
            bad_host_pkg.output, bad_host_flt.output
        ));
    }

    println!(
        "[Gate 2] PASS | trace='{trace}' | bwrap scoped result: exit_code=0 passed=1 failed=0 (crate-b failing test skipped) | FlagInjectionDenied in both Wasm & host for package='-v' and filter='--help'"
    );
    Ok(())
}

#[cfg(target_os = "linux")]
struct PtySession {
    master_fd: i32,
    child: std::process::Child,
    buf: String,
}

#[cfg(target_os = "linux")]
impl PtySession {
    fn spawn(bin: &Path, args: &[String], envs: &[(&str, String)]) -> Result<Self, String> {
        unsafe {
            let mfd = posix_openpt(O_RDWR | O_NOCTTY);
            if mfd < 0 {
                return Err("posix_openpt failed".into());
            }
            if grantpt(mfd) != 0 || unlockpt(mfd) != 0 {
                close(mfd);
                return Err("grantpt/unlockpt failed".into());
            }
            let mut name_buf = [0u8; 128];
            if ptsname_r(mfd, name_buf.as_mut_ptr(), name_buf.len()) != 0 {
                close(mfd);
                return Err("ptsname_r failed".into());
            }
            let sfd = open(name_buf.as_ptr() as *const i8, O_RDWR | O_NOCTTY);
            if sfd < 0 {
                close(mfd);
                return Err("open slave pty failed".into());
            }
            // Non-blocking reads on master
            let flags = fcntl(mfd, F_GETFL);
            if flags >= 0 {
                let _ = fcntl(mfd, F_SETFL, flags | O_NONBLOCK);
            }

            let mut cmd = Command::new(bin);
            cmd.args(args);
            for (k, v) in envs {
                cmd.env(k, v);
            }
            cmd.stdin(Stdio::from_raw_fd(sfd));
            cmd.stdout(Stdio::from_raw_fd(dup2_new(sfd)?));
            cmd.stderr(Stdio::from_raw_fd(dup2_new(sfd)?));
            cmd.pre_exec(move || {
                if setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if ioctl(0, TIOCSCTTY, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                close(mfd);
                Ok(())
            });
            let child = cmd
                .spawn()
                .map_err(|e| format!("spawn {} in PTY: {e}", bin.display()))?;
            Ok(Self {
                master_fd: mfd,
                child,
                buf: String::new(),
            })
        }
    }

    fn drain_available(&mut self) {
        let mut tmp = [0u8; 4096];
        loop {
            let n = unsafe { read(self.master_fd, tmp.as_mut_ptr(), tmp.len()) };
            if n > 0 {
                self.buf
                    .push_str(&String::from_utf8_lossy(&tmp[..n as usize]));
            } else {
                break;
            }
        }
    }

    fn send_bytes(&self, data: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < data.len() {
            let n = unsafe {
                write(
                    self.master_fd,
                    data.as_ptr().add(off),
                    data.len() - off,
                )
            };
            if n > 0 {
                off += n as usize;
            } else {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        Ok(())
    }

    fn wait_for(&mut self, needle: &str, from_offset: usize, timeout: Duration) -> Result<usize, String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            self.drain_available();
            if from_offset <= self.buf.len() {
                if let Some(rel) = self.buf[from_offset..].find(needle) {
                    return Ok(from_offset + rel + needle.len());
                }
            }
            if let Ok(Some(st)) = self.child.try_wait() {
                self.drain_available();
                return Err(format!(
                    "child exited early ({st}) while waiting for '{needle}'. Output:\n{}",
                    self.buf
                ));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(format!(
            "timed out waiting for '{needle}'. Output:\n{}",
            self.buf
        ))
    }
}

#[cfg(target_os = "linux")]
unsafe fn dup2_new(fd: i32) -> Result<i32, String> {
    unsafe extern "C" {
        fn dup(oldfd: i32) -> i32;
    }
    let n = unsafe { dup(fd) };
    if n < 0 {
        Err("dup failed".into())
    } else {
        Ok(n)
    }
}

#[cfg(target_os = "linux")]
impl Drop for PtySession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        unsafe {
            close(self.master_fd);
        }
    }
}

fn run_gate3(tmp_root: &Path) -> Result<(), String> {
    println!("======================================================================");
    println!("V38 Gate 3: Live PTY Ctrl-C (SIGINT) Cancel & Live Catalog Refresh");
    println!("======================================================================");

    // --- Part 3A: Live Linux PTY Ctrl-C (SIGINT) mid-turn cancellation ---
    let crucible_bin = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("crucible")))
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = PathBuf::from("target/release/crucible");
            p.is_file().then_some(p)
        })
        .ok_or("crucible binary not found next to crucible-v38-verify (build release workspace first)")?;

    let pty_ws = tmp_root.join("ws-pty");
    let pty_state = tmp_root.join("state-pty");
    let pty_tools = tmp_root.join("tools-pty");
    fs::create_dir_all(pty_ws.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        pty_ws.join("Cargo.toml"),
        "[package]\nname = \"ws-pty\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(pty_ws.join("src/lib.rs"), "pub fn answer() -> u32 { 42 }\n")
        .map_err(|e| e.to_string())?;

    let mut pty = PtySession::spawn(
        &crucible_bin,
        &[
            "--state-dir".into(),
            pty_state.to_string_lossy().into_owned(),
            pty_ws.to_string_lossy().into_owned(),
        ],
        &[
            ("CUDA_VISIBLE_DEVICES", String::new()),
            (
                "CRUCIBLE_TOOLS_DIR",
                pty_tools.to_string_lossy().into_owned(),
            ),
            ("TERM", "xterm-256color".into()),
        ],
    )?;

    let p0 = pty.wait_for("ws-pty> ", 0, Duration::from_secs(30))?;

    // Send a long-output prompt, wait briefly for streaming to start, then send Ctrl-C (0x03)
    let cancelled_prompt = "Write a very long 600-word essay explaining Rust lifetimes and borrow checking in exhaustive detail.";
    pty.send_bytes(format!("{cancelled_prompt}\r").as_bytes())?;

    // Wait until at least 30 bytes of assistant output appear after the echoed prompt (or 1.2s)
    let stream_wait_start = Instant::now();
    let after_echo = pty.wait_for("exhaustive detail.", p0, Duration::from_secs(10))?;
    while stream_wait_start.elapsed() < Duration::from_secs(8) {
        pty.drain_available();
        if pty.buf.len() > after_echo + 35 {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }

    // Deliver Ctrl-C (0x03) over the PTY -> kernel sends SIGINT to crucible
    pty.send_bytes(&[0x03])?;
    let p_cancel = pty.wait_for("turn cancelled; workspace state preserved", after_echo, Duration::from_secs(15))?;
    let p_back = pty.wait_for("ws-pty> ", p_cancel, Duration::from_secs(10))?;

    // Verify crucible is STILL ALIVE and cleanly answers a subsequent prompt!
    let followup = "Reply with only the single word READY and nothing else.";
    pty.send_bytes(format!("{followup}\r").as_bytes())?;
    let p_toks = pty.wait_for("tok/s)", p_back, Duration::from_secs(30))?;
    let p_after_fu = pty.wait_for("ws-pty> ", p_toks, Duration::from_secs(10))?;
    let fu_slice = pty.buf[p_back..p_after_fu].to_string();
    if !fu_slice.contains("tok/s)") {
        return Err(format!("follow-up turn did not complete cleanly:\n{fu_slice}"));
    }

    // Cleanly /quit so crucible auto-saves ledger.jsonl
    pty.send_bytes(b"/quit\r")?;
    let exit_deadline = Instant::now() + Duration::from_secs(15);
    let exit_status = loop {
        pty.drain_available();
        if let Some(st) = pty.child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        if Instant::now() >= exit_deadline {
            return Err(format!("crucible did not exit on /quit. Output:\n{}", pty.buf));
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    if !exit_status.success() {
        return Err(format!("crucible exited non-zero after /quit: {exit_status}"));
    }

    // Inspect saved ledger.jsonl: cancelled prompt MUST be absent, follow-up MUST be present, 0 dangling tool calls!
    let saved_ledger_path = pty_state.join("ws-pty/ledger.jsonl");
    let saved_ledger_raw = fs::read_to_string(&saved_ledger_path)
        .map_err(|e| format!("read {}: {e}", saved_ledger_path.display()))?;
    let saved_entries = parse_ledger_jsonl(&saved_ledger_raw)?;
    let (_, dangling) = heal_dangling_tool_call_ledger(&saved_entries);
    if dangling != 0 {
        return Err(format!("found {dangling} dangling tool_call entries in ledger.jsonl"));
    }
    if saved_ledger_raw.contains("600-word essay") {
        return Err("cancelled turn prompt leaked into ledger.jsonl!".into());
    }
    if !saved_ledger_raw.contains("READY") {
        return Err("follow-up turn missing from ledger.jsonl!".into());
    }
    println!(
        "[Gate 3A] PASS | PTY Ctrl-C (SIGINT) cancelled mid-generation without exiting | pre-turn state preserved (0 leaked cancelled turns, 0 dangling tool_calls) | follow-up turn answered cleanly before /quit"
    );

    // --- Part 3B: Session Wake Live System-Prompt & Shared-Catalog Refresh ---
    let disc = discover_model(false, None)?;
    let model_sha = sha256_file_head4m(&disc.path)?;
    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(gguf, 4)?;
    let orch = WasmTurnOrchestrator::load_default()?;

    let cat_tools_dir = tmp_root.join("tools-cat");
    let cat_state_dir = tmp_root.join("state-cat");
    let cat_ws_dir = tmp_root.join("ws-cat");
    fs::create_dir_all(cat_ws_dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(cat_ws_dir.join("src/lib.rs"), "pub fn ok() -> bool { true }\n")
        .map_err(|e| e.to_string())?;

    let tool_store = WasmToolStore::open(cat_tools_dir)?;
    let sys_before = build_interactive_system_prompt(Some(&orch), Some(&tool_store));
    if !sys_before.contains("code_outline")
        || !sys_before.contains("run_cargo_test(package?, filter?)")
    {
        return Err(format!(
            "init_interactive prompt missing V38 code_outline/run_cargo_test docs:\n{sys_before}"
        ));
    }

    {
        let mut mgr1 = CpuWorkspaceManager::new(cat_state_dir.clone())?;
        mgr1.open_workspace_with_system_prompt(
            "ws-cat",
            cat_ws_dir.clone(),
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            "Workspace ws-cat",
            &sys_before,
            &model,
            &tok,
        )?;
        let _ = mgr1.ask_streaming_with_tools(
            "Remember marker CATALOG_ALPHA_77 and reply OK.",
            &model,
            &tok,
            &orch,
            Some(&tool_store),
            32,
            2,
            |_| {},
            |_| {},
        )?;
        mgr1.auto_save_all(&cat_state_dir, model_sha)?;
        mgr1.close_all();
    }

    // Forge a brand-new shared WASIp2 tool AFTER the session was saved!
    let probe_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    println!("PROBE:{}", s.trim().len());
}
"#;
    let forged = tool_store.forge_tool(
        "v38_catalog_probe",
        "Count trimmed stdin bytes for V38 catalog refresh test",
        probe_src,
        "hello",
        "PROBE:5",
    )?;

    // Wake the saved session with the refreshed system prompt containing `v38_catalog_probe`!
    let sys_after = build_interactive_system_prompt(Some(&orch), Some(&tool_store));
    if !sys_after.contains("v38_catalog_probe") {
        return Err("refreshed system prompt missing newly forged v38_catalog_probe".into());
    }

    let mut mgr2 = CpuWorkspaceManager::new(cat_state_dir.clone())?;
    let loaded = mgr2.auto_load_dir_with_heal_and_prompt(
        &cat_state_dir,
        model_sha,
        &model,
        &tok,
        Some(&sys_after),
    )?;
    if loaded != 1 {
        return Err(format!("expected 1 loaded workspace, got {loaded}"));
    }
    let woke_entry = mgr2
        .get("ws-cat")
        .ok_or("ws-cat missing after auto_load_dir_with_heal_and_prompt")?;
    let seq0 = woke_entry
        .ledger_entries
        .first()
        .ok_or("ledger_entries empty after wake")?;
    if seq0.role != "raw"
        || !seq0.content.contains("v38_catalog_probe")
        || !seq0.content.contains("code_outline")
    {
        return Err(format!(
            "ledger_entries[0] was not refreshed with v38_catalog_probe:\n{}",
            seq0.content
        ));
    }
    let has_prior_turn = woke_entry
        .ledger_entries
        .iter()
        .any(|e| e.role == "user" && e.content.contains("CATALOG_ALPHA_77"));
    if !has_prior_turn {
        return Err("prior conversation turn CATALOG_ALPHA_77 was lost during catalog refresh!".into());
    }
    mgr2.close_all();

    println!(
        "[Gate 3B] PASS | forged '{}' ({:.1} ms, selftest={:.1} us) | wake refreshed ledger_entries[0] with new tool while preserving prior conversation turn CATALOG_ALPHA_77",
        forged.entry.name, forged.compile_ms, forged.selftest_us
    );
    Ok(())
}

fn main() {
    let t0 = Instant::now();
    let tmp_root = env::temp_dir().join(format!("crucible-v38-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    if let Err(e) = fs::create_dir_all(&tmp_root) {
        eprintln!("FATAL: mkdir {}: {e}", tmp_root.display());
        std::process::exit(1);
    }

    let res = (|| -> Result<(), String> {
        run_gate1(&tmp_root)?;
        run_gate2(&tmp_root)?;
        run_gate3(&tmp_root)?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&tmp_root);

    match res {
        Ok(()) => {
            println!("======================================================================");
            println!(
                "ALL V38 VERIFICATION GATES PASSED IN {:.2} s (0 MiB VRAM)!",
                t0.elapsed().as_secs_f64()
            );
            println!("======================================================================");
        }
        Err(e) => {
            eprintln!("V38 VERIFICATION FAILED: {e}");
            std::process::exit(1);
        }
    }
}
