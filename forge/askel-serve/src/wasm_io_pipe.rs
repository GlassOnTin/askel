//! Generic model-agnostic `WASIp2` REPL I/O pipes (`/pipe`, `/listen`) and standalone
//! `askel tool` CLI subcommands (`list`, `find`, `pipe`, `inspect`, `import`, `run`, `rollback`, `blob-put`, `blobs`).
//!
//! Keeps Askel 100% free of built-in speech/TTS/STT/protocol dependencies while letting a user
//! attach any verified `.wasm` component as "ears" (`hw:mic` -> `ears.wasm` -> prompt) or "voice"
//! (assistant reply -> `voice.wasm` -> `hw:pcm`), or run/import external `.wasm` tools standalone
//! at `0 MiB` GPU VRAM (`V54`).

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

use askel_runtime::sandbox::WasmResourceLimits;
use crate::workspace_mux::WorkspaceTaint;

use crate::hw_bus::{is_hw_bus_spec, open_linux_hw_bus};
use crate::hw_trace::RecordingHwBus;
use crate::wasm_cartridge::{
    export_cartridge_file, format_cartridge_inspection, format_verify_receipts,
    import_cartridge_file, inspect_cartridge_file, verify_all_tool_proofs, verify_tool_proofs,
};
use crate::wasm_laws::{
    check_pipe_compatibility, hoogle_search_tools, run_quickcheck_registered, ArrowSig,
    QuickCheckLaw,
};
use crate::wasm_tool_store::{validate_tool_name, WasmToolStore, WasmToolTestCase};

/// One bound `.wasm` I/O endpoint (`tool` name + optional `hw:*` capability grant).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeEndpoint {
    pub tool: String,
    pub hw_spec: Option<String>,
}

impl PipeEndpoint {
    /// Parse `"<tool>"` or `"<tool>@<hw_spec>"` or `("<tool>", Some("<hw_spec>"))`.
    pub fn parse(tool_or_spec: &str, explicit_hw: Option<&str>) -> Result<Self, String> {
        let (tool_raw, inline_hw) = match tool_or_spec.trim().split_once('@') {
            Some((t, h)) => (t.trim(), Some(h.trim())),
            None => (tool_or_spec.trim(), None),
        };
        validate_tool_name(tool_raw)?;
        let hw_opt = explicit_hw.map(str::trim).or(inline_hw).filter(|s| !s.is_empty());
        if let Some(hw) = hw_opt {
            if !is_hw_bus_spec(hw) {
                return Err(format!(
                    "InvalidHwSpec: '{hw}' is not a valid capability spec (expected e.g. hw:pcm, hw:mic, hw:serial, hw:usb)"
                ));
            }
        }
        Ok(Self {
            tool: tool_raw.to_string(),
            hw_spec: hw_opt.map(str::to_string),
        })
    }

    pub fn display_label(&self) -> String {
        match &self.hw_spec {
            Some(hw) => format!("{} ({hw})", self.tool),
            None => self.tool.clone(),
        }
    }
}

/// Interactive `/pipe` and `/listen` actions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipeSubcommand {
    Status,
    SetIn(Option<PipeEndpoint>),
    SetOut(Option<PipeEndpoint>),
    ClearAll,
    Listen(String),
}

/// Session-scoped `.wasm` input/output pipe bindings (`0` built-in speech/protocol assumptions).
#[derive(Debug, Clone, Default)]
pub struct ReplIoPipes {
    pub in_pipe: Option<PipeEndpoint>,
    pub out_pipe: Option<PipeEndpoint>,
}

impl ReplIoPipes {
    pub fn from_cli_specs(
        pipe_in: Option<&str>,
        pipe_out: Option<&str>,
    ) -> Result<Self, String> {
        let in_pipe = match pipe_in {
            Some(s) if !s.trim().is_empty() => Some(PipeEndpoint::parse(s, None)?),
            _ => None,
        };
        let out_pipe = match pipe_out {
            Some(s) if !s.trim().is_empty() => Some(PipeEndpoint::parse(s, None)?),
            _ => None,
        };
        Ok(Self { in_pipe, out_pipe })
    }

    pub fn format_status(&self) -> String {
        let in_s = self
            .in_pipe
            .as_ref()
            .map(PipeEndpoint::display_label)
            .unwrap_or_else(|| "off".into());
        let out_s = self
            .out_pipe
            .as_ref()
            .map(PipeEndpoint::display_label)
            .unwrap_or_else(|| "off".into());
        format!("wasm io pipes · in={in_s} · out={out_s} (use `/listen` to capture via in-pipe)")
    }

    pub fn apply_subcommand(
        &mut self,
        store: Option<&WasmToolStore>,
        sub: &PipeSubcommand,
    ) -> Result<String, String> {
        match sub {
            PipeSubcommand::Status => Ok(self.format_status()),
            PipeSubcommand::ClearAll => {
                self.in_pipe = None;
                self.out_pipe = None;
                Ok(self.format_status())
            }
            PipeSubcommand::SetIn(ep_opt) => {
                if let (Some(st), Some(ep)) = (store, ep_opt.as_ref()) {
                    if !st.has_tool(&ep.tool) {
                        return Err(format!(
                            "WASIp2 tool '{}' is not registered (use `/tools` or `askel tool import`)",
                            ep.tool
                        ));
                    }
                }
                self.in_pipe = ep_opt.clone();
                Ok(self.format_status())
            }
            PipeSubcommand::SetOut(ep_opt) => {
                if let (Some(st), Some(ep)) = (store, ep_opt.as_ref()) {
                    if !st.has_tool(&ep.tool) {
                        return Err(format!(
                            "WASIp2 tool '{}' is not registered (use `/tools` or `askel tool import`)",
                            ep.tool
                        ));
                    }
                }
                self.out_pipe = ep_opt.clone();
                Ok(self.format_status())
            }
            PipeSubcommand::Listen(_) => Ok(String::new()),
        }
    }

    /// Invoke `self.in_pipe` (`stdin_seed -> tool.wasm -> prompt text`), enforcing `Clean` taint
    /// whenever `hw_spec` is attached.
    pub fn capture_prompt(
        &self,
        store: Option<&WasmToolStore>,
        stdin_seed: &str,
        taint: WorkspaceTaint,
    ) -> Result<(String, String), String> {
        let store = store.ok_or_else(|| "shared WASIp2 tool store unavailable".to_string())?;
        let ep = self.in_pipe.as_ref().ok_or_else(|| {
            "no input WASIp2 pipe configured (set via `/pipe in <tool> [hw:mic]` first)".to_string()
        })?;
        let hw = match &ep.hw_spec {
            Some(spec) => {
                if taint != WorkspaceTaint::Clean {
                    return Err(
                        "TaintEscalationDenied: UntrustedExternal workspace cannot invoke hardware input pipe"
                            .into(),
                    );
                }
                Some(open_linux_hw_bus(spec))
            }
            None => None,
        };
        let out = store.invoke_tool_with_options(
            &ep.tool,
            &[],
            stdin_seed.as_bytes(),
            WasmResourceLimits::compute(),
            hw,
        )?;
        if !out.ok {
            return Err(format!(
                "input pipe '{}' failed: trap={:?} stderr={}",
                ep.tool, out.trap, out.stderr
            ));
        }
        let text = out.stdout.trim().to_string();
        if text.is_empty() {
            return Err(format!("input pipe '{}' returned empty text", ep.tool));
        }
        Ok((ep.tool.clone(), text))
    }

    /// Pipe an assistant turn's plain-text reply into `self.out_pipe` (`reply -> tool.wasm`),
    /// enforcing `Clean` taint whenever `hw_spec` is attached.
    pub fn emit_reply(
        &self,
        store: Option<&WasmToolStore>,
        reply_text: &str,
        taint: WorkspaceTaint,
    ) -> Result<Option<(String, Vec<u8>)>, String> {
        let Some(ref ep) = self.out_pipe else {
            return Ok(None);
        };
        let trimmed = reply_text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let store = store.ok_or_else(|| "shared WASIp2 tool store unavailable".to_string())?;
        let hw = match &ep.hw_spec {
            Some(spec) => {
                if taint != WorkspaceTaint::Clean {
                    return Err(
                        "TaintEscalationDenied: UntrustedExternal workspace cannot invoke hardware output pipe"
                            .into(),
                    );
                }
                Some(open_linux_hw_bus(spec))
            }
            None => None,
        };
        let out = store.invoke_tool_with_options(
            &ep.tool,
            &[],
            trimmed.as_bytes(),
            WasmResourceLimits::compute(),
            hw,
        )?;
        if !out.ok {
            return Err(format!(
                "output pipe '{}' failed: trap={:?} stderr={}",
                ep.tool, out.trap, out.stderr
            ));
        }
        Ok(Some((ep.tool.clone(), out.stdout_bytes)))
    }
}

/// Standalone `askel tool ...` CLI dispatcher (`0 MiB` GPU VRAM, no model load required).
pub fn run_tool_cli_subcommand(
    store: &WasmToolStore,
    args: &[String],
    passthrough: &[String],
) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    if matches!(sub, "-h" | "--help" | "help") {
        let topic = args.get(1).map(String::as_str);
        if let Some(txt) = crate::wasm_guest_shims::format_tool_cli_help(topic) {
            print!("{txt}");
            return Ok(());
        }
        return Err(format!("unknown `askel tool help` topic '{}'", topic.unwrap_or("")));
    }
    if passthrough.is_empty() && args[1..].iter().any(|a| a == "-h" || a == "--help") {
        if let Some(txt) = crate::wasm_guest_shims::format_tool_cli_help(Some(sub)) {
            print!("{txt}");
            return Ok(());
        }
    }
    match sub {
        "sdk" | "wit" => {
            print!("{}", crate::wasm_guest_shims::format_guest_sdk_reference());
            Ok(())
        }
        "rm" | "delete" | "remove" => {
            let mut target: Option<&str> = None;
            let mut force = false;
            for a in &args[1..] {
                match a.as_str() {
                    "--force" | "-f" => force = true,
                    other if target.is_none() => target = Some(other),
                    other => return Err(format!("unexpected arg '{other}'; usage: askel tool rm <name> [--force]")),
                }
            }
            let name = target.ok_or_else(|| "usage: askel tool rm <name> [--force]".to_string())?;
            let removed = store.remove_tool(name, force)?;
            println!("removed {} (v{}, {})", removed.name, removed.version, &removed.sha256[..12]);
            Ok(())
        }
        "list" | "ls" => {
            let tools = store.list_tools()?;
            if tools.is_empty() {
                println!("0 shared WASIp2 tools in {}", store.root_dir().display());
            } else {
                println!(
                    "shared WASIp2 tools ({} in {}):",
                    tools.len(),
                    store.root_dir().display()
                );
                for t in tools {
                    let short = &t.sha256[..t.sha256.len().min(12)];
                    let sig = ArrowSig::infer_for_entry(&t, None);
                    println!(
                        "  {:<20} v{:<2} {:<14} {short}  {:>7} B  {:>2} test(s)  {}",
                        t.name,
                        t.version,
                        sig.to_string(),
                        t.byte_len,
                        t.test_cases.len(),
                        t.description
                    );
                }
            }
            Ok(())
        }
        "inspect" => {
            let (name, s_line, e_line) = crate::wasm_guest_shims::parse_inspect_cli_args(args)?;
            if name.ends_with(".ask") || name.ends_with(".crb") || Path::new(&name).is_file() {
                let insp = inspect_cartridge_file(Path::new(&name))?;
                print!("{}", format_cartridge_inspection(&insp));
                return Ok(());
            }
            let report = store.format_tool_inspection(&name, s_line, e_line)?;
            print!("{report}");
            Ok(())
        }
        "history" | "versions" => {
            let name = args.get(1).ok_or_else(|| "usage: askel tool history <name>".to_string())?;
            print!("{}", crate::wasm_guest_shims::format_tool_history(store, name)?);
            Ok(())
        }
        "rollback" => {
            let name = args
                .get(1)
                .ok_or_else(|| "usage: askel tool rollback <name> [--to <sha256_prefix>]".to_string())?;
            let target_pfx = if args.get(2).map(String::as_str) == Some("--to") {
                Some(args.get(3).ok_or_else(|| "usage: askel tool rollback <name> --to <sha256_prefix>".to_string())?.as_str())
            } else {
                args.get(2).map(String::as_str)
            };
            let restored = crate::wasm_guest_shims::rollback_tool_to_prefix(store, name, target_pfx)?;
            let short = &restored.sha256[..restored.sha256.len().min(12)];
            println!(
                "rolled back {} -> v{} ({short}, {} B)",
                restored.name, restored.version, restored.byte_len
            );
            Ok(())
        }
        "import" => {
            let name = args.get(1).ok_or_else(|| {
                "usage: askel tool import <name> <file.wasm> [--desc <text>] [--test-in <s1> --test-expect <s2>]"
                    .to_string()
            })?;
            let file_s = args.get(2).ok_or_else(|| {
                "usage: askel tool import <name> <file.wasm> [--desc <text>]".to_string()
            })?;
            let mut desc = format!("Imported WASIp2 component {name}");
            let mut sig_opt: Option<String> = None;
            let mut test_in: Option<String> = None;
            let mut test_exp: Option<String> = None;
            let mut idx = 3usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--desc" | "-d" if idx + 1 < args.len() => {
                        desc = args[idx + 1].clone();
                        idx += 2;
                    }
                    "--sig" if idx + 1 < args.len() => {
                        sig_opt = Some(args[idx + 1].clone());
                        idx += 2;
                    }
                    "--test-in" if idx + 1 < args.len() => {
                        test_in = Some(args[idx + 1].clone());
                        idx += 2;
                    }
                    "--test-expect" if idx + 1 < args.len() => {
                        test_exp = Some(args[idx + 1].clone());
                        idx += 2;
                    }
                    other => {
                        desc = args[idx..].join(" ");
                        let _ = other;
                        break;
                    }
                }
            }
            desc = crate::wasm_guest_shims::apply_explicit_sig_prefix(sig_opt.as_deref(), &desc)?;
            let cases = match (test_in, test_exp) {
                (Some(inp), Some(exp)) => vec![WasmToolTestCase {
                    input: inp,
                    expected_output_substr: exp,
                }],
                (Some(inp), None) => vec![WasmToolTestCase {
                    input: inp,
                    expected_output_substr: String::new(),
                }],
                _ => Vec::new(),
            };
            let out = store.import_wasm_file(name, &desc, Path::new(file_s), &cases)?;
            let short = &out.entry.sha256[..out.entry.sha256.len().min(12)];
            println!(
                "imported {} v{} ({short}, {} B, aot={:.1} ms, net_imports=0, fs_imports=0)",
                out.entry.name, out.entry.version, out.entry.byte_len, out.aot_ms
            );
            Ok(())
        }
        "run" => {
            let name = args.get(1).ok_or_else(|| {
                "usage: askel tool run <name> [--hw <spec>] [--record <trace.hwjsonl>] [--compute] [--input <text>] [-- <args...>]"
                    .to_string()
            })?;
            let mut hw_spec: Option<String> = None;
            let mut record_trace: Option<PathBuf> = None;
            let mut compute = false;
            let mut explicit_input: Option<Vec<u8>> = None;
            let mut out_file: Option<PathBuf> = None;
            let mut tool_args: Vec<String> = Vec::new();
            let mut idx = 2usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--hw" if idx + 1 < args.len() => {
                        let raw = args[idx + 1].trim();
                        let norm = if raw.starts_with("replay:") { format!("hw:{raw}") } else { raw.to_string() };
                        hw_spec = Some(norm);
                        idx += 2;
                    }
                    "--record" if idx + 1 < args.len() => {
                        record_trace = Some(PathBuf::from(&args[idx + 1]));
                        idx += 2;
                    }
                    "--compute" => {
                        compute = true;
                        idx += 1;
                    }
                    "--input" if idx + 1 < args.len() => {
                        explicit_input = Some(crate::wasm_guest_shims::resolve_cli_input_arg(&args[idx + 1])?);
                        idx += 2;
                    }
                    "--input-file" | "-i" if idx + 1 < args.len() => {
                        explicit_input = Some(std::fs::read(&args[idx + 1]).map_err(|e| format!("read '{}': {e}", args[idx + 1]))?);
                        idx += 2;
                    }
                    "--output" | "-o" if idx + 1 < args.len() => {
                        out_file = Some(PathBuf::from(&args[idx + 1]));
                        idx += 2;
                    }
                    other => {
                        tool_args.push(other.to_string());
                        idx += 1;
                    }
                }
            }
            tool_args.extend(passthrough.iter().cloned());
            let is_no_input = store
                .inspect_tool(name)
                .ok()
                .is_some_and(|i| ArrowSig::infer_for_entry(&i.entry, None).input == "unit");
            let stdin_bytes = match explicit_input {
                Some(b) => b,
                None => crate::wasm_guest_shims::read_cli_stdin_smart(is_no_input)?,
            };
            let hw_cap = match hw_spec {
                Some(ref spec) => {
                    if !is_hw_bus_spec(spec) {
                        return Err(format!("invalid --hw spec '{spec}'"));
                    }
                    let base = open_linux_hw_bus(spec);
                    if let Some(rec_path) = record_trace {
                        Some(RecordingHwBus::wrap(base, rec_path)?
                            as std::sync::Arc<dyn askel_runtime::sandbox::HwBusCapability>)
                    } else {
                        Some(base)
                    }
                }
                None => {
                    if record_trace.is_some() {
                        return Err("--record <trace.hwjsonl> requires --hw <spec>".into());
                    }
                    None
                }
            };
            let limits = if compute {
                WasmResourceLimits::compute()
            } else {
                WasmResourceLimits {
                    max_fuel: 100_000_000,
                    max_memory_mib: 64,
                    max_wall_ms: 5_000,
                }
            };
            let arg_refs: Vec<&str> = tool_args.iter().map(String::as_str).collect();
            let res =
                store.invoke_tool_with_options(name, &arg_refs, &stdin_bytes, limits, hw_cap)?;
            if !res.stderr.is_empty() {
                eprintln!("{}", res.stderr);
            }
            if !res.ok {
                return Err(format!(
                    "tool '{name}' failed: trap={:?}",
                    res.trap.unwrap_or_else(|| "unknown".into())
                ));
            }
            if let Some(dst) = out_file {
                std::fs::write(&dst, &res.stdout_bytes)
                    .map_err(|e| format!("write '{}': {e}", dst.display()))?;
                return Ok(());
            }
            let mut out = io::stdout();
            out.write_all(&res.stdout_bytes)
                .map_err(|e| format!("write stdout: {e}"))?;
            if !res.stdout_bytes.is_empty()
                && !res.stdout_bytes.ends_with(b"\n")
                && out.is_terminal()
            {
                let _ = out.write_all(b"\n");
            }
            let _ = out.flush();
            Ok(())
        }
        "blob-put" => {
            let mut quiet = false;
            let mut file_opt: Option<&str> = None;
            for a in &args[1..] {
                match a.as_str() {
                    "-q" | "--quiet" => quiet = true,
                    other if file_opt.is_none() => file_opt = Some(other),
                    other => return Err(format!("unexpected arg '{other}'; usage: askel tool blob-put [-q] <path>")),
                }
            }
            let file_s = file_opt.ok_or_else(|| "usage: askel tool blob-put [-q] <path>".to_string())?;
            let info = store.cas().put_file(Path::new(file_s))?;
            if quiet {
                println!("{}", info.sha256);
            } else {
                println!("{}  {} B", info.sha256, info.byte_len);
            }
            Ok(())
        }
        "blobs" => {
            let list = store.cas().list_blobs()?;
            if list.is_empty() {
                println!("0 CAS blobs in {}", store.cas().cas_dir().display());
            } else {
                for b in list {
                    println!("  {}  {:>10} B", b.sha256, b.byte_len);
                }
            }
            Ok(())
        }
        "verify" => run_verify_cli(store, &args[1..]),
        "find" | "hoogle" => {
            let query = args[1..].join(" ");
            let hits = hoogle_search_tools(store, &query)?;
            if hits.is_empty() {
                println!("0 WASIp2 tools matching '{query}'");
            } else {
                for (t, sig) in hits {
                    println!(
                        "  {:<20} :: {:<14} v{:<2}  {}",
                        t.name,
                        sig.to_string(),
                        t.version,
                        t.description
                    );
                }
            }
            Ok(())
        }
        "pipe" => {
            let mut chain: Vec<String> = Vec::new();
            let mut explicit_input: Option<Vec<u8>> = None;
            let mut out_file: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--input" if i + 1 < args.len() => {
                        explicit_input = Some(crate::wasm_guest_shims::resolve_cli_input_arg(&args[i + 1])?);
                        i += 2;
                    }
                    "--input-file" | "-i" if i + 1 < args.len() => {
                        explicit_input = Some(std::fs::read(&args[i + 1]).map_err(|e| format!("read '{}': {e}", args[i + 1]))?);
                        i += 2;
                    }
                    "--output" | "-o" if i + 1 < args.len() => {
                        out_file = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => {
                        chain.push(args[i].clone());
                        i += 1;
                    }
                }
            }
            if chain.len() < 2 {
                return Err(
                    "usage: askel tool pipe <tool1> <tool2> [tool3...] [--input <text|@file>] [--input-file <path>] [-o <path>]".into(),
                );
            }
            let mut sigs = Vec::with_capacity(chain.len());
            for tname in &chain {
                let (entry, _, wasm_bytes, _) = store.read_verified_tool_bundle(tname)?;
                sigs.push(ArrowSig::infer_for_entry(&entry, Some(&wasm_bytes)));
            }
            for w in 0..(chain.len() - 1) {
                check_pipe_compatibility(&chain[w], &sigs[w], &chain[w + 1], &sigs[w + 1])?;
            }
            let first_no_input = sigs.first().is_some_and(|s| s.input == "unit");
            let mut cur_bytes = match explicit_input {
                Some(b) => b,
                None => crate::wasm_guest_shims::read_cli_stdin_smart(first_no_input)?,
            };
            for tname in &chain {
                let res = store.invoke_tool_with_options(
                    tname, &[], &cur_bytes, WasmResourceLimits::compute(), None,
                )?;
                if !res.ok {
                    return Err(format!("pipe stage '{tname}' trapped: {:?}", res.trap));
                }
                cur_bytes = res.stdout_bytes;
            }
            if let Some(dst) = out_file {
                std::fs::write(&dst, &cur_bytes).map_err(|e| format!("write '{}': {e}", dst.display()))?;
                return Ok(());
            }
            let mut out = io::stdout();
            out.write_all(&cur_bytes)
                .map_err(|e| format!("write stdout: {e}"))?;
            if !cur_bytes.is_empty() && !cur_bytes.ends_with(b"\n") && out.is_terminal() {
                let _ = out.write_all(b"\n");
            }
            let _ = out.flush();
            Ok(())
        }
        "forge" => run_forge_cli(store, &args[1..]),
        "pack" | "export" => run_pack_cli(store, &args[1..]),
        "unpack" | "import-cartridge" => run_unpack_cli(store, &args[1..]),
        "inspect-cartridge" | "cartridge" => run_cartridge_cli(store, &args[1..]),
        other => Err(format!(
            "unknown `askel tool` subcommand '{other}' (expected: list, find, forge, sdk, pipe, inspect, history, verify, pack, unpack, import, run, rollback, rm, blob-put, blobs)"
        )),
    }
}

/// Forge a zero-`rustc` kernel (`pipe:`, `stream:`, `shader:`) or Rust `.wasm` tool from the CLI (`0 MiB` VRAM).
pub fn run_forge_cli(store: &WasmToolStore, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", crate::wasm_guest_shims::format_tool_cli_help(Some("forge")).unwrap_or(""));
        return Ok(());
    }
    let usage = "usage: askel tool forge <name> <source_or_@file> [--desc <text>] [--sig <in->out>] [--test-in <s1> --test-expect <s2>]... [--quickcheck <law>] (run `askel tool forge --help` or `askel tool sdk`)";
    let name = args.first().ok_or_else(|| usage.to_string())?;
    let raw_src = args.get(1).ok_or_else(|| usage.to_string())?;
    let source = if let Some(file_p) = raw_src.strip_prefix('@') {
        std::fs::read_to_string(file_p).map_err(|e| format!("read '{file_p}': {e}"))?
    } else if !raw_src.contains('\n') && (raw_src.ends_with(".rs") || Path::new(raw_src).is_file()) {
        return Err(format!(
            "source argument '{raw_src}' looks like a file path; prefix it with '@' to compile from disk: `askel tool forge {name} @{raw_src} ...`"
        ));
    } else {
        raw_src.clone()
    };
    let mut desc = String::new();
    let mut sig_opt: Option<String> = None;
    let mut cases: Vec<WasmToolTestCase> = Vec::new();
    let mut pending_in: Option<String> = None;
    let mut quickcheck: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--desc" | "--description" | "-d" if i + 1 < args.len() => {
                desc = args[i + 1].clone();
                i += 2;
            }
            "--sig" if i + 1 < args.len() => {
                sig_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--test-in" if i + 1 < args.len() => {
                if let Some(prev) = pending_in.replace(args[i + 1].clone()) {
                    cases.push(WasmToolTestCase { input: prev, expected_output_substr: String::new() });
                }
                i += 2;
            }
            "--test-expect" if i + 1 < args.len() => {
                let inp = pending_in.take().unwrap_or_default();
                cases.push(WasmToolTestCase { input: inp, expected_output_substr: args[i + 1].clone() });
                i += 2;
            }
            "--quickcheck" | "--law" if i + 1 < args.len() => {
                quickcheck = Some(args[i + 1].clone());
                i += 2;
            }
            other => return Err(format!("unknown flag '{other}'; {usage}")),
        }
    }
    if let Some(inp) = pending_in.take() {
        cases.push(WasmToolTestCase { input: inp, expected_output_substr: String::new() });
    }
    desc = crate::wasm_guest_shims::apply_explicit_sig_prefix(sig_opt.as_deref(), &desc)?;
    let (first_in, first_exp, extra) = match cases.split_first() {
        Some((first, rest)) => (first.input.as_str(), first.expected_output_substr.as_str(), rest),
        None => ("", "", &[][..]),
    };
    let out = store.forge_tool_with_cases_and_law(
        name, &desc, &source, first_in, first_exp, extra, quickcheck.as_deref(),
    )?;
    if let Some((_, _, ref rgb)) = out.selftest_ppm {
        if let Some(warn) = crate::wasm_guest_shims::detect_near_black_shader_warning(&source, rgb) {
            eprintln!("{warn}");
        }
    }
    let short = &out.entry.sha256[..12.min(out.entry.sha256.len())];
    let laws_sfx = if out.entry.quickcheck_laws.is_empty() { String::new() } else { format!(", laws={:?}(64)", out.entry.quickcheck_laws) };
    println!(
        "forged {} -> v{} ({short}, {} B, compile={:.2} ms [{}], aot={:.1} ms, tests={}{laws_sfx}, fuel={})",
        out.entry.name, out.entry.version, out.entry.byte_len, out.compile_ms,
        out.containment, out.aot_ms, out.total_test_cases, out.max_selftest_fuel,
    );
    Ok(())
}

/// Export a signed `.ask` (`ASKELCB1`) cartridge from one or more registered `WASIp2` tools.
pub fn run_pack_cli(store: &WasmToolStore, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", crate::wasm_guest_shims::format_tool_cli_help(Some("pack")).unwrap_or(""));
        return Ok(());
    }
    let mut tools: Vec<String> = Vec::new();
    let mut blobs: Vec<String> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--blob" if i + 1 < args.len() => {
                blobs.push(args[i + 1].clone());
                i += 2;
            }
            tok if tok.starts_with('-') => {
                return Err(format!(
                    "unknown flag '{tok}'; usage: askel pack <tool...> [-o <out.ask>] [--blob <sha256>]"
                ));
            }
            tok => {
                if out_path.is_none()
                    && !tools.is_empty()
                    && (tok.ends_with(".ask") || tok.ends_with(".crb"))
                {
                    out_path = Some(PathBuf::from(tok));
                } else {
                    tools.push(tok.to_string());
                }
                i += 1;
            }
        }
    }
    if tools.is_empty() {
        return Err(
            "usage: askel pack <tool1> [tool2...] [-o <out.ask>] [--blob <sha256>]".into(),
        );
    }
    let dst = out_path.unwrap_or_else(|| PathBuf::from(format!("{}.ask", tools[0])));
    let receipt = export_cartridge_file(store, &tools, &blobs, &dst)?;
    let pk12 = &receipt.author_pubkey_hex[..12.min(receipt.author_pubkey_hex.len())];
    let pay12 = &receipt.payload_sha256[..12.min(receipt.payload_sha256.len())];
    println!(
        "packed {} ({} B, entry={}, tools={:?}, cas_blobs={}, author={pk12}, payload_sha256={pay12}, 0 ambient hw grants)",
        dst.display(),
        receipt.total_bytes,
        receipt.entry_tool,
        receipt.tools_packed,
        receipt.cas_blobs_packed.len(),
    );
    Ok(())
}

/// Verify and unpack a signed `.ask` (`ASKELCB1`) cartridge into `store` (`0` `rustc`, `0 MiB` VRAM).
pub fn run_unpack_cli(store: &WasmToolStore, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", crate::wasm_guest_shims::format_tool_cli_help(Some("unpack")).unwrap_or(""));
        return Ok(());
    }
    let (path, policy) = crate::wasm_guest_shims::parse_unpack_cli_args(args)?;
    let receipt = import_cartridge_file(store, &path, &policy)?;
    let pk12 = &receipt.author_pubkey_hex[..12.min(receipt.author_pubkey_hex.len())];
    let store_total = store.list_tool_names().len();
    println!(
        "unpacked {} -> entry={}, tools={:?}, cas_blobs={}, tests_passed={}, author={pk12} (0 ambient hw grants; store_total={store_total} incl. 9 Starter Orchestra)",
        path.display(),
        receipt.entry_tool,
        receipt.tools_imported,
        receipt.cas_blobs_imported.len(),
        receipt.total_tests_passed,
    );
    let hw_caps: Vec<&str> = receipt
        .required_capabilities
        .iter()
        .map(String::as_str)
        .filter(|c| c.starts_with("askel:hw/"))
        .collect();
    if !hw_caps.is_empty() {
        println!(
            "  note: advisory hardware bus import(s) {:?}; pass `--hw <spec>` explicitly at runtime to grant access",
            hw_caps
        );
    }
    Ok(())
}

/// Live cryptographic + sandbox regression proof verifier (`askel verify [tool|--all|file.ask]`).
pub fn run_verify_cli(store: &WasmToolStore, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", crate::wasm_guest_shims::format_tool_cli_help(Some("verify")).unwrap_or(""));
        return Ok(());
    }
    match args.first().map(String::as_str) {
        None | Some("--all") | Some("all") => {
            let receipts = verify_all_tool_proofs(store)?;
            print!("{}", format_verify_receipts(&receipts));
            Ok(())
        }
        Some(target)
            if target.ends_with(".ask")
                || target.ends_with(".crb")
                || Path::new(target).is_file() =>
        {
            let insp = inspect_cartridge_file(Path::new(target))?;
            print!("{}", format_cartridge_inspection(&insp));
            Ok(())
        }
        Some(tool_name) => {
            let mut qc_law: Option<String> = None;
            let mut qc_cases = 64usize;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--quickcheck" | "--law" if i + 1 < args.len() => {
                        qc_law = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--cases" if i + 1 < args.len() => {
                        qc_cases = args[i + 1]
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --cases: {e}"))?;
                        i += 2;
                    }
                    other => {
                        return Err(format!(
                            "unknown verify flag '{other}'; usage: askel verify <tool> [--quickcheck <law>] [--cases N]"
                        ));
                    }
                }
            }
            let r = verify_tool_proofs(store, tool_name)?;
            print!("{}", format_verify_receipts(&[r]));
            if let Some(law_spec) = qc_law {
                let law = QuickCheckLaw::parse(&law_spec)?;
                let qc = run_quickcheck_registered(store, tool_name, &law, qc_cases)?;
                println!(
                    "  PASS  QUICKCHECK {:<11} law={:<20} cases={:<3} fuel={:<9} exec={:>7.1} us",
                    tool_name, qc.law, qc.cases_checked, qc.max_fuel, qc.total_exec_us
                );
            }
            Ok(())
        }
    }
}

/// `askel cartridge <inspect|pack|unpack> ...` dispatcher.
pub fn run_cartridge_cli(store: &WasmToolStore, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", crate::wasm_guest_shims::format_tool_cli_help(Some("cartridge")).unwrap_or(""));
        return Ok(());
    }
    match args.first().map(String::as_str) {
        Some("inspect") | Some("verify") => {
            let file = args
                .get(1)
                .ok_or_else(|| "usage: askel cartridge inspect <file.ask>".to_string())?;
            let insp = inspect_cartridge_file(Path::new(file))?;
            print!("{}", format_cartridge_inspection(&insp));
            Ok(())
        }
        Some("pack") | Some("export") => run_pack_cli(store, &args[1..]),
        Some("unpack") | Some("import") => run_unpack_cli(store, &args[1..]),
        Some(file) if file.ends_with(".ask") || file.ends_with(".crb") => {
            let insp = inspect_cartridge_file(Path::new(file))?;
            print!("{}", format_cartridge_inspection(&insp));
            Ok(())
        }
        _ => Err(
            "usage: askel cartridge <inspect <file.ask> | pack <tool...> [-o out.ask] | unpack <file.ask> [--trust-pubkey <hex>|--trust-author]>"
                .into(),
        ),
    }
}
