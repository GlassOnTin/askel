//! Generic model-agnostic `WASIp2` REPL I/O pipes (`/pipe`, `/listen`) and standalone
//! `crucible tool` CLI subcommands (`list`, `inspect`, `import`, `run`, `rollback`, `blob-put`, `blobs`).
//!
//! Keeps Crucible 100% free of built-in speech/TTS/STT/protocol dependencies while letting a user
//! attach any verified `.wasm` component as "ears" (`hw:mic` -> `ears.wasm` -> prompt) or "voice"
//! (assistant reply -> `voice.wasm` -> `hw:pcm`), or run/import external `.wasm` tools standalone
//! at `0 MiB` GPU VRAM (`V54`).

use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;

use crucible_runtime::sandbox::WasmResourceLimits;
use crate::workspace_mux::WorkspaceTaint;

use crate::hw_bus::{is_hw_bus_spec, open_linux_hw_bus};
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
                            "WASIp2 tool '{}' is not registered (use `/tools` or `crucible tool import`)",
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
                            "WASIp2 tool '{}' is not registered (use `/tools` or `crucible tool import`)",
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

/// Standalone `crucible tool ...` CLI dispatcher (`0 MiB` GPU VRAM, no model load required).
pub fn run_tool_cli_subcommand(
    store: &WasmToolStore,
    args: &[String],
    passthrough: &[String],
) -> Result<(), String> {
    let sub = args.first().map(String::as_str).unwrap_or("list");
    match sub {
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
                    println!(
                        "  {:<20} v{:<2} {short}  {:>7} B  {:>2} test(s)  fuel={:<8}  {}",
                        t.name,
                        t.version,
                        t.byte_len,
                        t.test_cases.len(),
                        t.max_selftest_fuel,
                        t.description
                    );
                }
            }
            Ok(())
        }
        "inspect" => {
            let name = args
                .get(1)
                .ok_or_else(|| "usage: crucible tool inspect <name>".to_string())?;
            let report = store.format_tool_inspection(name, None, None)?;
            print!("{report}");
            Ok(())
        }
        "rollback" => {
            let name = args
                .get(1)
                .ok_or_else(|| "usage: crucible tool rollback <name>".to_string())?;
            let restored = store.rollback_tool(name)?;
            let short = &restored.sha256[..restored.sha256.len().min(12)];
            println!(
                "rolled back {} -> v{} ({short}, {} B)",
                restored.name, restored.version, restored.byte_len
            );
            Ok(())
        }
        "import" => {
            let name = args.get(1).ok_or_else(|| {
                "usage: crucible tool import <name> <file.wasm> [--desc <text>] [--test-in <s1> --test-expect <s2>]"
                    .to_string()
            })?;
            let file_s = args.get(2).ok_or_else(|| {
                "usage: crucible tool import <name> <file.wasm> [--desc <text>]".to_string()
            })?;
            let mut desc = format!("Imported WASIp2 component {name}");
            let mut test_in: Option<String> = None;
            let mut test_exp: Option<String> = None;
            let mut idx = 3usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--desc" | "-d" if idx + 1 < args.len() => {
                        desc = args[idx + 1].clone();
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
                "usage: crucible tool run <name> [--hw <spec>] [--compute] [--input <text>] [-- <args...>]"
                    .to_string()
            })?;
            let mut hw_spec: Option<String> = None;
            let mut compute = false;
            let mut explicit_input: Option<Vec<u8>> = None;
            let mut tool_args: Vec<String> = Vec::new();
            let mut idx = 2usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--hw" if idx + 1 < args.len() => {
                        hw_spec = Some(args[idx + 1].clone());
                        idx += 2;
                    }
                    "--compute" => {
                        compute = true;
                        idx += 1;
                    }
                    "--input" if idx + 1 < args.len() => {
                        explicit_input = Some(args[idx + 1].as_bytes().to_vec());
                        idx += 2;
                    }
                    other => {
                        tool_args.push(other.to_string());
                        idx += 1;
                    }
                }
            }
            tool_args.extend(passthrough.iter().cloned());
            let stdin_bytes = match explicit_input {
                Some(b) => b,
                None if !io::stdin().is_terminal() => {
                    let mut buf = Vec::new();
                    io::stdin()
                        .read_to_end(&mut buf)
                        .map_err(|e| format!("read stdin: {e}"))?;
                    buf
                }
                None => Vec::new(),
            };
            let hw_cap = match hw_spec {
                Some(ref spec) => {
                    if !is_hw_bus_spec(spec) {
                        return Err(format!("invalid --hw spec '{spec}'"));
                    }
                    Some(open_linux_hw_bus(spec))
                }
                None => None,
            };
            let limits = if compute {
                WasmResourceLimits::compute()
            } else {
                WasmResourceLimits {
                    max_fuel: 100_000_000,
                    max_memory_mib: 64,
                    max_wall_ms: 2_000,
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
            let file_s = args
                .get(1)
                .ok_or_else(|| "usage: crucible tool blob-put <path>".to_string())?;
            let info = store.cas().put_file(Path::new(file_s))?;
            println!("{}  {} B", info.sha256, info.byte_len);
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
        other => Err(format!(
            "unknown `crucible tool` subcommand '{other}' (expected: list, inspect, import, run, rollback, blob-put, blobs)"
        )),
    }
}
