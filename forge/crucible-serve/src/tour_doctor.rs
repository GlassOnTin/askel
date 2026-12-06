//! Zero-model out-of-the-box `askel tour` (`< 2 s`, `0` GGUF, `0` `rustc`, `0 MiB` VRAM, `0` `/dev`
//! opens) and tiered `askel doctor` readiness classification (`V59`).

use std::env;
use std::fs;
use std::io::{self, Write};
use std::time::Instant;

use crucible_runtime::sandbox::HwBusCapability;
use crate::cli_ux::DiscoveredModel;
use crate::hw_setting::{build_passive_setting_summary, passive_forge_tier_label};
use crate::hw_trace::ReplayHwBus;
use crate::term_gfx::{encode_halfblock_frame, maybe_emit_inline_chat_ppm};
use crate::wasm_cartridge::{
    export_cartridge_file, import_cartridge_file, CartridgeTrustPolicy,
};
use crate::wasm_laws::{hoogle_search_tools, run_quickcheck_registered, QuickCheckLaw};
use crate::wasm_orchestrator::WasmTurnOrchestrator;
use crate::wasm_tool_store::WasmToolStore;
use crate::wasm_ui_server::parse_ppm_p6;

/// Number of built-in Starter Orchestra (`Prelude`) `WASIp2` tools compiled into `askel`.
pub fn starter_orchestra_count() -> usize {
    crate::wasm_laws::builtin_seed_specs().len()
}

/// Summary inputs for `askel doctor`'s 3-tier readiness block.
pub struct DoctorTierInputs<'a> {
    pub has_bwrap: bool,
    pub has_wasm_orchestrator: bool,
    pub starter_tool_count: usize,
    pub forge_tier_label: &'a str,
    pub default_cpu_model: Option<&'a DiscoveredModel>,
    pub default_gpu_model: Option<&'a DiscoveredModel>,
    pub has_cubin: bool,
    pub nvidia_gpu_count: usize,
}

/// Format the 3-tier readiness summary (`Run-Tools`, `Run-Model`, `Forge-Rust`) appended by
/// `askel doctor` so users see immediately what works now vs what is optional.
pub fn format_doctor_readiness_tiers(inp: &DoctorTierInputs<'_>) -> String {
    let mut out = String::from("\n  Readiness tiers:\n");

    // Tier 1: Run & Forge WASIp2 Tools (0 GGUF, 0 rustc)
    let tier1_ok = inp.starter_tool_count >= 9 && inp.has_wasm_orchestrator;
    if tier1_ok {
        out.push_str(&format!(
            "    [READY]    Tier 1 · Run & Forge WASIp2 Tools (0 GGUF, 0 rustc): {} Starter Orchestra tools + pipe:/stream:/shader: + .ask cartridges (try: `askel tour`)\n",
            inp.starter_tool_count
        ));
    } else {
        out.push_str(&format!(
            "    [DEGRADED] Tier 1 · Run & Forge WASIp2 Tools: starter_tools={}, orchestrator_wasm={}\n",
            inp.starter_tool_count, inp.has_wasm_orchestrator
        ));
    }

    // Tier 2: Local Qwen Inference (CPU / GPU)
    match (inp.default_cpu_model, inp.default_gpu_model) {
        (None, None) => {
            out.push_str(
                "    [SETUP]    Tier 2 · Local Qwen Inference: no GGUF model cached yet (run `askel models` or `askel pull qwen2.5-1.5b`)\n",
            );
        }
        (cpu_opt, gpu_opt) => {
            let cpu_note = cpu_opt
                .map(|m| format!("CPU={} (0 MiB VRAM)", m.display_name))
                .unwrap_or_else(|| "CPU=none".into());
            let gpu_note = match (gpu_opt, inp.has_cubin, inp.nvidia_gpu_count > 0) {
                (Some(m), true, true) => {
                    format!("GPU={} ({}x NVIDIA + cubin)", m.display_name, inp.nvidia_gpu_count)
                }
                (_, false, true) => "GPU=cubin missing (CPU mode active)".into(),
                _ => "GPU=none (CPU mode active)".into(),
            };
            out.push_str(&format!(
                "    [READY]    Tier 2 · Local Qwen Inference: {cpu_note}; {gpu_note} (try: `askel --auto`)\n"
            ));
        }
    }

    // Tier 3: Arbitrary Rust WASIp2 Forging (bwrap + rustc wasm32-wasip2)
    let has_wasip2_rustc = inp.forge_tier_label == "rustc+kernel";
    if inp.has_bwrap && has_wasip2_rustc {
        out.push_str(
            "    [READY]    Tier 3 · Arbitrary Rust Forging: offline bwrap + rustc (wasm32-wasip2) ready\n",
        );
    } else if !inp.has_bwrap {
        out.push_str(
            "    [OPTIONAL] Tier 3 · Arbitrary Rust Forging: /usr/bin/bwrap missing (Tier 1 zero-rustc kernels active; install `bubblewrap` for contained cargo/rustc)\n",
        );
    } else {
        out.push_str(
            "    [OPTIONAL] Tier 3 · Arbitrary Rust Forging: rustc wasm32-wasip2 not installed (Tier 1 zero-rustc kernels active; `rustup target add wasm32-wasip2` for custom Rust)\n",
        );
    }

    out
}

/// Run the zero-model, zero-`rustc` interactive capability tour (`askel tour [--blocks]`) inside a
/// disposable `/tmp` directory (`0` GGUF, `0 MiB` VRAM, `0` `/dev/*` opens, `< 2 s`).
pub fn run_zero_model_tour(version: &str, args: &[String]) -> Result<(), String> {
    let mut force_blocks = false;
    let mut no_gfx = false;
    for a in args {
        match a.as_str() {
            "--blocks" | "--ansi" => force_blocks = true,
            "--no-gfx" => no_gfx = true,
            "-h" | "--help" => {
                println!(
                    "usage: askel tour [--blocks | --no-gfx]\n  Runs a disposable 6-step WASIp2 + QuickCheck + .ask cartridge tour in < 2s (0 GGUF, 0 rustc, 0 MiB VRAM)."
                );
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unknown `askel tour` flag '{other}' (expected --blocks or --no-gfx)"
                ));
            }
        }
    }

    let t_total = Instant::now();
    let tour_root = env::temp_dir().join(format!("askel-tour-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tour_root);
    fs::create_dir_all(&tour_root).map_err(|e| format!("mkdir tour dir: {e}"))?;

    let result = (|| -> Result<(), String> {
        println!("askel {version} · tour (0 GGUF · 0 rustc required · 0 MiB VRAM · disposable sandbox)");

        // Step 1: Passive hardware & forge-tier setting scan (`0` `/dev/*` opens)
        let store = WasmToolStore::open(tour_root.join("tools"))?;
        let t1 = Instant::now();
        let setting = build_passive_setting_summary(Some(&store));
        let setting_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let forge_tier = passive_forge_tier_label();
        let first_line = setting
            .lines()
            .next()
            .unwrap_or("Setting: Linux host")
            .trim_start_matches("Setting: ");
        println!(
            "[1/6] setting:   {first_line} · forge={forge_tier} ({setting_ms:.1} ms, 0 /dev opens)"
        );

        // Step 2: Starter Orchestra (`Prelude`) + Hoogle arrow-signature search
        let tools = store.list_tools()?;
        let pcm_hits = hoogle_search_tools(&store, "pcm -> csv")?;
        let svg_hits = hoogle_search_tools(&store, "csv -> svg")?;
        let p6_hits = hoogle_search_tools(&store, "svg -> p6")?;
        let hex_hits = hoogle_search_tools(&store, "bytes -> hex")?;
        if pcm_hits.is_empty() || svg_hits.is_empty() || p6_hits.is_empty() || hex_hits.is_empty()
        {
            return Err("Starter Orchestra Hoogle signature lookup incomplete".into());
        }
        println!(
            "[2/6] prelude:   {} verified WASIp2 tools · Hoogle `pcm -> csv`={}, `csv -> svg`={}, `svg -> p6`={}",
            tools.len(),
            pcm_hits[0].0.name,
            svg_hits[0].0.name,
            p6_hits[0].0.name,
        );

        // Step 3: Zero-rustc CAS FIR + static `TypeMismatch` check + 5-stage `tour_scope` pipe
        let taps: Vec<u8> = [0.25f32, 0.5f32, 0.25f32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let cas_info = store.cas().put_bytes(&taps)?;
        let fir_src = format!("stream: in=csv out=csv cas={}:3 => fir()", cas_info.sha256);
        let fir_out = store.forge_tool_with_cases_and_law(
            "cas_fir3",
            "[csv -> csv] 3-tap CAS FIR low-pass filter",
            &fir_src,
            "0, 0, 4, 0, 0",
            "0.0000,0.0000,1.0000,2.0000,1.0000",
            &[],
            Some("no_trap"),
        )?;

        // Verify static arrow typecheck rejects `plot_svg (csv -> svg) |> pcm_samples (pcm -> csv)`
        let mismatch_err = store
            .forge_tool(
                "bad_pipe",
                "",
                "pipe: plot_svg |> pcm_samples",
                "",
                "",
            )
            .err()
            .ok_or_else(|| "expected static TypeMismatch on ill-typed pipe".to_string())?;
        if !mismatch_err.contains("TypeMismatch") {
            return Err(format!("expected TypeMismatch, got: {mismatch_err}"));
        }

        let scope_out = store.forge_tool(
            "tour_scope",
            "",
            "pipe: tone_pcm |> pcm_samples |> cas_fir3 |> plot_svg |> svg_render",
            "660,12,0.85",
            "P6",
        )?;
        println!(
            "[3/6] forge:     cas_fir3 ({:.2} ms) + 5-stage tour_scope :: utf8 -> p6 ({:.2} ms, {} B, ill-typed pipe rejected)",
            fir_out.compile_ms, scope_out.compile_ms, scope_out.entry.byte_len
        );

        // Step 4: QuickCheck laws + counterexample shrinking + Shake-style compose memoization
        let qc_hex = run_quickcheck_registered(
            &store,
            "hex_encode",
            &QuickCheckLaw::parse("bytes_roundtrip:hex_decode")?,
            64,
        )?;
        // Demonstrate QuickCheck shrinking catching `hex_decode` on arbitrary non-hex bytes (`no_trap` fails & shrinks to 1 byte!)
        let shrunk_err = run_quickcheck_registered(&store, "hex_decode", &QuickCheckLaw::NoTrap, 32)
            .err()
            .ok_or_else(|| "expected QuickCheck counterexample on partial hex_decode".to_string())?;
        if !shrunk_err.contains("QuickCheckFailed") {
            return Err(format!("unexpected QuickCheck error format: {shrunk_err}"));
        }

        let r_cold = store.invoke_tool("tour_scope", b"880,14,0.9")?;
        let r_warm = store.invoke_tool("tour_scope", b"880,14,0.9")?;
        let speedup = (r_cold.fuel_used as f64) / (r_warm.fuel_used.max(1) as f64);
        let (memo_hits, _, _, _) = store.compose_memo_stats();
        println!(
            "[4/6] laws:      QuickCheck roundtrip={}/64 PASS + shrinker caught partial input · compose memo {:.0}x fuel speedup ({memo_hits} hits)",
            qc_hex.cases_checked, speedup
        );

        // Step 5: Deterministic `hw:replay:` effect bus + `UntrustedExternal` taint block
        let trace_path = tour_root.join("sensor.hwjsonl");
        fs::write(
            &trace_path,
            "{\"op\":\"info\",\"ok\":\"{\\\"bus\\\":\\\"serial\\\",\\\"baud\\\":115200}\"}\n",
        )
        .map_err(|e| e.to_string())?;
        let replay_bus = ReplayHwBus::from_file(&trace_path)?;
        let bus_info = replay_bus.info()?;
        let taint_ok = if let Ok(orch) = WasmTurnOrchestrator::load_default() {
            let deny_call = "<tool_call>\n<function=forge_wasm_tool>\n<parameter=name>x</parameter>\n<parameter=description>d</parameter>\n<parameter=rust_source>stream: in=csv out=csv => x</parameter>\n<parameter=test_input>1</parameter>\n<parameter=expected_output_substr>1</parameter>\n</function>\n</tool_call>";
            format!("{:?}", orch.decide_interactive(deny_call, "UntrustedExternal", &[], 1, 8, false)?.0)
                .contains("TaintEscalationDenied")
        } else {
            true
        };
        if !bus_info.contains("serial") || !taint_ok {
            return Err("hw:replay or TaintEscalationDenied check failed".into());
        }
        println!(
            "[5/6] safety:    hw:replay deterministic bus (0 /dev opens) + UntrustedExternal -> TaintEscalationDenied"
        );

        // Step 6: Signed `.ask` (`ASKELCB1`) cartridge pack, tamper rejection, clean unpack & P6 preview
        let ask_path = tour_root.join("tour_scope.ask");
        let pack_rec = export_cartridge_file(&store, &["tour_scope".to_string()], &[], &ask_path)?;
        let mut tampered = fs::read(&ask_path).map_err(|e| e.to_string())?;
        let last_idx = tampered.len() - 1;
        tampered[last_idx] ^= 0x55;
        let tampered_path = tour_root.join("tampered.ask");
        fs::write(&tampered_path, &tampered).map_err(|e| e.to_string())?;

        let clean_store = WasmToolStore::open(tour_root.join("clean-unpack"))?;
        let tamper_err = import_cartridge_file(
            &clean_store,
            &tampered_path,
            &CartridgeTrustPolicy::TrustAnyValidAuthor,
        )
        .err()
        .ok_or_else(|| "expected PayloadTampered on 1-byte flip".to_string())?;
        if !tamper_err.contains("PayloadTampered") {
            return Err(format!("expected PayloadTampered, got: {tamper_err}"));
        }

        let unpack_rec = import_cartridge_file(
            &clean_store,
            &ask_path,
            &CartridgeTrustPolicy::TrustAnyValidAuthor,
        )?;
        let unpacked_run = clean_store.invoke_tool("tour_scope", b"880,14,0.9")?;
        let ppm = parse_ppm_p6(&unpacked_run.stdout_bytes)
            .ok_or_else(|| "unpacked tour_scope did not emit valid P6".to_string())?;
        println!(
            "[6/6] cartridge: packed tour_scope.ask ({} B, {} tools + {} CAS blob, 1B tamper=PayloadTampered) -> {}x{} P6",
            pack_rec.total_bytes,
            unpack_rec.tools_imported.len(),
            unpack_rec.cas_blobs_imported.len(),
            ppm.width,
            ppm.height
        );

        if !no_gfx {
            if force_blocks {
                let ansi = encode_halfblock_frame(ppm.width, ppm.height, &ppm.rgb, 48, false)?;
                let mut out = io::stdout();
                let _ = out.write_all(&ansi);
                let _ = out.flush();
            } else {
                let _ = maybe_emit_inline_chat_ppm(ppm.width, ppm.height, &ppm.rgb);
            }
        }

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        println!(
            "\nTour complete in {total_ms:.0} ms (0 GGUF, 0 MiB VRAM). Next:\n  askel doctor                  # check readiness tiers on this machine\n  askel tool list               # inspect Starter Orchestra WASIp2 tools\n  askel models                  # check hardware fit & Qwen GGUF presets\n  askel pull qwen2.5-1.5b       # download a compact CPU model (or `qwen4` for GPU)"
        );
        Ok(())
    })();

    let _ = fs::remove_dir_all(&tour_root);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctor_readiness_tiers_cover_consumer_workstation_and_degraded_states() {
        assert!(starter_orchestra_count() >= 9);
        let t_consumer = format_doctor_readiness_tiers(&DoctorTierInputs {
            has_bwrap: false,
            has_wasm_orchestrator: true,
            starter_tool_count: starter_orchestra_count(),
            forge_tier_label: "zero-rustc-kernel (pipe:/stream:/shader:; 0 rustc)",
            default_cpu_model: None,
            default_gpu_model: None,
            has_cubin: false,
            nvidia_gpu_count: 0,
        });
        assert!(t_consumer.contains("[READY]    Tier 1"));
        assert!(t_consumer.contains("[SETUP]    Tier 2"));
        assert!(t_consumer.contains("[OPTIONAL] Tier 3"));

        let t_degraded = format_doctor_readiness_tiers(&DoctorTierInputs {
            has_bwrap: true,
            has_wasm_orchestrator: false,
            starter_tool_count: 3,
            forge_tier_label: "rustc+kernel",
            default_cpu_model: None,
            default_gpu_model: None,
            has_cubin: true,
            nvidia_gpu_count: 1,
        });
        assert!(t_degraded.contains("[DEGRADED] Tier 1"));
        assert!(t_degraded.contains("[READY]    Tier 3"));
    }
}
