// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V70 bounded post-ExitBootServices reset frontend (gate B2.2).

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use askel_verify::efi_ovmf::V70Options;

const USAGE: &str = "Usage: askel-v70-verify [--artifact-dir DIR] [--efi-bin PATH] [--tcg] [--timeout SECONDS] [--completion-runs N] [--fault-runs N]\n\
\n\
Runs the bounded post-ExitBootServices reset gate as a scenario loop: one\n\
normal-completion scenario plus N panic and N trap fault-reboot scenarios\n\
(default 1 + 3 + 3 = 7 QEMU boots). Each scenario retains its own evidence\n\
directory under target/efi-runs/, or as v70-* subdirectories inside\n\
--artifact-dir (which must be new or empty).\n\
--efi-bin tests the exact supplied bytes. --tcg forces TCG.\n\
--timeout overrides the per-scenario bound (1..=3600 seconds; defaults:\n\
completion KVM 25 / TCG 60, fault-reboot KVM 45 / TCG 120).\n\
--completion-runs N and --fault-runs N accept 0..=100; both cannot be 0.\n\
Completion scenarios assert the unchanged B1.1 receipt and QMP SHUTDOWN with\n\
no bounded-reset ladder events; fault scenarios assert the injected fault\n\
event, efi_bounded_reset, a second efi_entry in the persistent serial log,\n\
and that no AskelReceipt was persisted.\n\
Live Linux QEMU/OVMF execution is mandatory; physical hardware is not tested.";

fn main() {
    if std::env::args_os().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return;
    }
    let options = match parse_args(std::env::args_os().skip(1).collect()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("askel-v70-verify: {error}\nTry `askel-v70-verify --help`.");
            std::process::exit(2);
        }
    };
    if let Err(error) = askel_verify::efi_ovmf::run_v70(options) {
        eprintln!("askel-v70-verify FAILED: {error}");
        std::process::exit(1);
    }
}

fn parse_args(args: Vec<OsString>) -> Result<V70Options, String> {
    let mut options = V70Options::default();
    let mut completion_runs_seen = false;
    let mut fault_runs_seen = false;
    let mut index = 0usize;
    while index < args.len() {
        let flag = &args[index];
        index += 1;
        if flag == "--artifact-dir" {
            if options.artifact_dir.is_some() {
                return Err("--artifact-dir supplied more than once".into());
            }
            options.artifact_dir = Some(PathBuf::from(next_value(&args, &mut index, flag)?));
        } else if flag == "--efi-bin" {
            if options.efi_bin.is_some() {
                return Err("--efi-bin supplied more than once".into());
            }
            options.efi_bin = Some(PathBuf::from(next_value(&args, &mut index, flag)?));
        } else if flag == "--tcg" {
            if options.force_tcg {
                return Err("--tcg supplied more than once".into());
            }
            options.force_tcg = true;
        } else if flag == "--timeout" {
            if options.timeout_seconds.is_some() {
                return Err("--timeout supplied more than once".into());
            }
            let value = unicode_value(next_value(&args, &mut index, flag)?, flag)?;
            let seconds = value
                .parse::<u64>()
                .map_err(|_| format!("invalid --timeout value `{value}` (expected 1..=3600)"))?;
            if !(1..=3600).contains(&seconds) {
                return Err("--timeout must be between 1 and 3600 seconds".into());
            }
            options.timeout_seconds = Some(seconds);
        } else if flag == "--completion-runs" {
            if completion_runs_seen {
                return Err("--completion-runs supplied more than once".into());
            }
            completion_runs_seen = true;
            options.completion_runs = parse_run_count(next_value(&args, &mut index, flag)?, flag)?;
        } else if flag == "--fault-runs" {
            if fault_runs_seen {
                return Err("--fault-runs supplied more than once".into());
            }
            fault_runs_seen = true;
            options.fault_runs = parse_run_count(next_value(&args, &mut index, flag)?, flag)?;
        } else {
            return Err(format!(
                "unrecognized argument `{}`",
                flag.to_string_lossy()
            ));
        }
    }
    Ok(options)
}

fn parse_run_count(value: OsString, flag: &OsStr) -> Result<u32, String> {
    let flag_name = flag.to_string_lossy();
    let value = unicode_value(value, flag)?;
    let count = value
        .parse::<u32>()
        .map_err(|_| format!("invalid {flag_name} value `{value}` (expected 0..=100)"))?;
    if count > 100 {
        return Err(format!("{flag_name} must be between 0 and 100"));
    }
    Ok(count)
}

fn next_value(args: &[OsString], index: &mut usize, flag: &OsStr) -> Result<OsString, String> {
    if *index >= args.len() {
        return Err(format!("{} requires a value", flag.to_string_lossy()));
    }
    let value = args[*index].clone();
    *index += 1;
    Ok(value)
}

fn unicode_value(value: OsString, flag: &OsStr) -> Result<String, String> {
    value.into_string().map_err(|_| {
        format!(
            "{} value must be valid UTF-8 decimal digits",
            flag.to_string_lossy()
        )
    })
}