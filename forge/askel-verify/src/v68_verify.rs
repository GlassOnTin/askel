// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V68 retained QEMU/OVMF evidence frontend.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use askel_verify::efi_ovmf::V68Options;

const USAGE: &str = "Usage: askel-v68-verify [--artifact-dir DIR] [--efi-bin PATH] [--tcg] [--gdb PORT] [--timeout SECONDS]\n\
\n\
Defaults to a locked release EFI build and a unique target/efi-runs/<run-id> directory.\n\
--artifact-dir requires a new or empty directory. --efi-bin tests the exact supplied bytes.\n\
--tcg forces TCG. --gdb selects TCG, starts paused on 127.0.0.1, and prints attach instructions.\n\
--timeout overrides the boot timeout (1..=3600 seconds; defaults: KVM 25, TCG 60, GDB 3600).\n\
Live Linux QEMU/OVMF execution is mandatory; physical hardware is not tested.";

fn main() {
    if std::env::args_os().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return;
    }
    let options = match parse_args(std::env::args_os().skip(1).collect()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("askel-v68-verify: {error}\nTry `askel-v68-verify --help`.");
            std::process::exit(2);
        }
    };
    if let Err(error) = askel_verify::efi_ovmf::run_v68(options) {
        eprintln!("askel-v68-verify FAILED: {error}");
        std::process::exit(1);
    }
}

fn parse_args(args: Vec<OsString>) -> Result<V68Options, String> {
    let mut options = V68Options::default();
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
        } else if flag == "--gdb" {
            if options.gdb_port.is_some() {
                return Err("--gdb supplied more than once".into());
            }
            let value = unicode_value(next_value(&args, &mut index, flag)?, flag)?;
            let port = value
                .parse::<u16>()
                .map_err(|_| format!("invalid --gdb port `{value}` (expected 1..=65535)"))?;
            if port == 0 {
                return Err("--gdb port must be between 1 and 65535".into());
            }
            options.gdb_port = Some(port);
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
        } else {
            return Err(format!(
                "unrecognized argument `{}`",
                flag.to_string_lossy()
            ));
        }
    }
    Ok(options)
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
