// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use askel_trajectories::{validate_jsonl, TrajectoryRecord};

fn usage() {
    eprintln!(
        "askel-traj: Contract #4 verified trajectory validator & scrubber

USAGE:
  askel-traj validate <FILE.jsonl>
  askel-traj scrub <IN.jsonl> <OUT.jsonl>"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "validate" => {
            let path = Path::new(&args[2]);
            let content = match fs::read_to_string(path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error reading {}: {e}", path.display());
                    process::exit(1);
                }
            };
            match validate_jsonl(&content) {
                Ok(s) => {
                    println!(
                        "PASS: {} validated ({} total: {} recovery, {} verified, {} preference pair(s))",
                        path.display(),
                        s.total_records,
                        s.recovery_records,
                        s.verified_records,
                        s.preference_pairs
                    );
                }
                Err(errs) => {
                    eprintln!("FAIL: {} failed Contract #4 promotion gate ({} error(s)):", path.display(), errs.len());
                    for e in errs {
                        eprintln!("  - {e}");
                    }
                    process::exit(2);
                }
            }
        }
        "scrub" => {
            if args.len() < 4 {
                usage();
                process::exit(1);
            }
            let in_path = Path::new(&args[2]);
            let out_path = Path::new(&args[3]);
            let content = match fs::read_to_string(in_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error reading {}: {e}", in_path.display());
                    process::exit(1);
                }
            };
            let mut out_lines = Vec::new();
            let mut total_redactions = 0usize;
            for (i, line) in content.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                match TrajectoryRecord::from_json_line(t) {
                    Ok(mut rec) => {
                        total_redactions += rec.scrub_and_normalize();
                        out_lines.push(rec.to_json().to_compact_string());
                    }
                    Err(e) => {
                        eprintln!("line {}: parse error: {e}", i + 1);
                        process::exit(1);
                    }
                }
            }
            let out_text = format!("{}\n", out_lines.join("\n"));
            if let Err(e) = fs::write(out_path, out_text) {
                eprintln!("error writing {}: {e}", out_path.display());
                process::exit(1);
            }
            println!(
                "Scrubbed {} record(s) -> {} ({total_redactions} secret redaction(s))",
                out_lines.len(),
                out_path.display()
            );
        }
        _ => {
            usage();
            process::exit(1);
        }
    }
}
