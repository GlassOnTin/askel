//! Resumable Hugging Face GGUF pull planner and header-verified downloader (`crucible pull`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crucible_runtime::gguf::GgufFile;

use crate::cli_ux::{default_model_search_dirs, discover_all_models, format_size, peek_gguf_model};
use crate::model_catalog::{
    evaluate_model_fit, find_preset, HardwareProfile, ModelFit, QWEN_CATALOG,
};

/// One shard / file inside a [`PullPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullItem {
    pub url: String,
    pub dest_path: PathBuf,
    pub expected_bytes: Option<u64>,
    pub already_present: bool,
}

/// Resolved download plan for `crucible pull <preset | repo:file | url>`.
#[derive(Debug, Clone)]
pub struct PullPlan {
    pub label: String,
    pub hf_repo: String,
    pub dest_root: PathBuf,
    pub items: Vec<PullItem>,
    pub fit: Option<ModelFit>,
}

/// Default writable model download directory (`$CRUCIBLE_MODELS_DIR` or `${XDG_CACHE_HOME:-~/.cache}/crucible/models`).
pub fn default_pull_dir() -> PathBuf {
    if let Ok(custom) = env::var("CRUCIBLE_MODELS_DIR") {
        let t = custom.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    default_model_search_dirs()
        .into_iter()
        .next()
        .map(|(p, _, _)| p)
        .unwrap_or_else(|| env::temp_dir().join("crucible-models"))
}

/// Resolve a `crucible pull` target (`preset_id`, `org/repo:file1.gguf[,file2.gguf]`, or `https://.../*.gguf`).
pub fn build_pull_plan(
    target: &str,
    explicit_dir: Option<&Path>,
    hw: &HardwareProfile,
) -> Result<PullPlan, String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(
            "usage: crucible pull <preset | org/repo:file.gguf | https://.../*.gguf> [--dir <path>] [--dry-run]"
                .into(),
        );
    }
    let dest_root = explicit_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_pull_dir);
    let hf_base = env::var("CRUCIBLE_HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let hf_base = hf_base.trim_end_matches('/');

    if let Some(preset) = find_preset(trimmed) {
        let base_dir = match preset.subdir {
            Some(sub) => dest_root.join(sub),
            None => dest_root.clone(),
        };
        let mut items = Vec::with_capacity(preset.files.len());
        for (idx, rel) in preset.files.iter().enumerate() {
            let url = format!("{hf_base}/{}/resolve/main/{rel}", preset.hf_repo);
            let dest_path = base_dir.join(rel);
            let expected = if idx == 0 {
                Some(preset.primary_bytes)
            } else if idx == 1 && preset.ple_bytes > 0 {
                Some(preset.ple_bytes)
            } else {
                None
            };
            let already_present = peek_valid_gguf_file(&dest_path);
            items.push(PullItem {
                url,
                dest_path,
                expected_bytes: expected,
                already_present,
            });
        }
        let fit = evaluate_model_fit(
            preset.primary_bytes,
            preset.ple_bytes,
            preset.is_gpu_arch(),
            preset.params,
            hw,
        );
        return Ok(PullPlan {
            label: preset.id.to_string(),
            hf_repo: preset.hf_repo.to_string(),
            dest_root,
            items,
            fit: Some(fit),
        });
    }

    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let fname = trimmed
            .split('?')
            .next()
            .unwrap_or(trimmed)
            .rsplit('/')
            .next()
            .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
            .ok_or_else(|| format!("URL '{}' must end with a .gguf filename", trimmed))?;
        let dest_path = dest_root.join(fname);
        let already_present = peek_valid_gguf_file(&dest_path);
        return Ok(PullPlan {
            label: fname.to_string(),
            hf_repo: "direct-url".into(),
            dest_root,
            items: vec![PullItem {
                url: trimmed.to_string(),
                dest_path,
                expected_bytes: None,
                already_present,
            }],
            fit: None,
        });
    }

    if let Some((repo, files_csv)) = trimmed.split_once(':') {
        let repo = repo.trim();
        if !repo.contains('/') || repo.starts_with('/') || repo.contains("..") {
            return Err(format!(
                "invalid HuggingFace repo '{repo}' (expected org/repo:filename.gguf)"
            ));
        }
        let files: Vec<&str> = files_csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if files.is_empty() {
            return Err("missing .gguf filename after ':' (expected org/repo:file.gguf)".into());
        }
        let mut items = Vec::with_capacity(files.len());
        for rel in files {
            if !rel.to_ascii_lowercase().ends_with(".gguf") || rel.contains("..") {
                return Err(format!("invalid GGUF relative path '{rel}'"));
            }
            let url = format!("{hf_base}/{repo}/resolve/main/{rel}");
            let dest_path = dest_root.join(rel);
            let already_present = peek_valid_gguf_file(&dest_path);
            items.push(PullItem {
                url,
                dest_path,
                expected_bytes: None,
                already_present,
            });
        }
        return Ok(PullPlan {
            label: trimmed.to_string(),
            hf_repo: repo.to_string(),
            dest_root,
            items,
            fit: None,
        });
    }

    let known: Vec<&str> = QWEN_CATALOG.iter().map(|p| p.id).collect();
    Err(format!(
        "unknown Qwen preset '{trimmed}'.\nKnown presets: {}\nOr pass `org/repo:file.gguf` or a direct `https://.../*.gguf` URL.",
        known.join(", ")
    ))
}

fn peek_valid_gguf_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let aria = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|f| path.with_file_name(format!("{f}.aria2")))
        .unwrap_or_default();
    if aria.exists() {
        return false;
    }
    GgufFile::open(path).is_ok()
}

/// Execute a [`PullPlan`] (or print dry-run details without network traffic when `dry_run` is true).
pub fn execute_pull_plan(plan: &PullPlan, dry_run: bool, force: bool) -> Result<PathBuf, String> {
    if let Some(ref fit) = plan.fit {
        println!(
            "preset: {} ({}) · fit={} · {}",
            plan.label,
            plan.hf_repo,
            fit.tier.label(),
            fit.note
        );
        if !fit.tier.is_runnable() && !dry_run && !force {
            return Err(format!(
                "preset '{}' is '{}' on this hardware ({}). Pass --force to download anyway or run `crucible models` for fitted presets.",
                plan.label,
                fit.tier.label(),
                fit.note
            ));
        }
    }

    if !dry_run && !force {
        let local = discover_all_models();
        if let Some(preset) = find_preset(&plan.label) {
            if let Some(first_file) = preset.files.first() {
                let stem = Path::new(first_file)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                let clean = stem.split("-00001-of-").next().unwrap_or(stem);
                if let Some(found) = local
                    .iter()
                    .find(|m| m.display_name.eq_ignore_ascii_case(clean))
                {
                    println!(
                        "already installed at {} ({})",
                        found.path.display(),
                        format_size(found.file_bytes)
                    );
                    return Ok(found.path.clone());
                }
            }
        }
    }

    if dry_run {
        println!("dry-run pull plan -> {}", plan.dest_root.display());
        for (idx, item) in plan.items.iter().enumerate() {
            let sz = item
                .expected_bytes
                .map(|b| format!(" (~{})", format_size(b)))
                .unwrap_or_default();
            let state = if item.already_present {
                " [present]"
            } else {
                ""
            };
            println!(
                "  [{}/{}] {} -> {}{}{}",
                idx + 1,
                plan.items.len(),
                item.url,
                item.dest_path.display(),
                sz,
                state
            );
        }
        return Ok(plan.items[0].dest_path.clone());
    }

    let has_aria2 = Command::new("aria2c")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let hf_token = env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty());

    for (idx, item) in plan.items.iter().enumerate() {
        if item.already_present && !force {
            println!(
                "  [{}/{}] already present: {}",
                idx + 1,
                plan.items.len(),
                item.dest_path.display()
            );
            continue;
        }
        let parent = item
            .dest_path
            .parent()
            .ok_or_else(|| format!("invalid destination {}", item.dest_path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        let fname = item
            .dest_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("missing destination filename")?;

        println!(
            "  [{}/{}] downloading {} -> {}",
            idx + 1,
            plan.items.len(),
            item.url,
            item.dest_path.display()
        );

        if has_aria2 {
            let mut cmd = Command::new("aria2c");
            cmd.args([
                "--continue=true",
                "--max-connection-per-server=8",
                "--split=8",
                "--min-split-size=16M",
                "--file-allocation=none",
                "--console-log-level=warn",
                "--summary-interval=0",
                "-d",
            ])
            .arg(parent)
            .args(["-o", fname]);
            if let Some(ref tok) = hf_token {
                cmd.arg(format!("--header=Authorization: Bearer {tok}"));
            }
            cmd.arg(&item.url);
            let status = cmd
                .status()
                .map_err(|e| format!("spawn aria2c: {e}"))?;
            if !status.success() {
                return Err(format!("aria2c failed downloading {}", item.url));
            }
        } else {
            let part = item.dest_path.with_file_name(format!("{fname}.part"));
            let mut cmd = Command::new("curl");
            cmd.args(["-fL", "-C", "-", "--retry", "3", "-o"])
                .arg(&part);
            if let Some(ref tok) = hf_token {
                cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
            }
            cmd.arg(&item.url);
            let status = cmd
                .status()
                .map_err(|e| format!("spawn curl (install curl or aria2c): {e}"))?;
            if !status.success() {
                return Err(format!("curl failed downloading {}", item.url));
            }
            fs::rename(&part, &item.dest_path).map_err(|e| {
                format!(
                    "rename {} -> {}: {e}",
                    part.display(),
                    item.dest_path.display()
                )
            })?;
        }

        GgufFile::open(&item.dest_path).map_err(|e| {
            format!(
                "downloaded file {} failed GGUF header validation: {e}",
                item.dest_path.display()
            )
        })?;
    }

    let primary = &plan.items[0].dest_path;
    if let Some(m) = peek_gguf_model(primary, "xdg-cache") {
        let run_flag = if m.is_gpu_compatible() { " --gpu" } else { "" };
        println!(
            "ready: {} ({}, {}) · run: crucible{} --model {}",
            m.display_name,
            m.arch,
            format_size(m.file_bytes),
            run_flag,
            m.display_name
        );
    }
    Ok(primary.clone())
}
